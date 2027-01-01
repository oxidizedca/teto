/*
 * Copyright (C) 2023 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "berberis/runtime_primitives/translation_cache.h"

#include <linux/futex.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <ctime>
#include <map>
#include <new>
#include <mutex>  // std::lock_guard, std::mutex

#include "berberis/base/bit_util.h"
#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"

#include "berberis/runtime_primitives/jit_retire.h"
#include "berberis/runtime_primitives/code_pool.h"

#include "hot_profile.inc"

namespace berberis {

#include "profile_index.inc"

bool TranslationCache::TryCaptureProfile(SampleEntry* sample) {
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock || forking_) return false;
  auto* e = LookupGuestCodeEntryUnsafe(sample->pc);
  if (!e || e->kind!=sample->kind || e->guest_size!=sample->span || !e->host_size ||
      (e->kind!=GuestCodeEntry::Kind::kFinalLite &&
       e->kind!=GuestCodeEntry::Kind::kHeavyOptimized)) return false;
  sample->host=e->host_code->load();
  sample->length=e->host_size;
  return true;
}

TranslationCache::Swap TranslationCache::TryCaptureFinal(GuestAddr pc, SampleEntry* out) {
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock || forking_) return Swap::kBusy;
  auto* e = LookupGuestCodeEntryUnsafe(pc);
  if (!e || !e->host_size || !e->guest_size ||
      (e->kind != GuestCodeEntry::Kind::kFinalLite &&
       e->kind != GuestCodeEntry::Kind::kHeavyOptimized)) return Swap::kGone;
  *out = {pc, e->host_code->load(), e->host_size, e->guest_size, e->kind};
  return Swap::kOk;
}

void TranslationCache::CloseHotAdmissions() {
  std::lock_guard lock(mutex_);
  hot_profile::online::session.store(0, std::memory_order_release);
}

TranslationCache::Swap TranslationCache::TrySwapLive(const SampleEntry& from, HostCodePiece to) {
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock || forking_) return Swap::kBusy;
  auto* e = LookupGuestCodeEntryUnsafe(from.pc);
  if (!e || (from.kind != GuestCodeEntry::Kind::kHeavyOptimized &&
             from.kind != GuestCodeEntry::Kind::kFinalLite) ||
      e->kind != from.kind || e->host_code->load() != from.host ||
      e->host_size != from.length || e->guest_size != from.span ||
      (to.code && InHistoryPool(from.host))) return Swap::kGone;
  if (to.code && to.size) {
    const bool permanent = InHistoryPool(to.code);
    if (!permanent && jit_retire::IsTracked(from.host) &&
        !hot_profile::online::TakesReference(from, to))
      return Swap::kGone;
    if (sample_index_) sample_index_->Replace(from.pc, *e, from.host, e->kind, to);
    e->host_size = to.size;
    e->host_code->store(to.code);
    // Unlike a temporary promotion, this entry will never be restored.
    // Invalidation sees the new owner or the old one, never both.
    if (permanent) hot_profile::online::RetireInstalled(from.host);
  }
  return Swap::kOk;
}

bool TranslationCache::TryCopySampleEntries(GuestAddr* cursor, SampleEntry (&out)[64],
                                              size_t* used, bool* done) {
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock || forking_) return false;
  auto* index = sample_index_;
  // Seed a cold index alongside the caller's existing full scan. An
  // interrupted traversal resumes at its high-water mark on the next pass.
  const bool seed = index && !index->ready && !index->failed && *cursor <= index->cursor;
  auto it = guest_entries_.lower_bound(*cursor);
  for (unsigned i = 0; i < 64 && it != guest_entries_.end(); ++i, ++it) {
    const auto& entry = it->second;
    if (!entry.host_size || !SampleIndex::Present(entry.kind)) continue;
    const auto host = entry.host_code->load(std::memory_order_relaxed);
    if (seed && it->first >= index->cursor)
      index->Change(it->first, host, entry.host_size, true);
    if (SampleIndex::Sampled(entry.kind))
      out[(*used)++] = {it->first, host, entry.host_size, entry.guest_size, entry.kind};
  }
  *done = it == guest_entries_.end();
  if (!*done) *cursor = it->first;
  if (seed) {
    if (*done) index->ready = true;
    else if (*cursor > index->cursor) index->cursor = *cursor;
  }
  return true;
}

namespace {
// Wait on the actual, stable dispatch slot. The stripe only avoids a syscall
// when there are no waiters. A collision cannot wake a different guest PC.
struct alignas(64) WaitStripe {
  std::atomic<unsigned> count{0};
};
constinit WaitStripe waiters[64];

auto& WaitCount(const std::atomic<HostCodeAddr>* slot) {
  return waiters[(reinterpret_cast<uintptr_t>(slot) >> 2) & 63].count;
}

void WakeSlot(std::atomic<HostCodeAddr>* slot) {
  if (!WaitCount(slot).load()) return;
  ScopedErrno preserve;
  syscall(SYS_futex, slot, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
}  // namespace

// Entered only from the three temporary trampolines, including direct JIT
// transfers. Return to ExecuteGuest to deliver signals and reload the slot.
extern "C" __attribute__((used, visibility("hidden"))) void
berberis_WaitForPublication(ThreadState* state) {
  static_assert(sizeof(std::atomic<HostCodeAddr>) == sizeof(uint32_t));
  const auto pc = GetInsnAddr(GetCPUState(*state));
  const auto* slot = TranslationCache::GetInstance()->GetHostCodePtr(pc);
  const auto expected = slot->load();
  if (expected != kEntryTranslating && expected != kEntryInvalidating &&
      expected != kEntryWrapping) return;
  // Concurrent first translations usually finish before a sleep/wake round
  // trip. Only this state gets the longer, still bounded spin window.
  const int spins = expected == kEntryTranslating ? 1024 : 32;
  for (int i = 0; i < spins; ++i) {
    if (slot->load(std::memory_order_relaxed) != expected) return;
    __builtin_ia32_pause();
  }
  ScopedErrno preserve;
  auto& count = WaitCount(slot);
  count.fetch_add(1);
  // Pair with the publisher's seq_cst slot store followed by WaitCount.
  // FUTEX_WAIT further checks the expected value at enqueue. Bound a missed
  // signal, spurious wake or same-value ABA to a single short wait.
  if (slot->load() == expected && !ArePendingSignalsPresent(*state)) {
    constexpr timespec timeout{0, 1000000};
    if (syscall(SYS_futex, slot, FUTEX_WAIT_PRIVATE, expected, &timeout, nullptr, 0) < 0 &&
        errno != EAGAIN && errno != EINTR && errno != ETIMEDOUT) {
      constexpr timespec fallback{0, 50000};
      nanosleep(&fallback, nullptr);
    }
  }
  count.fetch_sub(1);
}

void TranslationCache::PrepareFork() {
  std::unique_lock lock(mutex_);
  // MappingMutex serializes forks. The heap and code pools must still be
  // accessible to the producers we are draining.
  forking_ = true;
  publications_.wait(lock, [this] { return publishers_ == 0; });
  address_map_.LockForFork();
  PrepareHotPoolFork();
  lock.release();  // Both parent and child call FinishFork.
}

void TranslationCache::FinishFork(bool child) {
  // Private futex sleepers belong only to the parent.
  if (child) {
    // MADV_DONTFORK excludes all index pages. A child that starts its own
    // trainer rebuilds the index against its private copy of guest_entries_.
    sample_index_ = nullptr;
    sample_index_failed_ = false;
    hot_profile::AfterForkChild();
    for (auto& bucket : waiters) bucket.count.store(0, std::memory_order_relaxed);
  }
  FinishHotPoolFork(child);
  address_map_.UnlockAfterFork();
  forking_ = false;
  mutex_.unlock();
  publications_.notify_all();
}

void TranslationCache::EndPublication() {
  CHECK_GT(publishers_, 0u);
  if (--publishers_ == 0 && forking_) publications_.notify_all();
}

TranslationCache* TranslationCache::GetInstance() {
  static auto* g_translation_cache = NewForever<TranslationCache>();
  return g_translation_cache;
}

GuestCodeEntry* TranslationCache::AddAndLockForTranslation(GuestAddr pc,
                                                           uint32_t counter_threshold) {
  // Make sure host code is updated under the mutex, so that it's in sync with
  // the set of the translating regions (e.g as invalidation observes it).
  std::unique_lock lock(mutex_);
  if (forking_) publications_.wait(lock, [this] { return !forking_; });

  // The old reader may leave after the last invalidation. Ensure new
  // translations can resume profiling even without a later invalidation.
  if (pause_profiling_.load(std::memory_order_relaxed)) TryDrainRetired();
  auto* host_code_ptr = GetHostCodePtrWritable(pc);
  bool added;
  auto* entry = AddUnsafe(pc,
                          host_code_ptr,
                          {kEntryNotTranslated, 0},  // TODO(b/232598137): set true host_size?
                          1,                         // Non-zero size simplifies invalidation.
                          GuestCodeEntry::Kind::kInterpreted,
                          &added);
  CHECK(entry);

  // Must not be translated yet.
  if (entry->host_code->load() != kEntryNotTranslated) {
    return nullptr;
  }

  // Check the threshold.
  if (entry->invocation_counter < counter_threshold) {
    ++entry->invocation_counter;
    return nullptr;
  }

  LockForTranslationUnsafe(pc, entry);
  return entry;
}

GuestCodeEntry* TranslationCache::LockForGearUpTranslation(GuestAddr pc) {
  return LockForGearUpTranslation(pc, nullptr);
}

GuestCodeEntry* TranslationCache::LockForGearUpTranslation(GuestAddr pc, HostCodePiece* lite,
                                                             HostCodeAddr* source) {
  std::unique_lock lock(mutex_);
  if (forking_) publications_.wait(lock, [this] { return !forking_; });

  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  if (!entry) {
    // Entry could have been invalidated and erased.
    return nullptr;
  }

  // This method should be called for lite-translated region, but we cannot
  // guarantee they stay as such before we lock the mutex.
  if (entry->kind == GuestCodeEntry::Kind::kPreparingHeavy ||
      entry->kind == GuestCodeEntry::Kind::kPendingHeavy) {
    // Multiple callers may have crossed the threshold before the slot
    // changed, or reached it again while the backend was still busy.
    __atomic_store_n(&entry->invocation_counter, 0u, __ATOMIC_RELAXED);
    return nullptr;
  }
  if (entry->kind != GuestCodeEntry::Kind::kLiteTranslated) return nullptr;

  if (source) *source = entry->host_code->load(std::memory_order_relaxed);
  if (lite) {
    // Keep the counting Lite body dispatchable. Only this producer can
    // publish, and a concurrent invalidation still finds it in translating_.
    *lite = {entry->host_code->load(), entry->host_size};
    entry->kind = GuestCodeEntry::Kind::kPreparingHeavy;
    __atomic_store_n(&entry->invocation_counter, 0u, __ATOMIC_RELAXED);
    bool inserted = translating_.emplace(entry, Translation{pc}).second;
    CHECK(inserted);
    ++publishers_;
  } else {
    LockForTranslationUnsafe(pc, entry);
  }
  return entry;
}

void TranslationCache::LockForTranslationUnsafe(GuestAddr pc, GuestCodeEntry* entry) {
  auto old = entry->host_code->exchange(kEntryTranslating);
  if (sample_index_) sample_index_->Replace(pc, *entry, old);
  if (entry->kind==GuestCodeEntry::Kind::kLiteTranslated) jit_retire::Retire(old);
  entry->kind = GuestCodeEntry::Kind::kUnderProcessing;

  bool inserted = translating_.emplace(entry, Translation{pc}).second;
  CHECK(inserted);
  ++publishers_;
}

void TranslationCache::SetTranslatedAndUnlock(GuestAddr pc,
                                              GuestCodeEntry* entry,
                                              uint32_t guest_size,
                                              GuestCodeEntry::Kind kind,
                                              HostCodePiece code) {
  PublishTranslation(pc, entry, guest_size, kind, code);
}

bool TranslationCache::PublishTranslation(GuestAddr pc, GuestCodeEntry* entry,
                                          uint32_t guest_size, GuestCodeEntry::Kind kind,
                                          HostCodePiece code) {
  CHECK(kind != GuestCodeEntry::Kind::kUnderProcessing);
  CHECK(kind != GuestCodeEntry::Kind::kPreparingHeavy);
  CHECK(kind != GuestCodeEntry::Kind::kGuestWrapped);
  CHECK(kind != GuestCodeEntry::Kind::kHostWrapped);
  // Make sure host code is updated under the mutex, so that it's in sync with
  // the set of the translating regions (e.g as invalidation observes it).
  std::lock_guard<std::mutex> lock(mutex_);

  EndPublication();  // mutex_ remains held through the final slot update.
  auto current = entry->host_code->load();

  // Might have been invalidated while translating.
  if (current == kEntryInvalidating) {
    // ATTENTION: all transitions from kEntryInvalidating are protected by mutex!
    entry->host_code->store(kEntryNotTranslated);
    // A pending job's fallback is the already retired Lite body.
    if (kind != GuestCodeEntry::Kind::kPendingHeavy && code.code)
      hot_profile::online::DiscardInstallation(code);
    WakeSlot(entry->host_code);
    Quarantine(guest_entries_.find(pc));
    return false;
  }

  if (entry->kind == GuestCodeEntry::Kind::kPreparingHeavy) {
    auto it = translating_.find(entry);
    CHECK(it != translating_.end());
    if (guest_size > it->second.limit - pc) {
      // Only the proposed extension was revoked. Keep the original Lite
      // body, including its live counter, and permit a later retry.
      if (code.code && code.code != current) hot_profile::online::DiscardInstallation(code);
      __atomic_store_n(&entry->invocation_counter, 0u, __ATOMIC_RELAXED);
      entry->kind = GuestCodeEntry::Kind::kLiteTranslated;
      translating_.erase(it);
      return false;
    }
    if (kind == GuestCodeEntry::Kind::kPendingHeavy) CHECK_EQ(current, code.code);
  } else {
    CHECK_EQ(current, kEntryTranslating);
    CHECK(entry->kind == GuestCodeEntry::Kind::kUnderProcessing);
  }
  if (entry->kind == GuestCodeEntry::Kind::kPreparingHeavy ||
      kind == GuestCodeEntry::Kind::kPendingHeavy) {
    // The old body may still be running even on synchronous completion.
    // Invalidation must cover the tail of both translations.
    guest_size = std::max(guest_size, entry->guest_size);
  }
  if (kind == GuestCodeEntry::Kind::kPendingHeavy) {
    // The fallback contains the original counting prologue.
    __atomic_store_n(&entry->invocation_counter, 0u, __ATOMIC_RELAXED);
  }
  if (kind == GuestCodeEntry::Kind::kFinalLite || kind == GuestCodeEntry::Kind::kHeavyOptimized)
    code = hot_profile::online::ResolveStage(code, guest_size, true);
  if (sample_index_) sample_index_->Replace(pc, *entry, current, kind, code);
  entry->host_code->store(code.code);
  if (current == kEntryTranslating) WakeSlot(entry->host_code);
  if (entry->kind==GuestCodeEntry::Kind::kPreparingHeavy && current!=code.code)
    jit_retire::Retire(current);

  CHECK_GT(guest_size, 0);
  entry->host_size = code.size;
  entry->guest_size = guest_size;
  entry->kind = kind;

  size_t num_erased = translating_.erase(entry);
  CHECK_EQ(num_erased, 1);

  if (max_guest_size_ < guest_size) {
    max_guest_size_ = guest_size;
  }
  return true;
}

// The pending Lite entry remains executable. A PC alone cannot identify
// its generation after invalidation or an unmap/remap. Code pool slots
// are not recycled while these jobs are alive. Fork drains all workers.
bool TranslationCache::FinishBackgroundTranslation(GuestAddr pc,
                                                    HostCodeAddr expected_lite,
                                                    uint32_t guest_size,
                                                    HostCodePiece code) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  if (!entry || entry->kind != GuestCodeEntry::Kind::kPendingHeavy ||
      entry->host_code->load() != expected_lite) {
    if (code.code) hot_profile::online::DiscardInstallation(code);
    return false;
  }
  if (code.code == kNullHostCodeAddr) {
    // Keep the original Lite block and permit a later retry.
    __atomic_store_n(&entry->invocation_counter, 0u, __ATOMIC_RELAXED);
    entry->kind = GuestCodeEntry::Kind::kLiteTranslated;
    return false;
  }
  CHECK_GT(guest_size, 0u);
  CHECK_LE(guest_size, entry->guest_size);
  code = hot_profile::online::ResolveStage(code, entry->guest_size, true);
  // Keep the conservative coverage of any in-flight Lite execution.
  if (sample_index_) sample_index_->Replace(pc, *entry, expected_lite,
                                            GuestCodeEntry::Kind::kHeavyOptimized, code);
  entry->host_size = code.size;
  entry->kind = GuestCodeEntry::Kind::kHeavyOptimized;
  entry->host_code->store(code.code);
  jit_retire::Retire(expected_lite);
  return true;
}

GuestCodeEntry* TranslationCache::AddAndLockForWrapping(GuestAddr pc) {
  // This should be relatively rare, don't need a fast pass.
  std::unique_lock lock(mutex_);
  if (forking_) publications_.wait(lock, [this] { return !forking_; });

  // ATTENTION: kEntryWrapping is a locked state, can return the entry.
  bool locked;
  auto* entry = AddUnsafe(pc,
                          GetHostCodePtrWritable(pc),
                          {kEntryWrapping, 0},  // TODO(b/232598137): set true host_size?
                          1,                    // Non-zero size simplifies invalidation.
                          GuestCodeEntry::Kind::kUnderProcessing,
                          &locked);
  if (locked) ++publishers_;
  return locked ? entry : nullptr;
}

void TranslationCache::SetWrappedAndUnlock(GuestAddr pc,
                                           GuestCodeEntry* entry,
                                           bool is_host_func,
                                           HostCodePiece code) {
  std::lock_guard<std::mutex> lock(mutex_);

  EndPublication();  // mutex_ remains held through the final slot update.
  auto current = entry->host_code->load();

  // Might have been invalidated while wrapping.
  if (current == kEntryInvalidating) {
    // ATTENTION: all transitions from kEntryInvalidating are protected by mutex!
    entry->host_code->store(kEntryNotTranslated);
    WakeSlot(entry->host_code);
    guest_entries_.erase(pc);
    return;
  }

  // Must be wrapping.
  CHECK_EQ(current, kEntryWrapping);
  CHECK(entry->kind == GuestCodeEntry::Kind::kUnderProcessing);

  // ATTENTION: all transitions from kEntryWrapping are protected by mutex!
  entry->host_code->store(code.code);
  WakeSlot(entry->host_code);

  entry->host_size = code.size;
  entry->kind =
      is_host_func ? GuestCodeEntry::Kind::kHostWrapped : GuestCodeEntry::Kind::kGuestWrapped;
  // entry->guest_size remains from 'wrapping'.
  CHECK_EQ(entry->guest_size, 1);
}

bool TranslationCache::IsHostFunctionWrapped(GuestAddr pc) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (auto* entry = LookupGuestCodeEntryUnsafe(pc)) {
    return entry->kind == GuestCodeEntry::Kind::kHostWrapped;
  }
  return false;
}

GuestCodeEntry* TranslationCache::AddUnsafe(GuestAddr pc,
                                            std::atomic<HostCodeAddr>* host_code_ptr,
                                            HostCodePiece host_code_piece,
                                            uint32_t guest_size,
                                            GuestCodeEntry::Kind kind,
                                            bool* added) {
  auto [it, inserted] = guest_entries_.emplace(
      std::pair{pc, GuestCodeEntry{host_code_ptr, host_code_piece.size, guest_size, kind, 0}});

  if (inserted) {
    host_code_ptr->store(host_code_piece.code);
  }

  *added = inserted;
  return &it->second;
}

GuestCodeEntry* TranslationCache::ProfilerLookupGuestCodeEntryByGuestPC(GuestAddr pc) {
  std::lock_guard<std::mutex> lock(mutex_);
  return LookupGuestCodeEntryUnsafe(pc);
}

uint32_t TranslationCache::GetInvocationCounter(GuestAddr pc) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  if (entry == nullptr) {
    return 0;
  }
  return entry->invocation_counter;
}

GuestCodeEntry* TranslationCache::LookupGuestCodeEntryUnsafe(GuestAddr pc) {
  auto it = guest_entries_.find(pc);
  if (it != std::end(guest_entries_)) {
    return &it->second;
  }

  return nullptr;
}

const GuestCodeEntry* TranslationCache::LookupGuestCodeEntryUnsafe(GuestAddr pc) const {
  return const_cast<TranslationCache*>(this)->LookupGuestCodeEntryUnsafe(pc);
}

GuestAddr TranslationCache::SlowLookupGuestCodeEntryPCByHostPC(HostCode pc) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto pc_addr = AsHostCodeAddr(pc);

  for (auto& it : guest_entries_) {
    auto* entry = &it.second;
    auto host_code = entry->host_code->load();
    if (host_code <= pc_addr && pc_addr < host_code + entry->host_size) {
      return it.first;
    }
  }
  return 0;
}

void TranslationCache::InvalidateEntriesBeingTranslatedUnsafe(GuestAddr start, GuestAddr end) {
  for (auto it = translating_.begin(); it != translating_.end();) {
    auto* entry = it->first;
    auto& region = it->second;
    // ARM64 decodes forward to at most AlignUp(pc + one guest page).
    // A synchronous gear-up must cover its previously published body too.
    const auto page = config::kGuestPageSize;
    const auto bound = (region.pc + 2 * page - 1) & ~(GuestAddr{page} - 1);
    if (end <= region.pc ||
        (start >= bound && start - region.pc >= entry->guest_size)) {
      ++it;
      continue;
    }
    if (entry->kind == GuestCodeEntry::Kind::kPreparingHeavy) {
      // Only the old Lite body is callable. Heavy and the fallback decode
      // forward from pc. Inlined leaves have their own live-slot guards.
      if (start >= region.pc + entry->guest_size) {
        region.limit = std::min(region.limit, start);
        ++it;
        continue;
      }
    }
    if (sample_index_)
      sample_index_->Replace(region.pc, *entry, entry->host_code->load(std::memory_order_relaxed));
    it = translating_.erase(it);
    if (entry->kind != GuestCodeEntry::Kind::kPreparingHeavy) {
      CHECK(entry->kind == GuestCodeEntry::Kind::kUnderProcessing);
      CHECK_EQ(entry->host_code->load(), kEntryTranslating);
    }
    auto old = entry->host_code->exchange(kEntryInvalidating);
    if (entry->kind==GuestCodeEntry::Kind::kPreparingHeavy) jit_retire::Retire(old);
    // A gear-up displaced a live Lite block. A cold translation did not.
    if (entry->host_size) entry->kind = GuestCodeEntry::Kind::kInvalidatingLite;
    entry->host_size = 0;
    // Keep guest_size so a range invalidation can see the previous body.
    // The entry will be erased on SetTranslatedAndUnlock.
  }
}

void TranslationCache::Quarantine(Nodes::iterator where) {
  // A counting body can still hold &entry->invocation_counter. Do not
  // reuse this node before the old invocation has returned to dispatch.
  const auto kind = where->second.kind;
  if (kind == GuestCodeEntry::Kind::kUncountedLite ||
      kind == GuestCodeEntry::Kind::kUnderProcessing ||
      kind == GuestCodeEntry::Kind::kGuestWrapped ||
      kind == GuestCodeEntry::Kind::kHostWrapped) {
    guest_entries_.erase(where);
  } else {
    old_nodes_.push_back({jit_retire::generation.fetch_add(1), guest_entries_.extract(where)});
  }
  TryDrainRetired();
}

void TranslationCache::TryDrainRetired() {
  if ((++pending_scan_ & 127) != 0) return;
  const uint64_t safe = jit_retire::SafeBefore();
  for (unsigned i = 0; i < 256 && !old_nodes_.empty() && old_nodes_.front().epoch < safe; ++i)
    old_nodes_.pop_front();
  // A soft limit: existing counted bodies can still be invalidated.
  // Uncounted installations do not retain their entry address.
  if (old_nodes_.size() >= 16384) pause_profiling_.store(true, std::memory_order_relaxed);
  if (old_nodes_.size() < 8192) pause_profiling_.store(false, std::memory_order_relaxed);
}

bool TranslationCache::InvalidateGuestRange(GuestAddr start, GuestAddr end) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (start >= end) return false;
  InvalidateEntriesBeingTranslatedUnsafe(start, end);

  std::map<GuestAddr, GuestCodeEntry>::iterator first;
  if (start <= max_guest_size_) {
    first = guest_entries_.begin();
  } else {
    first = guest_entries_.upper_bound(start - max_guest_size_);
  }

  // Tracks whether we invalidated any entry that a running thread might still be
  // executing (already-translated or being-wrapped). Only then must the caller
  // flush the guest code cache; a range with no such entry (e.g. freshly-written
  // code not yet translated) lets the caller skip that very expensive step.
  bool invalidated_executable = false;

  while (first != guest_entries_.end()) {
    auto curr = first++;
    auto guest_pc = curr->first;
    GuestCodeEntry* entry = &curr->second;

    CHECK_GT(entry->guest_size, 0);
    if (guest_pc + entry->guest_size <= start) {
      continue;
    }
    if (guest_pc >= end) {
      break;
    }

    HostCodeAddr current = entry->host_code->load();

    if (current == kEntryInvalidating) {
      // Only an intersecting, previously live translation needs a flush.
      // The translator still owns the entry until SetTranslatedAndUnlock.
      invalidated_executable |= entry->kind == GuestCodeEntry::Kind::kInvalidatingLite;
    } else if (current == kEntryWrapping) {
      // Wrapping entry range is known in advance, so we don't have it in translating_.
      entry->host_code->store(kEntryInvalidating);
      invalidated_executable = true;
      // Wrapping but invalidated entry is handled in SetWrappedAndUnlock.
    } else {
      if (sample_index_) sample_index_->Replace(guest_pc, *entry, current);
      entry->host_code->store(kEntryNotTranslated);
      if (entry->kind==GuestCodeEntry::Kind::kFinalLite ||
          entry->kind==GuestCodeEntry::Kind::kLiteTranslated ||
          entry->kind==GuestCodeEntry::Kind::kUncountedLite ||
          entry->kind==GuestCodeEntry::Kind::kHeavyOptimized ||
          entry->kind==GuestCodeEntry::Kind::kPendingHeavy) {
        jit_retire::NoteInvalidation(guest_pc);
        hot_profile::online::RetireInstalled(current);
      }
      Quarantine(curr);
      invalidated_executable = true;
    }
  }
  return invalidated_executable;
}

void TranslationCache::TriggerGearShift(GuestAddr target, size_t range) {
  std::lock_guard<std::mutex> lock(mutex_);
  GuestAddr start = (target > range) ? target - range : kNullGuestAddr;

  for (auto it = guest_entries_.lower_bound(start); it != guest_entries_.end(); ++it) {
    auto& [guest_pc, entry] = *it;
    CHECK_GT(entry.guest_size, 0);
    if ((guest_pc > target) && ((guest_pc - target) > range)) {
      break;
    }
    if (entry.kind == GuestCodeEntry::Kind::kLiteTranslated) {
      // Lite translator may update the counter non-atomically for efficiency, but here
      // we can be more strict.
      auto* counter = bit_cast<std::atomic<uint32_t>*>(&entry.invocation_counter);
      *counter = config::kGearSwitchThreshold;
    }
  }
}

}  // namespace berberis
