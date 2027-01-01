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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_TRANSLATION_CACHE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_TRANSLATION_CACHE_H_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>

#include "berberis/base/forever_map.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/table_of_tables.h"

namespace berberis {

// Translated code entry.
// ATTENTION: associated guest pc and host code pointer never change!
// TODO(b/232598137): consider making TranslationCache-internal!
struct GuestCodeEntry {
  std::atomic<HostCodeAddr>* const host_code;

  // Fields below are protected by TranslationCache mutex.

  uint32_t host_size;

  // Conservative invalidation range, including a previous Lite body that
  // may still be running. Positive even for special entries and wrappers.
  uint32_t guest_size;

  enum class Kind {
    kInterpreted,
    kLiteTranslated,
    kHeavyOptimized,
    kGuestWrapped,
    kHostWrapped,
    // E.g. translating, wrapping, invalidating.
    kUnderProcessing,
    // E.g. non-executable, unpredictable.
    kSpecialHandler,
    // The original Lite slot stays executable until the queued result is published.
    kPendingHeavy,
    // A retired Lite body can still be running during preflight.
    kInvalidatingLite,
    // The gear-up producer owns this entry in translating_. The original
    // Lite body remains callable until publication or invalidation.
    kPreparingHeavy,
    // New cold code without a prologue while old counter owners drain.
    kUncountedLite,
    // Only in the live experiment. A formerly counted node still needs quarantine.
    kFinalLite,
  };

  Kind kind;

  // The number of times this entry has been invoked.
  uint32_t invocation_counter;
};

// Cache of translated code regions:
// - Thread-safe: coordinates translation across threads.
// - Provides host code to execute for a given guest pc.
//   This is lock- and wait-free.
// - Tracks translated regions and invalidates them when corresponding guest code is updated.
//   This is protected by mutex.
//
// Each guest code cache entry is not necessarily translated code. Each entry is a _state machine_,
// where Lite remains executable during a pending background upgrade. Each entry always contains
// a pointer to code that should be executed; such code will either be translated code, or an
// berberis function e.g. to call the interpreter or to call a 'trampoline' function which
// calls a host function, or a no-op function for when the entry is to be invalidated, etc.
//
// The possible guest entry states are:
// - Preparing Heavy. A foreground translator has exclusive ownership,
//   but other callers can still execute the counted Lite entry. As with a
//   cold translation the final guest range is not yet known.
// - Pending Heavy. The original Lite body can execute while a worker
//   optimizes a private IR. The full union of the decoded ranges is live.
// - Not Translated. Execution should interpret or translate.
//   Nothing to track.
// - Translating. 'Locked' by a translating thread. Execution should interpret or wait for
//   translation to complete.
//   At this point the guest range for a region is still unknown, since we don't know how much of
//   the guest code at the start address can be translated to a continuous region until it is
//   translated.
//   Cancel cold translation on possible overlap. During gear-up keep a valid Lite
//   body live, but never commit a longer translation across a revoked range.
// - Invalidating. Execution should interpret or wait.
//   'Locked' by a translating thread, which should abandon the translation.
//   Nothing to track.
// - Translated. Execution should run generated code.
//   Guest range is now known. If guest code that overlaps the region gets updated, the entry should
//   be invalidated.
//
// There are more entries that do not correspond to real guest code:
// - wrapping. Execution should wait.
//   'locked' by a wrapper generating thread.
//   Nothing to track.
// - wrapped. Execution should run generated code.
//   Nothing to track.
//
class TranslationCache {
 public:
  TranslationCache() = default;
  ~TranslationCache();
  TranslationCache(const TranslationCache&) = delete;
  TranslationCache& operator=(const TranslationCache&) = delete;

  [[nodiscard]] static TranslationCache* GetInstance();

  bool SetStop(GuestAddr pc) {
    auto expected = kEntryNotTranslated;  // expect default value.
    auto host_code_ptr = GetHostCodePtrWritable(pc);
    if (host_code_ptr->compare_exchange_strong(expected, kEntryStop)) {
      return true;
    }
    return expected == kEntryStop;
  }

  void TestingClearStop(GuestAddr pc) {
    GetHostCodePtrWritable(pc)->store(kEntryNotTranslated);  // set default value.
  }

  // Inserts NotTranslated entry for the given PC if not inserted already. Then transitions from
  // NotTranslated state to Translating, or returns nullptr if the entry has not yet been
  // interpreted at least counter_threshold times, in which case the entry's interpretation counter
  // will be incremented. Also returns nullptr if the state was not Translating, or if somehow there
  // is no entry for the given PC.
  [[nodiscard]] GuestCodeEntry* AddAndLockForTranslation(GuestAddr pc, uint32_t counter_threshold);

  // Locks entry for the given PC for translation if it's currently in LiteTranslated state.
  // If successful returns the locked entry, otherwise returns nullptr.
  [[nodiscard]] GuestCodeEntry* LockForGearUpTranslation(GuestAddr pc);
  // With a non-null output, keep the old body callable during preparation.
  // Another threshold hit during preparation or queuing restarts counting.
  // The optional source address identifies the counted body even when
  // synchronous translation replaces its slot immediately.
  [[nodiscard]] GuestCodeEntry* LockForGearUpTranslation(GuestAddr pc, HostCodePiece* lite,
                                                       HostCodeAddr* source = nullptr);

  // Transitions the entry for the given guest address from Translating to Translated, making it
  // available to other threads.
  void SetTranslatedAndUnlock(GuestAddr pc,
                              GuestCodeEntry* entry,
                              uint32_t guest_size,
                              GuestCodeEntry::Kind kind,
                              HostCodePiece code);

  // Return false if invalidation cancelled the prepared job. Do not queue it
  // even if the retained Lite address is still the same.
  bool PublishTranslation(GuestAddr pc, GuestCodeEntry* entry, uint32_t guest_size,
                          GuestCodeEntry::Kind kind, HostCodePiece code);

  // Training only. Copy numeric values, never expose mutable nodes.
  struct SampleEntry {
    GuestAddr pc;
    HostCodeAddr host;
    uint32_t length;
    uint32_t span;
    GuestCodeEntry::Kind kind;
  };
  enum class SampleStatus { kOk, kBusy, kFallback };
  // A cold index requests the normal TryCopySampleEntries pass once. At
  // completion all subsequent windows can resolve only their sampled IPs.
  SampleStatus TryResolveSample(HostCodeAddr ip, SampleEntry* result);
  // Optional trainer teardown. No sampled addresses escape as node pointers.
  void ReleaseSampleIndex();
  bool TryCaptureProfile(SampleEntry* sample);
  enum class Swap { kBusy, kGone, kOk };
  // Names from disk never provide a host PC, size, or trusted tier.
  [[gnu::visibility("hidden")]] Swap TryCaptureFinal(GuestAddr pc, SampleEntry* out);
  // No temporary trampoline. Empty replacement is an identity check.
  Swap TrySwapLive(const SampleEntry& from, HostCodePiece replacement);
  // The controller drains admissions before withdrawing current translations.
  [[gnu::visibility("hidden")]] void CloseHotAdmissions();
  bool TryCopySampleEntries(GuestAddr* cursor, SampleEntry (&out)[64], size_t* used, bool* done);
  void PrepareFork();
  void FinishFork(bool child);

  // Complete only the matching still-live fallback. The caller may
  // supply a null code address to abandon an unsuccessful installation.
  bool FinishBackgroundTranslation(GuestAddr pc,
                                   HostCodeAddr expected_lite,
                                   uint32_t guest_size,
                                   HostCodePiece code);

  // ATTENTION: interpreter doesn't handle code that is being wrapped!
  [[nodiscard]] GuestCodeEntry* AddAndLockForWrapping(GuestAddr pc);

  void SetWrappedAndUnlock(GuestAddr pc,
                           GuestCodeEntry* entry,
                           bool is_host_func,
                           HostCodePiece code);

  [[nodiscard]] bool IsHostFunctionWrapped(GuestAddr pc) const;

  // TODO(b/232598137): flawed, used only in profiler - replace or remove!
  [[nodiscard]] GuestCodeEntry* ProfilerLookupGuestCodeEntryByGuestPC(GuestAddr pc);

  [[nodiscard]] uint32_t GetInvocationCounter(GuestAddr pc) const;

  // Find guest entry pc by a host pc.
  // WARNING: SUPER SLOW! Use it with caution.
  GuestAddr SlowLookupGuestCodeEntryPCByHostPC(HostCode pc);

  // Invalidate region of entries.
  // Returns true iff it invalidated any already-translated (executable) or
  // being-wrapped entry — i.e. code a running thread might still be executing,
  // for which callers must flush the guest code cache. Freshly-written code
  // with no translation in range returns false, letting the caller skip the
  // very expensive FlushGuestCodeCache (which forces every guest thread to the
  // dispatcher) — critical for large IC IVAU flush loops over decrypted code.
  bool InvalidateGuestRange(GuestAddr start, GuestAddr end);

  // Schedules gear shift translation for all lite-translated regions that are within range from
  // target.
  void TriggerGearShift(GuestAddr target, size_t range);

  [[nodiscard]] const std::atomic<std::atomic<HostCodeAddr>*>* main_table_ptr() const {
    return address_map_.main_table();
  }

  [[nodiscard]] const std::atomic<HostCodeAddr>* GetHostCodePtr(GuestAddr pc) {
    return address_map_.GetPointer(pc);
  }

  void PreZygoteForkUnsafe() {
    // Zygote's fork doesn't allow unrecognized open file descriptors, so we close them.
    address_map_.CloseDefaultMemfdUnsafe();
  }

  [[nodiscard]] GuestCodeEntry* LookupGuestCodeEntryUnsafeForTesting(GuestAddr pc) {
    return LookupGuestCodeEntryUnsafe(pc);
  }

 private:
  [[nodiscard]] GuestCodeEntry* LookupGuestCodeEntryUnsafe(GuestAddr pc);
  [[nodiscard]] const GuestCodeEntry* LookupGuestCodeEntryUnsafe(GuestAddr pc) const;
  [[nodiscard]] std::atomic<HostCodeAddr>* GetHostCodePtrWritable(GuestAddr pc) {
    return address_map_.GetPointer(pc);
  }

  // Add call record for an address, reuse if already here.
  [[nodiscard]] GuestCodeEntry* AddUnsafe(GuestAddr pc,
                                          std::atomic<HostCodeAddr>* host_code_ptr,
                                          HostCodePiece host_code_piece,
                                          uint32_t guest_size,
                                          GuestCodeEntry::Kind kind,
                                          bool* added);

  void LockForTranslationUnsafe(GuestAddr pc, GuestCodeEntry* entry);

  void InvalidateEntriesBeingTranslatedUnsafe(GuestAddr start, GuestAddr end);
  void EndPublication();

  // ATTENTION: all GuestCodeEntry state transitions must be protected by mutex!
  mutable std::mutex mutex_;

  // Stores guest entries that are in Translating state. These will also be in guest_entries_.
  struct Translation {
    GuestAddr pc;
    GuestAddr limit = ~GuestAddr{0};  // first invalidated byte after a live Lite body
  };
  ForeverMap<GuestCodeEntry*, Translation> translating_;

  // Guest code entries for all guest PCs ever looked up.
  ForeverMap<GuestAddr, GuestCodeEntry> guest_entries_;

  // Maps guest code addresses to the host address of the translated code.
  TableOfTables<GuestAddr, HostCodeAddr> address_map_{kEntryNotTranslated};

  using Nodes = ForeverMap<GuestAddr, GuestCodeEntry>;
  struct RetiredNode {
    uint64_t epoch;
    Nodes::node_type node;
  };
  std::list<RetiredNode, ForeverPoolAllocator<RetiredNode>> old_nodes_;
  void TryDrainRetired();
  uint32_t pending_scan_ = 0;
  std::atomic<bool> pause_profiling_{false};
  void Quarantine(Nodes::iterator where);
 public:
  bool CounterBudgetAvailable() const { return !pause_profiling_.load(std::memory_order_relaxed); }
 private:

  // The size of the largest entry.
  // Wrapped entries do not update it, so if we only have wrapped the size
  // should be 1 at least. This is practically only important for tests.
  size_t max_guest_size_{1};

  // Protected by mutex_. Includes wrapping and cancelled translations until
  // their producer acknowledges cancellation. Heavy jobs drain separately.
  size_t publishers_ = 0;
  bool forking_ = false;
  std::condition_variable publications_;

  // Append to the cache. Guest entries and dispatch slots are unchanged.
  // All access is serialized by mutex_. Allocation is deferred to sampling.
  struct SampleIndex;
  SampleIndex* sample_index_ = nullptr;
  bool sample_index_failed_ = false;
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_TRANSLATION_CACHE_H_
