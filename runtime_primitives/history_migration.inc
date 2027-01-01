// SPDX-License-Identifier: Apache-2.0
// One finite pass on the existing profile controller after a successful
// save or an explicit reload. No sampled IPs, code pointers, or map nodes
// are retained across sessions. No work goes to the foreground JIT queue.
namespace berberis::hot_profile::migration {
using online::Kind;
using online::Sample;
using online::Swap;

struct Job {
  GuestAddr pc;
  uint64_t generation;  // zero denotes a never-writable v1 file
  uint32_t index, hits;
};
struct Stats {
  unsigned v1 = 0, v2 = 0, live = 0, tracked = 0, lite = 0, heavy = 0;
  unsigned cold = 0, placed = 0, stale = 0, rejected = 0, full = 0;
  unsigned busy = 0, retries = 0, rollback = 0, bytes = 0, attempts = 0, known_full = 0;
};
// History capacity can only decrease. Remember actual failed appends,
// never estimates from another body. A permanent or quarantined original
// host PC is never reused. A live address is reusable, so always key on
// its original. No data is shared with dispatch or persisted to disk.
static HostCodeAddr refused[2 * kLimit];
static size_t sorted_count, refused_count;
struct Plan {
  Area ranges[kAreas];
  Job jobs[2 * kLimit];
  size_t size;
  unsigned excess;

  bool Snapshot(bool files, bool verified_rows) {
    size_t n = 0;
    {
      std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
      if (!gate) return false;
      if (files) {
        n = area_count;
        std::copy_n(areas, n, ranges);
      }
      if (verified_rows) {
        for (uint32_t i = 0; i < verified::nrows; ++i) {
          const auto& b = verified::bindings[i];
          if (b.pc) jobs[size++] = {b.pc, b.generation, i, verified::roster[i].hits};
        }
      }
    }
    // Search snapshots, never hold the guest mapping lock over the join.
    // v1 may have several executable aliases for one file offset.
    for (size_t i = 0; i < n && !cancelled.load(); ++i) {
      const auto& a = ranges[i];
      if (!a.selected) continue;
      for (size_t j = First({a.file, a.offset}); j < count; ++j) {
        const auto& r = history[j];
        if (r.key.file != a.file || r.key.offset - a.offset >= a.end - a.begin) break;
        if (size == std::size(jobs)) { ++excess; break; }
        jobs[size++] = {a.begin + (r.key.offset - a.offset), 0, uint32_t(j), r.hits};
      }
    }
    std::sort(jobs, jobs + size, [](const Job& a, const Job& b) {
      return a.hits != b.hits ? a.hits > b.hits : a.pc < b.pc;
    });
    return true;
  }
};

struct Attempt {
  const Job& job;
  Sample s{};
  Stats& d;

  bool CurrentLocked() const {
    if (cancelled.load() || incomplete.load()) return false;
    if (!job.generation) {
      const auto& k = history[job.index].key;
      const auto j = map_detail::FirstOverlap(areas, area_count, s.pc);
      if (j == area_count || !LiveReadableLocked(s.pc, s.span)) return false;
      const auto& a = areas[j];
      return a.file == k.file && IsFileHit(a, s.pc, s.span) &&
             a.offset + (s.pc - a.begin) == k.offset;
    }
    const auto& b = verified::bindings[job.index];
    if (b.pc != s.pc || b.generation != job.generation) return false;
    const auto& row = verified::roster[job.index];
    if (s.span != row.span) return false;
    verified::Request q{row, s.pc, job.generation, s, job.index};
    return verified::Current(q, false, false);
  }

  // Called only by the controller. During commit the history mutex is held.
  // Both other locks are try-only, including under concurrent invalidation.
  HotAppend Check(HostCodePiece to = {}) {
    std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
    if (!gate) return HotAppend::kBusy;
    if (!CurrentLocked()) return HotAppend::kGone;
    auto result = TranslationCache::GetInstance()->TrySwapLive(s, to);
    if (result == Swap::kOk) return HotAppend::kOk;
    return result == Swap::kBusy ? HotAppend::kBusy : HotAppend::kGone;
  }

  static HotAppend Publish(void* context, HostCodePiece to) {
    auto& a = *static_cast<Attempt*>(context);
    auto result = a.Check(to);
    if (result != HotAppend::kOk) ++a.d.rollback;
    return result;
  }

  // Return false only on transient contention. The caller caps retries.
  bool Run() {
    auto* cache = TranslationCache::GetInstance();
    {
      std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
      if (!gate) return false;
      auto status = cache->TryCaptureFinal(job.pc, &s);
      if (status == Swap::kBusy) return false;
      if (status == Swap::kGone) { ++d.cold; return true; }
      if (InHistoryPool(s.host)) { ++d.placed; return true; }
      if (!s.span || s.span > 4096 || ((s.pc | s.span) & 3) ||
          !CurrentLocked()) { ++d.stale; return true; }
    }

    auto* store = online::pool.load(std::memory_order_acquire);
    auto* body = store ? store->Lookup(s.host) : nullptr;
    const bool adaptive = adaptive_mode.load();
    if (adaptive) {
      // Same controller as the sampler. Other installers only add staged
      // bodies while holding the gate. Existing residents keep their heat.
      if (body) { ++d.placed; return true; }
      std::lock_guard lock(online::store_gate);
      if (!store || !store->Fits(s.length, online::Admission::kHistory)) { ++d.full; return true; }
    }
    const HostCodeAddr original = body ? body->old.host : s.host;
    if (sorted_count && std::binary_search(refused, refused + sorted_count, original)) {
      ++d.known_full;
      ++d.full;
      return true;
    }

    // Recheck v2 on the exact bytes consumed by the compiler. The suffix
    // contributes to identity only, never to the decode limit.
    struct Input {
      uint8_t magic[8];
      uint64_t offset;
      uint32_t span, ahead;
      uint32_t words[1024];
    } in;
    static_assert(offsetof(Input, words) == offsetof(verified::Input, data));
    const auto* row = job.generation ? &verified::roster[job.index] : nullptr;
    const size_t bytes = s.span + (row ? row->ahead : 0);
    iovec dst{in.words, bytes}, src{ToHostAddr<void>(s.pc), bytes};
    if (syscall(__NR_process_vm_readv, GetpidSyscall(), &dst, 1UL, &src, 1UL, 0UL) !=
        ssize_t(bytes)) { ++d.rejected; return true; }
    if (row) {
      memcpy(in.magic, verified::kMagic, 8);
      in.offset = row->key.offset;
      in.span = s.span;
      in.ahead = row->ahead;
      uint8_t digest[32];
      if (!verified::sha256(reinterpret_cast<const uint8_t*>(&in),
                            offsetof(Input, words) + bytes, digest) ||
          memcmp(digest, row->digest, sizeof(digest))) { ++d.stale; return true; }
    }
    const auto checked = Check();
    if (checked == HotAppend::kBusy) return false;
    if (checked != HotAppend::kOk) { ++d.stale; return true; }
    MachineCode code;
    const bool heavy = s.kind == Kind::kHeavyOptimized;
    if (!RecompileSnapshot(s.pc, in.words, s.span, heavy, &code) || !code.install_size()) {
      ++d.rejected;
      return true;
    }
    const bool tracked = jit_retire::IsTracked(original);
    if (cancelled.load()) return true;
    if (adaptive) {
      std::lock_guard lock(online::store_gate);
      auto* slot = store->Reserve(s, code, online::Admission::kHistory);
      if (!slot) { ++d.full; return true; }
      auto& b = **slot;
      const auto rc = Check({b.current.host, b.current.length});
      if (rc != HotAppend::kOk) {
        store->Release(*slot);
        ++d.rollback;
        if (rc == HotAppend::kBusy) return false;
        ++d.stale;
        return true;
      }
      b.heat = {sample_detail::Nanos(), hot_profile::adaptive::kPrior};
      store->MarkUsed(b);
      ++(job.generation ? d.v2 : d.v1);
      ++(heavy ? d.heavy : d.lite);
      d.tracked += tracked;
      d.bytes += code.install_size();
      return true;
    }
    const auto result = TryAppendHistory(&code, Publish, this);
    if (result == HotAppend::kBusy) return false;
    if (result == HotAppend::kGone) { ++d.stale; return true; }
    if (result == HotAppend::kFull) {
      if (refused_count < std::size(refused)) refused[refused_count++] = original;
      ++d.full;
      return true;
    }
    if (body) {
      // TrySwapLive already released the original installation reference.
      // Keep the old RX code and recovery map until the next grace period.
      store->Detach(*body);
      ++d.live;
    }
    ++(job.generation ? d.v2 : d.v1);
    ++(heavy ? d.heavy : d.lite);
    d.tracked += tracked;
    d.bytes += code.install_size();
    return true;
  }
};

static void Run(int command, bool files, bool verified_rows) {
  if ((!files && !verified_rows) || !live_mode.load() || observe || append_only ||
      cancelled.load() || incomplete.load() || Command() != command) return;
  const auto start = sample_detail::Nanos(), cpu = online::WorkerCPU();
  // Coalesced verification may still be retrying a contested mapping.
  for (unsigned i = 0; verified_rows && verified::pending && i < 4; ++i) {
    if (!sample_detail::SleepUntil(sample_detail::Nanos() + 2000000) ||
        Command() != command) return;
    verified::Poll();
  }
  void* mem = mmap(nullptr, sizeof(Plan), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) return;
  auto* plan = new (mem) Plan;
  plan->size = plan->excess = 0;
  bool ready = false;
  for (unsigned i = 0; i < 8 && !cancelled.load(); ++i) {
    if ((ready = plan->Snapshot(files, verified_rows))) break;
    if (!sample_detail::SleepUntil(sample_detail::Nanos() + 1000000)) break;
  }
  Stats d;
  online::Slice slice(sample_detail::Nanos());
  size_t i = 0;
  unsigned retry = 0;
  for (; ready && i < plan->size && !cancelled.load();) {
    if (!slice.Check()) break;
    if (!(d.attempts % 16) && Command() != command) break;
    ++d.attempts;
    Attempt attempt{plan->jobs[i], {}, d};
    if (!attempt.Run()) {
      if (retry++ < 2) {
        ++d.retries;
        if (!sample_detail::SleepUntil(sample_detail::Nanos() + 200000)) break;
        continue;
      }
      ++d.busy;
    }
    retry = 0;
    ++i;
  }
  if (refused_count != sorted_count) {
    std::sort(refused, refused + refused_count);
    sorted_count = refused_count;
  }
  const size_t total = plan->size;
  const unsigned excess = plan->excess;
  munmap(mem, sizeof(Plan));
  if (cancelled.load()) return;
  Report("MIGRATE cmd=%d jobs=%zu done=%zu v1=%u v2=%u live=%u tracked=%u lite=%u heavy=%u "
         "placed=%u cold=%u stale=%u reject=%u full=%u busy=%u retries=%u rollback=%u "
         "bytes=%u pauses=%u cpu_us=%lld wall_us=%lld excess=%u ready=%d known_full=%u\n",
         command, total, i, d.v1, d.v2, d.live, d.tracked, d.lite, d.heavy,
         d.placed, d.cold, d.stale, d.rejected, d.full, d.busy, d.retries, d.rollback,
         d.bytes, slice.pauses, (long long)((online::WorkerCPU() - cpu) / 1000),
         (long long)((sample_detail::Nanos() - start) / 1000), excess, ready, d.known_full);
}
}  // namespace berberis::hot_profile::migration
