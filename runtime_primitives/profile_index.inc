// SPDX-License-Identifier: Apache-2.0
// Included by translation_cache.cc inside namespace berberis.
//
// Index only published Teto code. Guest entries may be extracted, retired
// and reused, so do not cache node or host-slot pointers. The single source
// of truth is still guest_entries_ under mutex_. This side index is optional
// and is never accessed by a dispatcher, signal handler or execution reader.
struct TranslationCache::SampleIndex {
  using Kind = GuestCodeEntry::Kind;
  static constexpr size_t kBuckets = 1u << 16;
  static constexpr size_t kChunkCount = 65535;
  static constexpr size_t kPerChunk = 31;
  static constexpr uint64_t kPcMask = (uint64_t{1} << 48) - 1;
  static constexpr unsigned kMaxPerBucket = 2049;  // 32-byte starts + one crossing
  static constexpr unsigned kMaxSpan = 1u << 20;

  struct Bucket {
    uint16_t head;
    uint16_t size;
  };
  struct Chunk {
    uint16_t next;
    uint16_t used;
    // High 16 bits: first covered offset within this 64 KiB host bucket.
    // Low 48 bits: actual guest PC. Starts need not arrive in order.
    uint64_t keys[kPerChunk];
  };
  static_assert(sizeof(Chunk) == 256);
  GuestAddr cursor = 0;
  bool ready = false;
  bool failed = false;
  uint16_t free_head = 0;
  uint32_t allocated = 0;
  Bucket buckets[kBuckets]{};
  Chunk chunks[kChunkCount];  // untouched pages have no backing

  static SampleIndex* Create() {
    ScopedErrno save;
    // Create and initialize outside the cache lock on the sampling thread.
    // The index is process-local. FinishFork clears the child pointer
    // before permitting any new publications or samples.
    void* mem = mmap(nullptr, sizeof(SampleIndex), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return nullptr;
    if (madvise(mem, sizeof(SampleIndex), MADV_DONTFORK) != 0) {
      munmap(mem, sizeof(SampleIndex));
      return nullptr;
    }
    return new (mem) SampleIndex;
  }
  static void Destroy(SampleIndex* p) {
    if (!p) return;
    ScopedErrno save;
    munmap(p, sizeof(SampleIndex));
  }

  static bool Sampled(Kind kind) {
    return kind == Kind::kHeavyOptimized || kind == Kind::kFinalLite ||
           kind == Kind::kLiteTranslated;
  }
  static bool Present(Kind kind) {
    // Keep the callable Lite body indexed until the queued job completes.
    // A failed upgrade can restore the original kind without changing code.
    return Sampled(kind) || kind == Kind::kPreparingHeavy || kind == Kind::kPendingHeavy;
  }

  bool Add(Bucket& b, uint64_t key) {
    if (b.size >= kMaxPerBucket) return false;
    if (!b.head || chunks[b.head - 1].used == kPerChunk) {
      uint16_t i;
      if (free_head) {
        i = free_head;
        free_head = chunks[i - 1].next;
      } else {
        if (allocated == kChunkCount) return false;
        i = static_cast<uint16_t>(++allocated);
      }
      auto& c = chunks[i - 1];
      c.used = 0;
      c.next = b.head;
      b.head = i;
    }
    auto& c = chunks[b.head - 1];
    c.keys[c.used++] = key;
    ++b.size;
    return true;
  }

  bool Remove(Bucket& b, uint64_t key) {
    for (auto i = b.head; i; i = chunks[i - 1].next) {
      auto& c = chunks[i - 1];
      for (unsigned j = 0; j < c.used; ++j) {
        if (c.keys[j] != key) continue;
        auto& head = chunks[b.head - 1];
        c.keys[j] = head.keys[--head.used];
        if (!head.used) {
          const auto old = b.head;
          b.head = head.next;
          head.next = free_head;
          free_head = old;
        }
        --b.size;
        return true;
      }
    }
    return false;
  }

  // Coverage is half-open. A block crossing a boundary owns offset zero
  // in every subsequent bucket it occupies. A capacity or identity failure
  // disables the entire index rather than returning a partially updated view.
  void Change(GuestAddr pc, HostCodeAddr host, uint32_t size, bool inserting) {
    if (failed || !size) return;
    if (pc > kPcMask || size > kMaxSpan || uint64_t(host) + size > (uint64_t{1} << 32)) {
      failed = true;
      return;
    }
    const auto last = (uint64_t(host) + size - 1) >> 16;
    uint64_t key = (uint64_t(host) << 48) | pc;
    for (size_t j = host >> 16; j <= last; ++j) {
      if (!(inserting ? Add(buckets[j], key) : Remove(buckets[j], key))) {
        failed = true;
        return;
      }
      key = pc;
    }
  }

  void Replace(GuestAddr pc, const GuestCodeEntry& old, HostCodeAddr host,
               Kind kind = Kind::kInterpreted, HostCodePiece to = {}) {
    // While the first scan is in flight, only the prefix [0,cursor) has
    // been indexed. The rest will be read under the same lock in due course.
    if (failed || (!ready && pc >= cursor)) return;
    const bool remove = Present(old.kind);
    const bool add = Present(kind);
    if (remove && add && host == to.code && old.host_size == to.size) return;
    if (remove) Change(pc, host, old.host_size, false);
    if (add) Change(pc, to.code, to.size, true);
  }

  bool Candidate(HostCodeAddr ip, GuestAddr* pc) const {
    // The code pools never overlap. The predecessor is the only potential
    // owner. A following check against the live slot rejects alignment gaps.
    const auto& b = buckets[ip >> 16];
    const uint64_t upper = (uint64_t(ip) << 48) | kPcMask;
    uint64_t best = 0;
    bool found = false;
    for (auto i = b.head; i; i = chunks[i - 1].next) {
      const auto& c = chunks[i - 1];
      for (unsigned j = 0; j < c.used; ++j) {
        const auto key = c.keys[j];
        if (key <= upper && (!found || key > best)) {
          best = key;
          found = true;
        }
      }
    }
    *pc = best & kPcMask;
    return found;
  }
};

TranslationCache::~TranslationCache() {
  SampleIndex::Destroy(sample_index_);
}

void TranslationCache::ReleaseSampleIndex() {
  SampleIndex* old;
  {
    std::lock_guard lock(mutex_);
    old = sample_index_;
    sample_index_ = nullptr;
    sample_index_failed_ = false;
  }
  SampleIndex::Destroy(old);
}

TranslationCache::SampleStatus TranslationCache::TryResolveSample(HostCodeAddr ip,
                                                                   SampleEntry* result) {
  *result = {};
  if (!hot_profile::live_mode.load(std::memory_order_relaxed)) return SampleStatus::kFallback;
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock || forking_) return SampleStatus::kBusy;
  if (!sample_index_) {
    if (sample_index_failed_) return SampleStatus::kFallback;
    lock.unlock();
    auto* fresh = SampleIndex::Create();
    if (!lock.try_lock() || forking_ || sample_index_) {
      if (lock.owns_lock()) lock.unlock();
      SampleIndex::Destroy(fresh);
      return SampleStatus::kBusy;
    }
    if (!fresh) {
      sample_index_failed_ = true;
      return SampleStatus::kFallback;
    }
    fresh->ready = guest_entries_.empty();
    sample_index_ = fresh;
  }
  const auto* index = sample_index_;
  if (!index->ready || index->failed) return SampleStatus::kFallback;
  GuestAddr pc;
  if (!index->Candidate(ip, &pc)) return SampleStatus::kOk;
  const auto* e = LookupGuestCodeEntryUnsafe(pc);
  if (!e || !SampleIndex::Present(e->kind)) return SampleStatus::kFallback;
  if (!SampleIndex::Sampled(e->kind)) return SampleStatus::kOk;
  const auto host = e->host_code->load(std::memory_order_relaxed);
  if (host <= ip && ip - host < e->host_size)
    *result = {pc, host, e->host_size, e->guest_size, e->kind};
  return SampleStatus::kOk;
}
