// SPDX-License-Identifier: Apache-2.0
// Numeric sample records only. The receiver pauses and drains perf at each
// boundary. No raw IP from an earlier window survives as a prediction key.
namespace berberis::hot_profile {
namespace online {
struct Hit {
  Sample s;
  Key key;
  unsigned hits, prev;
  float score = 0;
};
static int64_t WorkerCPU() {
  timespec ts{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
// Spread a large cache walk across scheduler time slices. On a shared
// logical CPU, nice(8) alone still permits a several-ms contiguous run.
// Calls are made only between batches and after all locks are dropped.
struct Slice {
  static constexpr int64_t kWork = 250000;
  static constexpr int64_t kPause = 1000000;
  int64_t deadline;
  unsigned pauses = 0;
  explicit Slice(int64_t start) : deadline(start + kWork) {
    const char* bypass = standalone ? getenv("BERBERIS_LIVE_NOSLICE") : nullptr;
    if (bypass && !strcmp(bypass, "1")) deadline = INT64_MAX;
  }
  bool Check() {
    if (sample_detail::Nanos() < deadline) return !cancelled.load();
    ++pauses;
    if (!sample_detail::SleepUntil(sample_detail::Nanos() + kPause)) return false;
    deadline = sample_detail::Nanos() + kWork;
    return true;
  }
};
}  // namespace online
// Persistence uses a longer horizon than immediate eviction, even in
// accelerated eviction tests. Keep hits in the file as genuine raw counts.
static float SaveWeight(uint32_t end_ms, uint32_t at_ms, uint32_t hits) {
  const auto age = uint32_t(end_ms - at_ms);
  return adaptive::Heat{0, float(hits)}.At(int64_t(age) * 1000000, 60LL * 1000000000);
}
#include "verified_profile.inc"
namespace online {
struct Tracker {
  verified::Training validation;
  uint32_t ips[kSamples];
  // 128 KiB filter for low 32-bit host addresses. A zero bit rules out
  // a 4 KiB page with no perf hits, without searching the sorted IPs.
  uint64_t pages[1u << 14];
  bool Seen(uint32_t addr) const {
    return pages[addr >> 18] & (uint64_t{1} << ((addr >> 12) & 63));
  }
  Area ranges[kAreas];
  Hit a[kLimit], b[kLimit];
  Hit *old = a, *now = b;
  size_t previous = 0, n = 0, nranges = 0;
  unsigned eligible[kLimit];
  size_t trained = 0;
  Record history[kSamples];
  Ledger<Record> ledger;
  size_t checkpointed = 0;
  bool overflow = false;
  size_t window = 0;

  // A periodic save sorts a copy. Preserve both rolling ring cursors.
  size_t Reduce(Record* rows) {
    const bool rolling = adaptive_mode.load();
    const size_t size = std::min(trained, kSamples);
    const uint32_t end_ms = sample_detail::Nanos() / 1000000;
    auto by_key = [](const Record& x, const Record& y) { return x.key < y.key; };
    std::sort(rows, rows + size, by_key);
    size_t out = 0;
    for (size_t i = 0; i < size;) {
      Record r = rows[i++];
      float score = rolling ? SaveWeight(end_ms, r.reserved, r.hits) : 0;
      while (i < size && rows[i].key == r.key) {
        if (rolling) score += SaveWeight(end_ms, rows[i].reserved, rows[i].hits);
        r.hits += rows[i++].hits;
      }
      if (rolling && score < adaptive::kCold) continue;
      r.reserved = 0;
      if (r.hits >= kMinHits) rows[out++] = r;
    }
    if (out > kLimit) {
      std::partial_sort(rows, rows + kLimit, rows + out,
                        [](const Record& x, const Record& y) {
        return x.hits > y.hits || (x.hits == y.hits && x.key < y.key);
      });
      out = kLimit;
      std::sort(rows, rows + out, by_key);
    }
    return out;
  }

  // This table is only for history. Unkeyed samples remain eligible for
  // same-process promotion, subject to the mapping and publication checks.
  bool indexed = false;
  size_t queries = 0;
  bool Add(const Sample& s, size_t hits) {
    if (n == kLimit) return false;
    Key key{};
    const auto* r = std::lower_bound(ranges, ranges + nranges, s.pc,
                       [](const Area& a, GuestAddr pc) { return a.end <= pc; });
    if (r != ranges + nranges && IsFileHit(*r, s.pc, s.span))
      key = {r->file, r->offset + (s.pc - r->begin)};
    now[n++] = {s, key, uint32_t(hits), 0};
    return true;
  }

  bool Scan(size_t count, Slice& slice) {
    std::sort(ips, ips + count);
    n = nranges = queries = 0;
    indexed = false;
    validation.nranges=0;
    if (!count) return true;
    for (unsigned tries = 0; tries < 40; ++tries) {
      std::unique_lock lock(GuestMapShadow::MappingMutex(), std::try_to_lock);
      if (!lock) {
        if (cancelled.load()) return false;
        usleep(200);
        continue;
      }
      validation.CaptureLocked();
      nranges = area_count;
      std::copy_n(areas, nranges, ranges);
      break;
    }
    if ((!nranges && !validation.nranges) || incomplete.load()) overflow = true;
    auto* cache = TranslationCache::GetInstance();
    const char* slow = standalone ? getenv("BERBERIS_LIVE_FULLSCAN") : nullptr;
    if (!slow || strcmp(slow, "1")) {
      using Status = TranslationCache::SampleStatus;
      size_t i = 0;
      unsigned retries = 0;
      while (i < count) {
        if (!(queries++ & 15u) && !slice.Check()) return false;
        Sample s{};
        const auto status = cache->TryResolveSample(ips[i], &s);
        if (status == Status::kFallback) break;
        if (status == Status::kBusy) {
          if (++retries > 100 || cancelled.load()) return false;
          usleep(200);
          continue;
        }
        size_t next = i + 1;
        if (s.length) {
          while (next < count && ips[next] - s.host < s.length) ++next;
          if (!Add(s, next - i)) return false;
        } else {
          while (next < count && ips[next] == ips[i]) ++next;
        }
        i = next;
      }
      if (i == count) {
        // Restore guest-PC order for the merge with the previous window.
        // If an entry changed during lookup, discard both generations.
        std::sort(now, now + n, [](const Hit& a, const Hit& b) { return a.s.pc < b.s.pc; });
        size_t out = 0;
        for (size_t k = 0; k < n;) {
          size_t end = k + 1;
          while (end < n && now[k].s.pc == now[end].s.pc) ++end;
          if (end == k + 1) now[out++] = now[k];
          k = end;
        }
        n = out;
        indexed = true;
        return true;
      }
    }
    // Seed an empty index or fall back for the entire window on overflow.
    n = 0;
    memset(pages, 0, sizeof(pages));
    for (size_t i = 0; i < count; ++i) {
      const uint32_t ip = ips[i];
      pages[ip >> 18] |= uint64_t{1} << ((ip >> 12) & 63);
    }
    GuestAddr cursor = 0;
    bool done = false;
    for (unsigned tries = 0; !done && tries < 65536; ++tries) {
      if (cancelled.load()) return false;
      if ((tries & 7u) == 0 && !slice.Check()) return false;
      Sample batch[64];
      size_t used = 0;
      if (!cache->TryCopySampleEntries(&cursor, batch, &used, &done)) {
        usleep(200);
        continue;
      }
      for (size_t i = 0; i < used; ++i) {
        const auto& s = batch[i];
        if (s.length <= 4096 && !Seen(s.host) && !Seen(s.host + s.length - 1)) continue;
        auto* p = std::lower_bound(ips, ips + count, s.host);
        if (p == ips + count || *p - s.host >= s.length) continue;
        auto* q = p + 1;
        while (q != ips + count && *q - s.host < s.length) ++q;
        if (!Add(s, q-p)) return false;
      }
    }
    return done;
  }

#include "adaptive_feedback.inc"

  bool Finish(size_t count, bool partial) {
    auto wall = sample_detail::Nanos(), cpu = WorkerCPU();
    ++window;
    Slice slice(wall);
    // A skipped adaptive batch appends nothing. Let subsequent complete
    // windows checkpoint again. Mapping loss remains sticky in incomplete.
    if (adaptive_mode.load() && count) overflow = false;
    if (!Scan(count, slice)) {
      previous = 0;
      overflow = true;  // discard the incomplete training set
      Report("LIVE skip=%zu\n", window);
      return !cancelled.load();
    }
    const bool adaptive = adaptive_mode.load();
    size_t candidates = 0, last = 0, covered = 0, historical = 0, local = 0, files = 0;
    size_t blocked = 0, contended = 0;
    auto* store = pool.load();
    for (size_t i = 0; i < n; ++i) {
      auto& h = now[i];
      if (h.key.file.inode) files += h.hits;
      else local += h.hits;
      if (adaptive) {
        // Bounded rolling records, including phases after the first 75 s.
        const auto time_ms = uint32_t(wall / 1000000);
        if (h.key.file.inode) {
          history[trained++ % kSamples] = {h.key, h.hits, time_ms};
        } else {
          validation.Add(h.s, h.hits, time_ms);
        }
        continue;
      }
      if (h.key.file.inode && window <= (fast_tick ? 75 : 15)) {
        if (trained < kSamples) history[trained++] = {h.key, h.hits, 0};
        else overflow = true;
      }
      if (!h.key.file.inode && window <= (fast_tick ? 75 : 15))
        validation.Add(h.s,h.hits,window);
      if (store && store->Contains(h.s.host)) { covered += h.hits; continue; }
      if (InHistoryPool(h.s.host)) { historical += h.hits; continue; }
      if (h.s.kind != Kind::kFinalLite && h.s.kind != Kind::kHeavyOptimized) continue;
      while (last < previous && old[last].s.pc < h.s.pc) ++last;
      if (last == previous || old[last].s.pc != h.s.pc || old[last].s.host != h.s.host ||
          old[last].s.length != h.s.length || old[last].s.span != h.s.span ||
          old[last].s.kind != h.s.kind) continue;
      // A stable but ineligible anonymous/shared mapping must not consume
      // the entire 32-block budget. Check unkeyed entries before ranking.
      if (!h.key.file.inode) {
        std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
        if (!gate) { ++contended; continue; }
        if (!LiveReadableLocked(h.s.pc, h.s.span)) { ++blocked; continue; }
      }
      h.prev = old[last].hits;
      eligible[candidates++] = i;
    }
    if (adaptive) return Adapt(partial, wall, cpu, count, slice);
    const size_t take = std::min(candidates, size_t{32});
    std::partial_sort(eligible, eligible + take, eligible + candidates, [this](unsigned i, unsigned j) {
      const auto& x = now[i];
      const auto& y = now[j];
      if (x.hits + x.prev != y.hits + y.prev) return x.hits + x.prev > y.hits + y.prev;
      if (std::min(x.hits,x.prev) != std::min(y.hits,y.prev))
        return std::min(x.hits,x.prev) > std::min(y.hits,y.prev);
      if (x.hits != y.hits) return x.hits > y.hits;
      return x.key != y.key ? x.key < y.key : x.s.pc < y.s.pc;
    });
    Delta d;
    if (partial && store) {
      for (auto& slot : store->slots) {
        if (!slot) continue;
        if (slot->retired) ++d.pending;
        else ++d.active;
      }
    }
    const auto planned = WorkerCPU();
    if (!partial && !observe && !cancelled.load() && Command() == 1) {
      if (cooldown) --cooldown;
      if (!slice.Check()) return false;
      if (store) store->Sweep(ips, count, !append_only, d);
      // One batch, one writer, no work for the foreground Heavy queue.
      for (size_t j = 0; j < take && !cancelled.load(); ++j) {
        if (!slice.Check()) return false;
        const auto& h = now[eligible[j]];
        Promote(h.s, h.key, d);
      }
    }
    std::swap(old,now);
    previous = n;
    if (!standalone || diagnostic) {
      store = pool.load();
      Report("LIVE w=%zu tail=%d low=%zu rows=%zu history=%zu covered=%zu pick=%zu "
              "lite=%u heavy=%u reject=%u busy=%u full=%u drop=%u stale=%u free=%u reuse=%u "
              "active=%u pending=%u bytes=%zu faults=%u scan_us=%lld update_us=%lld wall_us=%lld pauses=%u "
              "indexed=%d queries=%zu file_hits=%zu local_hits=%zu local_pub=%u blocked=%zu contended=%zu overflow=%d mutable_pub=%u safe=%llu oldest=%llu requested=%u\n",
              window, partial, count, n, historical, covered, take, d.lite, d.heavy, d.rejected,
              d.deferred, d.full, d.demoted, d.stale, d.recycled, d.reused, d.active, d.pending,
              store ? store->used * kUnit : 0, recoveries.load(),
              (long long)((planned - cpu)/1000), (long long)((WorkerCPU() - planned)/1000),
              (long long)((sample_detail::Nanos() - wall)/1000), slice.pauses,
              indexed, queries, files, local, d.local, blocked, contended, overflow, d.mutable_pub,
              (unsigned long long)d.safe, (unsigned long long)d.oldest, d.requested);
    }
    return true;
  }
};
static Tracker* worker = nullptr;
}  // namespace online
static bool Tick(uint32_t* ips, size_t n, bool partial) {
  return online::worker && ips == online::worker->ips && online::worker->Finish(n, partial);
}
}  // namespace berberis::hot_profile
