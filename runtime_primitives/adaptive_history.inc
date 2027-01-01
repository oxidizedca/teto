// SPDX-License-Identifier: Apache-2.0
// This sidecar is a four-session observation ledger. Never bind a row from it.
// Only the ordinary v1/v2 readers may activate hints. Newest identity wins.
template <class Row>
struct Ledger {
  static constexpr size_t cap = 4 * kLimit;
  struct Meta {
    char magic[8];
    uint32_t width, anchor, count, bytes_hash;
  };
  // The tracker is a lazy, private, DONTFORK mapping. Freeze the ledger
  // on the first save. Later checkpoints replace this session's bit zero.
  Row prior[cap], next[cap], selected[cap];
  // Only actual observations enter recent. Its timestamps are private
  // to this training session and are never serialized as history bits.
  Row recent[kLimit];
  size_t recent_count = 0, held = 0;
  size_t old = 0;
  bool ready = false, seeded = false;
  static uint32_t sum(const Row* rows, size_t n) {
    auto* data = reinterpret_cast<const uint8_t*>(rows);
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < n * sizeof(Row); ++i) h = (h ^ data[i]) * 16777619u;
    return h;
  }
  static bool same(const Row& a, const Row& b) {
    if constexpr (sizeof(Row) == sizeof(Record))
      return a.key == b.key;
    else
      return a.key == b.key && a.span == b.span && a.ahead == b.ahead &&
             !memcmp(a.digest, b.digest, sizeof(a.digest));
  }
  template <class Validate>
  size_t ReadPast(int dir, const char* path, const Row* base, size_t count, Validate valid) {
    if (!count) return 0;
    LocalFd fd(openat(dir, path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
    struct stat st{};
    Meta h{};
    if (fd.get() < 0 || fstat(fd.get(), &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
        st.st_nlink != 1 || (st.st_mode & 077) || !Transfer(fd.get(), &h, sizeof(h), false) ||
        memcmp(h.magic, "TETOLG01", 8) || h.width != sizeof(Row) || h.anchor != sum(base, count) ||
        !h.count || h.count > cap || st.st_size != off_t(sizeof(h) + h.count * sizeof(Row)) ||
        !Transfer(fd.get(), prior, sizeof(Row) * h.count, false) ||
        h.bytes_hash != sum(prior, h.count))
      return 0;
    unsigned bins[4]{};
    for (size_t j = 0; j < h.count; ++j) {
      Row r = prior[j];
      if (!r.reserved || r.reserved > 15 || (j && !(prior[j - 1].key < r.key))) return 0;
      for (unsigned b = 0; b < 4; ++b)
        if ((r.reserved >> b & 1) && ++bins[b] > kLimit) return 0;
      r.reserved = 0;
      if (!valid(r)) return 0;
    }
    return h.count;
  }
  // Keep confirmed matches first. Split remaining places evenly under
  // saturation. Either side can use all unclaimed places. Both input
  // ranges are disjoint by key, so restoring key order is sufficient.
  template<class Matched, class IsOld, class Better>
  size_t Balance(size_t n, Matched matched, IsOld is_old, Better better) {
    if (n <= kLimit) return n;
    auto* start = std::partition(selected, selected + n, matched);
    auto* split = std::partition(start, selected + n, is_old);
    const size_t free = kLimit - size_t(start - selected);  // matches are a subset of fresh
    const size_t past = split - start, current = selected + n - split;
    const size_t take = std::min(past, std::max(free / 2, free - std::min(free, current)));
    const size_t live = free - take;
    if (take < past) std::nth_element(start, start + take, split, better);
    if (live < current) std::nth_element(split, split + live, selected + n, better);
    if (take < past) std::move(split, split + live, start + take);
    std::sort(selected, selected + kLimit, [](const Row& a, const Row& b) { return a.key < b.key; });
    return kLimit;
  }

  // Cover a gap in the rolling sample rings without accumulating the
  // same hits on successive writes. New evidence always replaces the old
  // identity, including changes in v2 span, lookahead or digest.
  void Blend(Row* fresh, size_t& count, uint32_t now_ms) {
    size_t i = 0, j = 0, n = 0;
    // Suppress a superseded prior identity even if the replacement
    // loses a place during selection. The prior arrays remain key sorted.
    if constexpr (sizeof(Row) != sizeof(Record)) {
      for (size_t a = 0, b = 0; a < old && b < count;) {
        if (prior[a].key < fresh[b].key) { ++a; continue; }
        if (fresh[b].key < prior[a].key) { ++b; continue; }
        if (!same(prior[a], fresh[b])) prior[a].reserved = 0;
        ++a;
        ++b;
      }
    }
    // A future tick is disjoint from all retained ages, even across wrap.
    const uint32_t matched = now_ms + 1u;
    while (i < recent_count || j < count) {
      if (j == count || (i < recent_count && recent[i].key < fresh[j].key)) {
        const auto& row = recent[i++];
        if (uint32_t(now_ms - row.reserved) < 120000) selected[n++] = row;
      } else {
        bool repeat = false;
        if (i < recent_count && recent[i].key == fresh[j].key) {
          repeat = same(recent[i], fresh[j]) && uint32_t(now_ms - recent[i].reserved) < 120000;
          ++i;
        }
        selected[n] = fresh[j++];
        selected[n++].reserved = repeat ? matched : now_ms;
      }
    }
    count = recent_count = Balance(n, [=](const Row& r) { return r.reserved == matched; },
        [=](const Row& r) { return r.reserved != now_ms; },
        [=](const Row& a, const Row& b) {
          if (a.reserved != b.reserved)
            return uint32_t(now_ms - a.reserved) < uint32_t(now_ms - b.reserved);
          return a.hits != b.hits ? a.hits > b.hits : a.key < b.key;
        });
    for (size_t k = 0; k < count; ++k) {
      recent[k] = selected[k];
      if (recent[k].reserved == matched) recent[k].reserved = now_ms;
      fresh[k] = selected[k];
      fresh[k].reserved = 0;
    }
  }

  // Only raw observations, never previously predicted hits, advance bit zero.
  size_t Merge(size_t old, Row* fresh, size_t& count) {
    size_t i = 0, j = 0, n = 0, m = 0;
    while (i < old || j < count) {
      Row row{};
      if (j == count || (i < old && prior[i].key < fresh[j].key)) {
        row = prior[i++];
        row.reserved = (row.reserved << 1) & 15;
      } else {
        row = fresh[j++];
        row.reserved = 1;
        if (i < old && prior[i].key == row.key) {
          if (same(prior[i], row)) row.reserved |= (prior[i].reserved << 1) & 15;
          else prior[i].reserved = 0;  // Do not revive a superseded identity on a later save.
          ++i;
        }
      }
      if (!row.reserved) continue;
      next[n++] = row;
      // One missed session is allowed even for a single real sighting.
      // Never promote a held prediction to a new observation.
      if ((row.reserved & 3) || std::popcount(row.reserved) >= 2) selected[m++] = row;
    }
    m = Balance(m, [](const Row& r) { return (r.reserved & 1) && r.reserved != 1; },
        [](const Row& r) { return !(r.reserved & 1); },
        [](const Row& a, const Row& b) {
          int delta = std::popcount(a.reserved) - std::popcount(b.reserved);
          if (delta) return delta > 0;
          if (a.reserved != b.reserved) return a.reserved < b.reserved;
          return a.hits != b.hits ? a.hits > b.hits : a.key < b.key;
        });
    held = 0;
    for (size_t k = 0; k < m; ++k) {
      if (!(selected[k].reserved & 1)) ++held;
      selected[k].reserved = 0;
      fresh[k] = selected[k];
    }
    count = m;
    return n;
  }
  bool Commit(int dir, const char* path, size_t n, uint32_t anchor) {
    Meta h{{}, sizeof(Row), anchor, uint32_t(n), sum(next, n)};
    memcpy(h.magic, "TETOLG01", 8);
    char tmp[96];
    snprintf(tmp, sizeof(tmp), ".%s-%d-%d", path, GetpidSyscall(), GettidSyscall());
    LocalFd fd(openat(dir, tmp, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600));
    if (fd.get() < 0) return false;
    if (Transfer(fd.get(), &h, sizeof(h), true) &&
        Transfer(fd.get(), next, n * sizeof(Row), true) && !fsync(fd.get()) && Saving() &&
        !renameat(dir, tmp, dir, path))
      return true;
    unlinkat(dir, tmp, 0);
    return false;
  }
};
template <class Row, class SaveFn, class Validate>
static bool RememberHistory(Ledger<Row>& ledger,
                            const char* path,
                            const Row* base,
                            size_t prior,
                            Row* fresh,
                            size_t& count,
                            SaveFn save,
                            Validate valid) {
  if (!count || !adaptive_mode.load()) return save(fresh, count);
  using Buffer = Ledger<Row>;
  LocalFd dir(OpenDir());
  if (dir.get() < 0) return false;
  auto* state = &ledger;
  if (!state->ready) {
    state->old = state->ReadPast(dir.get(), path, base, prior, valid);
    state->seeded = !state->old;
    if (state->seeded) {
      state->old = prior;
      for (size_t i = 0; i < prior; ++i) {
        state->prior[i] = base[i];
        state->prior[i].reserved = 1;
      }
    }
    state->ready = true;
  }
  const size_t seen = count;
  state->Blend(fresh, count, uint32_t(sample_detail::Nanos() / 1000000));
  const size_t stored = state->Merge(state->old, fresh, count);
  const bool ok = save(fresh, count);
  const bool merged = ok && state->Commit(dir.get(), path, stored, Buffer::sum(fresh, count));
  Report("LEDGER width=%zu seed=%d seen=%zu held=%zu records=%zu committed=%d\n",
         sizeof(Row),
         state->seeded,
         seen,
         state->held,
         stored,
         merged);
  return ok;
}
