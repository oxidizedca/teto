// SPDX-License-Identifier: Apache-2.0
// Included inside berberis::hot_profile. All changes, including history reload,
// are serialized by GuestMapShadow::MappingMutex. No dispatcher takes that lock.
namespace map_detail {
constexpr uint64_t kPage = 4096;
struct Range {
  uint64_t begin, end;
};

// Keep provenance separate from temporary permission. Only private mmap
// or an unambiguous move can grant provenance. W+X blocks a live promotion
// until a successful transition (the guest X bitmap also has to agree).
constexpr size_t kPrivateRanges = 8192;
constexpr size_t kWxRanges = 1024;
static Range private_ranges[kPrivateRanges], wx_ranges[kWxRanges];
static size_t private_count, wx_count;
// Rare fallback for a missed W+X insertion. Invalidate on every future RX
// transition, but never allow promotion for the lost private range.
static bool wx_overflow;

static bool Span(void* base, size_t len, Range* r) {
  const auto a = reinterpret_cast<uintptr_t>(base);
  if (config::kGuestPageSize != kPage || !len || (a & (kPage - 1)) || len > UINTPTR_MAX - a ||
      a + len > UINTPTR_MAX - (kPage - 1)) return false;
  *r = {a, (a + len + kPage - 1) & ~(kPage - 1)};
  return true;
}

template<class T>
static size_t FirstOverlap(T* v, size_t n, uint64_t begin) {
  return std::lower_bound(v, v + n, begin,
                          [](const T& a, uint64_t pc) { return a.end <= pc; }) - v;
}

static bool Private(Range r) {
  const size_t i = FirstOverlap(private_ranges, private_count, r.begin);
  return i < private_count && private_ranges[i].begin <= r.begin &&
         r.end <= private_ranges[i].end;
}

// Replace a half-open range, preserving both unaffected sides. A full table
// can lose eligibility, but must never associate a reused address with an
// earlier mapping. Changes to ordinary pages cost a single binary search.
template<size_t N>
static bool SetRange(Range (&v)[N], size_t& used, Range r, bool allow, bool exclusion) {
  size_t lo = FirstOverlap(v, used, r.begin);
  if (allow && lo && v[lo - 1].end == r.begin) --lo;
  size_t hi = lo;
  while (hi < used && (v[hi].begin < r.end || (allow && v[hi].begin == r.end))) ++hi;
  if (lo == hi && !allow) return true;
  Range keep[2];
  size_t n = 0;
  if (allow) {
    if (hi != lo) {
      r.begin = std::min(r.begin, v[lo].begin);
      r.end = std::max(r.end, v[hi - 1].end);
    }
    keep[n++] = r;
  } else {
    if (v[lo].begin < r.begin) keep[n++] = {v[lo].begin, r.begin};
    if (r.end < v[hi - 1].end) keep[n++] = {r.end, v[hi - 1].end};
  }
  const size_t available = N - (used - (hi - lo));
  // Never silently trim an exclusion. If a deletion needs an unavailable
  // split, keep the old exclusion. If insertion fails, revoke provenance.
  if (n > available && exclusion) return false;
  n = std::min(n, available);
  if (lo + n != hi)
    memmove(v + lo + n, v + hi, (used - hi) * sizeof(Range));
  std::copy_n(keep, n, v + lo);
  used = used - (hi - lo) + n;
  return true;
}

static void SetPrivate(Range r, bool allow) {
  SetRange(private_ranges, private_count, r, allow, false);
}

static bool OverlapsWx(Range r) {
  if (!wx_count) return false;
  size_t i = FirstOverlap(wx_ranges, wx_count, r.begin);
  return i < wx_count && wx_ranges[i].begin < r.end;
}

static void SetWx(Range r, bool wx) {
  if (!wx && !wx_count) return;
  if (!SetRange(wx_ranges, wx_count, r, wx, true) && wx) {
    wx_overflow = true;
    SetPrivate(r, false);
  }
}

static bool Selected(const Area& a) {
  if (!a.executable || !a.file.inode || !count) return false;
  const size_t i = First({a.file, a.offset});
  return i < count && history[i].key.file == a.file &&
         history[i].key.offset - a.offset < a.end - a.begin;
}
}  // namespace map_detail

#include "verified_maps.inc"

static void ReindexLocked() {
  for (auto& slot : hints) slot.store(0, std::memory_order_relaxed);
  for (size_t i = 0; i < area_count; ++i) {
    auto& a = areas[i];
    a.selected = map_detail::Selected(a);
    if (a.selected) Index(a);
  }
}

bool HasWritableExecLocked(void* base, size_t len) {
  using namespace map_detail;
  Range r;
  return wx_overflow || (wx_count && Span(base, len, &r) && OverlapsWx(r));
}

static bool LiveReadableLocked(uint64_t pc, size_t size) {
  if (!size || size > UINTPTR_MAX - pc || !live_mode.load(std::memory_order_relaxed) ||
      !map_detail::Private({pc, pc + size}) || map_detail::OverlapsWx({pc, pc + size})) return false;
  return GuestMapShadow::GetInstance()->IsExecutable(pc, size);
}

namespace map_detail {
// Only never-writable private files have durable identity. Retain a bounded
// number of non-executable mappings so a later mprotect(RX) can opt them in.
// Dormant mappings cannot displace live executable entries.
static constexpr size_t kDormant = kAreas / 4;
static size_t dormant_count;
static size_t eviction_cursor;

static void Erase(size_t pos) {
  if (!areas[pos].executable) --dormant_count;
  --area_count;
  memmove(areas + pos, areas + pos + 1, (area_count - pos) * sizeof(Area));
}

static bool Join(const Area& a, const Area& b) {
  return a.end == b.begin && a.executable == b.executable && a.file == b.file &&
         a.offset + (a.end - a.begin) == b.offset;
}

static bool Insert(Area a) {
  if (a.begin >= a.end) return false;
  size_t i = FirstOverlap(areas, area_count, a.begin);
  if (i && Join(areas[i-1], a)) {
    a.selected |= areas[i-1].selected;
    a.begin = areas[i-1].begin;
    a.offset = areas[i-1].offset;
    Erase(--i);
  }
  if (i < area_count && Join(a, areas[i])) {
    a.selected |= areas[i].selected;
    a.end = areas[i].end;
    Erase(i);
  }
  if (area_count == kAreas || (!a.executable && dormant_count >= kDormant)) {
    if (!dormant_count) {
      if (a.executable) incomplete.store(true);
      return false;
    }
    size_t pos = eviction_cursor % area_count;
    while (areas[pos].executable) pos = (pos + 1) % area_count;
    eviction_cursor = pos + 1;
    Erase(pos);
    if (pos < i) --i;
  }
  memmove(areas + i + 1, areas + i, (area_count - i) * sizeof(Area));
  areas[i] = a;
  ++area_count;
  if (!a.executable) ++dormant_count;
  return true;
}

// Keep the original file offset on any slice. In particular an RX -> R ->
// RX round trip rejoins its neighbours, but a page granted W loses its file
// identity for this entire mapping lifetime, including later RX transitions.
static Area SliceOf(Area a, uint64_t begin, uint64_t end) {
  a.offset += begin - a.begin;
  a.begin = begin;
  a.end = end;
  a.selected = false;
  return a;
}

enum class Change { kForget, kDormant, kExecute };

static void Edit(Range r, Change change) {
  bool rebuild = false;
  size_t i = FirstOverlap(areas, area_count, r.begin);
  while (i < area_count && areas[i].begin < r.end) {
    auto a = areas[i];
    if (change != Change::kForget && a.executable == (change == Change::kExecute)) {
      ++i;
      continue;
    }
    rebuild |= a.selected || (count && change == Change::kExecute);
    const auto x = std::max(a.begin, r.begin);
    const auto y = std::min(a.end, r.end);
    Erase(i);
    if (a.begin < x) Insert(SliceOf(a, a.begin, x));
    if (change != Change::kForget) {
      auto mid = SliceOf(a, x, y);
      mid.executable = change == Change::kExecute;
      Insert(mid);
    }
    if (y < a.end) Insert(SliceOf(a, y, a.end));
    // Insertion can coalesce or evict dormant records. Skip merged pieces
    // that already have the desired permissions.
    i = FirstOverlap(areas, area_count, y);
    if (i < area_count && areas[i].begin < y) ++i;
  }
  if (rebuild) ReindexLocked();
}

static void Register(Range r, int fd, int64_t offset, bool executable) {
  if (fd < 0 || offset < 0) return;
  ScopedErrno save;
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || !st.st_ino || !st.st_nlink ||
      st.st_size <= offset) return;
  auto ns = [](timespec t) { return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec; };
  File file{uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
            ns(st.st_mtim), ns(st.st_ctim)};
  Area a{r.begin, r.begin + std::min(r.end - r.begin, file.size - offset),
         uint64_t(offset), file, false, executable};
  a.selected = Selected(a);
  if (!Insert(a)) return;
  // Index only this new piece. Neighbouring hints survive coalescing.
  if (a.selected) Index(a);
}
}  // namespace map_detail

void Forget(void* base, size_t len) {
  using namespace map_detail;
  Range r;
  if (!tracking.load(std::memory_order_relaxed) || !Span(base, len, &r)) return;
  verified::Change(r, 0, true);
  SetPrivate(r, false);
  SetWx(r, false);
  Edit(r, Change::kForget);
}

void MapSucceeded(void* base, size_t len, int prot, int flags, int fd, int64_t offset) {
  using namespace map_detail;
  Range r;
  if (!tracking.load(std::memory_order_relaxed) || !Span(base, len, &r)) return;
  const bool priv = (flags & MAP_TYPE) == MAP_PRIVATE;
  const bool wx = (prot & PROT_WRITE) && (prot & PROT_EXEC);
  if (live_mode.load(std::memory_order_relaxed)) {
    verified::Change(r, 0, true);
    SetPrivate(r, priv);
    SetWx(r, wx);
  }
  Edit(r, Change::kForget);
  if (priv && !(flags & MAP_ANONYMOUS) && !(prot & PROT_WRITE))
    Register(r, fd, offset, prot & PROT_EXEC);
}

void Mapped(void* base, size_t len, int fd, int64_t offset) {
  MapSucceeded(base, len, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, offset);
}

void ProtectSucceeded(void* base, size_t len, int prot) {
  using namespace map_detail;
  Range r;
  if (!tracking.load(std::memory_order_relaxed) || !Span(base, len, &r)) return;
  if (live_mode.load(std::memory_order_relaxed)) {
    verified::Change(r, prot, false);
    SetWx(r, (prot & PROT_WRITE) && (prot & PROT_EXEC));
  }
  Edit(r, (prot & PROT_WRITE) ? Change::kForget :
          ((prot & PROT_EXEC) ? Change::kExecute : Change::kDormant));
}

// A move may concern a subrange of one file segment. Only transfer identity
// for an unambiguous contiguous source. No newly grown pages inherit keys.
void RemapSucceeded(void* from, size_t from_len, void* to, size_t to_len, int flags) {
  using namespace map_detail;
  Range src, dst;
  if (!tracking.load(std::memory_order_relaxed) || !Span(to, to_len, &dst)) return;
  if (!Span(from, from_len, &src)) {
    Forget(to, to_len);
    return;
  }
  if (src.begin == dst.begin) {
    if (dst.end < src.end)
      Forget(reinterpret_cast<void*>(dst.end), src.end - dst.end);
    else if (dst.end > src.end)
      Forget(reinterpret_cast<void*>(src.end), dst.end - src.end);
    return;
  }
  const uint64_t n = std::min(src.end - src.begin, dst.end - dst.begin);
  const bool regular = !(flags & MREMAP_DONTUNMAP);
  const Range moved{src.begin, src.begin + n};
  const bool wx = OverlapsWx(moved);
  const size_t wi = FirstOverlap(wx_ranges, wx_count, moved.begin);
  // A mixed W+X source cannot become a single known RX mapping.
  const bool known_private = regular && Private(moved) &&
      (!wx || (wx_ranges[wi].begin <= moved.begin && moved.end <= wx_ranges[wi].end));
  const size_t i = FirstOverlap(areas, area_count, src.begin);
  Area old{};
  if (regular && i < area_count && areas[i].begin <= src.begin &&
      areas[i].end >= src.begin + n) {
    old = SliceOf(areas[i], src.begin, src.begin + n);
    old.begin = dst.begin;
    old.end = dst.begin + n;
  }
  Forget(from, from_len);
  Forget(to, to_len);
  if (known_private) {
    SetPrivate({dst.begin, dst.begin + n}, true);
    if (wx) SetWx({dst.begin, dst.begin + n}, true);
  }
  if (old.file.inode) {
    old.selected = Selected(old);
    if (Insert(old) && old.selected) Index(old);
  }
}

// A failed fixed mapping can leave holes. Keep mapped neighbours and drop
// only the gaps. With no VMA information conservatively drop the target.
// Failed multi-page mprotect may have granted write on a mapped prefix;
// never convert a failed operation into a grant of executable eligibility.
namespace map_detail {
static void Reconcile(void* base, size_t len, bool protect, int prot) {
  Range r;
  if (!tracking.load(std::memory_order_relaxed) || !Span(base, len, &r)) return;
  const size_t i = FirstOverlap(areas, area_count, r.begin);
  const size_t j = FirstOverlap(private_ranges, private_count, r.begin);
  if ((i == area_count || areas[i].begin >= r.end) &&
      (j == private_count || private_ranges[j].begin >= r.end)) return;
  ScopedErrno saved;
  FILE* maps = fopen("/proc/self/maps", "re");
  if (!maps) {
    Forget(base, len);
    return;
  }
  uint64_t cursor = r.begin;
  char line[512], perms[5];
  uintptr_t begin, end;
  while (cursor < r.end && fgets(line, sizeof(line), maps)) {
    if (sscanf(line, "%lx-%lx %4s", &begin, &end, perms) != 3 || end <= cursor) continue;
    if (begin > cursor) {
      const auto gap_end = std::min(r.end, uint64_t(begin));
      Forget(reinterpret_cast<void*>(cursor), gap_end - cursor);
      cursor = gap_end;
      if (cursor == r.end) break;
    }
    const uint64_t stop = std::min(r.end, uint64_t(end));
    if (protect && perms[1] == 'w' && (prot & PROT_WRITE))
      // Host permissions do not distinguish guest RW from RWX. On failure
      // never undo an exclusion based on the requested permissions alone.
      ProtectSucceeded(reinterpret_cast<void*>(cursor), stop - cursor, prot | PROT_EXEC);
    cursor = stop;
  }
  fclose(maps);
  if (cursor < r.end) Forget(reinterpret_cast<void*>(cursor), r.end - cursor);
}
}  // namespace map_detail

void FailedReplacement(void* base, size_t len) {
  map_detail::Reconcile(base, len, false, 0);
}

void FailedProtection(void* base, size_t len, int prot) {
  if (len > map_detail::kPage && (errno == ENOMEM || errno == EACCES))
    map_detail::Reconcile(base, len, true, prot);
}
