// SPDX-License-Identifier: Apache-2.0
// Included inside hot_profile. The origin of a formerly executable private
// file survives writes only for v2. It is never eligible for the v1 index.
namespace verified {
using map_detail::Range;
constexpr size_t kTop = kLimit, kSources = 512;
struct Source {
  uint64_t begin, end, offset, generation;
  File file;
  bool rx;
};
struct Row {
  Key key;
  uint32_t hits, span, ahead, reserved;
  uint8_t digest[32];
};
static_assert(sizeof(Row) == 96);
struct Binding {
  uint64_t pc, generation;
  size_t slot;
};
static Source sources[kSources];
static size_t nsources;
static uint64_t serial;
static Row images[2][kTop];
static Row* roster = images[0];
static Binding bindings[kTop];
static size_t nrows, active;
static unsigned revoked, lost;
static std::atomic<bool> changed{false};

// Only the optional verifier thread installs hints. Writers hold MappingMutex.
// Invalidate only intersecting hints, including reads across the next page.
static void Revoke(Range r) {
  if (!active) return;
  for (size_t i = 0; i < nrows; ++i) {
    auto& b = bindings[i];
    if (b.pc && b.pc < r.end && b.pc + roster[i].span + roster[i].ahead > r.begin) {
      tags[b.slot].store(UINT64_MAX, std::memory_order_release);
      b = {};
      --active;
      ++revoked;
    }
  }
  if (!active) present.store(false, std::memory_order_release);
}

static void Insert(Source s) {
  if (nsources == kSources) { ++lost; return; }
  auto i = map_detail::FirstOverlap(sources, nsources, s.begin);
  memmove(sources+i+1, sources+i, (nsources-i)*sizeof(Source));
  sources[i] = s;
  ++nsources;
}

// A failed split can discard a source, never extend its eligibility.
static void Change(Range r, int prot, bool forget) {
  const bool rx = !forget && (prot & PROT_READ) && (prot & PROT_EXEC) && !(prot & PROT_WRITE);
  size_t i = map_detail::FirstOverlap(sources, nsources, r.begin);
  if (!rx && i < nsources && sources[i].begin < r.end) Revoke(r);
  while (i < nsources && sources[i].begin < r.end) {
    auto s = sources[i];
    if (rx && s.rx) { ++i; continue; }
    const auto start = std::max(r.begin, s.begin), end = std::min(r.end, s.end);
    const size_t want = (s.begin < start) + (end < s.end) + !forget;
    const bool full = nsources - 1 + want > kSources;
    if (full) Revoke({s.begin,s.end});
    --nsources;
    memmove(sources+i,sources+i+1,(nsources-i)*sizeof(Source));
    if (full) { ++lost; continue; }
    if (s.begin < start)
      Insert({s.begin,start,s.offset,s.generation,s.file,s.rx});
    if (!forget)
      Insert({start,end,s.offset+(start-s.begin),++serial,s.file,rx});
    if (end < s.end)
      Insert({end,s.end,s.offset+(end-s.begin),s.generation,s.file,s.rx});
    if (rx && nrows) changed.store(true, std::memory_order_release);
    i = map_detail::FirstOverlap(sources, nsources, end);
  }
  if (forget || !(prot & PROT_WRITE)) return;
  // Capture only previously registered, executable private file mappings.
  // This happens before Edit(kForget) removes their v1 identity.
  for (size_t j=map_detail::FirstOverlap(areas,area_count,r.begin);
       j<area_count && areas[j].begin<r.end; ++j) {
    const auto& a = areas[j];
    if (!a.executable) continue;
    const auto x = std::max(a.begin,r.begin), y = std::min(a.end,r.end);
    Insert({x,y,a.offset+(x-a.begin),++serial,a.file,false});
  }
}
}  // namespace verified
