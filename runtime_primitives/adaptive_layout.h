// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_LAYOUT_H_
#define BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_LAYOUT_H_
#include "adaptive_ranges.h"

namespace berberis::hot_profile::adaptive {
// Logical groups describe locality and invalidate residual code. They do
// not own free space. Adjacent free units can span any number of groups.
struct Layout {
  static constexpr size_t kUnitBytes = 32;
  static constexpr size_t kGroup = (64 * 1024) / kUnitBytes, kGroups = 128;
  static_assert(kGroup * kGroups == FreeRanges::kUnits);
  FreeRanges gaps;
  struct Group {
    uint16_t used = 0, tail = 0;
    Source lane = Source::kSample;
    bool heavy = false;
    uint64_t stamp = 0;
  } group[kGroups];
  uint64_t occupied[2]{};
  size_t last[3]{};
  unsigned overflow = 0;

  void Init(size_t limit) { gaps.Init(limit); }

  void Mark(size_t first, size_t n, Source source, bool allocate,
            bool rewrite = true, bool heavy = false) {
    const size_t end = first + n;
    size_t merged = first;
    if (allocate) gaps.Claim(first, end);
    else merged = gaps.Release(first, end);
    for (size_t i = first; i < end;) {
      const size_t j = i / kGroup, base = j * kGroup;
      auto& g = group[j];
      const auto next = std::min(end, base + kGroup);
      if (allocate) {
        if (!g.used) {
          g.lane = source;
          g.heavy = heavy;
        }
        if (g.lane != source) ++overflow;
        g.used += next - i;
        g.tail = std::max<size_t>(g.tail, next - base);
        // Reattaching an untouched extent does not overwrite any bytes.
        if (rewrite) ++g.stamp;
        occupied[j/64] |= uint64_t{1} << (j%64);
        if (g.lane == source) last[static_cast<size_t>(source)] = j;
      } else {
        g.used -= next - i;
        if (!g.used) {
          occupied[j/64] &= ~(uint64_t{1} << (j%64));
          g.tail = 0;
        } else if (next == base + g.tail) {
          // Account for holes immediately preceding the last live block.
          g.tail = merged - base;
        }
      }
      i = next;
    }
  }

  size_t Find(size_t units, Source source, bool heavy = false) const {
    if (!units || units > gaps.limit) return gaps.limit;
    // Keep hot streams together during initial fill. Once every group
    // has residents, prefer a tight gap to cutting up large extents.
    const size_t full = gaps.limit / kGroup;
    if (units <= kGroup && full >= 3) {
      const size_t next = occupied[0] == UINT64_MAX ? 64 + std::countr_one(occupied[1]) : std::countr_one(occupied[0]);
      if (next < full) {
        const auto j = last[static_cast<size_t>(source)];
        const auto& g = group[j];
        if (j < full && g.used && g.lane == source && g.tail + units <= kGroup)
          return j * kGroup + g.tail;
        return next * kGroup;
      }
    }
    // A source can contain tightly coupled Lite and Heavy bodies. Only
    // break ties between equally good fits by their local tier affinity.
    auto id = gaps.BestId(units);
    if (!id) return gaps.limit;
    size_t choice = gaps.nodes[id].begin;
    if (!gaps.nodes[id].next) return choice;
    const size_t length = gaps.nodes[id].Size();
    for (unsigned i = 0; i < 4 && id; ++i) {
      const auto& r = gaps.nodes[id];
      if (r.Size() != length) break;
      const auto& g = group[r.begin / kGroup];
      if (g.used && g.lane == source) {
        if (g.heavy == heavy) return r.begin;
        choice = r.begin;
      }
      id = r.next;
    }
    return choice;
  }
};
}  // namespace berberis::hot_profile::adaptive
#endif
