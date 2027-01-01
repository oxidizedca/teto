// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_RANGES_H_
#define BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_RANGES_H_

#include <algorithm>
#include <bit>
#include "adaptive_capacity.h"

namespace berberis::hot_profile::adaptive {

// All offsets are in 32-byte units. Only the store gate owner mutates these
// indices. No allocator metadata is written into executable storage.
struct FreeRanges {
  static constexpr size_t kUnits = 262144;
  static constexpr size_t kBins = 64 * 64;
  using Id = uint16_t;
  static_assert(kSlotCount + 1 <= UINT16_MAX);

  // At most one more gap than occupied slots, including staged and retired
  // slots. Zero is the null link. A split reuses the original descriptor.
  struct Range {
    uint32_t begin, end;
    Id prev, next;
    size_t Size() const { return end - begin; }
  } nodes[kSlotCount + 2]{};
  Id spare = 0, next = 1;
  size_t limit = 0;

  // Exact length classes through 4095 units. Keep the last bin sorted by
  // size. At most 64 gaps >=128 KiB can coexist in the entire pool.
  Id head[kBins]{};
  uint64_t lengths[64]{}, classes = 0;
  static size_t Bin(size_t n) { return std::min(n, kBins) - 1; }

  // Sparse predecessor index for arbitrary subrange claims (including
  // reattaching untouched code). Adjacent gaps are always coalesced, so
  // two neighbouring units cannot both be starts. Each pair shares an ID.
  Id start_id[kUnits / 2]{};
  uint64_t starts[kUnits / 64]{}, words[kUnits / 4096]{}, pages = 0;
  static uint64_t Below(size_t bit) { return (uint64_t{1} << bit) - 1; }
  static size_t Top(uint64_t bits) { return 63 - std::countl_zero(bits); }

  Id At(size_t p) const {
    return p < limit && (starts[p / 64] & (uint64_t{1} << (p % 64))) ? start_id[p / 2] : 0;
  }
  // Pressure walks advance from one body boundary to the next.
  size_t SkipGap(size_t p) const {
    const Id i = At(p);
    return i ? nodes[i].end : p + 1;
  }
  // Start of the last range beginning at or before p. May end before p.
  Id Previous(size_t p) const {
    size_t w = p / 64;
    uint64_t bits = starts[w] & (~uint64_t{} >> (63 - p % 64));
    if (!bits) {
      size_t page = w / 64;
      uint64_t earlier = words[page] & Below(w % 64);
      if (!earlier) {
        const auto before = pages & Below(page);
        if (!before) return 0;
        page = Top(before);
        earlier = words[page];
      }
      w = page * 64 + Top(earlier);
      bits = starts[w];
    }
    return start_id[(w * 64 + Top(bits)) / 2];
  }
  Id BestId(size_t n) const {
    if (!n || n > limit) return 0;
    const size_t bin = Bin(n);
    size_t c = bin / 64;
    auto mask = lengths[c] & (~uint64_t{} << (bin % 64));
    if (!mask) {
      const auto higher = classes & ~(Below(c) | (uint64_t{1} << c));
      if (!higher) return 0;
      c = std::countr_zero(higher);
      mask = lengths[c];
    }
    Id i = head[c * 64 + std::countr_zero(mask)];
    if (n > kBins)
      while (i && nodes[i].Size() < n) i = nodes[i].next;
    return i;
  }
  size_t Best(size_t n) const {
    const auto i = BestId(n);
    return i ? nodes[i].begin : limit;
  }

  void Insert(size_t begin, size_t end) {
    if (begin == end) return;
    const Id id = spare ? spare : next++;
    if (spare) spare = nodes[id].next;
    const size_t bin = Bin(end - begin);
    Id a = 0, b = head[bin];
    if (bin == kBins - 1) {
      while (b && nodes[b].Size() < end - begin) {
        a = b;
        b = nodes[b].next;
      }
    }
    nodes[id] = {static_cast<uint32_t>(begin), static_cast<uint32_t>(end), a, b};
    if (a) nodes[a].next = id;
    else head[bin] = id;
    if (b) nodes[b].prev = id;
    lengths[bin / 64] |= uint64_t{1} << (bin % 64);
    classes |= uint64_t{1} << (bin / 64);
    const size_t w = begin / 64;
    start_id[begin / 2] = id;
    starts[w] |= uint64_t{1} << (begin % 64);
    words[w / 64] |= uint64_t{1} << (w % 64);
    pages |= uint64_t{1} << (w / 64);
  }
  void Remove(Id id) {
    auto& r = nodes[id];
    const size_t bin = Bin(r.Size());
    if (r.prev) nodes[r.prev].next = r.next;
    else head[bin] = r.next;
    if (r.next) nodes[r.next].prev = r.prev;
    if (!head[bin]) {
      lengths[bin / 64] &= ~(uint64_t{1} << (bin % 64));
      if (!lengths[bin / 64]) classes &= ~(uint64_t{1} << (bin / 64));
    }
    const size_t w = r.begin / 64;
    starts[w] &= ~(uint64_t{1} << (r.begin % 64));
    if (!starts[w]) {
      words[w / 64] &= ~(uint64_t{1} << (w % 64));
      if (!words[w / 64]) pages &= ~(uint64_t{1} << (w / 64));
    }
    r.next = spare;
    spare = id;
  }
  void Init(size_t n) {
    limit = n;
    Insert(0, n);
  }
  // These are commits of known-free/known-owned intervals under store_gate.
  void Claim(size_t begin, size_t end) {
    const Id id = Previous(begin);
    const Range gap = nodes[id];
    Remove(id);
    Insert(gap.begin, begin);
    Insert(end, gap.end);
  }
  size_t Release(size_t begin, size_t end) {
    const Id left = Previous(begin);
    const Id right = At(end);
    if (left && nodes[left].end == begin) {
      begin = nodes[left].begin;
      Remove(left);
    }
    if (right) {
      end = nodes[right].end;
      Remove(right);
    }
    Insert(begin, end);
    return begin;
  }
};
}  // namespace berberis::hot_profile::adaptive
#endif
