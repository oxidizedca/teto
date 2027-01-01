// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_CAPACITY_H_
#define BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_CAPACITY_H_

#include <cstddef>
#include <cstdint>

namespace berberis::hot_profile::adaptive {

// The executable mapping, disk roster and sample window sizes are independent.
constexpr size_t kSlotCount = 6144;
enum class Source : uint8_t { kFast, kHistory, kSample };

// Charge staged, active and retired bodies alike. Only the store owner changes
// these counters. A history hint and feedback can both bypass the fast cap.
// Samples can also use any space that has not been claimed by either prior.
struct Capacity {
  static constexpr size_t kFastSlots = 3584;
  static constexpr size_t FastUnits(size_t limit) { return limit / 2; }
  struct Usage {
    size_t slots = 0;
    size_t units = 0;
  };
  Usage fast, history;
  bool Allows(Source source, size_t units, size_t limit) const {
    if (source == Source::kSample) return true;
    if (source == Source::kFast && (fast.slots >= kFastSlots || fast.units + units > FastUnits(limit)))
      return false;
    return fast.slots + history.slots < kSlotCount - 512 &&
           fast.units + history.units + units <= limit - limit / 16;
  }
  void Claim(Source source, size_t units) {
    if (source == Source::kSample) return;
    auto& u = source == Source::kFast ? fast : history;
    ++u.slots;
    u.units += units;
  }
  void Release(Source source, size_t units) {
    if (source == Source::kSample) return;
    auto& u = source == Source::kFast ? fast : history;
    --u.slots;
    u.units -= units;
  }
};

// A sparse release must always give a producer an index in constant time.
// Pop() is called only after checking the store's mode-specific slot limit.
struct FreeSlots {
  static_assert(kSlotCount <= UINT16_MAX);
  uint16_t reclaimed[kSlotCount];
  size_t next = 0, count = 0;
  size_t Pop() { return count ? reclaimed[--count] : next++; }
  void Push(size_t i) { reclaimed[count++] = static_cast<uint16_t>(i); }
};
}  // namespace berberis::hot_profile::adaptive
#endif
