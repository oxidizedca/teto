// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_COOLING_H_
#define BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_COOLING_H_

#include "adaptive_capacity.h"
#include "adaptive_heat.h"

namespace berberis::hot_profile::adaptive {

// One cursor per training session. Pressure here means saturation of the
// speculative quota itself, even when feedback still has plenty of room.
struct FastCooling {
  static constexpr size_t kScan = 128;
  static constexpr size_t kAttempts = 32;
  bool draining = false;
  size_t cursor = 0;

  static bool EnoughRoom(Capacity::Usage used, size_t limit) {
    return used.slots * 8 <= Capacity::kFastSlots * 7 &&
           used.units * 8 <= Capacity::FastUnits(limit) * 7;
  }

  bool Needed(Capacity::Usage used, size_t limit) {
    if (EnoughRoom(used, limit)) draining = false;
    else if (used.slots * 16 >= Capacity::kFastSlots * 15 ||
             used.units * 16 >= Capacity::FastUnits(limit) * 15) draining = true;
    return draining;
  }

  // A single recent observation can score just above 1 after a long silence.
  // Give a previously sampled body twice the quiet interval of a new
  // fast prior. This is a minimum, not an expiry time for high scores.
  static bool Cold(const Heat& heat, bool observed, int64_t now, int64_t half) {
    const int64_t quiet = half * (observed ? 16 : 8) / 5;
    return heat.stamp > 0 && now >= heat.stamp && now - heat.stamp >= quiet &&
           heat.At(now, half) < kCold;
  }

  // Advance even across hot, busy and unavailable entries. The high-water
  // mark bounds the number of initialized slots, including any holes.
  size_t Next(size_t high) {
    if (cursor >= high) cursor = 0;
    return cursor++;
  }
};
}  // namespace berberis::hot_profile::adaptive
#endif
