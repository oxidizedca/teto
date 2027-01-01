// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_HEAT_H_
#define BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_HEAT_H_
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace berberis::hot_profile::adaptive {
// All times are CLOCK_MONOTONIC nanoseconds. Only policy events consult time.
constexpr int64_t kHalf = 5'000'000'000;
constexpr float kPrior = 6.f, kFast = 3.f, kThreshold = 3.f, kCold = 1.f;
constexpr float kMargin = 1.5f;
inline bool Admit(float heat) { return heat >= kThreshold; }
inline bool Replace(float heat, float incumbent, float challenger) {
  return heat < kCold && incumbent * kMargin < challenger;
}
struct Heat {
  int64_t stamp = 0;
  float value = 0;
  float At(int64_t now, int64_t half = kHalf) const {
    if (!value || now <= stamp) return value;
    const int64_t elapsed = now - stamp;
    if (elapsed >= 32 * half) return 0;
    return value * std::exp2(-float(elapsed) / float(half));
  }
  float Hit(int64_t now, float weight, int64_t half = kHalf) {
    value = std::min(65535.f, At(now, half) + weight);
    stamp = std::max(stamp, now);
    return value;
  }
};
// Charge larger code for its footprint, without always preferring tiny thunks.
inline float Density(float heat, size_t units) {
  return heat / std::sqrt(float(std::max<size_t>(1, units)));
}
}  // namespace berberis::hot_profile::adaptive
#endif
