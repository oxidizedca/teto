// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_SCENE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_ADAPTIVE_SCENE_H_
#include "adaptive_capacity.h"
#include "adaptive_heat.h"

namespace berberis::hot_profile::adaptive {
// Long-term credit is for recurrence, not intensity. The first batch can
// contribute at most one point regardless of the number of samples it holds.
struct Frequency {
  Heat credit;
  int64_t last_hit = 0;
  static constexpr int64_t kRatio = 24;  // 120 s at the production 5 s half-life
  bool Stable(int64_t now, int64_t half) const {
    return credit.value >= 2.f && credit.At(now, half * kRatio) >= 2.f;
  }
  void Observe(int64_t now, int64_t half) {
    if (!credit.stamp || now - credit.stamp >= half) {
      credit.Hit(now, 1.f, half * kRatio);
      credit.value = std::min(credit.value, 4.f);
    }
    last_hit = now;
  }
};

// A returning group is identified by its previous period of co-activity.
// Two distinct recurring installations must return within a short window.
// This is a ranking hint. Never fetch, publish or credit an unsampled PC.
struct Returns {
  struct Vote {
    int64_t group = 0, until = 0;
    uint64_t first = 0;
    bool confirmed = false;
  } votes[64]{};
  enum class Hint : uint8_t { kNone, kSelf, kGroup };
  Hint Predict(const Frequency& f, uint64_t id, int64_t now, int64_t half) {
    const int64_t gap = now - f.last_hit;
    if (!id || !f.last_hit || gap < 2 * half || gap > 24 * half) return Hint::kNone;
    const auto group = f.last_hit / half;
    auto& vote = votes[group % 64];
    const bool stable = f.Stable(now, half);
    if (stable) {
      if (vote.group != group || now >= vote.until) {
        vote = {group, now + half * 2 / 5, id, false};
      } else if (vote.first != id) {
        vote.confirmed = true;
      }
    }
    if (vote.group == group && now < vote.until && vote.confirmed &&
        f.credit.At(now, half * Frequency::kRatio) >= 1.f)
      return Hint::kGroup;
    return stable ? Hint::kSelf : Hint::kNone;
  }
};

// Only a strong return signal can discount stale short heat. A whole
// cohort must account for at least 1/4 of all low-IP samples in a batch.
// Never discount a resident hit since the change, or a protected body.
struct Transition {
  int64_t start = 0;
  unsigned count = 0;
  void Note(int64_t now, int64_t half, size_t hits, size_t low) {
    if (hits >= 8 && 4 * hits >= low && (!start || now - start >= 2 * half)) {
      start = now;
      ++count;
    }
  }
  float Cost(const Heat& heat, int64_t now, int64_t half) const {
    const auto raw = heat.At(now, half);
    if (start && heat.stamp < start && now - start < 2 * half && now - heat.stamp >= half / 5)
      return raw / 256.f;
    return raw;
  }
};

// Protection is charged only to observed residents. There is no physical
// reservation. Let short bursts borrow all unoccupied space. Sustained
// allocation pressure lowers the protection ceiling from 1/2 to 1/4.
struct Protection {
  static constexpr uint16_t kNone = UINT16_MAX;
  uint16_t ids[kSlotCount / 2];
  size_t count = 0, units = 0, fast_units = 0, fast_count = 0, cursor = 0;
  int64_t since = 0, last = 0;
  unsigned eighths = 4;
  void Pressure(int64_t now, int64_t half) {
    if (!last || now - last > 2 * half) since = now;
    last = now;
    eighths = now - since >= 6 * half ? 2 : now - since >= 3 * half ? 3 : 4;
  }
  bool Over(size_t limit) const {
    return count > kSlotCount * eighths / 8 || units > limit * eighths / 8;
  }
  template<class Body> bool Grant(Body& b, size_t limit) {
    if (b.protection != kNone || count >= kSlotCount * eighths / 8 ||
        units + b.units > limit * eighths / 8) return false;
    if (b.source == Source::kFast) {
      if (fast_count >= Capacity::kFastSlots / 2 || fast_units + b.units > limit / 4) return false;
      fast_units += b.units;
      ++fast_count;
    }
    b.protection = static_cast<uint16_t>(count);
    ids[count++] = b.slot_index;
    units += b.units;
    return true;
  }
  template<class Body, class Slots> void Drop(Body& b, Slots& slots) {
    const auto at = b.protection;
    if (at == kNone) return;
    if (b.source == Source::kFast) {
      fast_units -= b.units;
      --fast_count;
    }
    units -= b.units;
    if (at != --count) {
      ids[at] = ids[count];
      slots[ids[at]]->protection = at;
    }
    b.protection = kNone;
  }
  template<class Slots> void Maintain(Slots& slots, size_t limit, int64_t now, int64_t half) {
    if (last && now - last > 2 * half) { since = last = 0; eighths = 4; }
    // Only inspect previously protected slots. Bounded work under store_gate.
    const size_t scans = std::min<size_t>(16, count);
    for (size_t i = 0; i < scans && count; ++i) {
      if (cursor >= count) cursor = 0;
      auto& b = *slots[ids[cursor]];
      if (!b.frequency.Stable(now, half) ||
          (Over(limit) && b.heat.At(now, half) < kCold)) Drop(b, slots);
      else ++cursor;
    }
  }
};
}  // namespace berberis::hot_profile::adaptive
#endif
