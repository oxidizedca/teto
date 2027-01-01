// SPDX-License-Identifier: Apache-2.0
// Included in Tracker. No dispatch hooks. An installation is identified by its
// original, never-reused address. Never attribute a recycled IP to a new owner.
struct Candidate {
  GuestAddr pc = 0;
  HostCodeAddr host = 0;
  adaptive::Heat heat;
  adaptive::Frequency frequency;
  int64_t boost_until = 0;
  float Score(int64_t now, int64_t half) const {
    const float raw = heat.At(now, half);
    return now < boost_until ? std::max(raw, adaptive::kThreshold) : raw;
  }
};
Candidate feedback[kSlots];
adaptive::Returns returns;
// Valid only during the matching candidate's short hint lifetime. Keep
// the tag separate to avoid padding every candidate to a larger stride.
uint8_t cohort[kSlots]{};
unsigned self_returns = 0, group_returns = 0, accelerated = 0, published = 0;
adaptive::Transition transition;
void Published(Candidate& c, int64_t wall) {
  if (wall < c.boost_until && !adaptive::Admit(c.heat.At(wall, HalfLife()))) ++published;
  c.heat = {};
  c.boost_until = 0;
}
Demand retry;
adaptive::FastCooling cooling;

// Called with store_gate held and perf paused. The indexed hits from this
// batch have already refreshed the heat of their current owners. Keep the
// ordinary fallback alive and let the next reader snapshot release the
// detached slot. No publication or reclamation work on the dispatch path.
void CoolFast(Store& store, int64_t wall, Delta& d) {
  using Policy = adaptive::FastCooling;
  auto projected = store.capacity.fast;
  if (!cooling.Needed(projected, store.limit)) return;
  // A slice or recompilation can have crossed the stop/save boundary.
  if (Command() != 1 || incomplete.load()) return;
  const auto high = store.free_slots.next;
  const auto scans = std::min(high, Policy::kScan);
  auto* cache = TranslationCache::GetInstance();
  size_t attempts = 0;
  for (size_t i = 0; i < scans && attempts < Policy::kAttempts; ++i) {
    auto& slot = store.slots[cooling.Next(high)];
    ++totals.cool_scan;
    if (!slot || slot->source != Admission::kFast || slot->retired ||
        slot->state.load(std::memory_order_acquire) != State::kActive ||
        slot->lost.load(std::memory_order_acquire) ||
        (slot->protection != adaptive::Protection::kNone && slot->frequency.Stable(wall, HalfLife())) ||
        !Policy::Cold(slot->heat, slot->observed, wall, HalfLife()) || Predicted(slot->current.pc)) continue;
    if (cancelled.load(std::memory_order_relaxed)) break;
    ++attempts;
    const auto swap = cache->TrySwapLive(slot->current, {slot->old.host, slot->old.length});
    if (swap == Swap::kBusy) { ++totals.cool_busy; continue; }
    if (swap == Swap::kOk) {
      slot->reusable=true;
      ++totals.cool;
      if (slot->observed) ++totals.cool_seen;
      ++totals.evict;
      ++totals.fallback;
    } else {
      ++d.stale;
    }
    store.Detach(*slot);
    ++d.pending;
    // This is only a stopping condition. Charge the real capacity until
    // Release(), including if an old reader survives many more batches.
    --projected.slots;
    projected.units -= slot->units;
    if (Policy::EnoughRoom(projected, store.limit)) break;
  }
}

size_t RecordFeedback(Store& store, int64_t now_ns, size_t& covered, size_t low, bool training) {
  size_t candidates = 0;
  size_t returning[64]{};
  for (size_t i = 0; i < n; ++i) {
    auto& h = now[i];
    if (auto* b = store.Lookup(h.s.host)) {
      if (b->state.load(std::memory_order_acquire) == State::kActive &&
          !b->retired && b->current.pc == h.s.pc && b->current.host == h.s.host) {
        b->heat.Hit(now_ns, h.hits, HalfLife());
        b->observed = true;
        // The persistent fallback, never the reusable hot address, identifies
        // a translation across a demotion. Its epoch dies with this tracker.
        const auto half = HalfLife();
        returns.Predict(b->frequency, b->old.host, now_ns, half);
        b->frequency.Observe(now_ns, half);
        if (b->protection == adaptive::Protection::kNone && b->frequency.Stable(now_ns, half))
          store.protection.Grant(*b, store.limit);
        auto& c = feedback[Bucket(h.s.pc)];
        if (c.pc == h.s.pc || !c.heat.stamp || c.heat.At(now_ns, half) < adaptive::kCold)
          c = {h.s.pc, b->old.host, {}, b->frequency, 0};
        covered += h.hits;
      }
      continue;
    }
    if (h.s.kind != Kind::kFinalLite && h.s.kind != Kind::kHeavyOptimized) continue;
    auto& c = feedback[Bucket(h.s.pc)];
    if (c.pc != h.s.pc || c.host != h.s.host) c = {h.s.pc, h.s.host, {}, {}, 0};
    const auto half = HalfLife();
    const auto hint = returns.Predict(c.frequency, h.s.host, now_ns, half);
    // Do not split votes at a batch boundary. A confirmed member can
    // contribute its actual observations again during the same hint.
    auto& group = cohort[Bucket(h.s.pc)];
    if (hint != adaptive::Returns::Hint::kNone)
      group = hint == adaptive::Returns::Hint::kGroup ? 1 + (c.frequency.last_hit / half) % 64 : 0;
    if (group && (hint != adaptive::Returns::Hint::kNone || now_ns < c.boost_until))
      returning[group - 1] += h.hits;
    c.frequency.Observe(now_ns, half);
    const auto raw = c.heat.Hit(now_ns, h.hits, half);
    if (hint != adaptive::Returns::Hint::kNone) {
      if (hint == adaptive::Returns::Hint::kGroup) ++group_returns;
      else ++self_returns;
      c.boost_until = now_ns + half * 2 / 5;
      if (!adaptive::Admit(raw)) ++accelerated;
    }
    const float score = c.Score(now_ns, half);
    if (!adaptive::Admit(score) || !h.s.span || h.s.span > 4096 ||
        ((h.s.pc | h.s.span) & 3)) continue;
    std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
    if (!gate || !ValidLocked(h.s, h.key)) continue;
    h.score = score;
    eligible[candidates++] = i;
  }
  if (training) transition.Note(now_ns, HalfLife(), *std::max_element(returning, returning + 64), low);
  return candidates;
}

bool Adapt(bool partial, int64_t wall, int64_t cpu, size_t count, Slice& slice) {
  auto* store = pool.load();
  if (!store) return true;
  Delta d;
  size_t covered = 0;
  std::unique_lock lock(store_gate);
  if (!partial && count && n && (nranges || validation.nranges))
    store->protection.Maintain(store->slots, store->limit, wall, HalfLife());
  const auto candidates = RecordFeedback(*store, wall, covered, count, !partial && !overflow);
  const size_t take = std::min(candidates, size_t{12});
  std::partial_sort(eligible, eligible + take, eligible + candidates, [this](unsigned i, unsigned j) {
    auto rank = [this](unsigned k) {
      return adaptive::Density(now[k].score, (now[k].s.length + kAdaptiveUnit - 1) / kAdaptiveUnit);
    };
    return rank(i) > rank(j);
  });
  // No periodic walk of active entries. Only reap lost owners and retired
  // bodies. A pressure event is the only reason to compare untouched scores.
  if (store->pending || store->dirty.load()) {
    store->Sweep(nullptr, 0, false, d, true);
    totals.free += d.recycled;
  }
  lock.unlock();
  const bool training=!partial && !cancelled.load() && Command()==1;
  lock.lock();
  if (training) {
    const auto first = totals.sampled;
    if (retry.units && !store->pending) {
      auto& c = feedback[Bucket(retry.sample.pc)];
      if (c.pc == retry.sample.pc && c.host == retry.sample.host &&
          adaptive::Admit(c.Score(wall, HalfLife())) &&
          store->Fits(retry.units * kAdaptiveUnit)) {
        Promote(retry.sample, retry.key, d, c.Score(wall, HalfLife()), &lock, &c.frequency);
        if (totals.sampled != first) { Published(c, wall); ++totals.retried; }
      }
      retry = {};
    }
    for (size_t j = 0; j < take && totals.sampled - first < 4 && d.full < 4; ++j) {
      lock.unlock();
      if (!slice.Check()) return false;
      lock.lock();
      const auto& h = now[eligible[j]];
      auto& c = feedback[Bucket(h.s.pc)];
      if (c.pc != h.s.pc || c.host != h.s.host) continue;
      const auto before = totals.sampled;
      Promote(h.s, h.key, d, h.score, &lock, &c.frequency);
      if (totals.sampled != before) { Published(c, wall); }
    }
    const auto& chosen = feedback[Bucket(demand.sample.pc)];
    const bool returning = demand.units && chosen.pc == demand.sample.pc &&
        chosen.host == demand.sample.host && chosen.boost_until > transition.start;
    demand.Process(*store, wall, retry, returning ? transition : adaptive::Transition{});
    // Global pressure and outstanding readers take precedence. Never cool
    // from an empty, incomplete, cancelled or save-only sample window.
    // Scan resets both range counts on every batch.
    if (count && n && (nranges || validation.nranges) && !store->pending &&
        !retry.units && !d.full && !cancelled.load()) {
      CoolFast(*store, wall, d);
    }
  }
  const auto bytes = store->used * kAdaptiveUnit;
  const auto protected_count = store->protection.count;
  const auto protected_bytes = store->protection.units * kAdaptiveUnit;
  const auto ceiling = store->protection.eighths;
  totals.Print(store, &lock);
  Report("ADAPT_BATCH n=%zu tail=%d low=%zu covered=%zu pick=%zu full=%u pending=%u bytes=%zu "
         "cpu_us=%lld wall_us=%lld indexed=%d overflow=%d "
         "protected=%zu protected_bytes=%zu eighths=%u self=%u group=%u accelerated=%u published=%u transitions=%u\n",
         window, partial, count, covered, take, d.full, d.pending, bytes,
         (long long)((WorkerCPU()-cpu)/1000), (long long)((sample_detail::Nanos()-wall)/1000),
         indexed, overflow, protected_count, protected_bytes, ceiling,
         self_returns, group_returns, accelerated, published, transition.count);
  return true;
}
