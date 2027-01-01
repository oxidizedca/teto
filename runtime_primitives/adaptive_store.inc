// SPDX-License-Identifier: Apache-2.0
// Included by live_store.inc inside hot_profile::online. The controller owns
// eviction, perf and reclamation. Producers only try to stage fresh code.
// No producer waits behind an index walk, a reader or a pool allocation.
static std::mutex store_gate;
static std::atomic<uint64_t> session{0};
static uint64_t serial;
static int64_t HalfLife() { return fast_tick ? adaptive::kHalf / 5 : adaptive::kHalf; }
struct Totals {
  std::atomic<unsigned> direct{}, prior{}, lite{}, heavy{}, aborted{};
  unsigned evict = 0, fallback = 0, free = 0, reuse = 0, sampled = 0, full = 0;
  unsigned retried = 0, pressure = 0, blocked = 0;
  unsigned cool = 0, cool_busy = 0, cool_seen = 0;
  uint64_t cool_scan = 0;
  std::atomic<unsigned> busy{};
  void Print(Store* p, std::unique_lock<std::mutex>* lock=nullptr) const {
    // Arguments have been copied by value when this body begins. Drop the
    // allocation gate before opening or formatting optional diagnostics.
    auto emit=[lock](const char* format,auto... values) {
      if(lock) lock->unlock();
      Report(format,values...);
    };
    const auto usage = p ? p->capacity : adaptive::Capacity{};
    emit("ADAPT direct=%u prior=%u lite=%u heavy=%u sampled=%u evict=%u fallback=%u "
           "free=%u reuse=%u bytes=%zu full=%u busy=%u aborted=%u pressure=%u blocked=%u retry=%u half_ms=%lld "
           "slots=%zu fast=%zu fast_bytes=%zu history=%zu history_bytes=%zu limited=%u "
           "no_slot=%u no_space=%u no_run=%u paused=%d cool=%u cool_scan=%llu cool_busy=%u cool_seen=%u\n",
           direct.load(), prior.load(), lite.load(), heavy.load(), sampled, evict, fallback, free + (p ? p->idle_freed : 0),
           reuse, p ? p->used * kAdaptiveUnit : 0, full, busy.load(), aborted.load(), pressure, blocked, retried,
           (long long)(HalfLife()/1000000), p ? p->bodies : 0, usage.fast.slots,
           usage.fast.units * kAdaptiveUnit, usage.history.slots, usage.history.units * kAdaptiveUnit,
           p ? p->limited : 0, p ? p->no_slot : 0, p ? p->no_space : 0, p ? p->no_run : 0,
           fast_paused.load(std::memory_order_relaxed), cool,
           static_cast<unsigned long long>(cool_scan), cool_busy, cool_seen);
  }
};
static Totals totals;

// Only observed demand displaces residents across admission classes. Keep at
// most one retry across a grace period, keyed by the non-recycled original
// address. No guest pointer is dereferenced without fresh identity checks.
struct Demand {
  size_t units = 0;
  float density = 0;
  Sample sample{};
  Key key{};
  void Note(Store& p, const Sample& s, const Key& k, size_t bytes, float score) {
    const size_t n = (bytes + kAdaptiveUnit - 1) / kAdaptiveUnit;
    const float d = adaptive::Density(score, n);
    if (n && n <= p.limit && d > density) *this = {n, d, s, k};
  }
  void Process(Store& p, int64_t now, Demand& retry, const adaptive::Transition& transition) {
    const auto goal = *this;
    *this = {};
    if (!goal.units || p.pending || p.Fits(goal.units * kAdaptiveUnit)) return;
    auto* cache = TranslationCache::GetInstance();
    if (cache->TrySwapLive(goal.sample, {}) != Swap::kOk) return;
    ++totals.pressure;
    p.protection.Pressure(now, HalfLife());
    // Search contiguous runs only on real pressure. A candidate must beat
    // every displaced body, and the total value of the displaced set.
    // A body never spans two runs. Include free space on either side.
    size_t best = p.limit, stop = 0, count = 0;
    const float budget = goal.density * std::sqrt(float(goal.units)) / adaptive::kMargin;
    float cheapest = budget;
    for (size_t start = 0; start < p.limit;) {
      size_t end = start, next = start + 1;
      float cost = 0;
      size_t victims = 0;
      while (end < p.limit && (end - start < goal.units || !victims)) {
        const auto* b = p.Owner(end);
        if (!b) { end = p.layout.gaps.SkipGap(end); continue; }
        end = b->first + b->units;
        if (!victims) next = end;
        if (b->state.load(std::memory_order_acquire) != State::kActive ||
            b->retired || ++victims > 8) { cost = budget; break; }
        if (b->protection != adaptive::Protection::kNone &&
            b->frequency.Stable(now, HalfLife())) { cost = budget; break; }
        const auto score = transition.Cost(b->heat, now, HalfLife());
        if (!adaptive::Replace(score, adaptive::Density(score, b->units), goal.density)) {
          cost = budget;
          break;
        }
        cost += score;
        if (cost >= cheapest) break;
      }
      if (victims && end - start >= goal.units && cost < cheapest) {
        cheapest = cost;
        best = start;
        stop = end;
        count = victims;
        if (!cheapest) break;
      }
      if (end == p.limit && !victims) break;
      start = next;
    }
    if (!count) { ++totals.blocked; return; }
    for (size_t j = best; j < stop;) {
      auto* b = p.Owner(j);
      if (!b) { j = p.layout.gaps.SkipGap(j); continue; }
      j = b->first + b->units;
      const auto swap = cache->TrySwapLive(b->current, {b->old.host, b->old.length});
      if (swap == Swap::kBusy) continue;
      if (swap == Swap::kOk) { b->reusable=true; ++totals.evict; ++totals.fallback; }
      p.Detach(*b);
      retry = goal;
    }
  }
};
static Demand demand;

// The translation cache serializes publication, including rejected asynchronous
// jobs. A staged body is invisible to cooling, invalidation and recovery until
// the cache publishes its slot. No store_gate acquisition under the cache lock.
static HostCodePiece ResolveStage(HostCodePiece piece, uint32_t span, bool publish) {
  if (!adaptive_mode.load(std::memory_order_relaxed) || !piece.code) return piece;
  auto* p = pool.load(std::memory_order_acquire);
  auto* b = p ? p->Lookup(piece.code) : nullptr;
  if (!b || b->state.load(std::memory_order_acquire) != State::kStaged) return piece;
  if (!publish || b->session != session.load(std::memory_order_acquire)) {
    const HostCodePiece out{b->old.host, b->old.length};
    ++totals.aborted;
    b->state.store(State::kAborted, std::memory_order_release);
    p->dirty.store(true, std::memory_order_release);
    return out;
  }
  b->current.span = b->old.span = span;
  ++totals.direct;
  if (b->source == Admission::kHistory) ++totals.prior;
  if (b->verified) ++verified::installed;
  ++(b->current.kind == Kind::kFinalLite ? totals.lite : totals.heavy);
  b->state.store(State::kActive, std::memory_order_release);
  return piece;
}

static void DiscardInstallation(HostCodePiece piece) {
  jit_retire::Retire(ResolveStage(piece, 0, false).code);
}

static void BeginAdaptive(pid_t tid) {
  std::lock_guard lock(store_gate);
  // One retry on a fresh control transition. A failed allocation never
  // generates a retry loop in the foreground translator.
  cooldown = 0;
  auto* p = Ensure();
  if (!p) return;
  demand = {};
  if (!session.load()) session.store(++serial, std::memory_order_release);
  sampling_tid.store(tid, std::memory_order_release);
}
static void EndAdaptive(bool restore) {
  sampling_tid.store(0, std::memory_order_release);
  std::lock_guard lock(store_gate);
  // Serialize with both final-tier publishers before looking for active
  // slots. Producers only try store_gate and never hold the cache lock here.
  TranslationCache::GetInstance()->CloseHotAdmissions();
  auto* p = pool.load();
  if (p) {
    for(auto& slot:p->slots) if(slot) slot->reusable=false;
    p->ForgetLeftovers();
    if (restore && !cancelled.load()) p->Withdraw();
    Report("POOL revived=%u recompiled=%u spill=%u queued=%zu\n",
           p->revivals,p->recompiles,p->layout.overflow,p->queued);
  }
  totals.Print(p);
}
}  // namespace berberis::hot_profile::online

namespace berberis::hot_profile {
HostCodePiece StageHot(MachineCode* code, uint64_t pc, uint32_t size,
                       HostCodePiece fallback, bool heavy) {
  using namespace online;
  const auto token = session.load(std::memory_order_acquire);
  if (!token || !fallback.code || !size || size > 4096 || cancelled.load() ||
      jit_retire::IsTracked(fallback.code)) return fallback;
  auto* p = pool.load(std::memory_order_acquire);
  if (!p) return fallback;
  const bool checked = verified::Match(pc);
  const bool prior = checked || FilePredicted(pc);
  if (!prior && (!sampling_tid.load(std::memory_order_acquire) ||
                 fast_paused.load(std::memory_order_relaxed))) return fallback;
  if (checked) ++verified::used;
  {
    std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
    if (!gate || !LiveReadableLocked(pc, size)) return fallback;
  }
  std::unique_lock lock(store_gate, std::try_to_lock);
  if (!lock) { ++totals.busy; return fallback; }
  if (session.load() != token || cancelled.load()) return fallback;
  Sample original{pc, fallback.code, fallback.size, size,
                  heavy ? Kind::kHeavyOptimized : Kind::kFinalLite};
  const float score = prior ? adaptive::kPrior : adaptive::kFast;
  auto* slot = p->Reserve(original, *code, prior ? Admission::kHistory : Admission::kFast, true);
  if (!slot) {
    ++totals.full;
    // The fallback can earn admission from subsequent samples. One
    // startup burst alone must not displace an existing installation.
    return fallback;
  }
  auto& b = **slot;
  b.heat = {sample_detail::Nanos(), score};
  b.session = token;
  b.verified = checked;
  if (p->MarkUsed(b)) ++totals.reuse;
  b.state.store(State::kStaged, std::memory_order_release);
  return {b.current.host, b.current.length};
}
}  // namespace berberis::hot_profile
namespace berberis::hot_profile::online {
