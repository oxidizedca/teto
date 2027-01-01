// SPDX-License-Identifier: Apache-2.0
// The controller owns eviction and reclamation. Adaptive installers use
// a try-only reservation and commit the selected address under the cache lock.
#include "adaptive_cooling.h"
#include "adaptive_scene.h"
#include "adaptive_layout.h"
#include <bitset>
#include <span>
#include <optional>
#include <sys/uio.h>
namespace berberis {
bool RecompileSnapshot(GuestAddr, const uint32_t*, uint32_t, bool, MachineCode*);
}
namespace berberis::hot_profile::online {
using Sample = TranslationCache::SampleEntry;
using Kind = GuestCodeEntry::Kind;
using Swap = TranslationCache::Swap;
constexpr size_t kBytes = 1u << 20;
constexpr size_t kUnit = 256;
constexpr size_t kAdaptiveUnit = adaptive::Layout::kUnitBytes;
constexpr size_t kUnits = 8 * kBytes / kAdaptiveUnit;
static_assert(kUnits == adaptive::Layout::kGroup * adaptive::Layout::kGroups);
using Admission = adaptive::Source;
struct Delta {
  unsigned local = 0, mutable_pub = 0, lite = 0, heavy = 0, rejected = 0, full = 0, deferred = 0;
  uint64_t safe = 0, oldest = 0;
  unsigned requested = 0;
  unsigned demoted = 0, stale = 0, recycled = 0, reused = 0, active = 0, pending = 0;
};
enum class State { kStaged, kActive, kAborted };
struct Body {
  // Both the map and the code are immutable between publication and grace.
  BodyRecoveryMap faults;
  // While current is installed, old holds the original installation's
  // reference. Restoring old transfers it back without changing the count.
  Sample old, current;
  size_t first, units;
  uint64_t retired = 0;
  unsigned absent = 0;
  uint16_t slot_index=0;
  bool reusable=false;
  std::atomic<bool> lost{false};
  adaptive::Heat heat;
  adaptive::Frequency frequency;
  uint16_t protection = adaptive::Protection::kNone;
  std::atomic<State> state{State::kActive};
  uint64_t session = 0;
  Admission source = Admission::kSample;
  bool verified = false;
  bool observed = false;  // controller only, reset by slot.emplace()
};
struct Store {
  ExecRegion region;
  const size_t unit_size = adaptive_mode.load() ? kAdaptiveUnit : kUnit;
  // Only the controller detaches and releases slots. Invalidation can
  // signal a lost owner even after the last training window.
  std::atomic<bool> dirty{false};
  bool pending = false;
  uint64_t blocked = 0;
  unsigned idle_ticks = 0, backoff = 0;
  // The controller alone appends and drains retired slots. Their epochs
  // increase monotonically, so a blocked head protects everything behind it.
  uint16_t retired_slots[adaptive::kSlotCount];
  size_t head=0, queued=0;
  adaptive::Layout layout;
  adaptive::Protection protection;
  void Detach(Body& b) {
    protection.Drop(b, slots);
    if(unit_size==kAdaptiveUnit) {
      retired_slots[(head+queued)%slots.size()]=b.slot_index;
      ++queued;
    }
    b.retired = jit_retire::generation.fetch_add(1);
    pending = true;
  }
  size_t limit = kUnits, used = 0, bodies = 0;
  size_t cursor = 0;
  size_t FindRun(size_t units, bool direct, Admission source, bool heavy = false) const {
    if (unit_size == kAdaptiveUnit) return layout.Find(units, source, heavy);
    const size_t attempts = direct ? std::min(limit, size_t{128}) : limit;
    size_t i = direct ? cursor : 0;
    size_t run = 0;
    for (size_t tries = 0; tries < attempts; ++tries) {
      if (i == limit) {
        if (!direct) break;
        i = run = 0;
      }
      if (auto* occupied = Owner(i)) {
        i = occupied->first + occupied->units;
        run = 0;
      } else {
        ++i;
        if (++run == units) return i - units;
      }
    }
    return limit;
  }
  bool Fits(uint32_t bytes, Admission source = Admission::kSample) const {
    const size_t units = (size_t(bytes) + unit_size - 1) / unit_size;
    return units && bodies < slots.size() && units <= limit - used &&
           capacity.Allows(source, units, limit) && FindRun(units, false, source) != limit;
  }
  // Accounting only. The controller or a publisher holds store_gate.
  // Record an entire extent per word, including both unaligned ends.
  uint64_t ever[kUnits / 64]{};
  bool MarkUsed(const Body& body) {
    const size_t begin = body.first, last = begin + body.units - 1;
    const auto lo = ~uint64_t{} << (begin % 64);
    const auto hi = ~uint64_t{} >> (63 - last % 64);
    auto* first = &ever[begin / 64];
    auto* end = &ever[last / 64];
    const bool reused = (*first >> (begin % 64)) & 1;
    if (first == end) {
      *first |= lo & hi;
    } else {
      *first |= lo;
      std::fill(first + 1, end, ~uint64_t{});
      *end |= hi;
    }
    return reused;
  }
  // Readers already hold a lease or the cache lock. Publish the 1-based
  // slot number only after initializing the body, and clear it before slot
  // reuse. Zero denotes a free unit. Signal recovery must stay lock-free.
  static_assert(adaptive::kSlotCount <= UINT16_MAX);
  static_assert(__atomic_always_lock_free(sizeof(uint16_t), nullptr));
  uint16_t owner[kUnits]{};
  std::optional<Body> storage[adaptive::kSlotCount];
  std::span<std::optional<Body>> slots{storage, adaptive_mode.load() ? adaptive::kSlotCount : 1024u};
  adaptive::FreeSlots free_slots;
  adaptive::Capacity capacity;
  unsigned limited = 0, no_slot = 0, no_space = 0, no_run = 0;
  void UpdateFast() const {
    if (unit_size != kAdaptiveUnit) return;
    const bool pause = bodies == slots.size() || used == limit ||
                       !capacity.Allows(Admission::kFast, 1, limit);
    if (pause != fast_paused.load(std::memory_order_relaxed))
      fast_paused.store(pause, std::memory_order_relaxed);
  }
  unsigned idle_freed = 0;

  bool Contains(uintptr_t host) const {
    return host - reinterpret_cast<uintptr_t>(region.begin()) < limit * unit_size;
  }

  // Readers hold an execution lease or the translation cache lock. The
  // interrupted thread holds its ExecuteGuest lease until recovery returns.
  Body* Owner(size_t unit) const {
    const auto id = __atomic_load_n(owner + unit, __ATOMIC_ACQUIRE);
    return id ? &*slots[id - 1] : nullptr;
  }
  Body* Lookup(uintptr_t host) const {
    if (!Contains(host)) return nullptr;
    const size_t unit = (host - reinterpret_cast<uintptr_t>(region.begin())) / unit_size;
    return Owner(unit);
  }

  // A released extent is free immediately. No code copies, owning pointers
  // or guest bytes are retained here. Any write in its group invalidates it.
  struct Leftover {
    Sample old, current;
    uint64_t stamp=0;
    BodyRecoveryMap::InlineSites sites;
  };
  Leftover leftovers[512]{};
  unsigned revivals=0, recompiles=0;
  void ForgetLeftovers() {
    for(auto& e: leftovers) e.stamp=0;
  }
  Leftover& Recent(GuestAddr pc) { return leftovers[Bucket(pc)%std::size(leftovers)]; }
  void Remember(Body& b) {
    const size_t g=b.first/adaptive::Layout::kGroup;
    if(!b.reusable || b.lost.load() || (b.first+b.units-1)/adaptive::Layout::kGroup!=g) return;
    auto& e=Recent(b.old.pc);
    if(!b.faults.SaveInline(e.sites)) return;
    e.old=b.old;
    e.current=b.current;
    e.stamp=layout.group[g].stamp;
  }
  Leftover* CheckRecent(const Sample& s) {
    auto& e=Recent(s.pc);
    if(!e.stamp || e.old.pc!=s.pc || e.old.host!=s.host || e.old.span!=s.span ||
       e.old.kind!=s.kind || e.old.length!=s.length) return nullptr;
    const auto first=(e.current.host-AsHostCodeAddr(region.begin()))/unit_size;
    if(e.stamp!=layout.group[first/adaptive::Layout::kGroup].stamp) {
      e.stamp=0;
      return nullptr;
    }
    return &e;
  }
  void Release(std::optional<Body>& slot) {
    protection.Drop(*slot, slots);
    cursor = slot->first;
    --bodies;
    used -= slot->units;
    for (size_t j = slot->first; j < slot->first + slot->units; ++j)
      __atomic_store_n(owner + j, uint16_t{0}, __ATOMIC_RELEASE);
    if(unit_size==kAdaptiveUnit) layout.Mark(slot->first,slot->units,slot->source,false);
    capacity.Release(slot->source, slot->units);
    free_slots.Push(&slot - slots.data());
    slot.reset();  // also recycle the recovery map nodes
    UpdateFast();
  }

  // An explicit cancellation also attempts to restore the original code.
  // Never tear down the mapping or wait for a busy cache or a reader.
  void Withdraw() {
    unsigned restored = 0, busy = 0;
    for (unsigned pass = 0; pass < 3; ++pass) {
      busy = 0;
      for (auto& slot : slots) {
        if (!slot || slot->retired || cancelled.load() ||
            slot->state.load(std::memory_order_acquire) != State::kActive) continue;
        auto& b = *slot;
        auto result = TranslationCache::GetInstance()->TrySwapLive(
            b.current, {b.old.host, b.old.length});
        if (result == Swap::kBusy) { ++busy; continue; }
        if (result == Swap::kOk) ++restored;
        Detach(b);
      }
      if (!busy || !sample_detail::SleepUntil(sample_detail::Nanos() + 200000)) break;
    }
    Report("WITHDRAW restored=%u busy=%u\n", restored, busy);
  }

  void Sweep(const uint32_t* ips, size_t n, bool evict, Delta& d, bool idle = false) {
    auto* cache = TranslationCache::GetInstance();
    // IPs have been drained and resolved. A slot retired here is ineligible
    // for reuse until a later sweep takes a fresh reader snapshot.
    const bool inspect = dirty.exchange(false, std::memory_order_acq_rel);
    // Only request a dispatcher exit if a previous scan observed a
    // blocker. Never consider that request itself a grace period.
    d.safe = pending ? jit_retire::SafeBefore(blocked, &d.requested) : 0;
    pending = false;
    blocked = 0;
    if(unit_size==kAdaptiveUnit) {
      while(queued) {
        auto& front=slots[retired_slots[head]];
        if(front->retired>=d.safe) {
          d.oldest=front->retired;
          if(d.safe) blocked=slots[retired_slots[(head+queued-1)%slots.size()]]->retired;
          break;
        }
        head=(head+1)%slots.size();
        --queued;
        Remember(*front);
        Release(front);
        ++d.recycled;
      }
      pending=queued!=0;
      d.pending+=queued;
      if(!inspect) {
        d.active=bodies-queued;
        return;
      }
    }
    for (auto& slot : slots) {
      if (!slot) continue;
      auto& b = *slot;
      const auto state = b.state.load(std::memory_order_acquire);
      if (state == State::kStaged) continue;
      if (state == State::kAborted) { Release(slot); ++d.recycled; continue; }
      if (b.retired) {
        if(unit_size==kAdaptiveUnit) continue;
        if (b.retired < d.safe) {
          Release(slot);
          ++d.recycled;
        } else {
          if (!d.oldest || b.retired < d.oldest) d.oldest = b.retired;
          if (d.safe && blocked < b.retired) blocked = b.retired;
          ++d.pending;
          pending = true;
        }
        continue;
      }
      const auto& cur = b.current;
      if (idle && (!inspect || (adaptive_mode.load() && !b.lost.load(std::memory_order_acquire)))) { ++d.active; continue; }
      if (!idle) {
        auto it = std::lower_bound(ips, ips + n, cur.host);
        const bool hit = it != ips + n && *it - cur.host < cur.length;
        if (hit) b.absent = 0;
        else if (b.absent < 2) ++b.absent;
      }
      const bool drop = !idle && evict && b.absent >= 2;
      // Never resurrect a lost entry. A try-lock miss is not invalidation.
      const auto result = cache->TrySwapLive(cur, drop ? HostCodePiece{b.old.host, b.old.length}
                                                     : HostCodePiece{});
      if (result == Swap::kBusy && inspect) dirty.store(true, std::memory_order_release);
      if (result == Swap::kBusy || (result == Swap::kOk && !drop)) {
        ++d.active;
        continue;
      }
      if (result == Swap::kGone) ++d.stale;
      else ++d.demoted;
      Detach(b);
      ++d.pending;
    }
  }

  // No perf window is open here. Never age an entry on an empty sample
  // set. A new invalidation bypasses the bounded backoff for old readers.
  void Idle() {
    if (!dirty.load(std::memory_order_acquire)) {
      if (!pending) return;
      if (idle_ticks) { --idle_ticks; return; }
    }
    Delta d;
    Sweep(nullptr, 0, false, d, true);
    idle_freed += d.recycled;
    if (d.stale || d.recycled || !pending) backoff = 0;
    else if (backoff < 4) ++backoff;
    idle_ticks = (1u << backoff) - 1;
    if (d.stale || d.recycled || (pending && backoff < 4))
      Report("REAP free=%u pending=%u active=%u stale=%u bytes=%zu safe=%llu oldest=%llu requested=%u\n",
             d.recycled, d.pending, d.active, d.stale, used * unit_size,
             (unsigned long long)d.safe, (unsigned long long)d.oldest, d.requested);
  }

  std::optional<Body>* Reserve(const Sample& s, MachineCode& code,
                               Admission source = Admission::kSample, bool direct = false) {
    return Place(s,&code,nullptr,source,direct);
  }
  std::optional<Body>* Place(const Sample& s, MachineCode* code, Leftover* recent,
                             Admission source, bool direct) {
    const size_t bytes=recent ? recent->current.length : code->install_size();
    const size_t units = (bytes + unit_size - 1) / unit_size;
    if (!capacity.Allows(source, units, limit)) { ++limited; return nullptr; }
    if (bodies >= slots.size()) { ++no_slot; return nullptr; }
    if (!units || units > limit - used) { ++no_space; return nullptr; }
    const bool heavy = s.kind == Kind::kHeavyOptimized;
    const size_t first = recent ? (recent->current.host-AsHostCodeAddr(region.begin()))/unit_size
                                : FindRun(units, direct, source, heavy);
    if(recent) {
      if(first>=limit || units>limit-first) return nullptr;
      for(size_t j=first;j<first+units;++j) if(owner[j]) return nullptr;
    }
    if (first == limit) { ++no_run; return nullptr; }
    auto& slot = slots[free_slots.Pop()];
    Body& b = slot.emplace();
    b.first = first;
    b.units = units;
    b.source = source;
    b.old = b.current = s;
    const auto* rx = region.begin() + unit_size * first;
    b.current.host = AsHostCodeAddr(rx);
    b.current.length = bytes;
    if(recent) {
      const auto& sites=recent->sites;
      for(size_t j=0;j<sites.size;++j) b.faults[sites.pc[j]]=sites.target[j];
      recent->stamp=0;
    } else {
      code->Install(&region, rx, &b.faults);
    }
    b.slot_index = &slot - slots.data();
    const auto id = static_cast<uint16_t>(b.slot_index + 1);
    for (size_t j = first; j < first + units; ++j)
      __atomic_store_n(owner + j, id, __ATOMIC_RELEASE);
    if (direct) cursor = first + units;
    if(unit_size==kAdaptiveUnit) layout.Mark(first, units, source, true, !recent, heavy);
    ++bodies;
    used += units;
    capacity.Claim(source, units);
    UpdateFast();
    return &slot;
  }
};

static constinit std::atomic<Store*> pool{nullptr};
static constinit std::atomic<unsigned> recoveries{0};

// Called with the cache mutex held. Only a matching reserved live body
// can take over the installation reference of a collectible translation.
static bool TakesReference(const Sample& from, HostCodePiece to) {
  auto* p = pool.load(std::memory_order_acquire);
  auto* b = p ? p->Lookup(to.code) : nullptr;
  return b && b->current.host == to.code && b->current.length == to.size &&
         b->old.pc == from.pc && b->old.host == from.host;
}

// Both invalidation and permanent migration release the displaced reference,
// even with sampling paused or after fork. A stale sweep must never release
// it again. The cache mutex prevents concurrent detachment of this body.
static void RetireInstalled(HostCodeAddr current) {
  auto* p = pool.load(std::memory_order_acquire);
  auto* b = p ? p->Lookup(current) : nullptr;
  jit_retire::Retire(b ? b->old.host : current);
  if (b) {
    b->lost.store(true, std::memory_order_release);
    p->dirty.store(true, std::memory_order_release);
  }
}

static unsigned cooldown = 0;
static Store* Ensure() {
  if (cooldown) return nullptr;
  if (auto* p = pool.load()) return p;
  size_t cap = adaptive_mode.load() ? 8 * kBytes : kBytes;
  if (const char* v = standalone ? getenv("BERBERIS_LIVE_KIB") : nullptr) {
    const unsigned kib = strtoul(v, nullptr, 10);
    if (kib >= 4 && kib <= cap / 1024 && !(kib % 4)) cap = kib * 1024u;
  }
  auto region = adaptive_mode.load() ? ExecRegionAnonymousFactory::TryCreateAdaptive(cap)
                                     : ExecRegionAnonymousFactory::TryCreate(cap);
  if (!region.begin()) {
    cooldown = 8;
    return nullptr;
  }
  alignas(Store) static unsigned char storage[sizeof(Store)];
  auto* p = new (storage) Store;
  p->region = std::move(region);
  p->limit = cap / p->unit_size;
  if (p->unit_size == kAdaptiveUnit) p->layout.Init(p->limit);
  pool.store(p, std::memory_order_release);
  return p;
}

#include "adaptive_store.inc"

static bool ValidLocked(const Sample& s, const Key& k) {
  if (!LiveReadableLocked(s.pc, s.span)) return false;
  if (!k.file.inode) return true;
  for (size_t i = 0; i < area_count; ++i) {
    const auto& a = areas[i];
    if (a.file == k.file && IsFileHit(a, s.pc, s.span) &&
        a.offset + (s.pc - a.begin) == k.offset) return true;
  }
  return false;
}

// No references into the allocator or mapping table cross this interval.
// Producers may fill the last space. Place and TrySwapLive recheck on return.
struct OutsideStore {
  std::unique_lock<std::mutex>* lock;
  explicit OutsideStore(std::unique_lock<std::mutex>* l) : lock(l) { if(lock) lock->unlock(); }
  ~OutsideStore() { if(lock) lock->lock(); }
};
static void Promote(const Sample& s, const Key& k, Delta& d, float heat = 0,
                    std::unique_lock<std::mutex>* lock = nullptr,
                    const adaptive::Frequency* frequency = nullptr) {
  if (!s.span || (s.pc | s.span) & 3 || s.span > 4096 || s.pc > UINTPTR_MAX - s.span ||
      (k.file.inode && (k.offset >= k.file.size || s.span > k.file.size - k.offset))) {
    ++d.rejected;
    return;
  }
  auto* cache = TranslationCache::GetInstance();
  {
    std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
    if (!gate || !ValidLocked(s, k) || cache->TrySwapLive(s, {}) != Swap::kOk) {
      ++d.deferred;
      return;
    }
  }
  Store* p = Ensure();
  auto* recent=heat && p ? p->CheckRecent(s) : nullptr;
  if (!p || (!recent && !p->Fits(s.length))) {
    if (heat && p) demand.Note(*p, s, k, s.length, heat);
    ++d.full;
    return;
  }
  const bool heavy = s.kind == Kind::kHeavyOptimized;
  std::optional<MachineCode> compiled;
  if(!recent) {
    ++p->recompiles;
    OutsideStore outside(lock);
    auto& code=compiled.emplace();
    // A concurrent revoke can race the copy. An incomplete read, loss of
    // mapping identity or changed slot cancels it. No locks over copy/codegen.
    uint32_t words[1024];
    iovec dst{words, s.span}, src{ToHostAddr<void>(s.pc), s.span};
    if (syscall(__NR_process_vm_readv, GetpidSyscall(), &dst, 1UL, &src, 1UL, 0UL) != s.span) {
      ++d.rejected;
      return;
    }
    // A replacement mapping at the same PC could have satisfied readv. Do
    // not even decode its words unless the original installation still matches.
    {
      std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
      if (!gate || cancelled.load() || !ValidLocked(s, k) ||
          cache->TrySwapLive(s, {}) != Swap::kOk) {
        ++d.deferred;
        return;
      }
    }
    if (!RecompileSnapshot(s.pc, words, s.span, heavy, &code)) {
      ++d.rejected;
      return;
    }
    if(lock && Command()!=1) return;
  } else if(lock) {
    OutsideStore outside(lock);
    if(Command()!=1) return;
  }
  if (cancelled.load()) return;
  auto* reservation = p->Place(s, recent?nullptr:&*compiled, recent, Admission::kSample, false);
  if (!reservation) {
    if (heat) demand.Note(*p, s, k, recent?recent->current.length:compiled->install_size(), heat);
    ++d.full;
    return;
  }
  auto& b = **reservation;
  const auto& cur = b.current;
  const bool tracked = jit_retire::IsTracked(s.host);
  bool installed = false;
  {
    std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
    installed = gate && !cancelled.load() && ValidLocked(s, k) &&
                cache->TrySwapLive(s, {cur.host, cur.length}) == Swap::kOk;
  }
  if (!installed) {
    p->Release(*reservation); // never visible to a dispatcher
    ++d.deferred;
    return;
  }
  if (heat) {
    b.heat = {sample_detail::Nanos(), heat};
    if (frequency) {
      b.frequency = *frequency;
      if (b.frequency.Stable(b.heat.stamp, HalfLife())) p->protection.Grant(b, p->limit);
    }
    if(recent) ++p->revivals;
    ++totals.sampled;
  }
  if (p->MarkUsed(b)) {
    if (heat) ++totals.reuse;
    ++d.reused;
  }
  ++d.active;
  if (!k.file.inode) ++d.local;
  if (tracked) ++d.mutable_pub;
  ++(heavy ? d.heavy : d.lite);
}
}  // namespace berberis::hot_profile::online

namespace berberis {
uintptr_t LookupLiveRecovery(uintptr_t addr) {
  using namespace hot_profile::online;
  auto* p = pool.load(std::memory_order_acquire);
  auto* b = p ? p->Lookup(addr) : nullptr;
  if (!b) return 0;
  const auto pc = b->faults.Lookup(addr);
  if (pc && hot_profile::diagnostic) recoveries.fetch_add(1, std::memory_order_relaxed);
  return pc;
}
}  // namespace berberis
