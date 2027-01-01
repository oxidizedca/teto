// SPDX-License-Identifier: Apache-2.0
// Included by code_pool.cc. The default pool (permanent stubs, normal
// translations) never participates in collection.
#include "berberis/runtime_primitives/jit_retire.h"
#include <sys/mman.h>
#include <optional>

namespace berberis::jit_retire {
namespace {
constexpr size_t kBytes = 256 * 1024;
constexpr size_t kMax = 256;
constexpr size_t kHistory = 16384;
constexpr size_t kCleanup = 2;
// Hints have no correctness role. Only previously invalidated guest pages
// are diverted, leaving ordinary cold-start and promoted code together.
constinit std::atomic<uint64_t> invalidated[kHistory]{};
inline auto& Hint(uint64_t pc) {
  return invalidated[((pc >> 12) ^ (pc >> 26)) % kHistory];
}
struct Part {
  ExecRegion region;
  PoolRecoveryMap recovery;
  size_t used = 0;
  pid_t owner = 0;
  uint64_t retired = 0;
  std::atomic<uint32_t> live{0};
};
// Readers of this index already own an installation or a lease. Each
// tracked host byte belongs to exactly one 4 KiB index range.
uint16_t by_page[1u << 20]{};
constinit std::atomic<bool> started{false};
struct Store {
  std::mutex lock;
  std::optional<Part> parts[kMax];
  Part* current = nullptr;
  unsigned cursor = 0;
  unsigned cooldown = 0;
  // Only called on rollover. A busy thread registry or old reader defers
  // freeing. Never signal another thread or wait for a grace period.
  void Sweep() {
    uint64_t safe = SafeBefore();
    unsigned left = kCleanup;
    for (size_t i = 0; i < kMax; ++i) {
      auto& v = parts[i];
      if (!v || &*v == current || v->live.load() != 0) continue;
      if (!v->retired) {
        v->retired = generation.fetch_add(1);
        continue;
      }
      if (!safe || v->retired >= safe) continue;
      auto* rx = const_cast<uint8_t*>(v->region.begin());
      // Never reuse a host PC: guarded leaves and pending Heavy jobs keep
      // numerical entry identities. Drop only this process's entire alias;
      // punching shared shmem would corrupt a fork child. No RW alias remains.
      void* out = mmap(rx,kBytes,PROT_NONE,
                       MAP_ANONYMOUS | MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE,-1,0);
      if (out == MAP_FAILED) continue;
      auto first = reinterpret_cast<uintptr_t>(rx) >> 12;
      for (size_t j = 0; j < kBytes / 4096; ++j) __atomic_store_n(&by_page[first + j],0,__ATOMIC_RELEASE);
      v.reset();
      if (!--left) break;
    }
  }
  Part* Next(pid_t pid) {
    if (current) {
      current->region.Detach();
      current = nullptr;
    }
    if (cooldown != 0) {
      --cooldown;
      return nullptr;
    }
    Sweep();
    for (size_t j=0; j<kMax; ++j) {
      unsigned i = cursor++ % kMax;
      if (parts[i]) continue;
      auto exec = ExecRegionAnonymousFactory::TryCreate(kBytes);
      if (!exec.begin()) {
        cooldown = 255;
        return nullptr;
      }
      auto& v = parts[i].emplace();
      v.region = std::move(exec);
      v.owner = pid;
      auto first = reinterpret_cast<uintptr_t>(v.region.begin()) >> 12;
      for (size_t n=0;n<kBytes/4096;++n) __atomic_store_n(&by_page[first+n],static_cast<uint16_t>(i+1),__ATOMIC_RELEASE);
      current = &v;
      started.store(true,std::memory_order_release);
      return current;
    }
    // No slot reusable yet. Route the next group through the ordinary
    // pool instead of scanning the thread registry on every single miss.
    cooldown = 255;
    return nullptr;
  }
};
Store* Get() {
  alignas(Store) static unsigned char storage[sizeof(Store)];
  static auto* store = new (storage) Store();
  return store;
}
}  // namespace
// A child must not inherit a recovery map midway through publication or
// the lock of a vanished installer. All callers hold the mapping gate and
// anonymous-pool fork locks. Sweep only tries the thread registry lock.
void PrepareFork() {
  Get()->lock.lock();
}

void FinishFork() {
  Get()->lock.unlock();
}

void NoteInvalidation(uint64_t pc) {
  Hint(pc).store((pc >> 12)+1,std::memory_order_relaxed);
}
HostCodeAddr InstallIfMutable(MachineCode* code, uint64_t pc) {
  if (Hint(pc).load(std::memory_order_relaxed) != (pc >> 12)+1 ||
      !code->install_size() || code->install_size()>kBytes) return kNullHostCodeAddr;
  auto* store=Get();
  std::unique_lock<std::mutex> lock(store->lock,std::try_to_lock);
  if (!lock) return kNullHostCodeAddr;
  auto* v=store->current;
  pid_t pid=getpid();
  if (!v || v->owner!=pid || v->used+code->install_size()>kBytes) {
    v=store->Next(pid);
    if (!v) return kNullHostCodeAddr;
  }
  const uint8_t* out=v->region.begin()+v->used;
  v->used+=(code->install_size()+31u)&~31u;
  // Account before handing the piece to the publisher. Failed publication
  // must release this reservation exactly once, just like replacement.
  v->live.fetch_add(1);
  code->Install(&v->region,out,&v->recovery);
  return AsHostCodeAddr(out);
}
bool IsTracked(HostCodeAddr addr) {
  return __atomic_load_n(&by_page[addr >> 12], __ATOMIC_ACQUIRE) != 0;
}
void Retire(HostCodeAddr addr) {
  if (!started.load(std::memory_order_acquire)) return;
  auto index=__atomic_load_n(&by_page[addr>>12],__ATOMIC_ACQUIRE);
  if (!index) return;
  auto& v=Get()->parts[index-1];
  // Do not access v after dropping the last reservation.
  const uint32_t before = v->live.fetch_sub(1);
  CHECK_GT(before, 0u);
}
uintptr_t LookupFault(uintptr_t addr) {
  if (addr>>32 || !started.load(std::memory_order_acquire)) return 0;
  auto index=__atomic_load_n(&by_page[addr>>12],__ATOMIC_ACQUIRE);
  if (!index) return 0;
  auto* store=Get();
  std::lock_guard<std::mutex> guard(store->lock);
  auto& v=store->parts[index-1];
  return v ? v->recovery.Lookup(addr) : 0;
}
}  // namespace berberis::jit_retire
