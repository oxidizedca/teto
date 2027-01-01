// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_JIT_RETIRE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_JIT_RETIRE_H_
#include <atomic>
#include <cstdint>
#include "berberis/runtime_primitives/host_code.h"
namespace berberis {
class MachineCode;
struct ThreadState;
namespace jit_retire {
// Only guest translations go here. A nonzero generation is a lease on every
// region that was still published on entry. Readers never wait for a writer.
inline constinit std::atomic<uint64_t> generation{1};
using ScanReaders = uint64_t (*)(uint64_t, unsigned*);
inline constinit std::atomic<ScanReaders> oldest_reader{nullptr};
inline uint64_t SafeBefore(uint64_t request = 0, unsigned* requested = nullptr) {
  if (auto scan = oldest_reader.load(std::memory_order_acquire)) return scan(request, requested);
  return 0;
}
// Only after a tail transfer to permanent code with no return into the
// displaced translation. Re-enter before reading a callable dispatch slot.
[[gnu::visibility("hidden")]] void Park(ThreadState*);
[[gnu::visibility("hidden")]] void Resume(ThreadState*);
// Serialize installation and collection across address-space duplication.
// After a successful fork the parent and child each release their own lock.
void PrepareFork();
void FinishFork();
void NoteInvalidation(uint64_t pc);
HostCodeAddr InstallIfMutable(MachineCode* code, uint64_t pc);
bool IsTracked(HostCodeAddr addr);
void Retire(HostCodeAddr addr);
uintptr_t LookupFault(uintptr_t addr);
}  // namespace jit_retire
}  // namespace berberis
#endif
