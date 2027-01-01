// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_HOT_PROFILE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_HOT_PROFILE_H_
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "berberis/runtime_primitives/host_code.h"
namespace berberis { class MachineCode; }
namespace berberis::hot_profile {
[[gnu::visibility("hidden")]] inline constinit std::atomic<bool> adaptive_mode{false};
[[gnu::visibility("hidden")]] inline constinit std::atomic<int> sampling_tid{0};
// Advisory only. Producers always recheck capacity under the store gate.
// A verified hint never consults this bit.
[[gnu::visibility("hidden")]] inline constinit std::atomic<bool> fast_paused{false};
[[gnu::visibility("hidden")]] HostCodePiece StageHot(
    MachineCode*, uint64_t pc, uint32_t size, HostCodePiece fallback, bool heavy);
// Fixed before the first guest translation. Only a single profile worker may write.
inline constinit std::atomic<bool> live_mode{false};
void Init();
void Stop();
void AfterForkChild();
// Writers run under the existing guest mapping gate.
void Mapped(void* base, size_t len, int fd, int64_t offset);
void Forget(void* base, size_t len);
void MapSucceeded(void* base, size_t len, int prot, int flags, int fd, int64_t offset);
bool HasWritableExecLocked(void* base, size_t len);
void ProtectSucceeded(void* base, size_t len, int prot);
void RemapSucceeded(void* from, size_t from_len, void* to, size_t to_len, int flags);
void FailedReplacement(void* base, size_t len);
void FailedProtection(void* base, size_t len, int prot);
// Process-private index. Changing a hint only affects placement on promotion.
inline constexpr size_t kSlots = 16384;
inline constinit std::atomic<uint64_t> hints[kSlots]{};
inline constinit std::atomic<bool> loaded{false};
inline constinit std::atomic<bool> tracking{false};
inline size_t Bucket(uint64_t pc) {
  return ((pc >> 2) * 0x9e3779b97f4a7c15ULL) >> 50;
}
namespace verified {
inline constexpr size_t kTagCount = kSlots, kProbes = 4096;
inline constinit std::atomic<uint64_t> tags[kTagCount]{};
inline constinit std::atomic<bool> present{false};
inline constinit std::atomic<unsigned> depth{1};
inline constinit std::atomic<unsigned> used{0}, installed{0};
inline size_t Tag(uint64_t pc, size_t n) {
  // Distinct hash bits for the initial slot and the stride. An odd
  // stride visits every slot, so even the last of 4096 keys fits.
  const uint64_t product=(pc>>2)*0x9e3779b97f4a7c15ULL;
  const uint64_t h=product^(product>>32);
  return ((h>>16)+n*(h|1)) % kTagCount;
}
inline bool Match(uint64_t pc) {
  if (!present.load(std::memory_order_acquire) || !pc) return false;
  const unsigned limit=depth.load(std::memory_order_acquire);
  for (size_t n=0;n<limit;++n) {
    const auto key=tags[Tag(pc,n)].load(std::memory_order_acquire);
    if (!key) break;
    if (key==pc) return true;
  }
  return false;
}
}  // namespace verified
inline bool FilePredicted(uint64_t pc) {
  if (!loaded.load(std::memory_order_relaxed) || !pc) return false;
  auto i = Bucket(pc);
  for (size_t n = 0; n < 32; ++n) {
    auto key = hints[(i + n) % kSlots].load(std::memory_order_relaxed);
    if (key == pc) return true;
    if (!key) break;
  }
  return false;
}
inline bool Predicted(uint64_t pc) {
  return FilePredicted(pc) || verified::Match(pc);
}
}  // namespace berberis::hot_profile
#endif
