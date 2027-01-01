// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace berberis::arm64_fp {

#if defined(__x86_64__)
// bionic libm can read rounding through x87 and restore it to both units.
// ARM swaps the encodings of upward and downward rounding relative to x86.
struct Control {
  uint32_t mxcsr;
  uint16_t cw;

  static Control Read() {
    Control c;
    asm volatile("stmxcsr %0; fnstcw %1" : "=m"(c.mxcsr), "=m"(c.cw) : : "memory");
    return c;
  }

  void WriteChangesFrom(Control before) const {
    if (cw != before.cw) asm volatile("fldcw %0" : : "m"(cw) : "memory");
    if (mxcsr != before.mxcsr) asm volatile("ldmxcsr %0" : : "m"(mxcsr) : "memory");
  }

  void Enter(uint32_t fpcr, bool fresh = false) const {
    constexpr uint32_t rc[] = {0, 2, 1, 3};
    const auto rounding = rc[(fpcr >> 22) & 3];
    constexpr uint32_t flush = (1u << 15) | (1u << 6);
    Control next = *this;
    next.cw = (cw & ~(3u << 10)) | (rounding << 10);
    next.mxcsr &= ~((3u << 13) | flush | (fresh ? 63u : 0u));
    next.mxcsr |= (rounding << 13) | (63u << 7);
    if (fpcr & (1u << 24)) next.mxcsr |= flush;
    next.WriteChangesFrom(*this);
  }

  void Leave(uint32_t& fpsr) const {
    const Control current = Read();
    // Keep guest sticky exceptions in FPSR, not in the caller's MXCSR.
    const auto e = current.mxcsr;
    fpsr |= (e & 1u) | ((e & 2u) << 6) | ((e & 60u) >> 1);
    WriteChangesFrom(current);
  }
};
#endif

}  // namespace berberis::arm64_fp
