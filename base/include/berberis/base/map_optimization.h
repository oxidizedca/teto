// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace berberis {

// Test the actual process ABI and a disposable private mapping once. A
// restricted kernel or sandbox must not turn an optional fast path into a
// startup dependency. The translator itself still requires ordinary mmap.
inline bool MapOptimizationAvailable() {
  static const bool available = [] {
    const char* off = std::getenv("BERBERIS_DISABLE_MAP_OPT");
    if (off && std::strcmp(off, "1") == 0) return false;
    const int saved = errno;
    const size_t size = getpagesize();
    bool ok = false;
    if (size == 4096 || size == 16384) {
      void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                     MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
      if (p != MAP_FAILED) ok = munmap(p, size) == 0;
    }
    errno = saved;
    return ok;
  }();
  return available;
}

}  // namespace berberis
