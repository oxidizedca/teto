// SPDX-License-Identifier: Apache-2.0
#include "berberis/guest_os_primitives/memory_observer.h"
#if defined(__BIONIC__) && defined(__x86_64__)
#include <cstring>
#include <dlfcn.h>
#include <sys/stat.h>
#include "berberis/base/fd.h"
#include "berberis/base/map_optimization.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"

extern "C" const TetoMemoryApi* TetoGetMemoryApiV1() {
  using namespace berberis;
  static constexpr TetoMemoryApi api{
      TETO_MEMORY_V1, sizeof(TetoMemoryApi),
      []() -> int { return GuestMapShadow::MappingMutex().try_lock(); },
      [] { GuestMapShadow::MappingMutex().unlock(); },
      TagHostOwnedFdUnsafe, CloseHostOwnedFdUnsafe,
      []() -> int { return MapOptimizationAvailable(); }};
  return &api;
}
#endif

namespace berberis::memory_observer {
void Initialize() {
#if defined(__BIONIC__) && defined(__x86_64__)
  if (observer) return;
  ScopedErrno saved;
  // Standard image path or a read-only extension directory mounted by init.
  for (auto path : {"/system_ext/lib64/libteto_memory.so", "/data/teto-memory/libteto_memory.so"}) {
    struct stat file{};
    if (stat(path, &file) || !S_ISREG(file.st_mode) || file.st_uid || (file.st_mode & 022)) continue;
    if (strncmp(path, "/data/", 6) == 0) {
      struct stat source{};
      if (stat("/system_ext/bin/teto-memory/libteto_memory.so", &source) ||
          source.st_dev != file.st_dev || source.st_ino != file.st_ino) continue;
    }
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) { dlerror(); continue; }
    auto attach = reinterpret_cast<TetoMemoryAttach>(dlsym(handle, "TetoAttachMemoryV1"));
    auto* candidate = attach ? attach(TetoGetMemoryApiV1) : nullptr;
    if (candidate && candidate->version == TETO_MEMORY_V1 &&
        candidate->size >= sizeof(TetoMemoryObserver) && candidate->before && candidate->after &&
        candidate->prepare_fork && candidate->finish_fork) {
      observer = candidate;
      return;  // Keep the library loaded across forks and thread shutdown.
    }
    dlerror();
    dlclose(handle);
  }
#endif
}
}  // namespace berberis::memory_observer
