/*
 * Copyright (C) 2015 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "berberis/runtime_primitives/exec_region_anonymous.h"

#include <sys/mman.h>


#include "berberis/base/fd.h"
#include "berberis/base/mmap.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/runtime_primitives/jit_pages.h"

namespace berberis {

namespace {

// region digitalis
// Shared body for Create/TryCreate. When `fatal` is false every failing step
// unwinds cleanly and yields an empty ExecRegion.
ExecRegion CreateImpl(size_t size, bool fatal, const char* name = "exec");
// endregion

}  // namespace

ExecRegion ExecRegionAnonymousFactory::Create(size_t size) {
  return CreateImpl(size, /*fatal=*/true);
}

// region digitalis
ExecRegion ExecRegionAnonymousFactory::TryCreate(size_t size) {
  return CreateImpl(size, /*fatal=*/false);
}
// endregion

// Distinguish our RX region from ordinary 4 MiB mappings in external probes.
ExecRegion ExecRegionAnonymousFactory::TryCreateAdaptive(size_t size) {
  return CreateImpl(size, false, "teto-hot");
}

namespace {

ExecRegion CreateImpl(size_t size, bool fatal, const char* name) {
  size = AlignUpPageSize(size);

  // Optional pools also need to tolerate descriptor exhaustion.
  ScopedErrno preserve;
  int fd = fatal ? CreateMemfdOrDie(name)
                 : static_cast<int>(RawSyscall(__NR_memfd_create, bit_cast<long>(name),
                                               MFD_CLOEXEC));
  if (fd < 0) return {};
  // region digitalis - tag as host-owned so a concurrent guest fd sweep can't
  // close the fd between here and the maps below; see fd.h.
  TagHostOwnedFdUnsafe(fd);
  // endregion
  if (fatal) {
    FtruncateOrDie(fd, static_cast<off64_t>(size));
  } else if (ftruncate64(fd, static_cast<off64_t>(size)) != 0) {
    CloseHostOwnedFdUnsafe(fd);
    return {};
  }

#if defined(__x86_64__)
  constexpr int kBerberisFlags = kMmapBerberis32Bit;
#else
  // TODO(b/363611588): enable for other backends (arm64/riscv64)
  constexpr int kBerberisFlags = 0;
#endif  // defined(__x86_64__)

  // region digitalis
  // Non-fatal path: map with MmapImpl and unwind on failure so the caller can
  // fall back to interpreting the region.
  void* exec = jit_pages::MapExecutable(fd, size);
  if (exec == MAP_FAILED) {
    MmapImplArgs args{.size = size,
                      .prot = PROT_READ | PROT_EXEC,
                      .flags = MAP_SHARED,
                      .fd = fd,
                      .berberis_flags = kBerberisFlags};
    exec = fatal ? MmapImplOrDie(args) : MmapImpl(args);
  }
  if (!fatal) {
    if (exec == MAP_FAILED) {
      CloseHostOwnedFdUnsafe(fd);
      return ExecRegion{};
    }
    void* write = MmapImpl(
        {.size = size, .prot = PROT_READ | PROT_WRITE, .flags = MAP_SHARED, .fd = fd});
    if (write == MAP_FAILED) {
      MunmapOrDie(exec, size);
      CloseHostOwnedFdUnsafe(fd);
      return ExecRegion{};
    }
    CloseHostOwnedFdUnsafe(fd);
    return ExecRegion{static_cast<uint8_t*>(exec), static_cast<uint8_t*>(write), size};
  }
  // endregion

  ExecRegion result{
      static_cast<uint8_t*>(exec),
      static_cast<uint8_t*>(MmapImplOrDie(
          {.size = size, .prot = PROT_READ | PROT_WRITE, .flags = MAP_SHARED, .fd = fd})),
      size};

  // region digitalis - close with the tag so the fdsan slot is left clean.
  // CloseUnsafe(fd);
  CloseHostOwnedFdUnsafe(fd);
  // endregion
  return result;
}

}  // namespace

}  // namespace berberis
