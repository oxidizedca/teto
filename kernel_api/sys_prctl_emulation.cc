/*
 * Copyright (C) 2018 The Android Open Source Project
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

#include "berberis/kernel_api/sys_prctl_emulation.h"

#include <linux/filter.h>
#include <linux/prctl.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <mutex>

#include "art_heap_name.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/guest_os_primitives/memory_observer.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"

#include "berberis/base/bit_util.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_os_primitives/syscall_numbers.h"

namespace berberis {

int PrctlForGuest(int option,
                  unsigned long arg2,
                  unsigned long arg3,
                  unsigned long arg4,
                  unsigned long arg5) {
  if (option == PR_SET_VMA && arg2 == PR_SET_VMA_ANON_NAME) {
    // Even clearing a single page's name splits ART's userfaultfd-managed
    // main heap and can break the next whole-heap mremap. Never inspect or
    // rewrite the guest name pointer. Keep the check and operation together.
    std::lock_guard<std::mutex> lock(GuestMapShadow::MappingMutex());
    int error;
    {
      ScopedErrno save;
      error = art_heap::CheckNameChange(arg3, arg4);
    }
    if (error) {
      errno = error;
      return -1;
    }
    memory_observer::Operation event({.op = TETO_MEMORY_NAME,
                                      .addr = reinterpret_cast<void*>(arg3), .length = arg4});
    int rc = prctl(option, arg2, arg3, arg4, arg5);
    event.Finish(rc == 0);
    return rc;
  }
  if (option == PR_SET_SECCOMP && arg2 == SECCOMP_MODE_FILTER) {
    auto prog = bit_cast<struct sock_fprog*>(arg3);
    for (int i = 0; i < prog->len; i++) {
      struct sock_filter& filter = prog->filter[i];
      if (BPF_CLASS(filter.code) != BPF_JMP) {
        continue;
      }
      // TODO(b/110423578): Even if we block host syscall this may not block
      // emulated guest syscall.
      int guest_nr = filter.k;
      int host_nr = ToHostSyscallNumber(guest_nr);
      if (host_nr == int{-1}) {
        TRACE_AND_ALOGE("Unsupported guest syscall number in PR_SET_SECCOMP: %d", guest_nr);
        TRACE_AND_ALOGE("Running prctl with invalid (-1) host syscall number...");
      }
      filter.k = host_nr;
    }
  }

  return prctl(option, arg2, arg3, arg4, arg5);
}

}  // namespace berberis
