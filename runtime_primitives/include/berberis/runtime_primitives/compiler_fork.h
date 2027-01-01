// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_COMPILER_FORK_H_
#define BERBERIS_RUNTIME_PRIMITIVES_COMPILER_FORK_H_

#include <atomic>

#include "berberis/base/scoped_errno.h"

namespace berberis {

// The guest's raw clone syscall bypasses libc atfork handlers. Keep
// this handshake independent of the guest/host-specific translator.
struct CompilerForkHooks {
  void (*prepare)();
  void (*finish)();
};
inline std::atomic<const CompilerForkHooks*> compiler_fork_hooks{nullptr};

class ScopedCompilerPause {
 public:
  ScopedCompilerPause() : hooks_(compiler_fork_hooks.load(std::memory_order_acquire)) {
    ScopedErrno keep_errno;
    if (hooks_) hooks_->prepare();
  }
  ~ScopedCompilerPause() {
    ScopedErrno keep_errno;
    if (hooks_) hooks_->finish();
  }
  ScopedCompilerPause(const ScopedCompilerPause&) = delete;
  ScopedCompilerPause& operator=(const ScopedCompilerPause&) = delete;

 private:
  const CompilerForkHooks* hooks_;
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_COMPILER_FORK_H_
