// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include "berberis/guest_os_primitives/memory_api.h"

namespace berberis::memory_observer {
// Published once during single-threaded runtime initialization, before any
// guest operation or fork. Never replace callbacks while a worker can run.
inline const TetoMemoryObserver* observer = nullptr;
void Initialize();

inline bool Available() { return observer != nullptr; }

class Operation {
 public:
  explicit Operation(TetoMemoryEvent event = {}) : event_(event) {
    if (observer && event.op) {
      int saved = errno;
      cookie_ = observer->before(&event_);
      errno = saved;
    }
  }
  void Finish(bool success, void* result = nullptr) const {
    if (observer && event_.op) {
      int saved = errno;
      observer->after(&event_, cookie_, success, result);
      errno = saved;
    }
  }
 private:
  TetoMemoryEvent event_;
  uint64_t cookie_ = 0;
};

inline void ForkPrepare() {
  if (observer) {
    int saved = errno;
    observer->prepare_fork();
    errno = saved;
  }
}
inline void AfterFork(bool child, bool shared_files = false) {
  if (observer) {
    int saved = errno;
    observer->finish_fork(child, shared_files);
    errno = saved;
  }
}
}  // namespace berberis::memory_observer
