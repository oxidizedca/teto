/*
 * Copyright (C) 2023 The Android Open Source Project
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

#ifndef BERBERIS_GUEST_OS_PRIMITIVES_GUEST_THREAD_MAP_H_
#define BERBERIS_GUEST_OS_PRIMITIVES_GUEST_THREAD_MAP_H_

#include <sys/types.h>  // pid_t
#include <mutex>

#include "berberis/base/forever_map.h"
#include "berberis/guest_os_primitives/guest_thread.h"

namespace berberis {

class GuestThreadMap {
 public:
  static GuestThreadMap* GetInstance();

  void ResetThreadTable(pid_t tid, GuestThread* thread);
  void InsertThread(pid_t tid, GuestThread* thread);
  GuestThread* RemoveThread(pid_t tid);
  GuestThread* FindThread(pid_t tid);

  // Raw guest clone rebuilds this map immediately in the child.
  void LockForClone() { mutex_.lock(); }
  void UnlockAfterClone() { mutex_.unlock(); }

  uint64_t OldestReader(uint64_t request, unsigned* requested) {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock) return 0;
    uint64_t result = UINT64_MAX;
    for (const auto& item : map_) {
      const uint64_t epoch = JitEpoch(item.second).load();
      if (!epoch) continue;
      if (epoch < result) result = epoch;
      // A long chain of direct jumps may never otherwise leave generated
      // code. As in FlushGuestCodeCache, request a normal dispatch exit.
      // Preserve disabled and pending states, never advance another reader.
      // Even on success the original epoch still limits THIS scan.
      if (epoch <= request && requested) {
        uint8_t enabled = kPendingSignalsEnabled;
        if (GetPendingSignalsStatusAtomic(*item.second->state())
                .compare_exchange_strong(enabled, kPendingSignalsPresent,
                                         std::memory_order_acq_rel)) ++*requested;
      }
    }
    return result;
  }

  // TODO(b/280551726): Replace template with function that accepts a function arg.
  template <typename F>
  void ForEachThread(const F& f) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& v : map_) {
      f(v.first, v.second);
    }
  }

 private:
  GuestThreadMap() = default;
  GuestThreadMap(const GuestThreadMap&) = delete;
  GuestThreadMap& operator=(const GuestThreadMap&) = delete;

  friend GuestThreadMap* NewForever<GuestThreadMap>();

  ForeverMap<pid_t, GuestThread*> map_;
  std::mutex mutex_;
};

}  // namespace berberis

#endif  // BERBERIS_GUEST_OS_PRIMITIVES_GUEST_THREAD_MAP_H_
