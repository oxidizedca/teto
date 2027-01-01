// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_JIT_PAGES_H_
#define BERBERIS_RUNTIME_PRIMITIVES_JIT_PAGES_H_

#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__BIONIC__)
#include <sys/system_properties.h>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace berberis::jit_pages {

constexpr size_t kPage = 2 * 1024 * 1024;
constexpr size_t kPool = 2 * kPage;
constexpr int kCollapse = 25;  // Linux MADV_COLLAPSE, including older NDK headers.

// Read only on pool rollover or in the background worker. No persistent
// string allocations. A disabled property never requests a new collapse.
inline unsigned Mode() {
#if defined(__BIONIC__)
  char value[PROP_VALUE_MAX] = {};
  __system_property_get("debug.berberis.jit_thp", value);
  const char* v = value;
#else
  const char* v = getenv("BERBERIS_JIT_THP");
#endif
  return v && (*v == '1' || *v == '2') && !v[1] ? *v - '0' : 0;
}

// MAP_FIXED is confined to our own reservation. Drop both unused ends,
// including on file mapping failure. Caller retains its original fallback.
inline void* MapExecutable(int fd, size_t size) {
#if defined(__x86_64__)
  if (size == kPool && Mode()) {
    constexpr size_t kReserve = kPool + kPage;
    void* reservation =
        mmap(nullptr, kReserve, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (reservation != MAP_FAILED) {
      uintptr_t lo = reinterpret_cast<uintptr_t>(reservation);
      uintptr_t base = (lo + kPage - 1) & ~(kPage - 1);
      void* rx = mmap(reinterpret_cast<void*>(base), size, PROT_READ | PROT_EXEC,
                      MAP_FIXED | MAP_SHARED, fd, 0);
      if (rx == MAP_FAILED) {
        munmap(reservation, kReserve);
      } else {
        if (base != lo) munmap(reservation, base - lo);
        munmap(reinterpret_cast<void*>(base + size), lo + kReserve - base - size);
      }
      return rx;
    }
  }
#endif
  return MAP_FAILED;
}

// Only detached, process-lifetime executable aliases are eligible. The
// compilation path never starts a thread, waits for space or runs madvise.
class Queue {
 public:
  void Submit(const uint8_t* rx, size_t size, size_t used) {
    if (!rx || size != kPool || used < kPool - 65536 ||
        (reinterpret_cast<uintptr_t>(rx) & (kPage - 1)) || Mode() != 2)
      return;
    if (pthread_mutex_trylock(&mutex_)) return;
    if (!stopping_ && count_ < kCapacity) {
      slots_[(first_ + count_) % kCapacity] = rx;
      ++count_;
      if (started_) {
        pthread_cond_signal(&wake_);
      } else {
        need_start_.store(true, std::memory_order_release);
      }
    }
    pthread_mutex_unlock(&mutex_);
  }

  // Called from a Heavy worker with guest signals already masked. Never
  // perform memory compaction on a compiler thread.
  void MaybeStart() {
    if (!need_start_.load(std::memory_order_relaxed)) return;
    if (!need_start_.exchange(false, std::memory_order_acq_rel)) return;
    pthread_mutex_lock(&mutex_);
    if (count_ && !stopping_ && !started_) {
      started_ = pthread_create(&thread_, nullptr, Entry, this) == 0;
      if (!started_) count_ = 0;
    }
    pthread_mutex_unlock(&mutex_);
  }

  // Heavy submitters are already quiesced by the compiler fork hooks.
  // Keep the lock across fork to exclude any remaining Lite producers.
  void Pause() {
    pthread_mutex_lock(&mutex_);
    stopping_ = true;
    bool join = started_;
    pthread_cond_signal(&wake_);
    pthread_mutex_unlock(&mutex_);
    if (join && pthread_join(thread_, nullptr) != 0) abort();
    pthread_mutex_lock(&mutex_);
    started_ = false;
    count_ = first_ = 0;
    need_start_.store(false, std::memory_order_release);
  }
  void Resume(bool shutdown) {
    stopping_ = shutdown;
    pthread_mutex_unlock(&mutex_);
  }

 private:
  static constexpr unsigned kCapacity = 8;
  static void* Entry(void* context) {
    pthread_setname_np(pthread_self(), "TetoJitPages");
    [[maybe_unused]] int priority = nice(5);
    static_cast<Queue*>(context)->Run();
    return nullptr;
  }

  void Run() {
    pthread_mutex_lock(&mutex_);
    while (!stopping_) {
      if (!count_) {
        pthread_cond_wait(&wake_, &mutex_);
        continue;
      }
      const uint8_t* rx = slots_[first_];
      first_ = (first_ + 1) % kCapacity;
      --count_;
      pthread_mutex_unlock(&mutex_);
      for (size_t offset = 0; offset < kPool && Mode() == 2; offset += kPage) {
        int result = madvise(const_cast<uint8_t*>(rx) + offset, kPage, kCollapse);
        if (result) break;  // Keep ordinary pages. No synchronous retry.
      }
      pthread_mutex_lock(&mutex_);
    }
    pthread_mutex_unlock(&mutex_);
  }

  std::atomic<bool> need_start_{false};
  pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t wake_ = PTHREAD_COND_INITIALIZER;
  pthread_t thread_{};
  const uint8_t* slots_[kCapacity]{};
  unsigned first_ = 0;
  unsigned count_ = 0;
  bool started_ = false;
  bool stopping_ = false;
};

__attribute__((visibility("hidden"))) inline constinit Queue queue;

}  // namespace berberis::jit_pages
#endif
