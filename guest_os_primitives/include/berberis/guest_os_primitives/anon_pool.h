// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>

#include "berberis/base/map_optimization.h"
#include "berberis/base/scoped_fd.h"

namespace berberis::anon_pool {

bool Enabled();
void Warm();
void Open(void* addr, size_t len);
void DirectMapped(void* result, void* hint, size_t length, int prot, int flags, int fd, off64_t offset);
void Invalidate(void* addr, size_t len);
void ForkPrepare();
void ForkParent();
void ForkChild(bool shared_files = false);

// All reservation state and callbacks are serialized by MappingMutex. This
// table describes untouched guest address space, never the lifetime of a
// kernel VMA. Anonymous VMAs can merge and split without changing ownership.
namespace reservations {

constexpr size_t kPage = 4096;
constexpr size_t kChunk = 16u << 20;
constexpr size_t kMaxRanges = 64;
constexpr size_t kSlice = 2u << 20;
constexpr size_t kLarge = (12u << 20) + kPage;
constexpr size_t kMaxSlices = 128;

struct Range {
  uintptr_t begin;
  uintptr_t end;
};

// Keep the original allocator grid independent of precise, page-granular
// splits. Exhausting one table must not consume slots from the other.
template <size_t grid>
struct Fresh {
  Range ranges[kMaxRanges];
  size_t count;

  void Add(Range r) {
    constexpr size_t minimum = grid ? grid : kSlice;
    if (r.end > r.begin && r.end - r.begin >= minimum && count < kMaxRanges) {
      ranges[count++] = r;
    }
  }

  bool Contains(Range span) const {
    for (size_t i = 0; i < count; ++i) {
      const Range r = ranges[i];
      if (span.begin >= r.begin && span.end <= r.end) {
        if constexpr (grid) return (span.begin - r.begin) % grid == 0;
        return true;
      }
    }
    return false;
  }

  void Cut(Range change, bool trim) {
    for (size_t i = count; i != 0;) {
      const Range r = ranges[--i];
      if (change.begin >= r.end || change.end <= r.begin) continue;
      ranges[i] = ranges[--count];
      if (change.begin > r.begin) Add({r.begin, change.begin});
      if (change.end >= r.end) continue;
      uintptr_t next = change.end;
      if constexpr (grid) {
        // A successful front munmap establishes the allocator's alignment.
        // Otherwise consume the entire intersecting chunk on the old grid.
        if (!trim || change.begin > r.begin) {
          const auto offset = (next - r.begin) % grid;
          if (offset) {
            if (r.end - next < grid - offset) continue;
            next += grid - offset;
          }
        }
      }
      Add({next, r.end});
    }
  }
};

enum class Phase { kNone, kWritable, kDiscarded, kClosed };

struct Slice {
  uintptr_t begin;
  Phase phase;
};

struct Table {
  Fresh<kChunk> chunks;
  Fresh<0> precise;
  Slice slices[kMaxSlices];
  size_t count;
  bool active;  // A donor or observer can outlive the last unopened chunk.
  bool queried;  // Direct RW allocations can enable donor invalidation first.

  Phase Lookup(uintptr_t start) const {
    for (size_t i = 0; i < count; ++i) {
      if (slices[i].begin == start) return slices[i].phase;
    }
    return Phase::kNone;
  }

  void Cut(Range change, bool trim) {
    chunks.Cut(change, trim);
    precise.Cut(change, trim);
    for (size_t i = count; i != 0;) {
      const uintptr_t start = slices[--i].begin;
      if (change.begin < start + kSlice && start < change.end) slices[i] = slices[--count];
    }
  }
};

inline Table table{};

inline bool Supported() {
#if (defined(__BIONIC__) && defined(__x86_64__)) || defined(BERBERIS_ANON_POOL_TEST)
  return getpagesize() == kPage && MapOptimizationAvailable() && Enabled();
#else
  return false;
#endif
}

inline bool IsMapping(uintptr_t addr, size_t len, uint64_t flags) {
  if (!len || (addr & (kPage - 1)) || (len & (kPage - 1)) || len > UINTPTR_MAX - addr) {
    return false;
  }
#ifdef PROCMAP_QUERY
  // Open a fresh descriptor for this mm. Reject named regions (including
  // ART), files, shared mappings, holes and a split inside the requested span.
  const int fd = TEMP_FAILURE_RETRY(open("/proc/self/maps", O_RDONLY | O_CLOEXEC));
  if (fd < 0) return false;
  ScopedFd maps(fd);
  char name[256];
  struct procmap_query q{};
  q.size = sizeof(q);
  q.query_addr = addr;
  q.vma_name_addr = reinterpret_cast<uintptr_t>(name);
  q.vma_name_size = sizeof(name);
  return TEMP_FAILURE_RETRY(ioctl(fd, PROCMAP_QUERY, &q)) == 0 &&
         q.vma_start <= addr && q.vma_end >= addr + len &&
         q.vma_flags == flags && q.inode == 0 && q.vma_name_size == 0 &&
         q.vma_page_size == kPage;
#else
  (void)flags;
  return false;
#endif
}

inline bool IsUnopened(uintptr_t addr, size_t len = kChunk) {
  return IsMapping(addr, len, 0);
}

// Only full, aligned host pages are interesting. Round the syscall length
// as the kernel does, but reject arithmetic overflow and malformed inputs.
inline bool Span(void* addr, size_t len, Range* out) {
  const auto start = reinterpret_cast<uintptr_t>(addr);
  if (!len || (start & (kPage - 1)) || len > UINTPTR_MAX - start ||
      start + len > UINTPTR_MAX - (kPage - 1)) {
    return false;
  }
  *out = {start, (start + len + kPage - 1) & ~(kPage - 1)};
  return true;
}

inline void Forget(void* addr, size_t len) {
  Range range;
  if (!table.active || !Span(addr, len, &range)) return;
  const int saved = errno;
  Invalidate(addr, range.end - range.begin);
  table.Cut(range, false);
  errno = saved;
}

// Stop observing an address and evict any internal donor there. Keep the
// guest reservation intact until the kernel has actually changed it.
inline void CancelOverlap(void* addr, size_t len) {
  Range range;
  if (!table.active || !Span(addr, len, &range)) return;
  const int saved = errno;
  Invalidate(addr, range.end - range.begin);
  errno = saved;
}

inline void BeforeMap(void* addr, size_t len, int flags) {
  if (flags & MAP_FIXED) {
    Forget(addr, len);
#ifdef MAP_FIXED_NOREPLACE
  } else if (flags & MAP_FIXED_NOREPLACE) {
    // A pool donor must not cause a spurious EEXIST. A genuine collision
    // leaves the prior guest reservation untouched.
    CancelOverlap(addr, len);
#endif
  }
}

inline void BeforeRemap(void* addr, size_t old_len, size_t new_len, int flags, void* dst) {
  if (!table.active) return;
  // Fixed moves may alter their destination even on failure. Never transfer
  // candidate history to an alias or keep it behind a DONTUNMAP move.
  Forget(addr, old_len ? old_len : new_len);
  if (flags & MREMAP_FIXED) {
    Forget(dst, new_len);
  } else if (old_len && new_len > old_len && !(flags & MREMAP_DONTUNMAP)) {
    // Release only donors blocking in-place expansion. Do not consume a
    // neighboring guest reservation when the grow fails or moves elsewhere.
    Range old_span, new_span;
    if (Span(addr, old_len, &old_span) && Span(addr, new_len, &new_span) &&
        old_span.end < new_span.end) {
      CancelOverlap(reinterpret_cast<void*>(old_span.end), new_span.end - old_span.end);
    }
  }
}

// Only a successful front unmap can rebase a future first opening.
inline void AfterUnmap(void* addr, size_t len, bool success) {
  Range range;
  if (table.active && Span(addr, len, &range)) table.Cut(range, success);
}

inline void Mapped(void* addr, size_t len, int prot, int flags, off64_t offset) {
  // A non-fixed result can reuse an address vacated by native code.
  Forget(addr, len);
  Range range;
  if (prot != PROT_NONE || (flags & ~MAP_NORESERVE) != (MAP_PRIVATE | MAP_ANONYMOUS) ||
      offset != 0 || len < kChunk ||
      (table.chunks.count == kMaxRanges && table.precise.count == kMaxRanges) ||
      !Span(addr, len, &range)) {
    return;
  }
  const int saved = errno;
  // Header support does not imply that this Android process can query its
  // VMAs. Probe the first candidate before starting a worker or charging a
  // donor. A transient failure must not disqualify unrelated reservations.
  if (Supported() && (table.queried || IsUnopened(range.begin))) {
    table.active = true;
    table.queried = true;
    table.chunks.Add(range);
    table.precise.Add(range);
    Warm();
  }
  errno = saved;
}

// The caller holds MappingMutex through the syscall and commits this value
// only on success. All overlapping history is revoked before the syscall:
// a failed mprotect or madvise can still have changed a prefix.
struct Transition {
  Phase phase = Phase::kNone;
  bool deliver = false;

  void Commit(void* addr, size_t len) const {
    if (phase != Phase::kNone && table.count < kMaxSlices) {
      table.slices[table.count++] = {reinterpret_cast<uintptr_t>(addr), phase};
    }
    if (deliver) {
      const int saved = errno;
      Open(addr, len);
      errno = saved;
    }
  }
};

inline Transition BeforeAdvice(void* addr, size_t len, int advice) {
  if (!table.active || advice == MADV_NORMAL) return {};
  const int saved = errno;
  Transition next;
  const auto start = reinterpret_cast<uintptr_t>(addr);
  if (advice == MADV_DONTNEED && len == kSlice && table.Lookup(start) == Phase::kWritable) {
    next.phase = Phase::kDiscarded;
  }
  Forget(addr, len);
  errno = saved;
  return next;
}

inline Transition BeforeProtect(void* addr, size_t len, int prot) {
  Range range;
  if (!table.active || !Span(addr, len, &range)) return {};
  const int saved = errno;
  Transition next;
  const auto start = range.begin;
  if (len == kSlice && start % kSlice == 0) {
    const Phase old = table.Lookup(start);
    if (prot == PROT_NONE && old == Phase::kDiscarded) {
      next.phase = Phase::kClosed;
    } else if (prot == (PROT_READ | PROT_WRITE) &&
               (old == Phase::kClosed || table.precise.Contains(range)) &&
               Enabled() && IsUnopened(start, len)) {
      // A fresh 2 MiB opening establishes provenance only. Never insert
      // pages until a full discard and subsequent close both succeeded.
      next.phase = Phase::kWritable;
      next.deliver = old == Phase::kClosed;
    }
  } else if (prot == (PROT_READ | PROT_WRITE) &&
             ((len == kChunk && table.chunks.Contains(range)) ||
              (len == kLarge && table.precise.Contains(range)))) {
    // The extra page belongs to the request. Test all 3073 pages together.
    next.deliver = Enabled() && IsUnopened(start, len);
  }
  Forget(addr, len);
  errno = saved;
  return next;
}

inline void AfterFork(bool child, bool shared_files = false) {
  const int saved = errno;
  if (child) {
    table = {};
    ForkChild(shared_files);
  } else {
    ForkParent();
  }
  errno = saved;
}

}  // namespace reservations
}  // namespace berberis::anon_pool
