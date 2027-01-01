// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "berberis/base/scoped_fd.h"

namespace berberis::art_heap {

inline constexpr char kName[] = "[anon:dalvik-main space]";

// Older kernels have no PROCMAP_QUERY. Keep a bounded line prefix: the
// anonymous entry fits easily; skip long paths through the actual newline.
inline int CheckMapsText(int fd, uintptr_t start, uintptr_t end) {
  char buffer[4096];
  char line[256];
  size_t used = 0;
  for (;;) {
    ssize_t count = TEMP_FAILURE_RETRY(read(fd, buffer, sizeof(buffer)));
    if (count < 0) return errno;
    if (count == 0) return used == 0 ? 0 : EIO;
    for (ssize_t i = 0; i < count; ++i) {
      if (buffer[i] != '\n') {
        if (used < sizeof(line)) line[used++] = buffer[i];
        continue;
      }
      if (used < sizeof(line) && used >= sizeof(kName) - 1 &&
          memcmp(line + used - (sizeof(kName) - 1), kName, sizeof(kName) - 1) == 0) {
        line[used] = '\0';
        unsigned long first, last, inode;
        char sharing;
        int pos = 0;
        if (sscanf(line, "%lx-%lx %*3c%c %*s %*s %lu %n",
                   &first, &last, &sharing, &inode, &pos) != 4) return EIO;
        if (sharing == 'p' && !inode && first < end && start < last &&
            strcmp(line + pos, kName) == 0) return EACCES;
      }
      used = 0;
    }
  }
}

// Called under MappingMutex. A stale snapshot could miss a moved heap or
// block a new occupant of the address. An inherited maps fd tracks the
// parent's mm. Open for this operation only and return a positive errno.
inline int CheckNameChange(uintptr_t start, size_t length) {
  const uintptr_t mask = getpagesize() - 1;
  // Leave invalid and empty ranges to prctl, including name validation.
  if (!length || (start & mask) || length > UINTPTR_MAX - mask - start) return 0;
  const uintptr_t end = start + ((length + mask) & ~mask);
  int fd = TEMP_FAILURE_RETRY(open("/proc/self/maps", O_RDONLY | O_CLOEXEC));
  if (fd < 0) return errno;
  ScopedFd close_maps(fd);
#ifdef PROCMAP_QUERY
  // A hole need not stop the kernel from renaming a later VMA.
  for (uintptr_t cursor = start; cursor < end;) {
    char name[256];
    struct procmap_query query = {};
    query.size = sizeof(query);
    query.query_flags = PROCMAP_QUERY_COVERING_OR_NEXT_VMA;
    query.query_addr = cursor;
    query.vma_name_addr = reinterpret_cast<uintptr_t>(name);
    query.vma_name_size = sizeof(name);
    if (TEMP_FAILURE_RETRY(ioctl(fd, PROCMAP_QUERY, &query)) < 0) {
      if (errno == ENOENT) return 0;
      // ioctl leaves the file position unchanged. Rescan the whole range.
      return CheckMapsText(fd, start, end);
    }
    if (query.vma_start >= end) return 0;
    if (query.vma_end <= cursor) return EIO;
    if (!query.inode && !(query.vma_flags & PROCMAP_QUERY_VMA_SHARED) &&
        query.vma_name_size == sizeof(kName) && memcmp(name, kName, sizeof(kName)) == 0) {
      return EACCES;
    }
    cursor = query.vma_end;
  }
  return 0;
#else
  return CheckMapsText(fd, start, end);
#endif
}

}  // namespace berberis::art_heap
