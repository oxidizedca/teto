// SPDX-License-Identifier: Apache-2.0
// C ABI for an optional process-local guest memory observer. No C++ types
// cross the shared library boundary. Both tables live until process exit.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  TETO_MEMORY_V1 = 1,
  TETO_MEMORY_MAP = 1, TETO_MEMORY_UNMAP, TETO_MEMORY_PROTECT,
  TETO_MEMORY_REMAP, TETO_MEMORY_ADVISE, TETO_MEMORY_NAME,
};

// Guest arguments before host flag adjustments. For ADVISE, value is
// advice. For MAP/PROTECT it is prot. Pointers are host virtual addresses.
typedef struct {
  uint32_t op;
  int32_t value, flags, fd;
  void *addr, *destination;
  uint64_t length, new_length;
  int64_t offset;
} TetoMemoryEvent;

typedef struct {
  uint32_t version, size;
  int (*try_lock_maps)(void);
  void (*unlock_maps)(void);
  void (*own_fd)(int);
  void (*release_fd)(int);
  int (*can_optimize)(void);
} TetoMemoryApi;

typedef struct {
  uint32_t version, size;
  // Paired under the same mapping lock. The observer owns the cookie.
  // result is the returned address for MAP/REMAP on success.
  uint64_t (*before)(const TetoMemoryEvent*);
  void (*after)(const TetoMemoryEvent*, uint64_t cookie, int success, void* result);
  void (*prepare_fork)(void);
  void (*finish_fork)(int child, int shared_files);
} TetoMemoryObserver;

typedef const TetoMemoryApi* (*TetoMemoryQuery)(void);
typedef const TetoMemoryObserver* (*TetoMemoryAttach)(TetoMemoryQuery);
__attribute__((visibility("default"))) const TetoMemoryApi* TetoGetMemoryApiV1(void);
__attribute__((visibility("default"))) const TetoMemoryObserver* TetoAttachMemoryV1(TetoMemoryQuery);

#ifdef __cplusplus
}
#endif
