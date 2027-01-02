# Teto memory observer ABI v1

[Public C header](../guest_os_primitives/include/berberis/guest_os_primitives/memory_api.h)
· [Loader](../guest_os_primitives/memory_observer.cc)
· [Guest memory operations](../kernel_api/sys_mman_emulation.cc)

The upstream ARM64 syscall dispatcher already handles guest address-space
changes. A process-local observer can use these events without enabling
instrumentation for unrelated syscalls. This interface covers the Teto guest
paths only. Native allocator calls and JIT code pools have separate lifetimes.

## Discovery

1. During guest thread manager initialization on Android x86_64, Teto checks
   `/system_ext/lib64/libteto_memory.so`, then `/data/teto-memory/libteto_memory.so`.
   The latter must refer to the same file as `/system_ext/bin/teto-memory/libteto_memory.so`.
2. Teto loads the optional library locally and calls `TetoAttachMemoryV1` with a
   pointer to `TetoGetMemoryApiV1`. The library checks the returned table and
   returns a permanent observer table or null. Each side checks version,
   minimum size and every mandatory function pointer.
3. Teto keeps one successful module loaded for the process lifetime. Missing
   libraries or incompatible tables leave ordinary guest operations available.
   A rejected module must have no live workers or retained callbacks.

## Contract

| Event | Before | After |
|---|---|---|
| MAP | Hint, length, guest protection, original flags, fd, offset | Returned host address on success |
| PROTECT | Address, length, requested guest protection | Success flag |
| UNMAP | Address, length | Success flag |
| REMAP | Source, old and new lengths, flags, destination hint | Returned address on success |
| ADVISE | Address, length, advice other than MADV_NORMAL | Success flag |
| NAME | Address and length for PR_SET_VMA_ANON_NAME | Success flag |

`before` returns a 64-bit cookie passed unchanged to `after`. The host holds
the mapping mutex across both callbacks and the operation, including failure.
Arguments are borrowed for the duration of the callback. Do not retain event
pointers, enter guest code or block on external I/O. Teto preserves errno.
The worker-side lock is try-only. Only a successful acquisition permits an
unlock. Tag internal descriptors with `own_fd` and close them with `release_fd`.

`prepare_fork` quiesces private state. `finish_fork` distinguishes the parent
(including failed calls) from the child and reports shared descriptor tables.
Both pthread fork and guest clone without CLONE_VM are covered. Child handlers
must discard inherited worker state without joining vanished threads or
closing the parent's shared descriptors.
