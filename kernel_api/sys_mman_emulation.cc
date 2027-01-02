// Modified by the Droidloom contributors in 2026; see Git history and NOTICE.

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

#include "berberis/kernel_api/sys_mman_emulation.h"

#include <sys/mman.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "berberis/base/scoped_errno.h"
// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
#include <algorithm>
#include <elf.h>
#include <unistd.h>
#endif
// endregion

#include "berberis/base/mmap.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/prctl_helpers.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_os_primitives/memory_observer.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"

#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/runtime_library.h"


namespace berberis {

namespace {

int ToHostProt(int guest_prot) {
  if (guest_prot & PROT_EXEC) {
    // Guest EXEC should _not_ be host EXEC but should be host READ!
    return (guest_prot & ~PROT_EXEC) | PROT_READ;
  }
  return guest_prot;
}

// Clobbers errno.
void UpdateGuestProt(int guest_prot, void* addr, size_t length) {
  GuestAddr guest_addr = ToGuestAddr(addr);
  GuestMapShadow* shadow = GuestMapShadow::GetInstance();
  if (guest_prot & PROT_EXEC) {
    shadow->SetExecutable(guest_addr, length);
  } else {
    shadow->ClearExecutable(guest_addr, length);
  }
}

}  // namespace

// Unmapping and dropping execute permission must retire live translations
// BEFORE changing host permissions. Keep only the affected bitmap bytes for
// rollback. A normal data mapping never allocates rollback storage.
class GuestExecRevocation {
 public:
  bool Prepare(void* addr, size_t size) {
    const GuestAddr start = ToGuestAddr(addr);
    const size_t page = config::kGuestPageSize;
    const GuestAddr limit = GuestAddr{1} << 48;
    if (!size || start >= limit || size > limit - start || !IsAlignedPageSize(start)) {
      return true;  // Leave invalid parameters and errno to the host.
    }
    auto* shadow = GuestMapShadow::GetInstance();
    const size_t first = start / page;
    const size_t last = (start + size - 1) / page;
    size_t begin = first / 8;
    size_t end = last / 8 + 1;
    const auto head_mask = static_cast<uint8_t>(0xffu << (first % 8));
    const auto tail_mask = static_cast<uint8_t>(0xffu >> (7 - last % 8));
    if (shadow->batch_pages_) {
      // Exclude executable neighbours before deciding to allocate storage.
      auto load = [&](size_t i) {
        return __atomic_load_n(shadow->shadow_ + i, __ATOMIC_RELAXED);
      };
      if (end == begin + 1) {
        if (!(load(begin) & head_mask & tail_mask)) return true;
      } else {
        if (!(load(begin) & head_mask)) ++begin;
        if (!(load(end - 1) & tail_mask)) --end;
        while (begin < end && !load(begin)) ++begin;
        if (begin == end) return true;
        while (end > begin + 1 && !load(end - 1)) --end;
      }
    } else if (shadow->GetExecutable(start, size) == kBitUnset) {
      return true;
    }
    data_ = shadow->shadow_ + begin;
    bytes_ = end - begin;
    if (bytes_ > sizeof(local_)) {
      auto* buf = Mmap(bytes_);
      if (buf == MAP_FAILED) return false;
      // Never put rollback storage in a hole about to be overwritten.
      const auto scratch = ToGuestAddr(buf);
      if (scratch < start + size && scratch + bytes_ > start) {
        MunmapOrDie(buf, bytes_);
        errno = ENOMEM;
        return false;
      }
      backup_ = static_cast<uint8_t*>(buf);
    } else {
      backup_ = local_;
    }
    for (size_t j = 0; j < bytes_; ++j) {
      backup_[j] = __atomic_load_n(data_ + j, __ATOMIC_RELAXED);
    }
    if (begin == first / 8) backup_[0] &= head_mask;
    if (end == last / 8 + 1) backup_[bytes_ - 1] &= tail_mask;
    shadow->ClearExecutable(start, size);
    return true;
  }

  ~GuestExecRevocation() {
    if (!backup_) return;
    ScopedErrno saved;
    if (!committed_) {
      // Restore permission metadata only. Retired translations stay retired.
      for (size_t i = 0; i < bytes_; ++i) {
        if (backup_[i]) __atomic_fetch_or(data_ + i, backup_[i], __ATOMIC_RELAXED);
      }
    }
    if (backup_ != local_) MunmapOrDie(backup_, bytes_);
  }

  void Commit() { committed_ = true; }

  // A failed fixed replacement can already have unmapped its destination.
  // Only ENOMEM from mincore proves a hole. An unsupported query must not
  // erase valid metadata. This is off the successful syscall path.
  void CheckDestination() {
    if (!backup_) return;
    ScopedErrno saved;
    const size_t page = config::kGuestPageSize;
    const size_t first = (data_ - GuestMapShadow::GetInstance()->shadow_) * 8;
    for (size_t i = 0; i < bytes_; ++i) {
      for (unsigned bits = backup_[i]; bits; bits &= bits - 1) {
        const unsigned bit = __builtin_ctz(bits);
        void* p = reinterpret_cast<void*>((first + i * 8 + bit) * page);
        unsigned char vec;
        if (mincore(p, page, &vec) != 0 && errno == ENOMEM) backup_[i] &= ~(1u << bit);
      }
    }
  }

  // Linux mprotect can apply a prefix before failing at a hole or a
  // read-only VMA. Never restore guest execute access to that prefix.
  // Use the current VMAs only on a failed multi-page revocation. Missing
  // procfs or an ambiguous result leaves the original rollback intact.
  void CheckProtection(void* addr, size_t size, int prot) {
    const size_t page = config::kGuestPageSize;
    if (!backup_ || size <= page || (errno != ENOMEM && errno != EACCES)) return;
    ScopedErrno saved;
    FILE* maps = fopen("/proc/self/maps", "re");
    if (!maps) return;
    const GuestAddr start = ToGuestAddr(addr);
    GuestAddr cursor = start;
    char line[512], perms[5];
    uintptr_t begin, end;
    while (fgets(line, sizeof(line), maps)) {
      if (sscanf(line, "%lx-%lx %4s", &begin, &end, perms) != 3 || end <= cursor) continue;
      if (begin > cursor || (perms[0] == 'r') != !!(prot & PROT_READ) ||
          (perms[1] == 'w') != !!(prot & PROT_WRITE)) {
        // Reached the first gap or a mapping that rejected the change.
        // Keep the same partial revocation in the profile's executable view.
        if (cursor > start) hot_profile::ProtectSucceeded(addr, cursor - start, prot);
        const size_t first = (data_ - GuestMapShadow::GetInstance()->shadow_) * 8;
        const size_t stop = cursor / page;
        if (stop > first) {
          const size_t full = (stop - first) / 8;
          if (full >= bytes_) {
            Commit();
          } else {
            memset(backup_, 0, full);
            backup_[full] &= 0xffu << (stop % 8);
          }
        }
        break;
      }
      cursor = end;
      if (cursor >= start + size) break;
    }
    fclose(maps);
  }

 private:
  uint8_t local_[640];  // Includes two partial bytes for a 16 MiB mapping.
  uint8_t* backup_ = nullptr;
  uint8_t* data_ = nullptr;
  size_t bytes_ = 0;
  bool committed_ = false;
};

void* MmapForGuest(void* addr, size_t length, int prot, int flags, int fd, off64_t offset) {
  const int guest_flags = flags;
  // Android applications can reserve arenas larger than RAM plus swap because
  // Android init selects overcommit mode 1. Preserve that behavior per mapping
  // when running inside a desktop container, without changing the host sysctl.
  // File-backed and shared mappings retain their original accounting semantics.
  if (IsConfigFlagSet(kAndroidMmapNoreserve) &&
      (flags & MAP_ANONYMOUS) && (flags & MAP_TYPE) == MAP_PRIVATE) {
    flags |= MAP_NORESERVE;
  }
  std::lock_guard<std::mutex> change(GuestMapShadow::MappingMutex());
  GuestExecRevocation replaced;
  if ((flags & MAP_FIXED) && !replaced.Prepare(addr, length)) return MAP_FAILED;
  memory_observer::Operation event({TETO_MEMORY_MAP, prot, guest_flags, fd, addr, nullptr, length, 0, offset});
  void* result = mmap64(addr, length, ToHostProt(prot), flags, fd, offset);
  if (result == MAP_FAILED) {
    event.Finish(false);
    replaced.CheckDestination();
    if (flags & MAP_FIXED) hot_profile::FailedReplacement(addr, length);
    return result;
  }
  replaced.Commit();
  event.Finish(true, result);
  // region digitalis - zero .bss partial pages for ELF segment mappings
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
  // When the guest linker mmaps a file-backed page for a LOAD segment that has
  // .bss (p_memsz > p_filesz), the kernel maps the full page from the file,
  // including bytes beyond p_filesz (e.g., section headers). The linker should
  // memset these to zero, but the ARM64 memset under translation may not execute
  // correctly. As a safety net, we detect ELF segments with .bss and zero the
  // partial page ourselves after the mmap.
  //
  // For APK-contained libraries, the fd points to the APK file and the offset
  // is non-zero. The ELF header is NOT at offset 0 of the fd. We find it by
  // searching backward from the current mapping offset.
  if (result != MAP_FAILED && fd >= 0 &&
      (flags & MAP_FIXED) && (flags & MAP_PRIVATE) && (prot & PROT_WRITE)) {
    Elf64_Ehdr ehdr;
    off64_t elf_base = -1;
    // Try offset 0 first (standalone ELF files).
    if (pread(fd, &ehdr, sizeof(ehdr), 0) == sizeof(ehdr) &&
        ehdr.e_ident[EI_MAG0] == ELFMAG0 && ehdr.e_ident[EI_MAG1] == ELFMAG1 &&
        ehdr.e_ident[EI_MAG2] == ELFMAG2 && ehdr.e_ident[EI_MAG3] == ELFMAG3) {
      elf_base = 0;
    }
    // If not found at 0, search backward from the mapping offset for the ELF
    // magic. This handles libraries stored inside APKs where the ELF starts at
    // a non-zero offset within the container file.
    if (elf_base < 0 && offset > 0) {
      size_t page_size = static_cast<size_t>(getpagesize());
      // The data segment is typically within 1MB of the ELF header. Search back
      // in page increments up to 2MB.
      off64_t search_limit = (offset > 0x200000) ? offset - 0x200000 : 0;
      for (off64_t candidate = (offset & ~(off64_t)(page_size - 1)) - page_size;
           candidate >= search_limit;
           candidate -= page_size) {
        if (pread(fd, &ehdr, sizeof(ehdr), candidate) == sizeof(ehdr) &&
            ehdr.e_ident[EI_MAG0] == ELFMAG0 && ehdr.e_ident[EI_MAG1] == ELFMAG1 &&
            ehdr.e_ident[EI_MAG2] == ELFMAG2 && ehdr.e_ident[EI_MAG3] == ELFMAG3 &&
            ehdr.e_type == ET_DYN && ehdr.e_machine == EM_AARCH64) {
          elf_base = candidate;
          break;
        }
      }
    }
    if (elf_base >= 0 && ehdr.e_phnum > 0 && ehdr.e_phnum <= 64) {
      Elf64_Phdr phdrs[64];
      ssize_t phdr_bytes = ehdr.e_phnum * sizeof(Elf64_Phdr);
      if (pread(fd, phdrs, phdr_bytes, elf_base + ehdr.e_phoff) == phdr_bytes) {
        size_t page_size = static_cast<size_t>(getpagesize());
        size_t mapped_length = (length + page_size - 1) & ~(page_size - 1);
        for (int i = 0; i < ehdr.e_phnum; i++) {
          if (phdrs[i].p_type != PT_LOAD) continue;
          if (phdrs[i].p_memsz <= phdrs[i].p_filesz) continue;
          // This segment has .bss (memsz > filesz).
          // Adjust p_offset to be relative to the container file (APK).
          off64_t seg_file_offset = elf_base + (off64_t)phdrs[i].p_offset;
          off64_t page_aligned_seg_offset = seg_file_offset & ~(off64_t)(page_size - 1);
          if (offset != page_aligned_seg_offset) continue;
          // Two PT_LOAD segments can share a page-aligned file offset (when
          // both p_offset values fall in the same file page, e.g. one segment
          // ends in the page and the next starts in the same page). In that
          // case the page_aligned_seg_offset check above matches BOTH segments
          // for whichever mmap the linker is doing. Disambiguate by length:
          // this mapping belongs to segment i only if it is small enough to be
          // explained by segment i's own memsz from its start in this page.
          size_t seg_in_mapping_offset = (size_t)(seg_file_offset - offset);
          size_t seg_max_mapping =
              (seg_in_mapping_offset + phdrs[i].p_memsz + page_size - 1) &
              ~(page_size - 1);
          if (mapped_length > seg_max_mapping) continue;
          off64_t seg_file_end = seg_file_offset + phdrs[i].p_filesz;
          if (seg_file_end >= offset && seg_file_end < offset + (off64_t)mapped_length) {
            size_t bss_start = (size_t)(seg_file_end - offset);
            // Cap at the segment's actual BSS size (memsz - filesz).
            size_t seg_bss_size = phdrs[i].p_memsz - phdrs[i].p_filesz;
            size_t bytes_to_zero = std::min(mapped_length - bss_start, seg_bss_size);
            if (bytes_to_zero > 0 && bss_start < mapped_length) {
              // When two .bss-bearing PT_LOADs share a file page, the checks
              // above can accept segment i against the OTHER segment's
              // mapping (offset and rounded length are identical for both),
              // and zeroing segment i's virtual bss range would then corrupt
              // the sibling's file-backed bytes. The signals available here
              // cannot distinguish the two mappings, so be conservative: if
              // the would-be-zeroed window overlaps any other PT_LOAD's file
              // extent, skip the safety-net zeroing rather than risk
              // corrupting real content.
              off64_t zero_file_start = offset + (off64_t)bss_start;
              off64_t zero_file_end = zero_file_start + (off64_t)bytes_to_zero;
              bool overlaps_other_segment = false;
              for (int j = 0; j < ehdr.e_phnum; j++) {
                if (j == i || phdrs[j].p_type != PT_LOAD || phdrs[j].p_filesz == 0) continue;
                off64_t j_start = elf_base + (off64_t)phdrs[j].p_offset;
                off64_t j_end = j_start + (off64_t)phdrs[j].p_filesz;
                if (j_start < zero_file_end && zero_file_start < j_end) {
                  overlaps_other_segment = true;
                  break;
                }
              }
              if (!overlaps_other_segment) {
                memset(static_cast<char*>(result) + bss_start, 0, bytes_to_zero);
              }
            }
          }
        }
      }
    }
  }
#endif
  // endregion
  if (hot_profile::tracking.load(std::memory_order_relaxed))
    hot_profile::MapSucceeded(result, length, prot, flags, fd, offset);
  // Publish executable pages only after the ELF mapping is initialized.
  if ((prot & PROT_EXEC) || !(flags & MAP_FIXED)) UpdateGuestProt(prot, result, length);
  return result;
}

int MunmapForGuest(void* addr, size_t length) {
  std::lock_guard<std::mutex> change(GuestMapShadow::MappingMutex());
  GuestExecRevocation old;
  if (!old.Prepare(addr, length)) return -1;
  memory_observer::Operation event({.op = TETO_MEMORY_UNMAP, .addr = addr, .length = length});
  int rc = munmap(addr, length);
  event.Finish(rc == 0);
  if (rc == 0) {
    old.Commit();
    if (hot_profile::tracking.load(std::memory_order_relaxed)) hot_profile::Forget(addr, length);
  }
  return rc;
}

int MprotectForGuest(void* addr, size_t length, int prot) {
  // In b/218772975 the app is scanning "/proc/self/maps" and tries to mprotect
  // mappings for some libraries found there (for unknown reason) effectively removing
  // execution permission. GuestMapShadow is pre-populated with such mappings, so we
  // suppress guest mprotect for them.
  if (GuestMapShadow::GetInstance()->IntersectsWithProtectedMapping(
          addr, static_cast<char*>(addr) + length)) {
    TRACE("Suppressing guest mprotect(%p, %zu) on a mapping protected from guest", addr, length);
    errno = EACCES;
    return -1;
  }

  std::lock_guard<std::mutex> change(GuestMapShadow::MappingMutex());
  GuestExecRevocation old;
  // A permission change retaining X must never transiently look like NX to
  // a concurrent guest reader. Invalidate code, not execution permission.
  // Invalidate before granting W (including a possible partial failure).
  // Invalidate again after W is gone, before allowing live promotion.
  const bool exec = prot & PROT_EXEC;
  const bool live = exec && hot_profile::live_mode.load(std::memory_order_relaxed);
  auto invalidate = [&] {
    const GuestAddr start = ToGuestAddr(addr);
    const size_t page = config::kGuestPageSize;
    const GuestAddr limit = GuestAddr{1} << 48;
    if (!length || start >= limit || length > limit - start || !IsAlignedPageSize(start)) return;
    InvalidateGuestRange(start, (start + length + page - 1) & ~(GuestAddr{page} - 1));
  };
  if (!exec && !old.Prepare(addr, length)) return -1;
  if (live && (prot & PROT_WRITE)) invalidate();
  memory_observer::Operation event({.op = TETO_MEMORY_PROTECT, .value = prot, .addr = addr, .length = length});
  int rc = mprotect(addr, length, ToHostProt(prot));
  if (rc == 0) {
    old.Commit();
    if (live && !(prot & PROT_WRITE) && hot_profile::HasWritableExecLocked(addr, length))
      invalidate();
    if (hot_profile::tracking.load(std::memory_order_relaxed))
      hot_profile::ProtectSucceeded(addr, length, prot);
    if ((prot & PROT_EXEC) && length) UpdateGuestProt(prot, addr, length);
    event.Finish(true);
  } else {
    event.Finish(false);
    if (!(prot & PROT_EXEC)) old.CheckProtection(addr, length, prot);
    hot_profile::FailedProtection(addr, length, prot);
  }
  return rc;
}

void* MremapForGuest(void* old_addr, size_t old_size, size_t new_size, int flags, void* new_addr) {
  std::lock_guard<std::mutex> change(GuestMapShadow::MappingMutex());
  // As we drop xbit for host mmap calls, host mappings might differ from guest
  // mappings, and host mremap might work when guest mremap should not. Check in
  // advance to avoid that. Rules for checks:
  // 1. Shrink without MREMAP_FIXED - always Ok.
  // 2. Shrink with MREMAP_FIXED - needs consistent permissions within new_size.
  // 3. Grow - needs consistent permissions within old_size.
  GuestMapShadow* shadow = GuestMapShadow::GetInstance();
  if (new_size <= old_size) {
    if ((flags & MREMAP_FIXED) &&
        shadow->GetExecutable(ToGuestAddr(old_addr), new_size) == kBitMixed) {
      errno = EFAULT;
      return MAP_FAILED;
    }
  } else {
    if (shadow->GetExecutable(ToGuestAddr(old_addr), old_size) == kBitMixed) {
      errno = EFAULT;
      return MAP_FAILED;
    }
  }

  // old_size == 0 creates a shared alias. DONTUNMAP moves the pages but
  // leaves a mapping with the original protection at the old address.
  const bool keep_source = old_size == 0 || (flags & MREMAP_DONTUNMAP);
  const bool source_exec = keep_source && shadow->IsExecutable(ToGuestAddr(old_addr), 1);
  GuestExecRevocation replaced;
  if ((flags & MREMAP_FIXED) && !replaced.Prepare(new_addr, new_size)) return MAP_FAILED;
  memory_observer::Operation event({.op = TETO_MEMORY_REMAP, .flags = flags, .addr = old_addr,
                                    .destination = new_addr, .length = old_size, .new_length = new_size});
  void* result = mremap(old_addr, old_size, new_size, flags, new_addr);

  if (result == MAP_FAILED) {
    event.Finish(false);
    replaced.CheckDestination();
    if (flags & MREMAP_FIXED) {
      hot_profile::FailedReplacement(new_addr, new_size);
      if (old_size > new_size) hot_profile::FailedReplacement(old_addr, old_size);
    }
    return result;
  }
  replaced.Commit();
  event.Finish(true, result);
  if (hot_profile::tracking.load(std::memory_order_relaxed))
    hot_profile::RemapSucceeded(old_addr, old_size, result, new_size, flags);
  if (old_size == 0) {
    UpdateGuestProt(source_exec ? PROT_EXEC : 0, result, new_size);
  } else {
    shadow->RemapExecutable(ToGuestAddr(old_addr), old_size, ToGuestAddr(result), new_size);
    if (source_exec) shadow->SetExecutable(ToGuestAddr(old_addr), old_size);
  }
  return result;
}

}  // namespace berberis
