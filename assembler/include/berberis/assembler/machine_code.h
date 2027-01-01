/*
 * Copyright (C) 2014 The Android Open Source Project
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

//
// Generated machine code.

#ifndef BERBERIS_ASSEMBLER_MACHINE_CODE_H_
#define BERBERIS_ASSEMBLER_MACHINE_CODE_H_

#include <bit>
#include <cstdint>
#include <string>

#include "berberis/base/arena_alloc.h"
#include "berberis/base/arena_vector.h"
#include "berberis/base/bit_util.h"
#include "berberis/base/forever_map.h"
#include "berberis/base/macros.h"  // DISALLOW_COPY_AND_ASSIGN

#if defined(__riscv)
#include <sys/cachectl.h>
#endif

namespace berberis {

enum class InstructionSize {
  // x86 assembly has 1 byte instructions.
  OneByte,
  // riscv and arm64 assembly have 4 bytes instructions.
  FourBytes,
};

enum class RelocationType {
  // Convert absolute address to PC-relative displacement.
  // Ensure displacement fits in 32-bit value.
  RelocAbsToDisp32,
  // Add recovery point and recovery code to global recovery code map.
  // TODO(eaeltsin): have recovery map for each region instead!
  RelocRecoveryPoint,
};

using RecoveryMap = ForeverMap<uintptr_t, uintptr_t>;

// Code pools allocate most fault PCs in increasing order. Keep the first
// entries in each 4 KiB address range together. This is a grouping key,
// independent of the system page size. All access uses the code pool lock.
class PoolRecoveryMap {
 public:
  PoolRecoveryMap() = default;

  uintptr_t& operator[](uintptr_t pc) {
    const uintptr_t key = pc >> 12;
    if (!cached_ || key != cached_key_) {
      // std::map preserves node addresses on insertion. The pool keeps
      // entries for its entire lifetime, including across region changes.
      cached_ = &buckets_[key];
      cached_key_ = key;
    }
    auto& bucket = *cached_;
    if (pc <= bucket.high) {
      // Repeated relocations must replace the prior target.
      for (size_t i = 0; i < bucket.count; ++i) {
        if (bucket.entries[i].pc == pc) return bucket.entries[i].target;
      }
    }
    if (bucket.count == kCapacity) return overflow_[pc];
    auto& slot = bucket.entries[bucket.count++];
    slot = {pc, 0};
    if (pc > bucket.high) bucket.high = pc;
    return slot.target;
  }

  // Only for a failed, never published append in a single monotonically
  // growing region, under its writer lock. The first page can be shared
  // with earlier code. Relocations within one body need not be sorted.
  void DiscardSuffix(uintptr_t begin) {
    cached_ = nullptr;
    const uintptr_t page = begin >> 12;
    auto it = buckets_.lower_bound(page);
    if (it != buckets_.end() && it->first == page) {
      auto& b = it->second;
      size_t kept = 0;
      b.high = 0;
      for (size_t i = 0; i < b.count; ++i) {
        const auto& e = b.entries[i];
        if (e.pc >= begin) continue;
        if (b.high < e.pc) b.high = e.pc;
        b.entries[kept++] = e;
      }
      b.count = kept;
      if (kept) ++it;
    }
    buckets_.erase(it, buckets_.end());
    overflow_.erase(overflow_.lower_bound(begin), overflow_.end());
  }

  [[nodiscard]] uintptr_t Lookup(uintptr_t pc) const {
    const auto it = buckets_.find(pc >> 12);
    if (it == buckets_.end()) return 0;
    const auto& bucket = it->second;
    for (size_t i = 0; i < bucket.count; ++i) {
      if (bucket.entries[i].pc == pc) return bucket.entries[i].target;
    }
    if (bucket.count < kCapacity) return 0;
    const auto extra = overflow_.find(pc);
    return extra == overflow_.end() ? 0 : extra->second;
  }

 private:
  static constexpr size_t kCapacity = 24;
  struct Entry {
    uintptr_t pc;
    uintptr_t target;
  };
  struct Bucket {
    Entry entries[kCapacity];
    size_t count = 0;
    uintptr_t high = 0;
  };
  ForeverMap<uintptr_t, Bucket> buckets_;
  RecoveryMap overflow_;
  Bucket* cached_ = nullptr;
  uintptr_t cached_key_ = 0;
  DISALLOW_COPY_AND_ASSIGN(PoolRecoveryMap);
};

// Short-lived code owns only a handful of fault sites in the common
// case. Avoid allocating a page bucket per tiny body. Overflow retains
// the unrestricted implementation and signal lookup remains read-only.
class BodyRecoveryMap {
 public:
  // Optional metadata for a released hot body. Never retain an overflow map.
  struct InlineSites {
    uintptr_t pc[4], target[4];
    size_t size;
  };
  bool SaveInline(InlineSites& dst) const {
    // With four sites there may be additional entries in overflow_.
    if (count_ >= 4) return false;
    dst.size = count_;
    for (size_t i = 0; i < count_; ++i) {
      dst.pc[i] = entries_[i].pc;
      dst.target[i] = entries_[i].target;
    }
    return true;
  }
  uintptr_t& operator[](uintptr_t pc) {
    for (size_t i = 0; i < count_; ++i)
      if (entries_[i].pc == pc) return entries_[i].target;
    if (count_ == 4) return overflow_[pc];
    auto& e = entries_[count_++];
    e.pc = pc;
    return e.target;
  }
  uintptr_t Lookup(uintptr_t pc) const {
    for (size_t i = 0; i < count_; ++i)
      if (entries_[i].pc == pc) return entries_[i].target;
    return count_ == 4 ? overflow_.Lookup(pc) : 0;
  }
 private:
  struct Entry { uintptr_t pc, target; };
  Entry entries_[4]{};
  size_t count_ = 0;
  PoolRecoveryMap overflow_;
};

// Generated machine code for host architecture. Used by trampolines
// and JIT translator.
// NOTE: this class is not intended for concurrent usage by multiple threads.
class MachineCode {
 public:
  MachineCode() : code_(&arena_), relocations_(&arena_) {
    // The amount is chosen according to the performance of spec2000 benchmarks.
    code_.reserve(1024);
  }

  Arena* arena() { return &arena_; }

  // TODO(eaeltsin): this will include const pool size when supported.
  [[nodiscard]] uint32_t install_size() const { return code_.size(); }

  [[nodiscard]] uint32_t code_offset() const { return code_.size(); }

  template <typename T>
  [[nodiscard]] T* AddrAs(uint32_t offset) {
    return bit_cast<T*>(AddrOf(offset));
  }

  template <typename T>
  [[nodiscard]] const T* AddrAs(uint32_t offset) const {
    return bit_cast<const T*>(AddrOf(offset));
  }

  template <typename T>
  void Add(const T& v) {
    // The width is known here. Keep the resize and write together so the
    // compiler can eliminate redundant initialization for small operands.
    const size_t offset = code_.size();
    code_.resize(offset + sizeof(T));
    memcpy(code_.data() + offset, &v, sizeof(T));
  }

  template <typename T>
  void AddSequence(const T* v, uint32_t count) {
    memcpy(AddrAs<T>(Grow(sizeof(T) * count)), v, sizeof(T) * count);
  }

  void AddU8(uint8_t v) { code_.push_back(v); }

  void AsString(std::string* result, InstructionSize insn_size) const;

  void AddRelocation(uint32_t dst, RelocationType type, uint32_t pc, intptr_t data) {
    relocations_.push_back(Relocation{dst, type, pc, data});
  }

  // Install to executable memory.
  template <typename ExecRegionType, typename Map = RecoveryMap>
  void Install(ExecRegionType* exec, const uint8_t* code, Map* recovery_map) {
    PerformRelocations(code, recovery_map);
    exec->Write(code, AddrAs<uint8_t>(0), code_.size());
#if defined(__riscv)
    __riscv_flush_icache((void*)code, (void*)(code + code_.size()), 0);
#endif
  }

  // Install to writable memory.
  void InstallUnsafe(uint8_t* code, RecoveryMap* recovery_map) {
    PerformRelocations(code, recovery_map);
    memcpy(code, AddrAs<uint8_t>(0), code_.size());
  }

  // Print generated code to stderr.
  void DumpCode(InstructionSize insn_size) const;

 private:
  struct Relocation {
    uint32_t dst;
    RelocationType type;
    uint32_t pc;
    intptr_t data;
  };
  using RelocationList = ArenaVector<Relocation>;

  [[nodiscard]] uint8_t* AddrOf(uint32_t offset);
  [[nodiscard]] const uint8_t* AddrOf(uint32_t offset) const;
  uint32_t Grow(uint32_t count);

  // Relocate the code, in assumption it is to be installed at address 'code'.
  void PerformRelocations(const uint8_t* code, RecoveryMap* recovery_map);
  void PerformRelocations(const uint8_t* code, PoolRecoveryMap* recovery_map);
  [[gnu::visibility("hidden")]] void PerformRelocations(const uint8_t* code, BodyRecoveryMap* recovery_map);
  template <typename Map>
  void ApplyRelocations(const uint8_t* code, Map* recovery_map);

  Arena arena_;
  ArenaVector<uint8_t> code_;
  RelocationList relocations_;

  DISALLOW_COPY_AND_ASSIGN(MachineCode);
};

}  // namespace berberis

#endif  // BERBERIS_ASSEMBLER_MACHINE_CODE_H_
