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

#ifndef BERBERIS_BACKEND_X86_64_VREG_BIT_SET_H_
#define BERBERIS_BACKEND_X86_64_VREG_BIT_SET_H_

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "berberis/backend/x86_64/machine_ir.h"
#include "berberis/base/arena_vector.h"

namespace berberis::x86_64 {

// Dynamically sized register set with word-wise union and iteration.
class VRegBitSet {
 public:
  VRegBitSet(size_t size, Arena* arena)
      : size_(size), words_((size + 63) / 64, uint64_t{0}, arena) {}

  void Set(MachineReg reg) {
    const auto i = reg.GetVRegIndex();
    DCHECK_LT(i, size_);
    words_[i / 64] |= uint64_t{1} << (i % 64);
  }
  void Reset(MachineReg reg) {
    const auto i = reg.GetVRegIndex();
    DCHECK_LT(i, size_);
    words_[i / 64] &= ~(uint64_t{1} << (i % 64));
  }
  // RemoveDeadCode reuses this set across blocks. Preserve its logical size.
  void Clear() { std::fill(words_.begin(), words_.end(), uint64_t{0}); }
  size_t Size() const { return size_; }

  bool operator[](MachineReg reg) const {
    const auto i = reg.GetVRegIndex();
    DCHECK_LT(i, size_);
    return words_[i / 64] & (uint64_t{1} << (i % 64));
  }

  // Padding bits in the last word start clear and are never set.
  size_t Next(size_t first) const {
    if (first >= size_) return size_;
    size_t index = first / 64;
    uint64_t bits = words_[index] & (~uint64_t{0} << (first % 64));
    while (!bits) {
      if (++index == words_.size()) return size_;
      bits = words_[index];
    }
    return index * 64 + std::countr_zero(bits);
  }

  VRegBitSet& operator|=(const VRegBitSet& other) {
    CHECK_EQ(size_, other.size_);
    for (size_t i = 0; i < words_.size(); ++i) words_[i] |= other.words_[i];
    return *this;
  }

  bool operator!=(const VRegBitSet& other) const {
    return size_ != other.size_ || words_ != other.words_;
  }

 private:
  size_t size_;
  ArenaVector<uint64_t> words_;
};

}  // namespace berberis::x86_64

#endif  // BERBERIS_BACKEND_X86_64_VREG_BIT_SET_H_
