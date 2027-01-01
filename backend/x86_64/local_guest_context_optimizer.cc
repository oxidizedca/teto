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

#include "berberis/backend/x86_64/local_guest_context_optimizer.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <span>
#include <variant>

#include "berberis/base/arena_vector.h"
#include "berberis/guest_state/guest_state_opaque.h"

namespace berberis::x86_64 {

namespace {

using OffsetCounterMap = ArenaVector<std::pair<size_t, int>>;

// region digitalis
// Bytes of the CPU-state slot a guest-context access actually touches, and
// whether it goes through an SIMD register. The map below is keyed by offset
// alone, so a mapping is only interchangeable with an access of the same
// register class that touches no more bytes than the mapping recorded.
struct ContextAccess {
  size_t size;
  bool is_simd;
};

ContextAccess GetContextAccess(const berberis::MachineInsn* insn) {
  switch (insn->opcode()) {
    case kMachineOpMovwRegMemBaseDisp:
    case kMachineOpMovwMemBaseDispReg:
      return {2, false};
    case kMachineOpMovqRegMemBaseDisp:
    case kMachineOpMovqMemBaseDispReg:
    case kMachineOpMovqMemBaseDispImm:
      return {8, false};
    case kMachineOpMovsdXRegMemBaseDisp:
    case kMachineOpMovsdMemBaseDispXReg:
      return {8, true};
    case kMachineOpMovdqaXRegMemBaseDisp:
    case kMachineOpMovdqaMemBaseDispXReg:
      return {16, true};
    default:
      // Not a recognized context access; IsCPUStateGet/Put gate every caller.
      return {0, false};
  }
}
// endregion digitalis

class LocalGuestContextOptimizer {
 public:
  explicit LocalGuestContextOptimizer(x86_64::MachineIR* machine_ir)
      : machine_ir_(machine_ir),
        mem_reg_map_(sizeof(CPUState), std::nullopt, machine_ir->arena()) {}

  void RemoveLocalGuestContextAccesses(const OptimizeLocalParams& params);

 private:
  using MappedValue = std::variant<MachineReg, uint64_t>;
  struct MappedRegUsage {
    MappedValue value;
    std::optional<MachineInsnList::iterator> last_store;
    // region digitalis
    ContextAccess access;
    // endregion digitalis
  };

  void ReplaceGetAndUpdateMap(const MachineInsnList::iterator insn_it);
  void ReplacePutAndUpdateMap(MachineInsnList& insn_list, const MachineInsnList::iterator insn_it);

  MachineIR* machine_ir_;
  ArenaVector<std::optional<MappedRegUsage>> mem_reg_map_;
};

void LocalGuestContextOptimizer::RemoveLocalGuestContextAccesses(
    const OptimizeLocalParams& params) {
  ArenaVector<int> counts(sizeof(CPUState), 0, machine_ir_->arena());
  ArenaVector<bool> optimized_offsets(sizeof(CPUState), false, machine_ir_->arena());
  ArenaVector<size_t> optimized_offset_list(machine_ir_->arena());
  OffsetCounterMap sorted_offsets(machine_ir_->arena());
  for (auto* bb : machine_ir_->bb_list()) {
    // Only selected offsets can have mappings. Reuse storage, never values.
    for (size_t offset : optimized_offset_list) {
      optimized_offsets[offset] = false;
      mem_reg_map_[offset] = std::nullopt;
    }
    optimized_offset_list.clear();
    sorted_offsets.clear();
    for (auto* insn : bb->insn_list()) {
      if (machine_ir_->IsCPUStateGet(insn) || machine_ir_->IsCPUStatePut(insn)) {
        const auto offset = AsMachineInsnX86_64(insn)->disp();
        if (++counts.at(offset) == 1) sorted_offsets.emplace_back(offset, 0);
      }
    }
    if (sorted_offsets.empty()) continue;
    for (auto& [offset, count] : sorted_offsets) {
      count = counts[offset];
      counts[offset] = 0;
    }
    // Preserve the old ascending input order, including ties in the sort
    // by frequency that selects which slots fit the register budget.
    std::sort(sorted_offsets.begin(), sorted_offsets.end(),
              [](auto a, auto b) { return a.first < b.first; });
    std::sort(sorted_offsets.begin(), sorted_offsets.end(),
              [](auto a, auto b) { return a.second > b.second; });

    size_t general_reg_count = 0;
    size_t simd_reg_count = 0;
    for (auto [offset, unused_counter] : sorted_offsets) {
      // TODO(b/232598137): Account for f and v register classes.
      // Simd regs.
      if (IsSimdOffset(offset)) {
        if (simd_reg_count++ < params.simd_reg_limit) {
          optimized_offsets[offset] = true;
          // region digitalis
          optimized_offset_list.push_back(offset);
          // endregion digitalis
        }
        continue;
      }
      // General regs and flags.
      if (general_reg_count++ < params.general_reg_limit) {
        optimized_offsets[offset] = true;
        // region digitalis
        optimized_offset_list.push_back(offset);
        // endregion digitalis
      }
    }

    for (auto insn_it = bb->insn_list().begin(); insn_it != bb->insn_list().end(); insn_it++) {
      auto* insn = AsMachineInsnX86_64(*insn_it);
      // region digitalis
      // Invalidate any cached offset whose register is redefined by this insn.
      // A destructive 2-address op (e.g. `psubd xn, xm`, kUseDef on xn) mutates
      // xn in place; if a prior Get cached xn as holding some guest offset, that
      // cache is now stale and must not be forwarded to a later Get of the same
      // offset. Runs BEFORE this insn's own Get records its dst, so a Get does
      // not self-invalidate the mapping it is about to establish. This preserves
      // riscv64 behaviour (its frontend never redefines a context-load register
      // while it is mapped, so the invalidation never fires there).
      for (int i = 0; i < insn->NumRegOperands(); i++) {
        if (!insn->RegKindAt(i).IsDef()) {
          continue;
        }
        MachineReg def_reg = insn->RegAt(i);
        for (size_t off : optimized_offset_list) {
          auto& entry = mem_reg_map_[off];
          if (entry.has_value() && std::holds_alternative<MachineReg>(entry.value().value) &&
              std::get<MachineReg>(entry.value().value) == def_reg) {
            entry = std::nullopt;
          }
        }
      }
      // endregion digitalis
      // Skip insn if it accesses regs with low priority
      if (machine_ir_->IsCPUStateGet(*insn_it) || machine_ir_->IsCPUStatePut(*insn_it)) {
        if (!optimized_offsets.at(insn->disp())) {
          continue;
        }

        if (machine_ir_->IsCPUStateGet(insn)) {
          ReplaceGetAndUpdateMap(insn_it);
        } else if (machine_ir_->IsCPUStatePut(insn)) {
          ReplacePutAndUpdateMap(bb->insn_list(), insn_it);
        }
      }
    }
  }
}

void LocalGuestContextOptimizer::ReplaceGetAndUpdateMap(const MachineInsnList::iterator insn_it) {
  auto* insn = AsMachineInsnX86_64(*insn_it);
  auto dst = insn->RegAt(0);
  auto disp = insn->disp();

  // region digitalis
  // The map is keyed by offset alone, so a mapping recorded by a narrower
  // access does not hold the bits a wider one needs: a 64-bit MOVSD of a guest
  // vector register zeroes the upper half of its XMM, and forwarding that to a
  // later 128-bit MOVDQA of the same register would read those zeroes instead
  // of the register's real upper half. Keep the load whenever the mapping is
  // narrower, or belongs to the other register class, and let it re-establish
  // the mapping at its own width.
  auto access = GetContextAccess(insn);
  // endregion digitalis

  // We only need to keep this load instruction if this is the first access to
  // the guest context at disp.
  // region digitalis
  if (!mem_reg_map_[disp].has_value() || mem_reg_map_[disp].value().access.size < access.size ||
      mem_reg_map_[disp].value().access.is_simd != access.is_simd) {
    mem_reg_map_[disp] = {dst, {}, access};
    return;
  }
  // endregion digitalis

  auto copy_size = insn->opcode() == kMachineOpMovdqaXRegMemBaseDisp ? 16 : 8;
  if (std::holds_alternative<MachineReg>(mem_reg_map_[disp].value().value)) {
    *insn_it = machine_ir_->NewInsn<PseudoCopy>(
        dst, std::get<MachineReg>(mem_reg_map_[disp].value().value), copy_size);
  } else {
    CHECK(insn->opcode() != kMachineOpMovdqaXRegMemBaseDisp &&
          insn->opcode() != kMachineOpMovsdXRegMemBaseDisp);
    *insn_it =
        machine_ir_->NewInsn<MovqRegImm>(dst, std::get<uint64_t>(mem_reg_map_[disp].value().value));
  }
}

void LocalGuestContextOptimizer::ReplacePutAndUpdateMap(MachineInsnList& insn_list,
                                                        const MachineInsnList::iterator insn_it) {
  auto* insn = AsMachineInsnX86_64(*insn_it);
  auto disp = insn->disp();

  // region digitalis
  auto access = GetContextAccess(insn);
  // A narrower store does not fully overwrite a wider one -- a 64-bit MOVSD
  // leaves the upper half of a guest vector register slot holding what the
  // earlier 128-bit MOVDQA wrote -- so only drop the earlier store when this
  // one covers every byte of it.
  if (mem_reg_map_[disp].has_value() && mem_reg_map_[disp].value().last_store.has_value() &&
      mem_reg_map_[disp].value().access.size <= access.size) {
    // endregion digitalis
    // Remove the last store instruction.
    auto last_store_it = mem_reg_map_[disp].value().last_store.value();
    insn_list.erase(last_store_it);
  }

  MappedValue new_value;
  if (insn->opcode() == kMachineOpMovqMemBaseDispImm) {
    new_value = insn->imm();
  } else {
    new_value = insn->RegAt(1);
  }
  // region digitalis
  mem_reg_map_[disp] = {new_value, {insn_it}, access};
  // endregion digitalis
}

}  // namespace

void RemoveLocalGuestContextAccesses(x86_64::MachineIR* machine_ir,
                                     const OptimizeLocalParams& params) {
  LocalGuestContextOptimizer optimizer(machine_ir);
  optimizer.RemoveLocalGuestContextAccesses(params);
}

// region digitalis
namespace {

// The continuation of a block that a faulting guest memory access ended: the
// target of its PseudoBranch, when the block's only other successor is the
// recovery block and the target has no other predecessor.
MachineBasicBlock* GetRecoveryContinuation(const MachineBasicBlock* bb) {
  if (bb->is_recovery() || bb->insn_list().empty() ||
      bb->insn_list().back()->opcode() != kMachineOpPseudoBranch || bb->out_edges().size() != 2) {
    return nullptr;
  }
  const auto* target = static_cast<const PseudoBranch*>(bb->insn_list().back())->then_bb();
  MachineBasicBlock* next = nullptr;
  bool has_recovery = false;
  for (auto* edge : bb->out_edges()) {
    if (edge->dst() == target) {
      next = edge->dst();
    } else {
      has_recovery |= edge->dst()->is_recovery();
    }
  }
  if (!next || !has_recovery || next->is_recovery() || next->in_edges().size() != 1) {
    return nullptr;
  }
  return next;
}

// Forwards guest-context reads within one chain of recovery-split blocks. The
// chain is a straight line (each continuation has a single predecessor), so a
// value recorded earlier in it reaches every later instruction unless an
// instruction in between redefines its register or writes the slot.
class RecoverySplitGetForwarder {
 public:
  RecoverySplitGetForwarder(MachineIR* machine_ir, const OptimizeLocalParams& params)
      : machine_ir_(machine_ir),
        params_(params),
        map_(sizeof(CPUState), std::nullopt, machine_ir->arena()),
        optimized_offsets_(sizeof(CPUState), false, machine_ir->arena()),
        optimized_offset_list_(machine_ir->arena()) {}

  void ForwardChain(const ArenaVector<MachineBasicBlock*>& chain);

 private:
  struct MappedValue {
    MachineReg reg;
    ContextAccess access;
    // Instruction count along the chain when the value was recorded.
    size_t position;
    const MachineBasicBlock* bb;
    // Recorded by this pass's own copy rather than by a get or put the local
    // pass also sees.
    bool forwarded;
    // The register holds exactly `access.size` bytes of the slot with the
    // rest zeroed, as a load from memory leaves it.
    bool zero_extended;
  };

  void SelectOffsets(const ArenaVector<MachineBasicBlock*>& chain);
  void InvalidateOverlapping(int64_t begin, int64_t end);
  void InvalidateReg(MachineReg reg);
  void ForwardInsn(const MachineBasicBlock* bb, MachineInsnList::iterator insn_it);

  MachineIR* machine_ir_;
  OptimizeLocalParams params_;
  ArenaVector<std::optional<MappedValue>> map_;
  ArenaVector<bool> optimized_offsets_;
  ArenaVector<size_t> optimized_offset_list_;
  size_t position_ = 0;
};

// Like the local pass, map only the most accessed slots of each class so the
// forwarded values do not crowd out the allocator. Flag-sized (2-byte) slots
// are left to the local pass: the flag fusions read cpu.flags across their
// own entry blocks.
void RecoverySplitGetForwarder::SelectOffsets(const ArenaVector<MachineBasicBlock*>& chain) {
  for (size_t offset : optimized_offset_list_) {
    optimized_offsets_[offset] = false;
    map_[offset] = std::nullopt;
  }
  optimized_offset_list_.clear();

  ArenaVector<int> counts(sizeof(CPUState), 0, machine_ir_->arena());
  for (auto* bb : chain) {
    for (auto* insn : bb->insn_list()) {
      if ((machine_ir_->IsCPUStateGet(insn) || machine_ir_->IsCPUStatePut(insn)) &&
          GetContextAccess(insn).size != 2) {
        counts.at(AsMachineInsnX86_64(insn)->disp())++;
      }
    }
  }
  OffsetCounterMap sorted(machine_ir_->arena());
  for (size_t offset = 0; offset < sizeof(CPUState); offset++) {
    if (counts[offset] > 0) {
      sorted.push_back({offset, counts[offset]});
    }
  }
  std::stable_sort(
      sorted.begin(), sorted.end(), [](auto a, auto b) { return a.second > b.second; });
  size_t general_reg_count = 0;
  size_t simd_reg_count = 0;
  for (auto [offset, unused_count] : sorted) {
    size_t& count = IsSimdOffset(offset) ? simd_reg_count : general_reg_count;
    size_t limit = IsSimdOffset(offset) ? params_.simd_reg_limit : params_.general_reg_limit;
    if (count++ < limit) {
      optimized_offsets_[offset] = true;
      optimized_offset_list_.push_back(offset);
    }
  }
}

void RecoverySplitGetForwarder::InvalidateOverlapping(int64_t begin, int64_t end) {
  for (size_t offset : optimized_offset_list_) {
    auto& entry = map_[offset];
    if (entry.has_value() && static_cast<int64_t>(offset) < end &&
        begin < static_cast<int64_t>(offset + entry.value().access.size)) {
      entry = std::nullopt;
    }
  }
}

void RecoverySplitGetForwarder::InvalidateReg(MachineReg reg) {
  for (size_t offset : optimized_offset_list_) {
    auto& entry = map_[offset];
    if (entry.has_value() && entry.value().reg == reg) {
      entry = std::nullopt;
    }
  }
}

void RecoverySplitGetForwarder::ForwardInsn(const MachineBasicBlock* bb,
                                            MachineInsnList::iterator insn_it) {
  auto* insn = AsMachineInsnX86_64(*insn_it);
  // No guest-context pass models a call as reading or writing guest state;
  // forget everything rather than carry a value across one.
  if (insn->opcode() == kMachineOpCallImm || insn->opcode() == kMachineOpCallImmArg) {
    for (size_t offset : optimized_offset_list_) {
      map_[offset] = std::nullopt;
    }
    return;
  }
  // A redefined register no longer holds the slot it was recorded for (this
  // runs before a get records its own destination).
  for (int i = 0; i < insn->NumRegOperands(); i++) {
    if (insn->RegKindAt(i).IsDef()) {
      InvalidateReg(insn->RegAt(i));
    }
  }

  if (machine_ir_->IsCPUStateGet(insn)) {
    size_t disp = insn->disp();
    auto access = GetContextAccess(insn);
    if (!optimized_offsets_[disp] || access.size == 2) {
      return;
    }
    MachineReg dst = insn->RegAt(0);
    auto& entry = map_[disp];
    if (!entry.has_value() || entry.value().access.is_simd != access.is_simd ||
        entry.value().access.size < access.size) {
      if (dst.IsVReg()) {
        entry = MappedValue{dst, access, position_, bb, false, true};
      }
      return;
    }
    // Within one block the local pass forwards the value later, with a plain
    // copy the allocator can coalesce.
    if (entry.value().bb == bb && !entry.value().forwarded) {
      return;
    }
    // A value carried further keeps its register live across the whole
    // chain: in long straight-line regions the allocator then spills it
    // (unbounded forwarding added hundreds of stack accesses to some hot
    // regions). Full vectors are not carried at all: XMM registers run out
    // first in the vector kernels the loop pass already keeps in registers.
    // Reload instead, and carry the reloaded value on.
    constexpr size_t kMaxForwardDistance = 32;
    constexpr size_t kMaxForwardedSimdSize = 8;
    if (access.is_simd && access.size > kMaxForwardedSimdSize) {
      if (dst.IsVReg()) {
        entry = MappedValue{dst, access, position_, bb, false, true};
      }
      return;
    }
    if (position_ - entry.value().position > kMaxForwardDistance) {
      if (dst.IsVReg()) {
        entry = MappedValue{dst, access, position_, bb, false, true};
      }
      return;
    }
    MachineReg src = entry.value().reg;
    if (access.is_simd && access.size == 8 &&
        !(entry.value().access.size == 8 && entry.value().zero_extended)) {
      // MOVSD from memory zeroes the upper half; the recorded register may
      // hold a full vector (or a scalar put's stale upper half).
      *insn_it = machine_ir_->NewInsn<MovqXRegXReg>(dst, src);
    } else {
      *insn_it = machine_ir_->NewInsn<PseudoCopy>(dst, src, access.size);
    }
    // The copy now holds the slot; carrying it on keeps the source's live
    // range short.
    if (access.size == entry.value().access.size && dst.IsVReg()) {
      entry = MappedValue{dst, access, position_, bb, true, true};
    }
    return;
  }

  if (machine_ir_->IsCPUStatePut(insn)) {
    size_t disp = insn->disp();
    auto access = GetContextAccess(insn);
    InvalidateOverlapping(disp, disp + access.size);
    if (optimized_offsets_[disp] && access.size != 2 &&
        insn->opcode() != kMachineOpMovqMemBaseDispImm && insn->RegAt(1).IsVReg()) {
      map_[disp] = MappedValue{insn->RegAt(1), access, position_, bb, false, false};
    }
    return;
  }

  // Any other access through the state pointer may write guest state in a
  // form the map does not model: forget every slot it could touch.
  for (int i = 0; i < insn->NumRegOperands(); i++) {
    if (insn->RegAt(i) == kCPUStatePointer) {
      constexpr int64_t kMaxAccessSize = 32;
      int64_t disp = static_cast<int32_t>(insn->disp());
      InvalidateOverlapping(disp, disp + kMaxAccessSize);
      int64_t disp2 = static_cast<int32_t>(insn->disp2());
      if (disp2 != 0) {
        InvalidateOverlapping(disp2, disp2 + kMaxAccessSize);
      }
      break;
    }
  }
}

// A 64-bit state access is safe to cross only when all eight bytes
// belong to one integer register. IsCPUStateGet/Put alone also accept
// accesses starting at the packed flags or inside a register.
template <typename State>
bool IsGuardRegisterSlot(size_t disp) {
  constexpr size_t kWidth = sizeof(uint64_t);
  if (disp % kWidth != 0) return false;
  const size_t offset = disp - offsetof(ThreadState, cpu);
  if (sizeof(State::x[0]) == kWidth && (offset - offsetof(State, x)) % kWidth == 0 &&
      offset - offsetof(State, x) < sizeof(State::x)) {
    return true;
  }
  // Some guests keep their stack pointer in the integer register file.
  if constexpr (requires { &State::sp; }) {
    return sizeof(State::sp) == kWidth && offset == offsetof(State, sp);
  }
  return false;
}

bool IsGuardRegisterMove(const berberis::MachineInsn* op, bool store) {
  const auto opcode = store ? kMachineOpMovqMemBaseDispReg : kMachineOpMovqRegMemBaseDisp;
  return op->opcode() == opcode && op->RegAt(store ? 0 : 1) == kCPUStatePointer &&
         op->RegAt(store ? 1 : 0).IsVReg() && !op->recovery_bb() && !op->recovery_pc() &&
         IsGuardRegisterSlot<CPUState>(AsMachineInsnX86_64(op)->disp());
}

// GetRecoveryContinuation already proved that the normal edge is private.
// Only sink into a private fault exit for an ordinary integer load. When
// moving NZCV, a previously sunk integer register store can stay in place.
MachineBasicBlock* GetLoadExit(MachineBasicBlock* bb,
                               MachineInsnList::iterator it,
                               bool allow_saved_x = false) {
  auto* load = *it;
  if ((load->opcode() != kMachineOpMovqRegMemBaseDisp &&
       load->opcode() != kMachineOpMovlRegMemBaseDisp &&
       load->opcode() != kMachineOpMovzxblRegMemBaseDisp &&
       load->opcode() != kMachineOpMovzxwlRegMemBaseDisp) ||
      !load->RegAt(1).IsVReg() || std::next(it) != std::prev(bb->insn_list().end())) {
    return nullptr;
  }
  for (auto* edge : bb->out_edges()) {
    auto* dst = edge->dst();
    if (dst == load->recovery_bb() && dst->is_recovery() && dst->in_edges().size() == 1 &&
        dst->out_edges().empty()) {
      auto& code = dst->insn_list();
      if (code.size() != 1 &&
          !(allow_saved_x && code.size() == 2 &&
            IsGuardRegisterMove(code.front(), /*store=*/true))) {
        continue;
      }
      auto* jump = code.back();
      if (jump->opcode() == kMachineOpPseudoJump &&
          static_cast<PseudoJump*>(jump)->kind() == PseudoJump::Kind::kExitGeneratedCode) {
        return dst;
      }
    }
  }
  return nullptr;
}

// On the two-block integer path there may be no intervening guest access,
// including an operation whose fault recovery is implicit. The only memory
// accesses handled separately below are fixed CPUState slots.
bool IsBranchPutArithmetic(const berberis::MachineInsn* insn) {
  switch (insn->opcode()) {
    case kMachineOpPseudoCopy:
    case kMachineOpPseudoReadFlags:
    case kMachineOpMovlRegReg:
    case kMachineOpMovqRegReg:
    case kMachineOpMovlRegImm:
    case kMachineOpMovqRegImm:
    case kMachineOpAddlRegReg:
    case kMachineOpAddqRegReg:
    case kMachineOpAddlRegImm:
    case kMachineOpAddqRegImm:
    case kMachineOpSublRegReg:
    case kMachineOpSubqRegReg:
    case kMachineOpSublRegImm:
    case kMachineOpSubqRegImm:
    case kMachineOpAndlRegReg:
    case kMachineOpAndqRegReg:
    case kMachineOpAndlRegImm:
    case kMachineOpAndqRegImm:
    case kMachineOpXorlRegImm:
    case kMachineOpTestlRegReg:
    case kMachineOpTestqRegReg:
    case kMachineOpTestlRegImm:
    case kMachineOpTestqRegImm:
      return true;
    default:
      return false;
  }
}

// An address temporary is often overwritten by the load that uses it. Its
// old value must survive a fault but need not hit ThreadState on success.
// RenameVRegs will carry the original value to each recovery exit.
bool SinkLoadPut(MachineIR* ir,
                 std::span<MachineBasicBlock* const> chain,
                 size_t index,
                 MachineInsnList::iterator put,
                 MachineBasicBlock* taken = nullptr) {
  auto* store = *put;
  if (store->opcode() != kMachineOpMovqMemBaseDispReg || !ir->IsCPUStatePut(store) ||
      !store->RegAt(1).IsVReg() || store->recovery_bb() || store->recovery_pc()) {
    return false;
  }
  const auto disp = AsMachineInsnX86_64(store)->disp();
  const size_t offset = disp - offsetof(ThreadState, cpu.x);
  constexpr size_t kWidth = sizeof(uint64_t);
  if (sizeof(CPUState::x[0]) != kWidth || offset >= sizeof(CPUState::x) || offset % kWidth) {
    return false;
  }

  // A guard and its direct successor need just the taken exit. The
  // longer path still requires a load with a private recovery block.
  const bool direct = taken && chain.size() == 2;
  // Do not mutate until the overwrite and every intervening use are known.
  MachineBasicBlock* exits[2];
  size_t count = 0;
  const MachineReg value = store->RegAt(1);
  berberis::MachineInsn** reads[2];
  size_t num_reads = 0;
  auto it = std::next(put);
  constexpr int kMaxDistance = 20;
  for (int n = 0; n < kMaxDistance; ++n) {
    auto* bb = chain[index];
    if (it == bb->insn_list().end()) {
      return false;
    }
    auto* insn = *it;
    if (taken && index == 0 && insn->opcode() == kMachineOpPseudoCondBranch) {
      // SinkGuardedLoadPut checked both edges. A conditional branch
      // consumes flags only and cannot redefine the saved value.
      exits[count++] = taken;
      it = chain[++index]->insn_list().begin();
      continue;
    }
    if (insn->recovery_pc() || insn->opcode() == kMachineOpCallImm ||
        insn->opcode() == kMachineOpCallImmArg || MachineIR::IsControlTransfer(insn)) {
      return false;
    }
    bool touches_state = false;
    for (int i = 0; i < insn->NumRegOperands(); ++i) {
      if (insn->RegAt(i) == value && insn->RegKindAt(i).IsDef()) {
        return false;
      }
      touches_state |= insn->RegAt(i) == kCPUStatePointer;
    }
    if (insn->recovery_bb()) {
      if ((taken && index == 0) || count == std::size(exits) ||
          index + 1 == chain.size() || touches_state) {
        return false;
      }
      auto* exit = GetLoadExit(bb, it);
      if (!exit) {
        return false;
      }
      exits[count++] = exit;
      it = chain[++index]->insn_list().begin();
      continue;
    }
    if (!touches_state) {
      if (insn->has_side_effects() || (direct && !IsBranchPutArithmetic(insn))) {
        return false;
      }
      ++it;
      continue;
    }
    if (!ir->IsCPUStateGet(insn) && !ir->IsCPUStatePut(insn)) {
      return false;
    }
    const auto off = AsMachineInsnX86_64(insn)->disp();
    if (off >= disp + kWidth || off + GetContextAccess(insn).size <= disp) {
      ++it;
      continue;
    }
    // A guard can read the value twice: once to test it, once for the address.
    if (off == disp && insn->opcode() == kMachineOpMovqRegMemBaseDisp &&
        num_reads < (taken ? 2u : 1u) && insn->RegAt(0).IsVReg()) {
      reads[num_reads++] = &*it;
      ++it;
      continue;
    }
    if (off != disp || count == 0 || (taken && count != (direct ? 1u : 2u)) ||
        insn->opcode() != kMachineOpMovqMemBaseDispReg) {
      return false;
    }
    // Keep the existing register assignment and branch layout for
    // unguarded load-to-branch tails. Removing one store there can slow dispersed
    // lookups even when it shortens the successful path.
    if (!taken && bb->insn_list().back()->opcode() == kMachineOpPseudoCondBranch) {
      return false;
    }
    for (size_t j = 0; j < num_reads; ++j) {
      auto** read = reads[j];
      *read = ir->NewInsn<PseudoCopy>((*read)->RegAt(0), value, kWidth);
    }
    for (size_t j = 0; j < count; ++j) {
      exits[j]->insn_list().push_front(j == 0 ? store : ir->CloneInstruction(store));
    }
    return true;
  }
  return false;
}

// CMP/TST can leave a short NZCV materialization before the jump on
// each edge. The saved X register will be written *before* this sequence
// on the private taken edge. Never move or duplicate the flag updates.
bool IsGuardFlagExit(MachineIR* ir, MachineBasicBlock* side) {
  auto& code = side->insn_list();
  if ((code.size() != 3 && code.size() != 4) || !DoesCpuStateHaveFlags()) {
    return false;
  }
  auto* put = *std::prev(code.end(), 2);
  if (put->opcode() != kMachineOpMovwMemBaseDispReg || !ir->IsCPUStatePut(put) ||
      AsMachineInsnX86_64(put)->disp() != GetThreadStateFlagOffset() ||
      !put->RegAt(1).IsVReg() || put->recovery_bb() || put->recovery_pc()) {
    return false;
  }
  // Accept only AND, optional XOR and the 16-bit flag put. The final
  // branch is validated separately, like the bare CBZ/CBNZ exit.
  for (auto it = code.begin(); it != std::prev(code.end(), 2); ++it) {
    auto* op = *it;
    if (op->opcode() != (it == code.begin() ? kMachineOpAndlRegImm : kMachineOpXorlRegImm) ||
        op->RegAt(0) != put->RegAt(1) || op->recovery_bb() || op->recovery_pc()) {
      return false;
    }
  }
  return true;
}

// A checked pointer may be overwritten by its first dereference. On
// success the loaded value supersedes it. Both the direct side exit and
// the load's recovery block must still materialize the original pointer.
void SinkGuardedLoadPut(MachineIR* ir, MachineBasicBlock* load, MachineBasicBlock* next) {
  if (load->in_edges().size() != 1) return;
  auto* guard = load->in_edges()[0]->src();
  if (guard == next || guard->is_recovery() || guard->out_edges().size() != 2 ||
      guard->insn_list().empty()) {
    return;
  }
  auto* last = guard->insn_list().back();
  if (last->opcode() != kMachineOpPseudoCondBranch || last->recovery_bb() ||
      last->recovery_pc() || guard == load || load == next || load == ir->bb_list().front() ||
      next == ir->bb_list().front()) {
    return;
  }
  auto* branch = static_cast<PseudoCondBranch*>(last);
  if (branch->else_bb() != load) return;
  for (auto* edge : guard->out_edges()) {
    auto* side = edge->dst();
    if (side != branch->then_bb()) continue;
    if (side == guard || side == load || side == next || side == ir->bb_list().front() ||
        side->is_recovery() || side->in_edges().size() != 1 ||
        (side->insn_list().size() != 1 && !IsGuardFlagExit(ir, side))) {
      return;
    }
    // Keep the entry guard unchanged. An immediate early-out otherwise
    // pays an extra copy and has to jump over the now-contiguous chain.
    // Restrict the extension to guards on the normal edge of a recovery split.
    if (side->insn_list().size() > 1 &&
        (guard->in_edges().size() != 1 ||
         GetRecoveryContinuation(guard->in_edges().front()->src()) != guard)) {
      return;
    }
    auto* jump = side->insn_list().back();
    if (jump->recovery_bb() || jump->recovery_pc()) return;
    // A shared destination is fine, provided we write on the private
    // edge before the merge. Never insert directly into a shared target.
    if (jump->opcode() != kMachineOpPseudoBranch &&
        (jump->opcode() != kMachineOpPseudoJump ||
         static_cast<PseudoJump*>(jump)->kind() != PseudoJump::Kind::kJumpWithoutPendingSignalsCheck)) {
      return;
    }
    MachineBasicBlock* path[] = {guard, load, next};
    auto& list = guard->insn_list();
    for (auto it = std::prev(list.end()); it != list.begin();) {
      --it;
      if (SinkLoadPut(ir, path, 0, it, side)) {
        list.erase(it);
        return;
      }
    }
    return;
  }
}

// If the very next arithmetic block replaces the whole X register, keep
// its previous value live in a virtual register and materialize it only
// on the other edge. Both destinations must be private. RenameVRegs runs
// afterwards, so edge copies also protect values used by the comparison.
void SinkBranchPut(MachineIR* ir, MachineBasicBlock* guard) {
  auto& list = guard->insn_list();
  if (guard->is_recovery() || guard->out_edges().size() != 2 || list.size() < 2 ||
      list.back()->opcode() != kMachineOpPseudoCondBranch || list.back()->recovery_bb() ||
      list.back()->recovery_pc()) {
    return;
  }
  auto* branch = static_cast<PseudoCondBranch*>(list.back());
  auto* side = guard->out_edges().front()->dst();
  auto* next = guard->out_edges().back()->dst();
  if (side != branch->then_bb()) {
    std::swap(side, next);
  }
  if (side != branch->then_bb() || next != branch->else_bb() || side == next ||
      side == guard || next == guard || side == ir->bb_list().front() ||
      next == ir->bb_list().front() || side->is_recovery() || next->is_recovery() ||
      side->in_edges().size() != 1 || next->in_edges().size() != 1) {
    return;
  }
  MachineBasicBlock* path[] = {guard, next};
  // Carry one recent temporary at most. Do not inspect long blocks in full.
  auto it = std::prev(list.end());
  for (int i = 0; i < 8 && it != list.begin(); ++i) {
    --it;
    if (SinkLoadPut(ir, path, 0, it, side)) {
      list.erase(it);
      return;
    }
  }
}

// A CMP/TST can feed two guarded loads in succession. The first guard's
// NZCV is still needed if its load faults, but both edges of the second
// guard can replace it before it is ever used on the success path.
MachineInsnList::iterator SkipFlagPut(MachineIR* ir,
                                      MachineBasicBlock* bb,
                                      MachineReg packed,
                                      MachineInsnList::iterator it) {
  auto& code = bb->insn_list();
  if (it == code.end() || (*it)->opcode() != kMachineOpAndlRegImm || (*it)->RegAt(0) != packed ||
      (*it)->recovery_bb() || (*it)->recovery_pc()) {
    return code.end();
  }
  ++it;
  if (it != code.end() && (*it)->opcode() == kMachineOpXorlRegImm &&
      (*it)->RegAt(0) == packed && !(*it)->recovery_bb() && !(*it)->recovery_pc()) {
    ++it;
  }
  if (it == code.end() || (*it)->opcode() != kMachineOpMovwMemBaseDispReg ||
      (*it)->RegAt(1) != packed || (*it)->recovery_bb() || (*it)->recovery_pc() ||
      !ir->IsCPUStatePut(*it) || AsMachineInsnX86_64(*it)->disp() != GetThreadStateFlagOffset()) {
    return code.end();
  }
  return std::next(it);
}

MachineReg GuardRawFlags(MachineBasicBlock* guard) {
  auto& code = guard->insn_list();
  if (code.size() < 2 || guard->is_recovery() || guard->out_edges().size() != 2 ||
      code.back()->opcode() != kMachineOpPseudoCondBranch || code.back()->recovery_bb() ||
      code.back()->recovery_pc()) {
    return kInvalidMachineReg;
  }
  auto* read = *std::prev(code.end(), 2);
  if (read->opcode() != kMachineOpPseudoReadFlags || !read->RegAt(0).IsVReg() ||
      read->recovery_bb() || read->recovery_pc()) {
    return kInvalidMachineReg;
  }
  return read->RegAt(0);
}

bool ReplacesGuardFlags(MachineIR* ir, MachineBasicBlock* next, MachineReg old) {
  const auto packed = GuardRawFlags(next);
  auto& code = next->insn_list();
  if (packed == kInvalidMachineReg || packed == old || code.size() > 16) return false;
  for (auto it = code.begin(); it != std::prev(code.end(), 2); ++it) {
    auto* op = *it;
    if (op->recovery_bb() || op->recovery_pc()) return false;
    if (op->opcode() == kMachineOpPseudoReadFlags ||
        (!IsBranchPutArithmetic(op) && !IsGuardRegisterMove(op, /*store=*/false) &&
         !IsGuardRegisterMove(op, /*store=*/true))) {
      return false;
    }
    for (int i = 0; i < op->NumRegOperands(); ++i) {
      if (op->RegAt(i) == old) return false;
    }
  }
  for (auto* edge : next->out_edges()) {
    auto* dst = edge->dst();
    if (dst == next || dst->is_recovery() || dst->in_edges().size() != 1) return false;
    auto it = dst->insn_list().begin();
    // The checked X register can already have been sunk to the taken edge.
    if (it != dst->insn_list().end() && IsGuardRegisterMove(*it, /*store=*/true)) {
      if ((*it)->RegAt(1) == old || (*it)->RegAt(1) == packed) return false;
      ++it;
    }
    if (SkipFlagPut(ir, dst, packed, it) == dst->insn_list().end()) return false;
  }
  return true;
}

// Keep the post-branch packing on the other edge. Move the load edge's
// mask, optional carry inversion and store together, before RenameVRegs
// connects the original raw flags to the private recovery block.
void SinkFaultFlags(MachineIR* ir, MachineBasicBlock* bb) {
  auto& code = bb->insn_list();
  if (code.size() < 6 || code.size() > 12 || bb->in_edges().size() != 1 ||
      code.front()->opcode() != kMachineOpAndlRegImm || bb == ir->bb_list().front()) {
    return;
  }
  auto* next = GetRecoveryContinuation(bb);
  if (!next || next == bb || next == ir->bb_list().front()) return;
  auto* guard = bb->in_edges().front()->src();
  const auto raw = GuardRawFlags(guard);
  if (raw == kInvalidMachineReg || guard == next) return;
  auto end = SkipFlagPut(ir, bb, raw, code.begin());
  if (end == code.end() || !ReplacesGuardFlags(ir, next, raw)) return;
  auto load_it = std::prev(code.end(), 2);
  auto* exit = GetLoadExit(bb, load_it, /*allow_saved_x=*/true);
  if (!exit || (*load_it)->recovery_pc()) return;
  // Restrict the address calculation to GPR copies, a state read and
  // BZHI, which overwrites the EFLAGS previously clobbered by AND/XOR.
  if ((*std::prev(load_it))->opcode() != kMachineOpBzhiqRegRegReg) return;
  for (auto it = end; it != std::prev(code.end()); ++it) {
    auto* op = *it;
    if (it != load_it && (op->recovery_bb() || op->recovery_pc() ||
                          !(op->opcode() == kMachineOpBzhiqRegRegReg ||
                            op->opcode() == kMachineOpPseudoCopy ||
                            op->opcode() == kMachineOpMovqRegImm ||
                            IsGuardRegisterMove(op, /*store=*/false)))) {
      return;
    }
    for (int i = 0; i < op->NumRegOperands(); ++i) {
      if (op->RegAt(i) == raw) return;
    }
  }
  auto& fault = exit->insn_list();
  if (fault.size() == 2 && fault.front()->RegAt(1) == raw) return;
  fault.splice(fault.begin(), code, code.begin(), end);
}

void RecoverySplitGetForwarder::ForwardChain(const ArenaVector<MachineBasicBlock*>& chain) {
  SelectOffsets(chain);
  for (auto* bb : chain) {
    for (auto insn_it = bb->insn_list().begin(); insn_it != bb->insn_list().end(); insn_it++) {
      ForwardInsn(bb, insn_it);
      position_++;
    }
  }
}

}  // namespace

void ForwardGuestContextGetsAcrossRecoverySplits(x86_64::MachineIR* machine_ir,
                                                 const OptimizeLocalParams& params) {
  RecoverySplitGetForwarder forwarder(machine_ir, params);
  ArenaVector<MachineBasicBlock*> chain(machine_ir->arena());
  for (auto* bb : machine_ir->bb_list()) {
    if (bb->in_edges().size() == 1 && GetRecoveryContinuation(bb->in_edges()[0]->src()) == bb) {
      continue;  // Not a chain head: forwarded with its predecessor.
    }
    chain.clear();
    for (auto* link = bb; link != nullptr; link = GetRecoveryContinuation(link)) {
      chain.push_back(link);
    }
    if (chain.size() > 1) {
      forwarder.ForwardChain(chain);
      for (size_t i = 0; i + 1 < chain.size(); ++i) {
        auto& list = chain[i]->insn_list();
        // Prefer the shortest live range and carry at most one extra
        // value per fault edge. A used recovery exit is no longer bare.
        for (auto it = list.end(); it != list.begin();) {
          --it;
          if (SinkLoadPut(machine_ir, chain, i, it)) {
            list.erase(it);
            break;
          }
        }
      }
      SinkGuardedLoadPut(machine_ir, chain[0], chain[1]);
    }
  }
  for (auto* bb : machine_ir->bb_list()) {
    SinkBranchPut(machine_ir, bb);
  }
  if (DoesCpuStateHaveFlags()) {
    for (auto* bb : machine_ir->bb_list()) SinkFaultFlags(machine_ir, bb);
  }
}
// endregion digitalis

}  // namespace berberis::x86_64
