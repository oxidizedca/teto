/*
 * Copyright (C) 2021 The Android Open Source Project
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

#include "berberis/backend/x86_64/code_gen.h"

#include <iterator>
#include <utility>

#include "berberis/assembler/machine_code.h"
#include "berberis/backend/code_emitter.h"
#include "berberis/backend/common/machine_ir_opt.h"
#include "berberis/backend/common/reg_alloc.h"
#include "berberis/backend/x86_64/insn_folding.h"
#include "berberis/backend/x86_64/local_guest_context_optimizer.h"
#include "berberis/backend/x86_64/loop_guest_context_optimizer.h"
#include "berberis/backend/x86_64/machine_ir.h"
#include "berberis/backend/x86_64/machine_ir_check.h"
#include "berberis/backend/x86_64/machine_ir_opt.h"
#include "berberis/backend/x86_64/read_flags_optimizer.h"
// region digitalis
#include "berberis/backend/x86_64/place_blocks_before_branch_targets.h"
#include "berberis/backend/x86_64/remove_nop_reg_moves.h"
#include "berberis/backend/x86_64/use_lea_for_copied_adds.h"
#include "berberis/backend/x86_64/use_vex_three_operand_forms.h"
// endregion
#include "berberis/backend/x86_64/rename_copy_uses.h"
#include "berberis/backend/x86_64/rename_vregs.h"
#include "berberis/base/checks.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/tracing.h"
// region digitalis
#include "berberis/runtime_primitives/platform.h"
// endregion

namespace berberis::x86_64 {

namespace {

// After allocation, LAHF + SETO overwrite AX. On the path to the next
// comparison, prove that neither byte is observed before another complete
// overwrite. Accept only register arithmetic and non-faulting state accesses.
// In particular, a recovery edge must never see a different register image.
bool ReplacesPackedFlags(const MachineBasicBlock* bb) {
  unsigned remaining = 8;
  for (const auto* insn : bb->insn_list()) {
    if (remaining-- == 0 || insn->recovery_bb() || insn->recovery_pc()) {
      return false;
    }
    switch (insn->opcode()) {
      case kMachineOpPseudoReadFlags:
        return insn->RegAt(0) == MachineRegs::kRAX;
      case kMachineOpPseudoCopy:
        // A live X value across a guard can require a scratch copy before
        // the next comparison. A hard GPR copy emits only a register MOV.
        // The common check below excludes every copy involving RAX.
        if (!insn->RegAt(0).IsHardReg() || !insn->RegAt(1).IsHardReg() ||
            !IsGReg(insn->RegAt(0)) || !IsGReg(insn->RegAt(1))) {
          return false;
        }
        break;
      case kMachineOpMovlRegMemBaseDisp:
      case kMachineOpMovqRegMemBaseDisp:
        if (insn->RegAt(1) != kMachineRegRBP) {
          return false;
        }
        break;
      case kMachineOpMovlMemBaseDispReg:
      case kMachineOpMovqMemBaseDispReg:
        if (insn->RegAt(0) != kMachineRegRBP) {
          return false;
        }
        break;
      case kMachineOpLeaqRegMemBaseDisp:
      case kMachineOpLeaqRegMemBaseIndexDisp:
      case kMachineOpAddlRegReg:
      case kMachineOpAddqRegReg:
      case kMachineOpAddlRegImm:
      case kMachineOpAddqRegImm:
      case kMachineOpAndlRegImm:
      case kMachineOpAndqRegImm:
      case kMachineOpAndlRegReg:
      case kMachineOpAndqRegReg:
      case kMachineOpMovlRegReg:
      case kMachineOpMovqRegReg:
      case kMachineOpMovlRegImm:
      case kMachineOpMovqRegImm:
      case kMachineOpSublRegImm:
      case kMachineOpSubqRegImm:
      case kMachineOpSublRegReg:
      case kMachineOpSubqRegReg:
        break;
      default:
        return false;
    }
    for (int i = 0; i < insn->NumRegOperands(); ++i) {
      if (insn->RegAt(i) == MachineRegs::kRAX) {
        return false;
      }
    }
  }
  return false;
}

// The only instruction crossed is a Jcc (possibly followed by JMP).
// Both leave EFLAGS intact. Do this last so no allocator, edge copies or
// layout changes can introduce a clobber. No new live virtual registers.
void SinkBranchFlags(MachineIR* ir) {
  auto& blocks = ir->bb_list();
  for (auto it = blocks.begin(); it != blocks.end(); ++it) {
    auto* bb = *it;
    auto& code = bb->insn_list();
    if (bb->is_recovery() || code.size() < 2 || bb->out_edges().size() != 2 ||
        code.back()->opcode() != kMachineOpPseudoCondBranch) {
      continue;
    }
    auto read = std::prev(code.end(), 2);
    if ((*read)->opcode() != kMachineOpPseudoReadFlags ||
        (*read)->RegAt(0) != MachineRegs::kRAX || (*read)->RegAt(1) != kMachineRegFLAGS ||
        (*read)->recovery_bb() || (*read)->recovery_pc()) {
      continue;
    }
    const auto* branch = static_cast<const PseudoCondBranch*>(code.back());
    auto* taken = bb->out_edges().front()->dst();
    auto* next = bb->out_edges().back()->dst();
    if (taken != branch->then_bb()) {
      std::swap(taken, next);
    }
    if (taken != branch->then_bb() || next != branch->else_bb() || taken == next ||
        taken == bb || next == bb || taken == blocks.front() || next == blocks.front() ||
        taken->is_recovery() || next->is_recovery() || taken->in_edges().size() != 1 ||
        next->in_edges().size() != 1) {
      continue;
    }
    if (ReplacesPackedFlags(next)) {
      taken->insn_list().splice(taken->insn_list().begin(), code, read);
    } else {
      // A guarded load must retain the original packed flags before
      // the branch. Keep the normal path contiguous when the private
      // side exit saves a GPR and the continuation can fault.
      auto& side = taken->insn_list();
      auto& path = next->insn_list();
      if (side.empty() || side.front()->opcode() != kMachineOpMovqMemBaseDispReg ||
          side.front()->RegAt(0) != kMachineRegRBP || path.size() < 2 ||
          !(*std::prev(path.end(), 2))->recovery_bb()) {
        continue;
      }
    }
    // Keep a chain contiguous if the only intervening block is a
    // private save-and-jump stub that already needs an explicit jump.
    auto after = std::next(it);
    if (after != blocks.end() && *after == taken && std::next(after) != blocks.end() &&
        *std::next(after) == next && taken->insn_list().size() <= 6 &&
        taken->insn_list().back()->opcode() == kMachineOpPseudoBranch &&
        taken->out_edges().size() == 1 && taken->out_edges().front()->dst() != next) {
      blocks.splice(blocks.end(), blocks, after);
    }
  }
}

}  // namespace

void GenCode(MachineIR* machine_ir, MachineCode* machine_code, const GenCodeParams& params) {
  // region digitalis
  // MachineIR validation costs a full IR walk per translation; production
  // images opt out via ro.berberis.flags=disable-ir-check, while host tests
  // (no flags configured) always validate.
  if (!IsConfigFlagSet(kDisableIrCheck)) {
    // endregion
    CHECK_EQ(CheckMachineIR(*machine_ir), kMachineIRCheckSuccess);
    // region digitalis
  }
  // endregion
  if (IsConfigFlagSet(kVerboseTranslation) || IsConfigFlagSet(kPrintIRs)) {
    TRACE("MachineIR before optimizations {\n");
    TRACE("%s", machine_ir->GetDebugString().c_str());
    TRACE("}\n\n");
  }

  // Required unconditionally by RenameVRegs.
  RemoveCriticalEdges(machine_ir);

  if (!IsConfigFlagSet(kDisableHeavyOptimizations)) {
    MoveColdBlocksToEnd(machine_ir);
    RemoveLoopGuestContextAccesses(machine_ir);
    // region digitalis
    // Values the local pass cannot carry past the end of a recovery split.
    ForwardGuestContextGetsAcrossRecoverySplits(machine_ir);
    // endregion digitalis
  }

  // Required unconditionally for the correct work of AllocRegs.
  RenameVRegs(machine_ir);

  if (!IsConfigFlagSet(kDisableHeavyOptimizations)) {
    RemoveLocalGuestContextAccesses(machine_ir);
    RemoveRedundantPut(machine_ir);
    FoldInsns(machine_ir);
    // Call this after all phases that create copy instructions.
    RenameCopyUses(machine_ir);
    RemoveDeadCode(machine_ir);
    FoldWriteFlags(machine_ir);
    // TODO(369881234): Re-enable after root causing and fixing the crash.
    // OptimizeReadFlags(machine_ir);
    // region digitalis
    if (host_platform::kHasAVX) {
      UseVexThreeOperandForms(machine_ir);
    }
    UseLeaForCopiedAdds(machine_ir);
    // endregion
  }

  AllocRegs(machine_ir);

  if (!IsConfigFlagSet(kDisableHeavyOptimizations)) {
    RemoveNopPseudoCopy(machine_ir);
    // region digitalis
    RemoveNopRegMoves(machine_ir);
    // endregion
    x86_64::RemoveForwarderBlocks(machine_ir);
    // region digitalis
    PlaceBlocksBeforeBranchTargets(machine_ir);
    SinkBranchFlags(machine_ir);
    // endregion
  }

  // region digitalis
  if (!IsConfigFlagSet(kDisableIrCheck)) {
    // endregion
    CHECK_EQ(CheckMachineIR(*machine_ir), kMachineIRCheckSuccess);
    // region digitalis
  }
  // endregion

  if (IsConfigFlagSet(kVerboseTranslation) || IsConfigFlagSet(kPrintIRs)) {
    TRACE("MachineIR before emit {\n");
    TRACE("%s", machine_ir->GetDebugString().c_str());
    TRACE("}\n\n");
  }

  if (IsConfigFlagSet(kPrintIRsAsDot)) {
    TRACE("MachineIR before emit as Dot {\n");
    TRACE("%s", machine_ir->GetDebugStringAsDot().c_str());
    TRACE("}\n\n");
  }

  if (!params.skip_emit) {
    CodeEmitter emitter(
        machine_code, machine_ir->FrameSize(), machine_ir->NumBasicBlocks(), machine_ir->arena());
    machine_ir->Emit(&emitter);
    emitter.Finalize();
  }
}

}  // namespace berberis::x86_64
