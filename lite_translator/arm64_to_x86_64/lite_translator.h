// Modified by the Droidloom contributors in 2026; see Git history and NOTICE.

/*
 * Copyright (C) 2026 utzcoz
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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_X86_64_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_X86_64_H_

#include "berberis/guest_state/strict_scalar_nan.h"
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "berberis/assembler/common.h"
#include "berberis/assembler/x86_64.h"
#include "berberis/base/bit_util.h"
#include "berberis/base/checks.h"
#include "berberis/base/macros.h"
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/exclusive_monitor.h"
#include "berberis/runtime_primitives/platform.h"

#include "allocator.h"
#include "register_maintainer.h"

namespace berberis {

class LiteTranslator {
 public:
  // Use x86_64::Assembler directly since there is no ARM64-specific MacroAssembler yet.
  using Assembler = x86_64::Assembler;
  using Decoder = Decoder<SemanticsPlayer<LiteTranslator>>;
  using Register = Assembler::Register;
  static constexpr auto no_register = Assembler::no_register;
  using SimdRegister = Assembler::XMMRegister;
  static constexpr auto no_simd_register = Assembler::no_xmm_register;
  using Condition = Assembler::Condition;

  explicit LiteTranslator(MachineCode* machine_code,
                          GuestAddr pc,
                          LiteTranslateParams params = LiteTranslateParams{},
                          const uint32_t* snapshot = nullptr)
      : as_(machine_code),
        success_(true),
        pc_(pc),
        start_pc_(pc),
        snapshot_(snapshot),
        params_(params),
        is_region_end_reached_(false),
        // track whether any SIMD/FP register was allocated.
        // If not, this region can't have dirtied MXCSR exception bits, so the
        // MXCSR -> FPSR mirror at region exit can be elided. Integer-only hot
        // loops (e.g. bionic linker CdEntryMapZip32::AddToMap hash probe) hit
        // 9+ region exits per iteration; eliding the 12-x86-insn mirror saves
        // ~100 host insns per iteration there. Instructions that only move
        // SIMD/FP data (NonRaisingSimdScope) don't count, so a region of
        // integer work plus vector loads, stores and permutes elides it too.
        fp_dirty_(false)
        {}

  //
  // Guest state getters/setters.
  //

  GuestAddr GetInsnAddr() const { return pc_; }

  // For out-of-line lookahead helpers. Callers check the full span against
  // end_pc and the guest page boundary before asking for the first word.
  const uint32_t* InstructionAt(GuestAddr pc) const {
    if (snapshot_) [[unlikely]] return snapshot_ + (pc - start_pc_) / sizeof(uint32_t);
    return ToHostAddr<const uint32_t>(pc);
  }

  void SetLeafPc(GuestAddr pc) {
    // Inlined calls can revisit an address without falling through to it.
    clean_address_ = {};
    pc_ = pc;
  }
  // Take the slow exit with the register/FPSR snapshot at THIS boundary.
  // The inlined fast path neither flushes nor reloads those guest registers.
  void BeginGuardedLeaf(const Arm64LeafRecipe& r) {
    auto* slow = as_.MakeLabel();
    as_.Cmpb({.base = Assembler::rbp, .disp = offsetof(ThreadState, pending_signals_status)},
             kPendingSignalsPresent);
    as_.Jcc(Condition::kEqual, *slow);
    as_.Movq(as_.rax, r.slot);
    as_.Cmpl({.base = as_.rax}, static_cast<int32_t>(r.expected));
    as_.Jcc(Condition::kNotEqual, *slow);
    recovery_exits_.push_back({slow, r.pc, ModifiedMappedRegs(), fp_dirty_,
                               /*interpret=*/false, /*regular_dispatch=*/true});
  }

  // A taken guard leaves the inline path at the callee PC. Save the state
  // before any later leaf or caller instructions modify mapped registers.
  void GuardLeafExit(uint32_t op) {
    const auto reg = GetReg(op & 31);
    if (!success()) return;
    auto* taken = as_.MakeLabel();
    if (op >> 31) {
      as_.Testq(reg, reg);
    } else {
      as_.Testl(reg, reg);
    }
    as_.Jcc((op >> 24) & 1 ? Condition::kNotEqual : Condition::kEqual, *taken);
    const GuestAddr dest = GetInsnAddr() + 4 * ((op >> 5) & 0x7ffffu);
    recovery_exits_.push_back({taken, dest, ModifiedMappedRegs(), fp_dirty_,
                               /*interpret=*/false, /*regular_dispatch=*/true});
  }

  void LeafReturnPoll(GuestAddr pc) {
    auto* slow = as_.MakeLabel();
    as_.Cmpb({.base = Assembler::rbp, .disp = offsetof(ThreadState, pending_signals_status)},
             kPendingSignalsPresent);
    as_.Jcc(Condition::kEqual, *slow);
    recovery_exits_.push_back({slow, pc, ModifiedMappedRegs(), fp_dirty_,
                               /*interpret=*/false, /*regular_dispatch=*/true});
  }

  void IncrementInsnAddr(uint8_t insn_size) { pc_ += insn_size; }

  Register GetReg(uint8_t reg) {
    CHECK_LT(reg, std::size(ThreadState{}.cpu.x));
    // bail early if already in error state (e.g. from Undefined())
    if (!success()) return no_register;
    if (IsRegMappingEnabled()) {
      auto [mapped_reg, is_new_mapping] = GetMappedRegisterOrMap(reg);
      // spill to temp when permanent pool is full
      if (!success()) {
        // Pool full: clear failure and fall through to temp-based load.
        success_ = true;
      } else {
        if (is_new_mapping) {
          int32_t offset = offsetof(ThreadState, cpu.x[0]) + reg * 8;
          as_.Movq(mapped_reg, {.base = Assembler::rbp, .disp = offset});
        }
        return mapped_reg;
      }
    }
    Register result = AllocTempReg();
    int32_t offset = offsetof(ThreadState, cpu.x[0]) + reg * 8;
    as_.Movq(result, {.base = Assembler::rbp, .disp = offset});
    return result;
  }

  // A saved register is often overwritten before it is used. Do not
  // consume a permanent mapping for an unmapped, save-only input.
  void SaveStackPair(unsigned rt, unsigned rt2, int32_t offset) {
    auto input = [this](unsigned reg) -> Register {
      if (gp_maintainer_.IsMapped(reg)) return gp_maintainer_.GetMapped(reg);
      auto tmp = AllocTempReg();
      if (success()) {
        const int32_t disp = offsetof(ThreadState, cpu.x[0]) + reg * 8;
        as_.Movq(tmp, {.base = Assembler::rbp, .disp = disp});
      }
      return tmp;
    };
    const auto sp = GetSp();
    const auto addr = offset ? AddImm(sp, offset) : sp;
    const auto first = input(rt);
    const auto second = input(rt2);
    if (success()) StorePair(Decoder::LoadStoreSize::k64bit, addr, 0, first, second, 8);
  }

  // Signed-offset STP/LDP with the same SP. No writeback; apply TBI after
  // each offset and leave both guest accesses and recovery points intact.
  void StackPairs(const uint32_t* words, unsigned count, bool load) {
    // Five temps fit the permanent mapping allocator's existing reserve.
    Register sp = GetSp();
    Register bits = AllocTempReg();
    Register addr = AllocTempReg();
    Register a = AllocTempReg();
    Register b = AllocTempReg();
    if (!success()) return;
    as_.Movl(bits, 56);
    auto input = [this](unsigned reg, Register tmp) -> Register {
      if (gp_maintainer_.IsMapped(reg)) return gp_maintainer_.GetMapped(reg);
      const int32_t disp = offsetof(ThreadState, cpu.x[0]) + reg * 8;
      as_.Movq(tmp, {.base = Assembler::rbp, .disp = disp});
      return tmp;
    };
    for (unsigned i = 0; i < count; ++i) {
      const uint32_t w = words[i];
      const unsigned rt = w & 31;
      const unsigned rt2 = (w >> 10) & 31;
      const int32_t offset = (static_cast<int32_t>(((w >> 15) & 127) ^ 64) - 64) * 8;
      if (offset) {
        as_.Leaq(addr, {.base = sp, .disp = offset});
        as_.Bzhiq(addr, addr, bits);
      } else {
        as_.Bzhiq(addr, sp, bits);
      }
      if (load) {
        auto* fault = as_.MakeLabel();
        as_.SetRecoveryPoint(fault);
        as_.Movq(a, {.base = addr});
        AddRecoveryExit(fault);
        fault = as_.MakeLabel();
        as_.SetRecoveryPoint(fault);
        as_.Movq(b, {.base = addr, .disp = 8});
        AddRecoveryExit(fault);
        // Commit neither register until both loads have succeeded.
        SetReg(rt, a);
        SetReg(rt2, b);
      } else {
        const auto first = input(rt, a);
        const auto second = input(rt2, b);
        StoreClean(Decoder::LoadStoreSize::k64bit, addr, 0, first);
        StoreClean(Decoder::LoadStoreSize::k64bit, addr, 8, second);
      }
      IncrementInsnAddr(4);
    }
  }

  // MOV Wd, Wm always zero-extends, including a self move. Write a
  // permanent destination directly. A spill still commits all 64 bits.
  void MoveWord(unsigned dst, Register value) {
    auto [out, unused] = GetMappedRegisterOrMap(dst);
    if (success()) {
      as_.Movl(out, value);
      gp_maintainer_.NoticeModified(dst);
      return;
    }
    success_ = true;
    auto word = AllocTempReg();
    if (!success()) return;
    as_.Movl(word, value);
    SetReg(dst, word);
  }

  void SetReg(uint8_t reg, Register value) {
    CHECK_LT(reg, std::size(ThreadState{}.cpu.x));
    // bail early if already in error state (e.g. from Undefined())
    if (!success()) return;
    if (IsRegMappingEnabled()) {
      auto [mapped_reg, _] = GetMappedRegisterOrMap(reg);
      if (success()) {
        as_.Movq(mapped_reg, value);
        gp_maintainer_.NoticeModified(reg);
        return;
      }
      // spill: pool full, write through to ThreadState
      success_ = true;
    }
    int32_t offset = offsetof(ThreadState, cpu.x[0]) + reg * 8;
    as_.Movq({.base = Assembler::rbp, .disp = offset}, value);
  }

  Register GetSp() {
    Register result = AllocTempReg();
    int32_t offset = offsetof(ThreadState, cpu.sp);
    as_.Movq(result, {.base = Assembler::rbp, .disp = offset});
    return result;
  }

  void SetSp(Register value) {
    int32_t offset = offsetof(ThreadState, cpu.sp);
    as_.Movq({.base = Assembler::rbp, .disp = offset}, value);
  }

  [[nodiscard]] Register GetImm(uint64_t imm) {
    Register imm_reg = AllocTempReg();
    as_.Movq(imm_reg, imm);
    return imm_reg;
  }

  [[nodiscard]] Register Copy(Register value) {
    Register result = AllocTempReg();
    as_.Movq(result, value);
    return result;
  }

  void StoreMappedRegs() { StoreMappedRegs(ModifiedMappedRegs()); }

  //
  // Region exit methods.
  //

  void ExitGeneratedCode(GuestAddr target);
  void ExitRegion(GuestAddr target);
  void ExitRegionIndirect(Register target, bool long_return);

  // Binds recovery_label (the fault handler of the memory access just emitted)
  // to an exit to the current guest instruction. The exit stub goes out of
  // line, after the region's last exit (EmitRecoveryExits), so the fault-free
  // path falls through the access instead of jumping over an inline stub after
  // every load and store. The stub flushes the mapped registers modified so
  // far and mirrors MXCSR if FP work happened so far: exactly what an inline
  // ExitGeneratedCode(GetInsnAddr()) at this point would emit.
  void AddRecoveryExit(AssemblerBase::Label* recovery_label) {
    recovery_exits_.push_back({recovery_label, GetInsnAddr(), ModifiedMappedRegs(), fp_dirty_});
  }

  // Emits the stubs AddRecoveryExit deferred. Call once, after the region's
  // final exit, before finalizing the assembler.
  void EmitRecoveryExits();

  // Arm and x86 make different NaNs and the FP lowerings make x86's.
  // - FMAX/FMIN/FMAXNM/FMINNM and their pairwise/across forms: the x86 lowering is wrong for any
  //   NaN source, so such an instruction with a NaN source lane leaves the region before it runs
  //   and runs in the interpreter (Arm's FPProcessNaNs, FPCR.DN).
  // - FDIV and FSQRT, which make a NaN from NaN-free sources (0/0, sqrt(-x)): x86's default NaN
  //   is negative, Arm's positive. After them, an out-of-line stub clears the sign of rd's lanes
  //   that hold x86's default NaN, and resumes. Lanes rd's instruction does not write are zero.
  // Not covered by default (the interpreter is exact; a check after every FADD/FMUL/FMADD cost matmul 25%
  // in two-gear): the sign of NaNs FADD/FSUB/FMUL/FMA make (Inf-Inf, 0*Inf), FPCR.DN and the
  // signalling-before-quiet order of two NaN sources in arithmetic. FP16 is not guarded.
  void FpNaNGuardSources(std::initializer_list<uint8_t> srcs, bool is_double, int lanes);
  void FpNaNGuardResult(uint8_t rd, bool is_double);

  // Mirror host MXCSR cumulative exception bits into emulated_fpsr at ARM FPSR
  // positions. Called from every region-exit path: System V x86_64 ABI lets
  // C++ runtime callees clobber MXCSR exception bits, so the capture must
  // happen here in JIT context, not in the interpreter MRS-FPSR handler.
  void EmitMxcsrToFpsrMirror();

  //
  // Instruction implementations.
  // Each method corresponds to a SemanticsPlayer callback.
  // Unsupported instructions set success_ = false for interpreter fallback.
  //

  void FpDataProc3(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra,
                   uint8_t ftype, bool o1, bool o0) {
    const bool strict = ftype <= 1 && StrictScalarNaN();
    if (strict) FpNaNGuardSources({rn, rm, ra}, ftype == 1, 1);
    FpDataProc3Lowering(rd, rn, rm, ra, ftype, o1, o0);
    if (strict) FpNaNGuardResult(rd, ftype == 1);
  }

  // FP instructions: the lowerings, wrapped in the NaN guards (see FpNaNGuardSources).
  // Lanes per source: scalar 1, vector by Q and the element size.
  static int FpLanes(bool q, bool is_double) { return q ? (is_double ? 2 : 4) : (is_double ? 1 : 2); }
  void FpDataProc1(const Decoder::FpDataProc1Args& args) {
    FpDataProc1Lowering(args);
    if (args.opcode == 0b000011 && args.ftype <= 0b01) FpNaNGuardResult(args.rd, args.ftype == 0b01);  // FSQRT
  }
  void FpDataProc2(const Decoder::FpDataProc2Args& args) {
    if (args.ftype > 0b01) return FpDataProc2Lowering(args);
    if (args.opcode >= 0b0100 && args.opcode <= 0b0111) {  // FMAX, FMIN, FMAXNM, FMINNM
      FpNaNGuardSources({args.rn, args.rm}, args.ftype == 0b01, 1);
    }
    const bool strict = args.opcode <= 3 && StrictScalarNaN();
    if (strict) FpNaNGuardSources({args.rn, args.rm}, args.ftype == 1, 1);
    FpDataProc2Lowering(args);
    if (strict || args.opcode == 1) FpNaNGuardResult(args.rd, args.ftype == 1);
  }
  void AdvSimdThreeSame(const Decoder::AdvSimdThreeSameArgs& args) {
    using O = Decoder::AdvSimdThreeSameOpcode;
    const O op = args.opcode;
    // The pairwise path checks active lanes with integer operations only.
    if (op == O::kFmaxpV || op == O::kFmaxnmpV) return FpPairwiseMinMax(args, true);
    if (op == O::kFminpV || op == O::kFminnmpV) return FpPairwiseMinMax(args, false);
    const bool min_max = op == O::kFmaxV || op == O::kFminV ||
                         op == O::kFmaxnmV || op == O::kFminnmV;
    if (args.is_fp16 || (!min_max && op != O::kFdivV)) return AdvSimdThreeSameLowering(args);
    const bool is_double = args.size & 1;
    if (min_max) FpNaNGuardSources({args.rn, args.rm}, is_double, FpLanes(args.q, is_double));
    AdvSimdThreeSameLowering(args);
    if (op == O::kFdivV) FpNaNGuardResult(args.rd, is_double);
  }
  void CountLeadingDwords(const Decoder::AdvSimdTwoRegMiscArgs& args, bool sign) {
    NonRaisingSimdScope integer(this);
    auto value = AllocTempSimdReg();
    if (!success()) return;
    LoadVReg(value, args.rn);
    if (sign) {
      // CLS counts identical bits below the sign bit. Complement negatives,
      // count leading zeros and subtract one, including all-zero/all-one lanes.
      auto mask = AllocTempSimdReg();
      if (!success()) return;
      as_.Movdqa(mask, value);
      as_.Psrad(mask, int8_t{31});
      as_.Pxor(value, mask);
      as_.Vplzcntd(value, value);
      as_.Pcmpeqd(mask, mask);
      as_.Paddd(value, mask);
    } else {
      as_.Vplzcntd(value, value);
    }
    if (!args.q) MaskLow64(value);
    StoreVReg(args.rd, value);
  }

  void AdvSimdTwoRegMisc(const Decoder::AdvSimdTwoRegMiscArgs& args) {
    using O = Decoder::AdvSimdTwoRegMiscOpcode;
    const bool across_min_max = args.opcode == O::kFmaxv || args.opcode == O::kFminv ||
                               args.opcode == O::kFmaxnmv || args.opcode == O::kFminnmv;
    if (across_min_max && !args.is_fp16) FpNaNGuardSources({args.rn}, /*is_double=*/false, 4);  // .4S
    AdvSimdTwoRegMiscLowering(args);
    if (args.opcode == O::kFsqrtV && !args.is_fp16) FpNaNGuardResult(args.rd, args.size & 1);
  }
  void AdvSimdScalarPairwise(const Decoder::AdvSimdScalarPairwiseArgs& args) {
    using O = Decoder::AdvSimdScalarPairwiseOpcode;
    if (args.opcode == O::kAddp || args.opcode == O::kFaddpScalar || args.is_fp16) {
      return AdvSimdScalarPairwiseLowering(args);
    }
    FpNaNGuardSources({args.rn}, args.size & 1, 2);
    AdvSimdScalarPairwiseLowering(args);
  }

  // integer data-processing, branches, scalar load/store, system handlers (see lite_translator_integer_ctrl.inc).
#include "lite_translator_integer_ctrl.inc"
  // SIMD complex-FP / dot-product / modified-immediate / SIMD load-store handlers (see lite_translator_simd_fp_misc.inc).
#include "lite_translator_simd_fp_misc.inc"
  // scalar floating-point handlers (see lite_translator_fp_scalar.inc).
#include "lite_translator_fp_scalar.inc"
  // SIMD copy (INS/DUP/UMOV/SMOV) handlers (see lite_translator_simd_copy.inc).
#include "lite_translator_simd_copy.inc"
  // SIMD three-same-register vector arithmetic handlers (see lite_translator_simd_three_same.inc).
#include "lite_translator_simd_three_same.inc"
  // SIMD three-different-register, extract, permute, table handlers (see lite_translator_simd_three_diff_perm.inc).
#include "lite_translator_simd_three_diff_perm.inc"
  // cryptographic extension (SHA/SM3/SM4/AES) handlers (see lite_translator_crypto.inc).
#include "lite_translator_crypto.inc"
  // SIMD multi/single structure load/store (LD1/ST1 ...) handlers (see lite_translator_simd_struct_ldst.inc).
#include "lite_translator_simd_struct_ldst.inc"
  // integer carry, one-source, extract, cond-compare, exclusive/atomic handlers (see lite_translator_int_carry_excl.inc).
#include "lite_translator_int_carry_excl.inc"
  // scalar FP data-processing / compare / estimate tables handlers (see lite_translator_fp_dataproc.inc).
#include "lite_translator_fp_dataproc.inc"
  // SIMD two-register-misc vector handlers (see lite_translator_simd_two_reg_misc.inc).
#include "lite_translator_simd_two_reg_misc.inc"
  // SIMD scalar two-register-misc handlers (see lite_translator_simd_scalar_two_reg_misc.inc).
#include "lite_translator_simd_scalar_two_reg_misc.inc"
  // SIMD scalar three-same handlers (see lite_translator_simd_scalar_three_same.inc).
#include "lite_translator_simd_scalar_three_same.inc"
  // SIMD scalar pairwise + shift-by-immediate handlers (see lite_translator_simd_scalar_pairwise_shift.inc).
#include "lite_translator_simd_scalar_pairwise_shift.inc"
  // SIMD by-element (vector + scalar indexed) handlers (see lite_translator_simd_indexed.inc).
#include "lite_translator_simd_indexed.inc"
  //
  // Accessor helpers.
  //

  [[nodiscard]] Assembler* as() { return &as_; }
  [[nodiscard]] bool success() const { return success_; }
  bool is_region_end_reached() const { return is_region_end_reached_; }
  bool needs_fallthrough() const { return !terminal_dispatch_; }

  // Emit a conditional exit directly from the host comparison. The
  // branch does not change EFLAGS. Its stub saves the comparison using
  // the dirty state at this instruction, then polls and dispatches.
  void DeferCmpExit(Condition cc, GuestAddr target) {
    auto* taken = as_.MakeLabel();
    as_.Jcc(cc, *taken);
    recovery_exits_.push_back({taken, target, ModifiedMappedRegs(), fp_dirty_,
                               /*interpret=*/false, /*regular_dispatch=*/true,
                               /*pack_cmp=*/true});
  }

  // The taken branch observes CMP's NZCV. On fall-through the following SUBS
  // replaces those flags, so they can stay in the host flags register.
  void EmitCmpBranchBeforeSubs(unsigned rn, unsigned rm, unsigned cond, GuestAddr target) {
    auto lhs = GetReg(rn);
    auto rhs = GetReg(rm);
    if (!success()) return;
    constexpr Condition not_taken[] = {Condition::kNotEqual, Condition::kEqual,
                                      Condition::kCarry, Condition::kNotCarry};
    as_.Cmpl(lhs, rhs);
    if (params_.allow_dispatch && !params_.enable_self_profiling) {
      DeferCmpExit(not_taken[cond ^ 1], target);
      return;
    }
    auto* cont = as_.MakeLabel();
    as_.Jcc(not_taken[cond], *cont);
    EmitStoreArmNZCV(true);  // taken target observes original CMP flags
    ExitRegion(target);
    as_.Bind(cont);
  }

  static constexpr Condition kSubConditions[] = {
      Condition::kEqual,        Condition::kNotEqual,       // EQ, NE
      Condition::kAboveEqual,   Condition::kBelow,          // CS, CC
      Condition::kNegative,     Condition::kPositiveOrZero, // MI, PL
      Condition::kOverflow,     Condition::kNoOverflow,     // VS, VC
      Condition::kAbove,        Condition::kBelowEqual,     // HI, LS
      Condition::kGreaterEqual, Condition::kLess,           // GE, LT
      Condition::kGreater,      Condition::kLessEqual,      // GT, LE
  };

  // Integer CMP is SUBS to ZR. Use native conditions before packing NZCV,
  // including the reversed borrow and the unsigned HI/LS pair. No guest
  // register or flag may be lost when the next instruction leaves the region.
  void CompareAndConsume(uint32_t cmp, uint32_t next, bool branch, unsigned cond,
                         bool overwrite_on_fallthrough) {
    const auto lhs = GetReg((cmp >> 5) & 31);
    const bool imm = (cmp & (1u << 28)) != 0;  // 0x71... vs 0x6b... (ignoring sf)
    const auto rhs = imm ? no_register : GetReg((cmp >> 16) & 31);
    if (!success()) return;
    auto compare = [&] {
      if (imm) {
        const int32_t n = ((cmp >> 10) & 4095) << ((cmp & (1u << 22)) ? 12 : 0);
        if (cmp >> 31) as_.Cmpq(lhs, n);
        else as_.Cmpl(lhs, n);
      } else {
        if (cmp >> 31) as_.Cmpq(lhs, rhs);
        else as_.Cmpl(lhs, rhs);
      }
    };
    if (branch) {
      const int32_t disp = (static_cast<int32_t>(((next >> 5) & 0x7ffff) ^ 0x40000) -
                            0x40000) * 4;
      const GuestAddr target = GetInsnAddr() + 4 + disp;
      compare();
      if (disp > 0 && params_.allow_dispatch && !params_.enable_self_profiling) {
        DeferCmpExit(kSubConditions[cond], target);
        if (!overwrite_on_fallthrough) EmitStoreArmNZCV(/*is_sub=*/true);
        return;
      }
      // Inline exits still use the inverse condition. Back edges must
      // keep the existing loop poll and both copies of NZCV.
      auto* cont = as_.MakeLabel();
      as_.Jcc(kSubConditions[cond ^ 1], *cont);
      EmitStoreArmNZCV(/*is_sub=*/true);
      if (disp <= 0) is_region_end_reached_ = true;
      ExitRegionOrLoop(target);
      as_.Bind(cont);
      EmitStoreArmNZCV(/*is_sub=*/true);
      return;
    }

    // CSEL, CSINC, CSINV, CSNEG (including CSET/CSETM). Compute the
    // false operand in a temp *before* CMP, so aliases cannot clobber
    // either compare input. CMOV leaves the flags intact for NZCV.
    auto operand = [&](unsigned reg) { return reg == 31 ? GetImm(0) : GetReg(reg); };
    const auto yes = operand((next >> 5) & 31);
    const auto no = operand((next >> 16) & 31);
    const bool wide = (next >> 31) != 0;
    const auto op = static_cast<Decoder::ConditionalSelectOpcode>(
        ((next >> 29) & 2) | ((next >> 10) & 1));
    const auto result = PrepareSelectFalse(op, wide, no);
    if (!success()) return;
    compare();
    if (wide) as_.Cmovq(kSubConditions[cond], result, yes);
    else as_.Cmovl(kSubConditions[cond], result, yes);
    EmitStoreArmNZCV(/*is_sub=*/true);
    SetReg(next & 31, result);
    packed_flags_for_ = pc_ + 8;
  }

  // These integer operations finish with the NZCV store and possibly
  // a GP move. RAX is reserved, never allocated to a guest or temp.
  static constexpr int32_t kConditionBits[] = {
      CPUState::kFlagZero, CPUState::kFlagCarry, CPUState::kFlagNegative, CPUState::kFlagOverflow};
  void KeepPackedFlags() { packed_flags_for_ = pc_ + 4; }
  void ForwardPackedFlagsAcrossMov() {
    if (packed_flags_for_ == pc_) KeepPackedFlags();
  }

  void FreeTempRegs() {
    gp_allocator_.FreeTemps();
    simd_allocator_.FreeTemps();
  }

  // In-region loops (LiteTranslateParams::allow_in_region_loops).
  //
  // An earlier backward-branch inlining (a per-PC label map + local jumps)
  // was removed: it looped without signal checks, and its back-edge variant
  // miscompiled codec loops. Two things make a back-edge safe here:
  //  - every iteration checks pending signals and exits through dispatch when
  //    one is pending, as every region exit does;
  //  - the loop head sees the register state the back-edge leaves. A first
  //    pass records the region's final guest-register mappings, modified set
  //    and fp_dirty_; the looping pass maps and loads all those registers
  //    before the head and marks the modified ones, so no lazy first-use load
  //    re-reads stale ThreadState in a later iteration, and every exit and
  //    recovery stub stores what any iteration may have changed. A back-edge
  //    reached after a new mapping (state differing from the head's) exits.
  struct LoopEntryState {
    GuestAddr end_pc = 0;
    GuestAddr head_pc = 0;
    std::bitset<kNumGuestRegs> mapped;
    std::bitset<kNumGuestRegs> modified;
    bool fp_dirty = false;
  };

  [[nodiscard]] bool saw_local_back_edge() const { return saw_local_back_edge_; }

  [[nodiscard]] LoopEntryState CaptureLoopEntryState() {
    LoopEntryState state;
    for (unsigned i = 0; i < kNumGuestRegs; i++) {
      state.mapped[i] = gp_maintainer_.IsMapped(i);
    }
    state.head_pc = loop_pc_;
    state.end_pc = pc_;
    state.modified = ModifiedMappedRegs();
    state.fp_dirty = fp_dirty_;
    return state;
  }

  // Emit a head only on an actual decoder boundary. The prefix, if
  // present, runs once. The register preload also runs only once.
  bool EmitLoopHead(const LoopEntryState& state);
  bool TryLoopLatch();

  // At most one local backward edge, always with a pending-signal poll.
  void ExitRegionOrLoop(GuestAddr target);

  bool IsRegMappingEnabled() { return params_.enable_reg_mapping; }

  std::bitset<kNumGuestRegs> ModifiedMappedRegs() {
    // Snapshot by value. Recovery exits must keep the state at the faulting instruction.
    return IsRegMappingEnabled() ? gp_maintainer_.Modified() : std::bitset<kNumGuestRegs>{};
  }

  void StoreMappedRegs(const std::bitset<kNumGuestRegs>& modified) {
    static_assert(kNumGuestRegs <= 64);
    for (auto bits = modified.to_ullong(); bits; bits &= bits - 1) {
      const unsigned i = std::countr_zero(bits);
      auto mapped_reg = gp_maintainer_.GetMapped(i);
      int32_t offset = offsetof(ThreadState, cpu.x[0]) + i * 8;
      as_.Movq({.base = Assembler::rbp, .disp = offset}, mapped_reg);
    }
  }

  std::tuple<Register, bool> GetMappedRegisterOrMap(int reg) {
    if (gp_maintainer_.IsMapped(reg)) {
      return {gp_maintainer_.GetMapped(reg), false};
    }
    if (auto alloc_result = gp_allocator_.Alloc()) {
      gp_maintainer_.Map(reg, alloc_result.value());
      if (loop_head_ != nullptr) {
        mapped_after_loop_head_ = true;
      }
      return {alloc_result.value(), true};
    }
    success_ = false;
    return {Assembler::no_register, false};
  }

  Register AllocTempReg() {
    if (auto reg_option = gp_allocator_.AllocTemp()) {
      return reg_option.value();
    }
    success_ = false;
    return Assembler::no_register;
  }

  SimdRegister AllocTempSimdReg() {
    // any SIMD/FP work in the region marks MXCSR as
    // possibly-dirty so the mirror at region exit isn't elided, except in an
    // instruction that only moves data (see NonRaisingSimdScope).
    if (!in_non_raising_simd_insn_) {
      fp_dirty_ = true;
    }
    if (auto reg_option = simd_allocator_.AllocTemp()) {
      return reg_option.value();
    }
    success_ = false;
    return Assembler::no_xmm_register;
  }

  // Byte offset of guest vector register v within ThreadState.
  static constexpr int32_t VRegOffset(unsigned v) {
    return static_cast<int32_t>(offsetof(ThreadState, cpu.v[0]) + v * sizeof(__uint128_t));
  }
  // Load/store a full 128-bit guest vector register.
  void LoadVReg(SimdRegister xmm, unsigned v) {
    as_.Movdqu(xmm, {.base = Assembler::rbp, .disp = VRegOffset(v)});
  }
  void StoreVReg(unsigned v, SimdRegister xmm) {
    as_.Movdqu({.base = Assembler::rbp, .disp = VRegOffset(v)}, xmm);
  }
  // Number of guest instructions consumed, or zero to decode normally.
  unsigned TryFpRun(uint32_t first);

  // Forward just the preceding straight-line arithmetic result into
  // the first XMM operand of the next instruction. Each translator (and
  // loop pass) starts empty. Keep every ThreadState store for side exits.
  // Never publish a result with a post-store fixup, e.g. FDIV's NaN path.
  enum class FpShape : uint8_t { kSingle, kDouble, kVector };
  struct FpResult {
    GuestAddr next_pc;
    SimdRegister reg;
    unsigned v;
    FpShape shape;
  };
  FpResult last_fp_{0, no_simd_register, 0, FpShape::kVector};

  // Must be the first SIMD access of the instruction. The temp allocator
  // may return a different register, in which case reload as usual.
  void LoadFpFirst(SimdRegister dst, unsigned v, FpShape shape) {
    if (last_fp_.next_pc == pc_ && last_fp_.reg == dst &&
        last_fp_.v == v && last_fp_.shape == shape) {
      return;
    }
    if (shape == FpShape::kVector) {
      LoadVReg(dst, v);
    } else if (shape == FpShape::kDouble) {
      as_.Movsd(dst, {.base = Assembler::rbp, .disp = VRegOffset(v)});
    } else {
      as_.Movss(dst, {.base = Assembler::rbp, .disp = VRegOffset(v)});
    }
  }

  void StoreFpResult(unsigned v, SimdRegister src, FpShape shape) {
    StoreVReg(v, src);
    last_fp_ = {pc_ + 4, src, v, shape};
  }

  // Zero the upper 64 bits (Q=0 / D-register semantics).
  void MaskLow64(SimdRegister xmm) {
    // SSE2 MOVQ xmm, xmm keeps the low qword and clears the high qword.
    as_.Movq(xmm, xmm);
  }

  // Shared RDX/RCX spill scaffolding for UDIV/SDIV. Both hand-place the
  // dividend in RDX:RAX and must preserve RDX — and RCX when the guest divisor
  // maps to RDX — across the host DIV/IDIV. ARM {U,S}DIV return 0 for a zero
  // divisor (x86 DIV/IDIV fault), so both check the divisor first. kSigned
  // selects IDIV + CQO/CDQ sign-extension and the INT_MIN/-1 special case (ARM
  // returns INT_MIN where x86 IDIV faults); the unsigned path zero-extends RDX
  // and skips that case. The emitted instruction sequence is identical to the
  // former per-opcode hand-written bodies.
  template <bool kSigned>
  void EmitDivCommon(Register res, Register src1, Register src2, bool is_64bit) {
    constexpr int32_t kSlot = sizeof(uint64_t);
    Assembler::Label* zero = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();
    as_.Subq(Assembler::rsp, kSlot);
    as_.Movq({.base = Assembler::rsp}, Assembler::rdx);  // save rdx (clobbered by DIV/IDIV)
    // If src2 is rdx, save rcx and use it as the divisor, since rdx is
    // clobbered below. The rcx SAVE must happen BEFORE the divide-by-zero (and,
    // for signed, the src2==-1) branch so the stack stays balanced on those
    // paths too: the `done` block always restores rcx when src2==rdx, so a save
    // that only ran on the divide path would leave the other paths popping a
    // phantom slot (corrupting rcx/rdx and unbalancing rsp).
    if (src2 == Assembler::rdx) {
      as_.Subq(Assembler::rsp, kSlot);
      as_.Movq({.base = Assembler::rsp}, Assembler::rcx);  // save rcx
    }
    if (is_64bit) {
      as_.Testq(src2, src2);
    } else {
      as_.Testl(src2, src2);
    }
    as_.Jcc(Condition::kEqual, *zero);
    if (kSigned) {
      // INT_MIN / -1: ARM64 returns INT_MIN, x86_64 IDIV faults.
      Assembler::Label* do_div = as_.MakeLabel();
      if (is_64bit) {
        as_.Cmpq(src2, static_cast<int32_t>(-1));
      } else {
        as_.Cmpl(src2, static_cast<int32_t>(-1));
      }
      as_.Jcc(Condition::kNotEqual, *do_div);
      // src2 == -1: result = -src1 (which equals INT_MIN for INT_MIN input).
      if (is_64bit) {
        as_.Movq(res, src1);
        as_.Negq(res);
      } else {
        as_.Movl(res, src1);
        as_.Negl(res);
      }
      as_.Jmp(*done);
      as_.Bind(do_div);
    }
    // {RDX:RAX (unsigned) or sign-extended src1} / divisor → quotient in RAX.
    // Move src1 to rax BEFORE clobbering rcx/rdx (src1 might be rcx or rdx).
    as_.Movq(Assembler::rax, src1);
    // Now that src1 is safely in rax, copy the divisor out of rdx into rcx.
    if (src2 == Assembler::rdx) {
      as_.Movq(Assembler::rcx, Assembler::rdx);
    }
    if (kSigned) {
      if (is_64bit) {
        as_.Cqo();
        as_.Idivq(src2 == Assembler::rdx ? Assembler::rcx : src2);
      } else {
        as_.Cdq();
        as_.Idivl(src2 == Assembler::rdx ? Assembler::rcx : src2);
      }
    } else {
      as_.Xorl(Assembler::rdx, Assembler::rdx);
      if (is_64bit) {
        as_.Divq(src2 == Assembler::rdx ? Assembler::rcx : src2);
      } else {
        as_.Divl(src2 == Assembler::rdx ? Assembler::rcx : src2);
      }
    }
    as_.Movq(res, Assembler::rax);
    as_.Jmp(*done);
    as_.Bind(zero);
    as_.Xorl(res, res);
    as_.Bind(done);
    // Restore rcx if we saved it (src2==rdx case).
    if (src2 == Assembler::rdx) {
      if (res != Assembler::rcx) {
        as_.Movq(Assembler::rcx, {.base = Assembler::rsp});
      }
      as_.Addq(Assembler::rsp, kSlot);  // pop rcx slot
    }
    if (res == Assembler::rdx) {
      as_.Addq(Assembler::rsp, kSlot);  // discard saved rdx
    } else {
      as_.Movq(Assembler::rdx, {.base = Assembler::rsp});
      as_.Addq(Assembler::rsp, kSlot);  // restore rdx
    }
  }

  // 8-bit widen-multiply: computes the per-lane byte product of xn and xm,
  // leaving the low-8-bit-truncated result in xn. x86 has no PMULLB, so each
  // 8 bytes is widened to 16-bit words (low + high half separately), PMULLW'd,
  // masked to the low byte of each word (so PACKUSWB doesn't saturate), then
  // packed. Clobbers xm and allocates two SIMD temps. Returns false (with
  // success_ already cleared) if the temp pool is exhausted; the caller must
  // Undefined()/return without emitting more.
  [[nodiscard]] bool EmitByteMulWiden(SimdRegister xn, SimdRegister xm) {
    SimdRegister xn_hi = AllocTempSimdReg();
    SimdRegister xm_hi = AllocTempSimdReg();
    if (!success()) {
      return false;
    }
    as_.Movdqa(xn_hi, xn);
    as_.Movdqa(xm_hi, xm);
    as_.Psrldq(xn_hi, int8_t{8});
    as_.Psrldq(xm_hi, int8_t{8});
    as_.Pmovzxbw(xn, xn);
    as_.Pmovzxbw(xm, xm);
    as_.Pmovzxbw(xn_hi, xn_hi);
    as_.Pmovzxbw(xm_hi, xm_hi);
    as_.Pmullw(xn, xm);
    as_.Pmullw(xn_hi, xm_hi);
    // Reuse xm as the 0x00FF×8 mask: PCMPEQB writes all-ones, PSRLW 8
    // clears the high byte of each 16-bit lane.
    as_.Pcmpeqb(xm, xm);
    as_.Psrlw(xm, int8_t{8});
    as_.Pand(xn, xm);
    as_.Pand(xn_hi, xm);
    as_.Packuswb(xn, xn_hi);
    return true;
  }

  // explicit marker for FP-affecting paths that don't go
  // through AllocTempSimdReg (e.g. a future scalar FP path that directly uses
  // a fixed XMM register). Currently unused; kept for forward use.
  void MarkFpDirty() { fp_dirty_ = true; }

  // Wraps the translation of an instruction whose host lowering only moves
  // data: SIMD/FP loads and stores, lane and register moves, immediates,
  // permutes, EXT and TBL. None of the x86 instructions these emit (moves,
  // inserts and extracts, shuffles, integer packs/compares/logic) can set an
  // MXCSR exception flag, so their temp SIMD registers leave the region's
  // FP-dirty bit alone. A region that does nothing else keeps the
  // MXCSR -> FPSR mirror elided, like an integer-only region. Instructions
  // that can raise (FP arithmetic, compares, conversions, rounding) must not
  // use this scope.
  class NonRaisingSimdScope {
   public:
    // `active` false makes the scope a no-op, for handlers where only some
    // encodings just move data.
    explicit NonRaisingSimdScope(LiteTranslator* translator, bool active = true)
        : translator_(translator), saved_(translator->in_non_raising_simd_insn_) {
      translator_->in_non_raising_simd_insn_ = saved_ || active;
    }
    ~NonRaisingSimdScope() { translator_->in_non_raising_simd_insn_ = saved_; }
    NonRaisingSimdScope(const NonRaisingSimdScope&) = delete;
    NonRaisingSimdScope& operator=(const NonRaisingSimdScope&) = delete;

   private:
    LiteTranslator* translator_;
    bool saved_;
  };
  bool fp_dirty() const { return fp_dirty_; }

 private:
  // Helper: extract ARM64 NZCV flags from x86_64 EFLAGS after ADD/SUB.
  //
  // x86_64 LAHF stores flags into AH with bit positions that happen to match
  // the ARM64 flag word layout:
  //   AX[15] = SF = ARM64 N    AX[14] = ZF = ARM64 Z    AX[8] = CF = ARM64 C
  // ARM64 V (overflow) at bit 0 is extracted via SETO.
  //
  // For SUB, ARM64 C = !x86_CF (ARM64 uses inverted borrow), so invert CF before LAHF.
  // use AL for overflow (avoids clobbering rcx in allocator pool).
  // LAHF stores SF|ZF|CF to AH (bits 8-15). SETCC OF stores to AL (bits 0-7).
  // AND kFlagsNZCVMask keeps N(bit15), Z(bit14), C(bit8), V(bit0). No rcx save/restore needed.
  void EmitStoreArmNZCV(bool is_sub) {
    // CMC only changes CF. In particular OF remains available for SETO.
    if (is_sub) as_.Cmc();
    as_.Lahf();
    as_.Setcc(Condition::kOverflow, Assembler::rax);
    as_.Andl(Assembler::rax, static_cast<int32_t>(kFlagsNZCVMask));
    int32_t flags_offset = offsetof(ThreadState, cpu.flags);
    as_.Movw({.base = Assembler::rbp, .disp = flags_offset}, Assembler::rax);
  }

  // Emit a jump to `not_met` when the ARM64 condition `cond` is NOT satisfied
  // by the current NZCV in ThreadState.cpu.flags. Used by B.cond and
  // CCMP/CCMN when a native comparison or a packed test is unavailable.
  //
  // Single-bit conditions test cpu.flags in memory directly (Btw on
  // [rbp+flags]) and allocate no scratch register, keeping the hot branch path
  // off the GP pool (less register pressure -> fewer early region exits). Only
  // the N==V comparisons (GE/LT/GT/LE) load flags into a scratch for the XOR.
  // ARM flag bit positions in cpu.flags: N=15, Z=14, C=8, V=0. Btw sets CF to
  // the tested bit, so the Jcc polarity mirrors the previous Btl-on-register
  // form exactly.
  void EmitJumpIfCondNotMet(Decoder::Condition cond, const Assembler::Label& not_met) {
    const int32_t f = offsetof(ThreadState, cpu.flags);
    // (N xor V) in CF, then jump to not_met with the given polarity. Used by
    // the signed comparisons; needs flags in a scratch for the XOR.
    auto emit_n_xor_v = [&](Condition jump_when) {
      Register flags_reg = AllocTempReg();
      as_.Movzxwl(flags_reg, {.base = Assembler::rbp, .disp = f});
      Register tmp = AllocTempReg();
      as_.Movl(tmp, flags_reg);
      as_.Shrl(tmp, kFlagNegativeBit);  // N -> bit 0
      as_.Xorl(tmp, flags_reg);                // bit 0 = N ^ V
      as_.Btl(tmp, kFlagOverflowBit);    // CF = N ^ V
      as_.Jcc(jump_when, not_met);
    };
    switch (cond) {
      case Decoder::Condition::kEq:  // Z==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kNe:  // Z==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kCs:  // C==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kCc:  // C==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kMi:  // N==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagNegativeBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kPl:  // N==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagNegativeBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kVs:  // V==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagOverflowBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kVc:  // V==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagOverflowBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kHi:  // C==1 && Z==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kNotCarry, not_met);  // C==0 -> not met
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, not_met);     // Z==1 -> not met
        break;
      case Decoder::Condition::kLs: {  // C==0 || Z==1
        Assembler::Label* met = as_.MakeLabel();
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kNotCarry, *met);     // C==0 -> met
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kNotCarry, not_met);  // C==1 && Z==0 -> not met
        as_.Bind(met);
        break;
      }
      case Decoder::Condition::kGe:  // N==V
        emit_n_xor_v(Condition::kCarry);         // N!=V -> not met
        break;
      case Decoder::Condition::kLt:  // N!=V
        emit_n_xor_v(Condition::kNotCarry);      // N==V -> not met
        break;
      case Decoder::Condition::kGt:  // Z==0 && N==V
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, not_met);     // Z==1 -> not met
        emit_n_xor_v(Condition::kCarry);         // N!=V -> not met
        break;
      case Decoder::Condition::kLe: {  // Z==1 || N!=V
        Assembler::Label* met = as_.MakeLabel();
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, *met);        // Z==1 -> met
        emit_n_xor_v(Condition::kNotCarry);      // Z==0 && N==V -> not met
        as_.Bind(met);
        break;
      }
      case Decoder::Condition::kAl:
      case Decoder::Condition::kNv:
        // Always met: emit nothing.
        break;
    }
  }

  // emit ARM FP-compare NZCV from x86 UCOMIS flags.
  //
  // UCOMISS/UCOMISD set ZF/PF/CF and leave SF/OF untouched, so the integer
  // EmitStoreArmNZCV path (which copies SF into ARM N and OF into ARM V)
  // produced random N and V.  Map the four ordered outcomes by jump-table:
  //   x86 ZF PF CF   ARM NZCV (bit15 N, bit14 Z, bit8 C, bit0 V)   value
  //   gt:  0 0 0  -> 0 0 1 0                                       0x0100
  //   lt:  0 0 1  -> 1 0 0 0                                       0x8000
  //   eq:  1 0 0  -> 0 1 1 0                                       0x4100
  //   uo:  1 1 1  -> 0 0 1 1                                       0x0101
  // The Movl-imm sequence below preserves EFLAGS (MOV doesn't touch them),
  // so the Jcc reads UCOMISS's flags directly.
  void EmitStoreArmFpNZCV() {
    Assembler::Label* uo_label = as_.MakeLabel();
    Assembler::Label* eq_label = as_.MakeLabel();
    Assembler::Label* lt_label = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();

    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpGreater));  // gt (default)
    as_.Jcc(Condition::kParityEven, *uo_label);  // PF=1 -> unordered (NaN)
    as_.Jcc(Condition::kEqual, *eq_label);       // ZF=1 (PF=0) -> equal
    as_.Jcc(Condition::kBelow, *lt_label);       // CF=1 -> less
    as_.Jmp(*done);                              // else gt

    as_.Bind(lt_label);
    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpLess));
    as_.Jmp(*done);

    as_.Bind(eq_label);
    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpEqual));
    as_.Jmp(*done);

    as_.Bind(uo_label);
    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpUnordered));

    as_.Bind(done);
    int32_t flags_offset = offsetof(ThreadState, cpu.flags);
    as_.Movw({.base = Assembler::rbp, .disp = flags_offset}, Assembler::rax);
  }

  // Helper: emit shift of src into dst by a compile-time constant amount.
  void EmitShift(Register dst, Register src, Decoder::ShiftType shift_type,
                 uint8_t shift_amount, bool is_64bit) {
    if (is_64bit) {
      as_.Movq(dst, src);
      if (shift_amount == 0) return;
      switch (shift_type) {
        case Decoder::ShiftType::kLsl:
          as_.Shlq(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kLsr:
          as_.Shrq(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kAsr:
          as_.Sarq(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kRor:
          as_.Rorq(dst, static_cast<int8_t>(shift_amount));
          break;
      }
    } else {
      as_.Movl(dst, src);
      if (shift_amount == 0) return;
      switch (shift_type) {
        case Decoder::ShiftType::kLsl:
          as_.Shll(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kLsr:
          as_.Shrl(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kAsr:
          as_.Sarl(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kRor:
          as_.Rorl(dst, static_cast<int8_t>(shift_amount));
          break;
      }
    }
  }

  Assembler as_;
  bool success_;
  GuestAddr pc_;
  const GuestAddr start_pc_;
  const uint32_t* const snapshot_;
  Allocator<Register> gp_allocator_;
  RegisterFileMaintainer<Register, kNumGuestRegs> gp_maintainer_;
  Allocator<SimdRegister> simd_allocator_;
  const LiteTranslateParams params_;
  bool is_region_end_reached_;
  bool terminal_dispatch_ = false;
  // see constructor comment.
  bool fp_dirty_;
  // Set while a NonRaisingSimdScope is open.
  bool in_non_raising_simd_insn_ = false;
  // Fault exits deferred by AddRecoveryExit, with the state captured at the
  // faulting access, and the interpreter exits of the FP NaN guards.
  struct RecoveryExit {
    AssemblerBase::Label* label;
    GuestAddr pc;
    std::bitset<kNumGuestRegs> modified;
    bool fp_dirty;
    bool interpret = false;
    bool regular_dispatch = false;  // Guard exit, not the interpreter/fault path.
    bool pack_cmp = false;  // Direct Jcc from a CMP, EFLAGS still live.
  };
  // Out-of-line stubs of FpNaNGuardResult, with two free temporaries.
  struct NaNSignFix {
    AssemblerBase::Label* label;
    AssemblerBase::Label* resume;
    SimdRegister t1, t2;
    uint8_t v;
    bool is_double;
  };
  std::vector<NaNSignFix> nan_sign_fixes_;

  std::vector<RecoveryExit> recovery_exits_;
  // Only valid at this exact next guest PC. The sentinel is unaligned.
  GuestAddr packed_flags_for_ = ~GuestAddr{0};
  // In-region loop state (see LoopEntryState).
  Assembler::Label* loop_head_ = nullptr;
  bool mapped_after_loop_head_ = false;
  bool saw_local_back_edge_ = false;

  // Only valid for a bounded loop ending in CMP or an in-place
  // SUBS, optionally followed by an independent pointer increment.
  struct LoopFlags {
    GuestAddr pc = 0;
    uint8_t count = 0;
    uint8_t lhs = 0;
    uint8_t rhs = 0;
    uint8_t ptr = 0;
    uint8_t cond = 0;
    int32_t delta = 0;
    int32_t stride = 0;
    bool compare = false;
    bool wide = false;
    bool loads = false;
  } latch_;
  // At an interior loop head the prefix has already mapped all operands.
  // The first load can reuse AL as the BZHI count. Bit 8, ignored by BZHI,
  // distinguishes a taken back edge from the first iteration on a fault.
  static constexpr int32_t kLoopTbiBits = 56;
  static constexpr int32_t kLoopBackEdge = 1 << 8;
  bool ReuseLoopTbiCount() const {
    return latch_.loads && loop_pc_ != start_pc_ && host_platform::kHasBMI2;
  }
  bool latch_emitted_ = false;
  void CheckLatch(GuestAddr end);
  void RebuildLoopFlags();
  GuestAddr loop_pc_ = 0;
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_X86_64_H_
