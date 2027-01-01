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

#include "lite_translator.h"

#include <cstddef>
#include <optional>

#include "berberis/base/checks.h"
#include "berberis/base/macros.h"
#include "berberis/code_gen_lib/code_gen_lib.h"
#include "berberis/guest_state/guest_state.h"

namespace berberis {

using Register = LiteTranslator::Register;
using Condition = LiteTranslator::Condition;

namespace {

// A homogeneous straight-line run has no guest memory access, control
// transfer, FPCR change, interpreter exit or post-store NaN fixup.
enum class RunOp : uint8_t { kAdd, kSub, kMul, kMadd, kMsub, kNmadd, kNmsub };
enum class RunShape : uint8_t { kS, kD, k2S, k4S, k2D };

struct FpOp {
  RunOp op;
  RunShape shape;
  uint8_t rd, rn, rm, ra;
};

bool DecodeFpOp(uint32_t w, FpOp& op) {
  op.rd = w & 31;
  op.rn = (w >> 5) & 31;
  op.rm = (w >> 16) & 31;
  op.ra = op.rn;
  const bool wide = w & (1u << 22);
  if ((w & 0xff000000u) == 0x1e000000u) {
    op.shape = wide ? RunShape::kD : RunShape::kS;
    switch (w & 0xffa0fc00u) {
      case 0x1e200800u: op.op = RunOp::kMul; return true;
      case 0x1e202800u: op.op = RunOp::kAdd; return true;
      case 0x1e203800u: op.op = RunOp::kSub; return true;
      default: return false;
    }
  }
  if ((w & 0xff800000u) == 0x1f000000u) {
    if (!host_platform::kHasFMA) return false;
    op.shape = wide ? RunShape::kD : RunShape::kS;
    op.ra = (w >> 10) & 31;
    constexpr RunOp kFused[] = {RunOp::kMadd, RunOp::kMsub, RunOp::kNmadd, RunOp::kNmsub};
    op.op = kFused[((w >> 20) & 2) | ((w >> 15) & 1)];
    return true;
  }
  const bool q = w & (1u << 30);
  if (wide && !q) return false;
  op.shape = wide ? RunShape::k2D : q ? RunShape::k4S : RunShape::k2S;
  switch (w & 0xbfa0fc00u) {
    case 0x0e20d400u: op.op = RunOp::kAdd; return true;
    case 0x0ea0d400u: op.op = RunOp::kSub; return true;
    case 0x2e20dc00u: op.op = RunOp::kMul; return true;
    case 0x0e20cc00u:
    case 0x0ea0cc00u:
      if (!host_platform::kHasFMA) return false;
      op.op = (w & (1u << 23)) ? RunOp::kMsub : RunOp::kMadd;
      op.ra = op.rd;
      return true;
    default: return false;
  }
}

}  // namespace

unsigned LiteTranslator::TryFpRun(uint32_t first) {
  // Use only the captured words. Neither a translation limit nor a 4 KiB
  // page boundary may be crossed, even when just looking ahead.
  FpOp ops[16];
  unsigned count = 0;
  uint32_t used = 0;
  bool reuse = false;
  for (; count < std::size(ops); ++count) {
    const unsigned offset = 4 * count;
    if (offset + 4 > params_.end_pc - pc_ || (pc_ & 4095) + offset > 4092) break;
    const uint32_t word = offset ? *InstructionAt(pc_ + offset) : first;
    auto& op = ops[count];
    if (!DecodeFpOp(word, op) || (count && op.shape != ops[0].shape)) break;
    const uint32_t read = (1u << op.rn) | (1u << op.rm) | (1u << op.ra);
    const uint32_t added = read | (1u << op.rd);
    // Leave one XMM available for destructive aliases of the second
    // operand or of a multiply input. The run owns the temporary pool.
    if (std::popcount(used | added) >= 16) break;
    reuse |= (used & added) != 0;
    used |= added;
  }
  if (count < 2 || !reuse) return 0;

  // No guest FP values survive in host registers past this run. Scalar
  // inputs start with zeroed upper lanes. All outputs have the same shape.
  std::optional<SimdRegister> regs[32];
  std::optional<SimdRegister> scratch;
  const auto shape = ops[0].shape;
  auto input = [&](unsigned v) {
    if (!regs[v]) {
      regs[v] = AllocTempSimdReg();
      if (shape == RunShape::kS) {
        as_.Movss(*regs[v], {.base = as_.rbp, .disp = VRegOffset(v)});
      } else if (shape == RunShape::kD) {
        as_.Movsd(*regs[v], {.base = as_.rbp, .disp = VRegOffset(v)});
      } else {
        LoadVReg(*regs[v], v);
      }
    }
    return *regs[v];
  };
  uint32_t dirty = 0;
  for (unsigned i = 0; i < count; ++i) {
    const auto& op = ops[i];
    const bool fma = op.op >= RunOp::kMadd;
    const auto a = input(op.ra);
    const auto n = input(op.rn);
    const auto m = input(op.rm);
    if (!success()) return count;
    if (op.rd != op.ra) {
      if (op.rd == op.rm || (fma && op.rd == op.rn)) {
        if (!scratch) scratch = AllocTempSimdReg();
        std::swap(regs[op.rd], scratch);
      } else if (!regs[op.rd]) {
        regs[op.rd] = AllocTempSimdReg();
      }
      if (!success()) return count;
      as_.Movdqa(*regs[op.rd], a);
    }
    const auto d = *regs[op.rd];
    // Retain operand order, rounding, signed zeros and FP exception
    // behavior of the regular lowerings. Never turn MUL + ADD into FMA.
    if (fma) {
      if (shape == RunShape::kS) {
        switch (op.op) {
          case RunOp::kMadd: as_.Vfmadd231ss(d, n, m); break;
          case RunOp::kMsub: as_.Vfnmadd231ss(d, n, m); break;
          case RunOp::kNmadd: as_.Vfnmsub231ss(d, n, m); break;
          case RunOp::kNmsub: as_.Vfmsub231ss(d, n, m); break;
          default: break;
        }
      } else if (shape == RunShape::kD) {
        switch (op.op) {
          case RunOp::kMadd: as_.Vfmadd231sd(d, n, m); break;
          case RunOp::kMsub: as_.Vfnmadd231sd(d, n, m); break;
          case RunOp::kNmadd: as_.Vfnmsub231sd(d, n, m); break;
          case RunOp::kNmsub: as_.Vfmsub231sd(d, n, m); break;
          default: break;
        }
      } else if (shape == RunShape::k2D) {
        if (op.op == RunOp::kMadd) as_.Vfmadd231pd(d, n, m);
        else as_.Vfnmadd231pd(d, n, m);
      } else {
        if (op.op == RunOp::kMadd) as_.Vfmadd231ps(d, n, m);
        else as_.Vfnmadd231ps(d, n, m);
      }
    } else if (shape == RunShape::kS) {
      if (op.op == RunOp::kAdd) as_.Addss(d, m);
      else if (op.op == RunOp::kSub) as_.Subss(d, m);
      else as_.Mulss(d, m);
    } else if (shape == RunShape::kD) {
      if (op.op == RunOp::kAdd) as_.Addsd(d, m);
      else if (op.op == RunOp::kSub) as_.Subsd(d, m);
      else as_.Mulsd(d, m);
    } else if (shape == RunShape::k2D) {
      if (op.op == RunOp::kAdd) as_.Addpd(d, m);
      else if (op.op == RunOp::kSub) as_.Subpd(d, m);
      else as_.Mulpd(d, m);
    } else {
      if (op.op == RunOp::kAdd) as_.Addps(d, m);
      else if (op.op == RunOp::kSub) as_.Subps(d, m);
      else as_.Mulps(d, m);
    }
    if (shape == RunShape::k2S) MaskLow64(d);
    dirty |= 1u << op.rd;
  }
  while (dirty) {
    const unsigned v = std::countr_zero(dirty);
    StoreVReg(v, *regs[v]);
    dirty &= dirty - 1;
  }
  last_fp_.next_pc = ~GuestAddr{0};
  return count;
}

//
// Region exit methods.
//

// Capture host MXCSR cumulative exception bits and OR-mirror them into
// emulated_fpsr at ARM FPSR bit positions, before exiting the JIT region.
//
// Why at region exit, not per FP op: the System V x86_64 ABI treats MXCSR
// exception bits 0-5 as caller-saved status flags, so the C++ runtime in the
// dispatch path (berberis_HandleInterpret, InterpretBatch, ...) is permitted
// to clobber them. A lazy mirror in the interpreter MRS-FPSR handler reads
// MXCSR after that C++ has already run and may have wiped the bits set by
// JIT-emitted DIVSS/MULSS/SQRTSS/etc. Capturing here, while still in JIT
// context, preserves the cumulative state for the interpreter to read out
// of emulated_fpsr.
//
//   MXCSR[0] IE (invalid)   -> FPSR[0] IOC
//   MXCSR[1] DE (denormal)  -> FPSR[7] IDC
//   MXCSR[2] ZE (div-zero)  -> FPSR[1] DZC
//   MXCSR[3] OE (overflow)  -> FPSR[2] OFC
//   MXCSR[4] UE (underflow) -> FPSR[3] UFC
//   MXCSR[5] PE (inexact)   -> FPSR[4] IXC
//
// (ARM ARM C5.2.8 / Intel SDM 11.6.6.)
//
// The translated code below uses rsi/rcx/rdx as scratches (caller-saved at the
// region boundary) and a 4-byte slot at [rsp] inside the JIT region's
// kFrameSizeAtTranslatedCode-byte frame (already reserved by
// berberis_RunGeneratedCode). All callers have already saved dirty guest
// mappings. Leave RAX intact for the next PC on indirect exits.
void LiteTranslator::EmitMxcsrToFpsrMirror() {
  // skip mirror entirely if no SIMD/FP op was emitted in
  // the region: MXCSR cannot have been dirtied by this region, so the mirror
  // would only OR in already-stale bits (which are no-ops) at significant
  // host cost. Integer-only hot loops like CdEntryMapZip32::AddToMap probe
  // hit 9+ region exits per iteration; this elides the ~12-insn mirror per
  // exit. Correctness: any earlier region's MXCSR bits were already mirrored
  // into emulated_fpsr at *its* exit, and the dispatch-loop C++ between
  // regions can only clear MXCSR exception bits (caller-saved per SysV
  // x86_64 ABI 3.2.1), not set them.
  if (!fp_dirty_) {
    return;
  }
  // stmxcsr [rsp]
  as_.Stmxcsr({.base = as_.rsp, .disp = 0});
  // Read the full 32 bits just stored. Each consumer masks off control bits.
  as_.Movl(as_.rsi, {.base = as_.rsp, .disp = 0});
  // edx = IE (bit 0 -> IOC bit 0)
  as_.Movl(as_.rdx, as_.rsi);
  as_.Andl(as_.rdx, int32_t{0x01});
  // ecx = (esi >> 1) & 0x1E  -- {ZE,OE,UE,PE} bits 2..5 -> {DZC,OFC,UFC,IXC} bits 1..4
  as_.Movl(as_.rcx, as_.rsi);
  as_.Shrl(as_.rcx, int8_t{1});
  as_.Andl(as_.rcx, int32_t{0x1E});
  as_.Orl(as_.rdx, as_.rcx);
  // Move DE to IDC in place. Mask before shifting to use an 8-bit immediate.
  as_.Andl(as_.rsi, int32_t{0x02});
  as_.Shll(as_.rsi, int8_t{6});
  as_.Orl(as_.rdx, as_.rsi);
  // or [rbp + offsetof(cpu.emulated_fpsr)], edx
  int32_t fpsr_off = offsetof(ThreadState, cpu.emulated_fpsr);
  as_.Orl({.base = as_.rbp, .disp = fpsr_off}, as_.rdx);
}

void LiteTranslator::ExitGeneratedCode(GuestAddr target) {
  StoreMappedRegs();
  EmitMxcsrToFpsrMirror();
  as_.Movq(as_.rax, target);
  EmitExitGeneratedCode(&as_, as_.rax);
}

void LiteTranslator::Svc(uint16_t imm) {
  UNUSED(imm);
  // Translate the syscall inline rather than bailing to the interpreter. A
  // success_=false bail would end the region BEFORE the SVC, mark the SVC PC
  // kInterpreted, and route every syscall through a dispatcher round-trip plus
  // an interpreter batch — costly on the hot path since real apps issue
  // syscalls constantly (futex, ioctl, binder, IO).
  //
  // RunGuestSyscall reads and writes the guest register file in ThreadState
  // directly (x8 = number, x0-x5 = args, x0 = result) and may run a guest
  // signal handler, so flush the mapped guest registers and mirror the FP
  // status first, exactly as a region exit does. EmitSyscall then stamps
  // insn_addr, calls RunGuestSyscall, and direct-dispatches to pc+4, so this
  // ends the region (like Branch). It does NOT exit to the SVC's own PC, which
  // is what made an earlier attempt loop forever.
  StoreMappedRegs();
  EmitMxcsrToFpsrMirror();
  is_region_end_reached_ = true;
  EmitSyscall(&as_, GetInsnAddr());
}

void LiteTranslator::EmitRecoveryExits() {
  // Each stub runs on its originating edge, so it may use the capture-time state:
  // the mappings it stores never change once made, and the MXCSR mirror is
  // gated on the FP work done before the faulting access.
  bool fp_dirty = fp_dirty_;
  for (size_t index = 0; index < recovery_exits_.size(); ++index) {
    const auto& exit = recovery_exits_[index];
    as_.Bind(exit.label);
    // One guest access can have multiple host fault sites (notably LDP
    // and STP). Keep every fault PC, but emit one identical exit body.
    if (!exit.interpret && !exit.regular_dispatch && !exit.pack_cmp &&
        index + 1 < recovery_exits_.size()) {
      const auto& next = recovery_exits_[index + 1];
      if (exit.pc == next.pc && exit.modified == next.modified && exit.fp_dirty == next.fp_dirty &&
          !next.interpret && !next.regular_dispatch && !next.pack_cmp) {
        continue;
      }
    }
    if (latch_emitted_ && latch_.loads && !exit.interpret && exit.pc < latch_.pc &&
        exit.pc >= loop_pc_ && !exit.regular_dispatch) {
      // Only the initial loads of the loop may fault here. On the first iteration the
      // incoming NZCV still lives in ThreadState, otherwise rebuild it.
      auto* orig = as_.MakeLabel();
      if (ReuseLoopTbiCount()) {
        as_.Cmpl(as_.rax, kLoopTbiBits);
      } else {
        as_.Testl(as_.rax, as_.rax);
      }
      as_.Jcc(Condition::kEqual, *orig);
      RebuildLoopFlags();
      as_.Bind(orig);
    }
    // No instructions between this edge's CMP and Jcc can alter its
    // flags. Save NZCV before spilling guest registers or mirroring FP.
    if (exit.pack_cmp) EmitStoreArmNZCV(/*is_sub=*/true);
    StoreMappedRegs(exit.modified);
    fp_dirty_ = exit.fp_dirty;
    EmitMxcsrToFpsrMirror();
    if (exit.regular_dispatch) {
      EmitDirectDispatch(&as_, exit.pc, /*check_pending_signals=*/true);
    } else if (exit.interpret) {
      EmitInterpretInsn(&as_, exit.pc);
    } else {
      as_.Movq(as_.rax, exit.pc);
      EmitExitGeneratedCode(&as_, as_.rax);
    }
  }
  fp_dirty_ = fp_dirty;
  recovery_exits_.clear();
  for (const auto& fix : nan_sign_fixes_) {
    as_.Bind(fix.label);
    const int32_t v = VRegOffset(fix.v);
    // t1 = lanes equal to x86's default NaN (FP32 0xFFC00000, FP64 0xFFF8000000000000).
    as_.Pcmpeqd(fix.t1, fix.t1);
    if (fix.is_double) {
      as_.Psllq(fix.t1, int8_t{51});
      as_.Pcmpeqd(fix.t1, {.base = as_.rbp, .disp = v});
      as_.Pshufd(fix.t2, fix.t1, static_cast<int8_t>(0b10'11'00'01));  // both dwords of a lane must match
      as_.Pand(fix.t1, fix.t2);
      as_.Psllq(fix.t1, int8_t{63});
    } else {
      as_.Pslld(fix.t1, int8_t{22});
      as_.Pcmpeqd(fix.t1, {.base = as_.rbp, .disp = v});
      as_.Pslld(fix.t1, int8_t{31});
    }
    as_.Pandn(fix.t1, {.base = as_.rbp, .disp = v});  // their sign cleared: Arm's default NaN
    as_.Movdqu({.base = as_.rbp, .disp = v}, fix.t1);
    as_.Jmp(*fix.resume);
  }
  nan_sign_fixes_.clear();

  // Smaller hot paths can move every subsequent entry in the code pool.
  // Keep the old allocation size, with the removed bytes beyond all
  // terminating dispatches, recovery stubs and NaN fixup jumps.
  for (uint32_t i = 0; i < elided_address_bytes_; ++i) {
    as_.Nop();
  }
  elided_address_bytes_ = 0;
}

void LiteTranslator::FpNaNGuardSources(std::initializer_list<uint8_t> srcs,
                                       bool is_double,
                                       int lanes) {
  SimdRegister any = AllocTempSimdReg();
  SimdRegister x = AllocTempSimdReg();
  Register mask = AllocTempReg();
  if (!success()) return;
  bool first = true;
  for (uint8_t src : srcs) {
    SimdRegister dst = first ? any : x;
    LoadVReg(dst, src);
    if (is_double) {
      as_.Cmpunordpd(dst, dst);
    } else {
      as_.Cmpunordps(dst, dst);
    }
    if (!first) as_.Por(any, x);
    first = false;
  }
  if (is_double) {
    as_.Movmskpd(mask, any);
  } else {
    as_.Movmskps(mask, any);
  }
  as_.Testl(mask, (1 << lanes) - 1);
  Assembler::Label* exit = as_.MakeLabel();
  as_.Jcc(Assembler::Condition::kNotZero, *exit);
  recovery_exits_.push_back(
      {exit, GetInsnAddr(), ModifiedMappedRegs(), fp_dirty_, /*interpret=*/true});
}

void LiteTranslator::FpNaNGuardResult(uint8_t rd, bool is_double) {
  SimdRegister x = AllocTempSimdReg();
  SimdRegister t2 = AllocTempSimdReg();  // for the stub only
  Register mask = AllocTempReg();
  if (!success()) return;
  LoadVReg(x, rd);
  if (is_double) {
    as_.Cmpunordpd(x, x);
    as_.Movmskpd(mask, x);
  } else {
    as_.Cmpunordps(x, x);
    as_.Movmskps(mask, x);
  }
  as_.Testl(mask, mask);
  Assembler::Label* fix = as_.MakeLabel();
  Assembler::Label* resume = as_.MakeLabel();
  as_.Jcc(Assembler::Condition::kNotZero, *fix);
  as_.Bind(resume);
  nan_sign_fixes_.push_back({fix, resume, x, t2, rd, is_double});
}

void LiteTranslator::ExitRegion(GuestAddr target) {
  StoreMappedRegs();
  EmitMxcsrToFpsrMirror();
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, target, /* check_pending_signals */ true);
  } else {
    as_.Movq(as_.rax, target);
    EmitExitGeneratedCode(&as_, as_.rax);
  }
}

// Save the final subtraction only on an observable exit. A taken loop
// keeps a first-iteration bit in EAX, outside the mapped register pool.
// The short prefix may load only before changing the latch inputs. Loads
// may still fault, so their normal recovery stubs restore the prior flags.
void LiteTranslator::CheckLatch(GuestAddr end) {
  if (!params_.allow_dispatch || !params_.enable_reg_mapping || fp_dirty_ || end <= pc_ ||
      end > params_.end_pc || end - pc_ < 12 || end - pc_ > 64 || (pc_ & 4095) + (end - pc_) > 4096)
    return;
  const auto* w = InstructionAt(pc_);
  const unsigned last = static_cast<unsigned>((end - pc_) / 4) - 1;
  const uint32_t jump = w[last];
  if ((jump & 0xff000010u) != 0x54000000u || ((jump >> 5) & 0x7ffff) != 0x80000 - last) return;
  LoopFlags plan;
  const auto mapped = [this](unsigned reg) { return reg < 31 && gp_maintainer_.IsMapped(reg); };
  plan.cond = jump & 15;
  unsigned index = last - 1;
  // An ADD Xp, Xp, #imm between the subtraction and the branch.
  if ((w[index] & 0xff800000) == 0x91000000 && index > 1) {
    plan.ptr = w[index] & 31;
    if (!mapped(plan.ptr) || ((w[index] >> 5) & 31) != plan.ptr) return;
    plan.stride = ((w[index] >> 10) & 4095) << ((w[index] >> 22 & 1) * 12);
    --index;
  }
  const uint32_t op = w[index];
  plan.lhs = (op >> 5) & 31;
  plan.wide = op >> 31;
  plan.pc = pc_ + index * 4;
  plan.count = last + 1 - index;
  if ((op & 0x7fe0fc1f) == 0x6b00001f && plan.count == 2) {
    plan.compare = true;
    plan.rhs = (op >> 16) & 31;
    if (!mapped(plan.rhs) || plan.cond >= 14) return;
  } else if ((op & 0x7f800000) == 0x71000000 && (op & 31) == plan.lhs) {
    if ((plan.count == 3 && plan.ptr == plan.lhs) || plan.cond > 1) return;
    plan.delta = ((op >> 10) & 4095) << ((op >> 22 & 1) * 12);
  } else {
    return;
  }
  if (!mapped(plan.lhs)) return;

  // Only ordinary loads, unshifted arithmetic and forward CMP guards.
  // Nothing here reads the old flags or forwards EAX into a
  // faulting access. A taken compare exit publishes its own NZCV.
  bool can_load = true;
  for (unsigned i = 0; i < index; ++i) {
    const uint32_t v = w[i];
    const unsigned rd = v & 31, rn = (v >> 5) & 31;
    // A loop after a prefix cannot spend more permanent registers.
    if (pc_ != start_pc_ && (!mapped(rn) || (rd != 31 && !mapped(rd)) ||
                             ((v & 0x1e000000u) == 0x0a000000u && !mapped((v >> 16) & 31))))
      return;
    if (can_load && ((v & 0xbfc00000u) == 0xb9400000u || (v & 0xbfe00c00u) == 0xb8400000u)) {
      if (rn == 31 || rd == 31 || rd == plan.lhs || (plan.compare && rd == plan.rhs)) return;
      plan.loads = true;
      continue;
    }
    can_load = false;
    // ADD/SUB without S or an unshifted AND/ORR/EOR. None can
    // fault or consume the previous iteration's NZCV.
    if (((v & 0x3f800000u) == 0x11000000u || (v & 0x3fe0fc00u) == 0x0b000000u ||
         ((v & 0x1fe0fc00u) == 0x0a000000u && ((v >> 29) & 3) != 3)) &&
        rd != 31 && rn != 31)
      continue;
    // CMP with a strictly forward conditional branch. A taken
    // edge materializes that CMP, never the loop's previous flags.
    if ((v & 0x7fe0fc1fu) == 0x6b00001fu && rn != 31 && ((v >> 16) & 31) != 31 && i + 1 < index) {
      const uint32_t br = w[++i];
      if ((br & 0xff800010u) == 0x54000000u && (br & 15) < 14 && (br & 0x7fffe0u)) continue;
    }
    return;
  }
  latch_ = plan;
}

void LiteTranslator::RebuildLoopFlags() {
  const auto a = gp_maintainer_.GetMapped(latch_.lhs);
  if (latch_.compare) {
    const auto b = gp_maintainer_.GetMapped(latch_.rhs);
    if (latch_.wide)
      as_.Cmpq(a, b);
    else
      as_.Cmpl(a, b);
  } else {
    // Recreate the pre-subtraction value modulo the guest width, then
    // subtract again in a scratch register to recover C and V as well.
    as_.Leaq(as_.rax, {.base = a, .disp = latch_.delta});
    if (latch_.wide)
      as_.Subq(as_.rax, latch_.delta);
    else
      as_.Subl(as_.rax, latch_.delta);
  }
  EmitStoreArmNZCV(/*is_sub=*/true);
}

bool LiteTranslator::TryLoopLatch() {
  if (!latch_.count || latch_.pc != pc_ || mapped_after_loop_head_) return false;
  const auto a = gp_maintainer_.GetMapped(latch_.lhs);
  if (latch_.compare) {
    const auto b = gp_maintainer_.GetMapped(latch_.rhs);
    if (latch_.wide)
      as_.Cmpq(a, b);
    else
      as_.Cmpl(a, b);
  } else {
    // CheckLatch proved the stride and counter use distinct mappings.
    // Group the subtract with Jcc. No guest memory or polling in between.
    if (latch_.count == 3) {
      const auto ptr = gp_maintainer_.GetMapped(latch_.ptr);
      as_.Leaq(ptr, {.base = ptr, .disp = latch_.stride});
      gp_maintainer_.NoticeModified(latch_.ptr);
    }
    if (latch_.wide)
      as_.Subq(a, latch_.delta);
    else
      as_.Subl(a, latch_.delta);
    gp_maintainer_.NoticeModified(latch_.lhs);
  }
  // Use live EFLAGS on fall-through. Poll on every taken edge,
  // including when a step of zero makes the loop unbounded.
  auto* done = as_.MakeLabel();
  as_.Jcc(kSubConditions[latch_.cond ^ 1], *done);
  if (latch_.loads) {
    as_.Movl(as_.rax, ReuseLoopTbiCount() ? (kLoopBackEdge | kLoopTbiBits) : 1);
  }
  as_.Cmpb({.base = Assembler::rbp, .disp = offsetof(ThreadState, pending_signals_status)},
           kPendingSignalsPresent);
  as_.Jcc(Condition::kNotEqual, *loop_head_);
  RebuildLoopFlags();
  ExitGeneratedCode(loop_pc_);
  as_.Bind(done);
  if (!latch_.compare && latch_.cond == 1) {
    // Falling through B.NE means SUBS produced zero. Equal operands
    // imply Z and C, with neither a negative result nor signed overflow.
    as_.Movw({.base = Assembler::rbp, .disp = offsetof(ThreadState, cpu.flags)},
             int16_t{CPUState::kFlagZero | CPUState::kFlagCarry});
  } else {
    EmitStoreArmNZCV(/*is_sub=*/true);
  }
  latch_emitted_ = true;
  IncrementInsnAddr(4 * latch_.count);
  return true;
}

bool LiteTranslator::EmitLoopHead(const LoopEntryState& state) {
  CHECK(loop_head_ == nullptr);
  const bool inner = pc_ != start_pc_;
  if (inner) {
    // No reload at an interior entry. Everything the body maps must
    // already be live, and the entire body must satisfy CheckLatch.
    if (state.mapped != CaptureLoopEntryState().mapped) return false;
    CheckLatch(state.end_pc);
    if (!latch_.count) return false;
  }
  for (unsigned i = 0; i < kNumGuestRegs; i++) {
    if (!state.mapped[i]) {
      continue;
    }
    // Keep the prefix's live values. ThreadState may not have them yet.
    if (inner) {
      if (state.modified[i]) gp_maintainer_.NoticeModified(i);
      continue;
    }
    // The first pass held all these mappings at once, at its end, with no
    // temps live, so the pool fits them here too.
    auto [mapped_reg, is_new_mapping] = GetMappedRegisterOrMap(i);
    CHECK(success());
    CHECK(is_new_mapping);
    int32_t offset = offsetof(ThreadState, cpu.x[0]) + i * 8;
    as_.Movq(mapped_reg, {.base = Assembler::rbp, .disp = offset});
    if (state.modified[i]) {
      gp_maintainer_.NoticeModified(i);
    }
  }
  // No scratch, host flags or vectors from the prefix can reach
  // the loop head on subsequent iterations.
  clean_address_ = {};
  packed_flags_for_ = ~GuestAddr{0};
  last_fp_.reg = no_simd_register;
  loop_pc_ = state.head_pc;
  fp_dirty_ = state.fp_dirty;
  if (!inner) CheckLatch(state.end_pc);
  if (ReuseLoopTbiCount()) {
    as_.Movl(as_.rax, kLoopTbiBits);
  } else if (latch_.loads) {
    as_.Xorl(as_.rax, as_.rax);
  }
  loop_head_ = as_.MakeLabel();
  as_.Bind(loop_head_);
  return true;
}

void LiteTranslator::ExitRegionOrLoop(GuestAddr target) {
  if (params_.allow_in_region_loops && target > start_pc_ && target < pc_ &&
      pc_ - start_pc_ < 20 * sizeof(uint32_t) && pc_ - target < 16 * sizeof(uint32_t) &&
      (pc_ >> 12) == (start_pc_ >> 12) && !fp_dirty_ &&
      params_.enable_reg_mapping && params_.allow_dispatch) {
    // The first pass only proposes this head. Only TryLoopLatch can
    // link an interior edge; other branches retain the ordinary exit.
    saw_local_back_edge_ = true;
    loop_pc_ = target;
  }
  if (params_.allow_in_region_loops && target == start_pc_) {
    saw_local_back_edge_ = true;
    if (!loop_head_) loop_pc_ = start_pc_;
    if (loop_head_ != nullptr && loop_pc_ == target && !mapped_after_loop_head_) {
      // Same check as the dispatch's (EmitDirectDispatch): with a signal
      // pending, fall through to the region exit, which returns to the
      // dispatcher to handle it.
      const int32_t offset = offsetof(ThreadState, pending_signals_status);
      as_.Cmpb({.base = Assembler::rbp, .disp = offset}, kPendingSignalsPresent);
      as_.Jcc(Condition::kNotEqual, *loop_head_);
    }
  }
  ExitRegion(target);
}

void LiteTranslator::ExitRegionIndirect(Register target, bool long_return) {
  StoreMappedRegs();
  // All mappings are committed. Preserve the target before the mirror
  // reuses RSI, RCX and RDX, any of which can hold it.
  if (target != as_.rax) as_.Movq(as_.rax, target);
  EmitMxcsrToFpsrMirror();
  if (params_.allow_dispatch) {
    EmitIndirectDispatch(&as_, as_.rax, long_return);
  } else {
    EmitExitGeneratedCode(&as_, as_.rax);
  }
}

//
// BranchCond: evaluate ARM64 condition code from stored NZCV flags.
//
// ARM64 NZCV flags are stored in ThreadState.cpu.flags as a uint16_t.
// On x86_64 host, the bit positions are:
//   N = bit 15 (CPUState::kFlagNegative)
//   Z = bit 14 (CPUState::kFlagZero)
//   C = bit 8  (CPUState::kFlagCarry)
//   V = bit 0  (CPUState::kFlagOverflow)
//
void LiteTranslator::BranchCond(Decoder::Condition cond, int32_t offset) {
  Assembler::Label* cont = as_.MakeLabel();

  // Avoid an immediate store-to-load round trip for single-bit conditions.
  // The guest flags are still stored, including on the not-taken path.
  const unsigned code = static_cast<unsigned>(cond);
  // Keep backward branch layout unchanged for indirect-call loops.
  if (offset > 0 && packed_flags_for_ == pc_ && code < 8) {
    as_.Testl(as_.rax, kConditionBits[code >> 1]);
    as_.Jcc((code & 1) ? Condition::kNotEqual : Condition::kEqual, *cont);
  } else {
    EmitJumpIfCondNotMet(cond, *cont);
  }

  // forward branch extension with back-edge detection
  GuestAddr target = GetInsnAddr() + offset;
  if (offset <= 0) {
    // Backward branch (or self-loop): end region to prevent infinite loops.
    is_region_end_reached_ = true;
  }
  // Taken path: exit to the branch target, or loop to the region start.
  ExitRegionOrLoop(target);
  // Fall-through: continue translating if forward branch (is_region_end_reached_ not set).
  as_.Bind(cont);
}

//
// CCMP/CCMN: Conditional Compare.
// If condition is true: compare rn with rm (CMP or CMN) and set NZCV flags.
// If condition is false: set NZCV flags to the immediate nzcv value.
//
void LiteTranslator::ConditionalCompare(bool is_neg, bool is_64bit, Register rn, Register rm,
                                         Decoder::Condition cond, uint8_t nzcv) {
  // We need to evaluate the condition from the current flags, then either
  // do a CMP/CMN (updating flags) or set flags to the nzcv immediate.

  int32_t flags_offset = offsetof(ThreadState, cpu.flags);

  Assembler::Label* cond_false = as_.MakeLabel();
  Assembler::Label* done = as_.MakeLabel();

  // Evaluate condition — jump to cond_false if NOT met. Tests cpu.flags in
  // memory directly (shared with BranchCond / CSEL); flags_offset is still
  // used below to write the immediate-nzcv result on the false path.
  EmitJumpIfCondNotMet(cond, *cond_false);

  // Condition is true: perform CMP (is_neg=false) or CMN (is_neg=true).
  // CMN is non-destructive (it only sets NZCV from rn+rm), but x86 has no
  // non-destructive add, so the sum must go to a scratch register — never into
  // rn. With register mapping enabled, rn is the live x86 register for the
  // guest source register, so adding into it would silently corrupt that guest
  // register for the rest of the JIT region (CMP's Cmpq is genuinely
  // non-destructive, so only the CMN path is affected). ADD sets the same
  // EFLAGS regardless of where the result lands, so the scratch copy preserves
  // the flag semantics.
  if (is_64bit) {
    if (is_neg) {
      Register tmp_cmn = AllocTempReg();
      as_.Movq(tmp_cmn, rn);
      as_.Addq(tmp_cmn, rm);  // CMN: add into scratch, only flags matter
    } else {
      as_.Cmpq(rn, rm);  // CMP: subtract and check flags
    }
  } else {
    if (is_neg) {
      Register tmp_cmn = AllocTempReg();
      as_.Movl(tmp_cmn, rn);
      as_.Addl(tmp_cmn, rm);
    } else {
      as_.Cmpl(rn, rm);
    }
  }
  // Store the resulting x86 flags as ARM64 NZCV.
  EmitStoreArmNZCV(/*is_sub=*/!is_neg);
  as_.Jmp(*done);

  // Condition is false: set NZCV to the immediate value.
  as_.Bind(cond_false);
  {
    // ARM64 nzcv immediate: bit3=N, bit2=Z, bit1=C, bit0=V
    // Map to x86_64 flag positions: N=bit15, Z=bit14, C=bit8, V=bit0
    uint16_t flags_val = 0;
    if (nzcv & 0x8) flags_val |= CPUState::kFlagNegative;
    if (nzcv & 0x4) flags_val |= CPUState::kFlagZero;
    if (nzcv & 0x2) flags_val |= CPUState::kFlagCarry;
    if (nzcv & 0x1) flags_val |= CPUState::kFlagOverflow;
    Register imm_reg = AllocTempReg();
    as_.Movl(imm_reg, static_cast<int32_t>(flags_val));
    as_.Movw({.base = Assembler::rbp, .disp = flags_offset}, imm_reg);
  }
  as_.Bind(done);
}

}  // namespace berberis
