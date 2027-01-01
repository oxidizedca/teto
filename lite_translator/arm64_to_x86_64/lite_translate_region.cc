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
#include "berberis/lite_translator/lite_translate_region.h"

#include <cstdint>
#include <tuple>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/checks.h"
#include "berberis/base/tracing.h"
#include "berberis/code_gen_lib/code_gen_lib.h"
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"

#include "arm64_to_x86_64/lite_translator.h"

namespace berberis {

namespace {

// Separate the PC index from the bounded, per-thread recipe store. Reusing
// a payload slot can leave stale indices. A lookup still checks the full PC
// and count, and BeginGuardedLeaf still validates the installed host entry.
constexpr unsigned kLeafSlots = 1024;
thread_local Arm64LeafRecipe leaves[256]{};
thread_local uint8_t leaf_index[kLeafSlots]{};
thread_local uint8_t next_leaf{};
unsigned LeafSlot(GuestAddr pc) { return ((pc >> 2) ^ (pc >> 9)) % kLeafSlots; }

// Retain displaced recipes in a small per-thread victim cache. A different
// index also distinguishes PCs that alias in the primary table. Only the
// translator looks here; the generated slot and signal guards are unchanged.
constexpr unsigned kVictimCount = 64;
thread_local Arm64LeafRecipe victims[kVictimCount]{};
unsigned VictimSlot(GuestAddr pc) {
  return ((pc >> 2) ^ (pc >> 12) ^ (pc >> 19)) % kVictimCount;
}

Arm64LeafRecipe FindLeaf(GuestAddr pc) {
  const auto& first = leaves[leaf_index[LeafSlot(pc)]];
  if (first.count && first.pc == pc) return first;
  return victims[VictimSlot(pc)];
}

// Inline straight-line loads and integer operations through the regular decoder.
// The accepted encodings preserve SP and the caller's link register.
bool LeafWord(uint32_t w) {
  const unsigned rd = w & 31, rn = (w >> 5) & 31;
  if (rd >= 30) return false;
  // ADR / ADRP write only Rd. SetLeafPc below makes the normal decoder
  // use the callee's guest PC, including its own page for ADRP.
  if ((w & 0x1f000000u) == 0x10000000u) return true;
  // Unsigned-offset integer loads, including narrow fields and sign extension.
  // No writeback. Exclude stores, SIMD, PRFM and unallocated combinations.
  if ((w & 0x3f000000u) == 0x39000000u) {
    const unsigned size = w >> 30;
    const unsigned opc = (w >> 22) & 3;
    return opc == 1 || (opc == 2 && size < 3) || (opc == 3 && size < 2);
  }
  // Valid UBFM (including UBFX/LSR/LSL): N == sf, W shifts below 32.
  if ((w & 0x7f800000u) == 0x53000000u) {
    return (w >> 31) ? (w & (1u << 22)) != 0 : (w & 0x00608000u) == 0;
  }
  if ((w & 0x3f800000u) == 0x11000000u) return rn != 31;  // ADD/SUB imm, no flags
  if ((w & 0x3fe00000u) == 0x0b000000u)                 // ADD/SUB LSL
    return (w >> 31) || !(w & (1u << 15));
  if ((w & 0x1f200000u) == 0x0a000000u && ((w >> 29) & 3) != 3)
    return (w >> 31) || !(w & (1u << 15));  // AND/ORR/EOR shifted
  return false;
}

void Finalize(LiteTranslator* translator, GuestAddr pc) {
  // B/BL and BR/BLR/RET already emitted both the state flush and a
  // terminating transfer. A conditional backward branch still needs its
  // not-taken exit even though it also ended the region.
  if (translator->needs_fallthrough()) translator->ExitRegion(pc);
  translator->EmitRecoveryExits();
  translator->as()->Finalize();
}

void GenIncrementProfileCounter(x86_64::Assembler* as, const LiteTranslateParams& params) {
  CHECK(params.counter_location);
  *params.counter_location = 0;

  as->Movq(as->rcx, bit_cast<int64_t>(params.counter_location));
  static_assert(sizeof(*params.counter_location) == 4);
  as->Addl({.base = as->rcx}, 1);
  as->Cmpl({.base = as->rcx}, params.counter_threshold);
  as->Jcc(x86_64::Assembler::Condition::kGreater, params.counter_threshold_callback);
}

struct PassResult {
  bool success;
  GuestAddr stop_pc;
  bool saw_local_back_edge;
  LiteTranslator::LoopEntryState loop_entry;
};

// One translation of the region into machine_code. With loop_entry, we
// bind a verified loop head at its guest PC (LiteTranslator::EmitLoopHead).
template <bool kSnapshot>
PassResult TranslatePass(GuestAddr start_pc,
                         MachineCode* machine_code,
                         const LiteTranslateParams& params,
                         const LiteTranslator::LoopEntryState* loop_entry,
                         const uint32_t* snapshot) {
  LiteTranslator translator(machine_code, start_pc, params, snapshot);
  // Specialize the fetches in the main translation loop. Foreground
  // translation keeps its direct instruction loads, including debug logs.
  const auto instruction = [=](GuestAddr pc) -> const uint32_t* {
    if constexpr (kSnapshot) return snapshot + (pc - start_pc) / sizeof(uint32_t);
    return ToHostAddr<const uint32_t>(pc);
  };
  SemanticsPlayer sem_player(&translator);
  Decoder decoder(&sem_player);

  if (!kSnapshot && params.enable_self_profiling) {
    GenIncrementProfileCounter(translator.as(), params);
  }

  // Track a SUBS result across at most one pointer increment. The
  // guest PC check also rejects gaps from the shortcuts below.
  unsigned counter = 31;
  bool wide_counter = false;
  bool advanced = false;
  GuestAddr subs_pc = 0;

  // At most two guarded BL edges, with the old single-leaf instruction budget.
  unsigned linked = 0;
  unsigned linked_words = 0;
  while (translator.GetInsnAddr() < params.end_pc && !translator.is_region_end_reached()) {
    // No early termination on register pressure: the allocator reserves a
    // fixed block of temp registers (Allocator::kReservedTempRegs) that
    // permanent mappings can never consume, so once the mapping pool is full,
    // guest-register accesses spill through ThreadState memory (GetReg/SetReg)
    // and translation continues to the region's natural end. Ending the region
    // here instead would split hot straight-line code (function prologues are
    // the worst case) into fragments too small for the heavy tier to gear up.
    // Match CMP, branch and SUBS within the region and the current 4 KiB page.
    // The decoder handles SUBS on fall-through, computing its destination and NZCV.
    // A region that ends before SUBS uses ordinary instruction decoding.
    const GuestAddr pc = translator.GetInsnAddr();
    if (loop_entry && translator.TryLoopLatch()) {
      break;
    }
    // Skip a head inside a fused operation. An interior head must not
    // see a prefix-only SUBS, a stale address or a linked call's state.
    if (loop_entry != nullptr && pc == loop_entry->head_pc &&
        (pc == start_pc || linked == 0) && translator.EmitLoopHead(*loop_entry)) {
      counter = 31;
      advanced = false;
    }
    if (!kSnapshot && linked < 2 && params.allow_dispatch && !params.enable_self_profiling &&
        params.end_pc-pc >= 4) {
      uint32_t w = *instruction(pc);
      if ((w >> 26) == 0x25u) {  // BL imm26, signed word displacement
        int64_t imm = int32_t((w & 0x03ffffffu) ^ 0x02000000u) - 0x02000000;
        GuestAddr target=pc + imm*4;
        const auto r = FindLeaf(target);
        if (r.count && r.pc == target && target != start_pc &&
            linked_words + r.count <= Arm64LeafRecipe::kMax) {
          translator.SetReg(30, translator.GetImm(pc+4));
          if (!translator.success()) return {false,pc,false,{}};
          translator.FreeTempRegs();
          translator.BeginGuardedLeaf(r);
          for (unsigned i=0; i<r.count; ++i) {
            translator.SetLeafPc(target+4*i);
            const auto op = r.words[i];
            if ((op & 0x7e000000u) == 0x34000000u) {
              translator.GuardLeafExit(op);
            } else {
              decoder.Decode(reinterpret_cast<const uint16_t*>(&r.words[i]));
            }
            if (!translator.success()) return {false,pc,false,{}};
            translator.FreeTempRegs();
          }
          // The leaf preserves LR. Poll for signals at its return boundary,
          // then resume decoding at the caller's next instruction.
          translator.SetLeafPc(pc+4);
          translator.LeafReturnPoll(pc+4);
          ++linked;
          linked_words += r.count;
          continue;
        }
      }
    }
    if (params.end_pc - pc >= 12 && (pc & 4095) <= 4084) {
      const auto* words = instruction(pc);
      const uint32_t cmp = words[0];
      if ((cmp & 0xffe0fc1fu) == 0x6b00001fu) {
        const uint32_t br = words[1], sub = words[2];
        const unsigned rn = (cmp >> 5) & 31, rm = (cmp >> 16) & 31;
        const unsigned disp = (br >> 5) & 0x7ffff;
        if ((br & 0xff00001cu) == 0x54000000u && disp > 0 && disp < 0x40000 &&
            (sub & 0x7f800000u) == 0x71000000u && rn != 31 && rm != 31 &&
            (sub & 31) != 31 && ((sub >> 5) & 31) != 31) {
          translator.EmitCmpBranchBeforeSubs(rn, rm, br & 3, pc + 4 + 4 * disp);
          if (!translator.success()) return {false, pc, false, {}};
          translator.FreeTempRegs();
          translator.IncrementInsnAddr(8);
          continue;
        }
      }
    }
    if (params.enable_reg_mapping && params.end_pc - pc >= 4 && (pc & 4095) <= 4092) {
      uint32_t w = *instruction(pc);
      unsigned dst = w & 31, base = (w >> 5) & 31;
      // SUBS followed by backward B.EQ/B.NE, with an optional independent
      // ADD Xp, Xp, #imm. Keep the original self-profiling path for an
      // adjacent branch.
      // Decode both arithmetic instructions normally, including the NZCV
      // write. ADD preserves NZCV and must not overwrite the counter.
      if ((w & 0x7f800000u) == 0x71000000u && dst != 31 && base != 31) {
        counter = dst;
        wide_counter = (w >> 31) != 0;
        subs_pc = pc;
        advanced = false;
      } else if (counter != 31 && pc == subs_pc + 4 &&
                 (w & 0xff800000u) == 0x91000000u && dst == base &&
                 dst != 31 && dst != counter) {
        advanced = true;
      } else if (counter != 31 && (w & 0xff80001eu) == 0x54800000u &&
                 ((advanced && pc == subs_pc + 8) ||
                  (!params.enable_self_profiling && !advanced && pc == subs_pc + 4))) {
        // Bit 23 is set, so the 19-bit branch displacement is negative.
        const int32_t imm19 = static_cast<int32_t>((w >> 5) & 0x7ffffu);
        const int32_t offset = (imm19 - 0x80000) * 4;
        auto value = translator.GetReg(counter);
        if (!translator.success()) return {false, pc, false, {}};
        // Test the result instead of reloading the packed Z bit. The usual
        // branch handler retains loop state, signal polling and dispatch.
        translator.CompareAndBranch((w & 1) != 0, wide_counter, value, offset);
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(4);
        continue;
      } else {
        counter = 31;
      }

      // CMP + integer branch or select. Never peek past this guest
      // page, a clamped translation boundary, or into a leaf recipe.
      if (!params.enable_self_profiling && params.end_pc - pc >= 8 && (pc & 4095) <= 4088 &&
          dst == 31 && base != 31 &&
          ((w & 0x7f800000u) == 0x71000000u ||  // CMP Wn/Xn, #imm
           ((w & 0x7fe0fc00u) == 0x6b000000u && ((w >> 16) & 31) != 31))) {
        const uint32_t next = *instruction(pc + 4);
        const bool branch = (next & 0xff000010u) == 0x54000000u;
        const bool select = (next & 0x3fe00800u) == 0x1a800000u && (next & 31) != 31;
        const unsigned cond = (branch ? next : next >> 12) & 15;
        if ((branch || select) && cond < 14) {
          const bool overwrite = branch && params.allow_dispatch && !(next & (1u << 23)) &&
                                 translator.ReplacesNZCV(8);
          translator.CompareAndConsume(w, next, branch, cond, overwrite);
          if (!translator.success()) return {false, pc, false, {}};
          translator.FreeTempRegs();
          translator.IncrementInsnAddr(8);
          continue;
        }
      }

      if (!params.enable_self_profiling && translator.TryInPlace(w, dst, base)) {
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(4);
        continue;
      }

      // Only an arithmetic run can keep XMM temporaries between instructions.
      if ((w & 0x8e000000u) == 0x0e000000u &&
          params.end_pc - pc >= 8 && (pc & 4095) <= 4088) {
        const unsigned count = translator.TryFpRun(w);
        if (!translator.success()) return {false, pc, false, {}};
        if (count) {
          translator.FreeTempRegs();
          translator.IncrementInsnAddr(static_cast<uint8_t>(count * 4));
          continue;
        }
      }

      // Fold MOVN / MOVZ only with a following MOVK to the same W or X.
      // No instruction in this bounded sequence can fault or consume flags.
      // Preserve both the 4 KiB page limit and a clamped region end.
      if (!params.enable_self_profiling && dst != 31 && params.end_pc - pc >= 8 &&
          (pc & 4095) <= 4088 && (w & 0x3f800000u) == 0x12800000u && ((w >> 31) || !(w & (1u << 22)))) {
        const bool wide = (w >> 31) != 0;
        uint64_t value = uint64_t((w >> 5) & 65535) << (((w >> 21) & 3) * 16);
        if (!(w & (1u << 30))) value = ~value;
        unsigned span = 4;
        while (span < 16 && params.end_pc - pc >= span + 4 && (pc & 4095) + span <= 4092) {
          const uint32_t next = *instruction(pc + span);
          if ((next & 0xff80001fu) != (0x72800000u | (w & 0x8000001fu)) ||
              (!wide && (next & (1u << 22)))) break;
          const unsigned shift = ((next >> 21) & 3) * 16;
          value = (value & ~(uint64_t{65535} << shift)) |
                  (uint64_t((next >> 5) & 65535) << shift);
          span += 4;
        }
        if (span > 4) {
          if (!wide) value = static_cast<uint32_t>(value);
          translator.SetMappedConstant(dst, value, span);
          if (!translator.success()) return {false, pc, false, {}};
          translator.FreeTempRegs();
          translator.IncrementInsnAddr(span);
          continue;
        }
      }
      // ADR and ADRP replace the entire destination. Keep the existing
      // same-register ADRP + ADD fold within a single guest page.
      if (!params.enable_self_profiling && (w & 0x1f000000u) == 0x10000000u && dst != 31) {
        const bool page = (w >> 31) != 0;
        const uint32_t imm21 = (((w >> 5) & 0x7ffffu) << 2) | ((w >> 29) & 3);
        const int64_t delta = static_cast<int64_t>(imm21 ^ 0x100000u) - 0x100000;
        GuestAddr addr = page ? (pc & ~GuestAddr{4095}) + static_cast<GuestAddr>(delta * 4096)
                              : pc + static_cast<GuestAddr>(delta);
        uint8_t span = 4;
        if (page && params.end_pc - pc >= 8 && (pc & 4095) <= 4088) {
          const uint32_t add = *instruction(pc + 4);
          if ((add & 0xff8003ffu) == (0x91000000u | (dst << 5) | dst)) {
            addr += ((add >> 10) & 4095) << ((add & (1u << 22)) ? 12 : 0);
            span = 8;
          }
        }
        translator.SetMappedConstant(dst, addr, span);
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(span);
        continue;
      }
      // MOV Wd, Wm / MOV Xd, Xm is ORR with a zero left input and no shift.
      // Exclude ZR operands. A W self-move still has to clear the upper half.
      if ((w & 0x7fe0ffe0u) == 0x2a0003e0u && dst != 31 && ((w >> 16) & 31) != 31) {
        auto value = translator.GetReg((w >> 16) & 31);
        if (!translator.success()) return {false, pc, false, {}};
        if (w >> 31) {
          translator.SetReg(dst, value);
          translator.ForwardAddressAcrossMove(dst, (w >> 16) & 31);
        } else {
          translator.MoveWord(dst, value);
        }
        translator.ForwardPackedFlagsAcrossMov();
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(4);
        continue;
      }
      // Group only signed-offset X-register pairs on SP, stopping at
      // any writeback, direction change, translation bound or page end.
      if (!params.enable_self_profiling && host_platform::kHasBMI2 &&
          (w & 0xff8003e0u) == 0xa90003e0u &&
          params.end_pc - pc >= 8 && (pc & 4095) <= 4088) {
        uint32_t pairs[6];
        unsigned n = 0;
        const bool load = (w & 0x00400000u) != 0;
        for (; n < std::size(pairs) && 4 * (n + 1) <= params.end_pc - pc &&
               (pc & 4095) + 4 * n <= 4092; ++n) {
          const uint32_t next = n == 0 ? w : *instruction(pc + 4 * n);
          if ((next & 0xffc003e0u) != (w & 0xffc003e0u)) break;
          const unsigned a = next & 31, b = (next >> 10) & 31;
          if (a < 19 || a > 30 || b < 19 || b > 30 || (load && a == b)) break;
          pairs[n] = next;
        }
        if (n >= 2) {
          translator.StackPairs(pairs, n, load);
          if (!translator.success()) return {false, pc, false, {}};
          translator.FreeTempRegs();
          continue;
        }
      }
      // STP Xt, Xt2, [SP, #simm] only: no writeback, SIMD, ZR, or STNP.
      const unsigned rt2 = (w >> 10) & 31;
      if ((w & 0xffc003e0u) == 0xa90003e0u && dst >= 19 && dst < 31 &&
          rt2 >= 19 && rt2 < 31) {
        const int32_t off = (int32_t(((w >> 15) & 127) ^ 64) - 64) * 8;
        translator.SaveStackPair(dst, rt2, off);
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(4);
        continue;
      }
      // Plain integer post-indexed LDR, no writeback overlap, no SP or ZR.
      if (!params.enable_self_profiling && (w & 0xbfe00c00u) == 0xb8400400u &&
          dst != 31 && base != 31 && dst != base) {
        const int32_t delta = static_cast<int32_t>(((w >> 12) & 511) ^ 256) - 256;
        translator.LoadAndAdvance(dst, base, delta, (w >> 30) & 1);
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(4);
        continue;
      }
      // Unsigned integer loads (B/H/W/X) and W/X stores. Exclude
      // sign extension, register offsets, writeback and narrow SP forms.
      const bool scaled = (w & 0x3f800000u) == 0x39000000u;
      const bool unscaled = (w & 0x3fa00c00u) == 0x38000000u;
      const bool load = (w & 0x00400000u) != 0;
      const unsigned size = w >> 30;
      if ((scaled || unscaled) && dst != 31 &&
          ((!params.enable_self_profiling && size >= 2) || (load && base != 31))) {
        const int32_t off = scaled ? int32_t(((w >> 10) & 4095) << size)
                                   : int32_t(((w >> 12) & 511) ^ 256) - 256;
        if (load) {
          translator.LoadDirect(
              dst, base, off, static_cast<LiteTranslator::Decoder::LoadStoreSize>(size));
        } else {
          translator.StoreDirect(dst, base, off, size == 3);
        }
        if (!translator.success()) return {false, pc, false, {}};
        translator.FreeTempRegs();
        translator.IncrementInsnAddr(4);
        continue;
      }
    }
    uint8_t insn_size = decoder.Decode(reinterpret_cast<const uint16_t*>(instruction(pc)));
    if (!translator.success()) {
      // A speculative rejection must not consume foreground diagnostics.
      if constexpr (kSnapshot) return {false, translator.GetInsnAddr(), false, {}};
      static uint64_t breaks = 0;
      const auto break_count = __atomic_add_fetch(&breaks, uint64_t{1}, __ATOMIC_RELAXED);
      if (break_count <= 20 || break_count % 50000 == 0) {
        GuestAddr fail_pc = translator.GetInsnAddr();
        uint32_t insn = *instruction(fail_pc);
        TRACE_AND_ALOGD("berberis: JIT break #%lu pc=0x%lx insn=0x%08x",
                        (unsigned long)break_count,
                        (unsigned long)fail_pc,
                        insn);
      }
      return {false, translator.GetInsnAddr(), false, {}};
    }
    translator.FreeTempRegs();
    translator.IncrementInsnAddr(insn_size);
  }

  // A backward branch always ends the region, so this is the state
  // every back-edge leaves.
  auto loop_state = translator.CaptureLoopEntryState();
  Finalize(&translator, translator.GetInsnAddr());

  const bool local_loop = translator.saw_local_back_edge() &&
                          (loop_state.head_pc == start_pc || linked == 0);
  return {translator.success(), translator.GetInsnAddr(), local_loop, loop_state};
}

}  // namespace

Arm64LeafRecipe CaptureArm64Leaf(GuestAddr pc, GuestAddr end) {
  Arm64LeafRecipe r{};
  bool conditional = false;
  for (unsigned i = 0; i <= Arm64LeafRecipe::kMax; ++i) {
    const unsigned span = 4 * (i + 1);
    if (end < pc || end - pc < span || (pc & 4095) + span > 4096) break;
    uint32_t w = *ToHostAddr<const uint32_t>(pc + 4*i);
    if (w == 0xd65f03c0u && i) { r.pc=pc; r.count=i; return r; }
    if (i == Arm64LeafRecipe::kMax) break;
    // Outlined atomic addition or bitwise update, optionally with BTI c. Inline the
    // ordinary decoder operations, including the live LSE capability
    // load. The CBZ edge still enters the original fallback routine.
    if (i == 0 && (w == 0xd503245fu || (w & 0x9f000000u) == 0x90000000u)) {
      static_assert(Arm64LeafRecipe::kMax >= 5);
      const unsigned hint = w == 0xd503245fu;
      const unsigned bytes = 4 * (hint + 5);
      if (end - pc >= bytes && (pc & 4095) <= 4096 - bytes) {
        const auto* body = ToHostAddr<const uint32_t>(pc);
        const auto* ops = body + hint;
        const unsigned tmp = ops[0] & 31;
        const uint32_t op = ops[3];
        const uint32_t kind = op & 0xbf20fc00u;
        // Only word/doubleword LDADD, LDCLR, LDEOR and LDSET. Keep the
        // ordering bits in the original instruction passed to the decoder.
        const bool supported = kind == 0xb8200000u || kind == 0xb8201000u ||
                               kind == 0xb8202000u || kind == 0xb8203000u;
        if ((ops[0] & 0x9f000000u) == 0x90000000u && tmp < 30 &&
            (ops[1] & 0xffc003ffu) == (0x39400000u | (tmp << 5) | tmp) &&
            ops[2] == (0x34000060u | tmp) &&
            supported &&
            (op & 31) < 30 && ((op >> 5) & 31) < 30 && ((op >> 16) & 31) < 30 &&
            ops[4] == 0xd65f03c0u) {
          r.pc = pc;
          r.count = hint + 4;
          for (unsigned j = 0; j < r.count; ++j) r.words[j] = body[j];
          return r;
        }
      }
    }
    // Permit one forward CBZ/CBNZ guard that exits through normal dispatch.
    if (!conditional && (w & 0x7e800000u) == 0x34000000u &&
        (w & 31) < 30 && ((w >> 5) & 0x7ffffu) > 1) {
      r.words[i] = w;
      conditional = true;
      continue;
    }
    if (!LeafWord(w)) {
      // Recognize SXTW, MADD and ADD as a complete leaf ending in RET.
      // The decoder uses the original words and their guest PCs.
      if (i != 0 || (w & 0xfffffc00u) != 0x93407c00u ||  // SXTW Xd,Wn
          (w & 31) >= 30 || ((w >> 5) & 31) >= 30 ||
          end - pc < 16 || (pc & 4095) > 4096 - 16) break;
      const auto* body = ToHostAddr<const uint32_t>(pc);
      const uint32_t mul = body[1], add = body[2];
      if ((mul & 0xffe08000u) != 0x9b000000u ||  // MADD Xd,Xn,Xm,Xa
          (mul & 31) >= 30 || ((mul >> 5) & 31) >= 30 ||
          ((mul >> 16) & 31) >= 30 || ((mul >> 10) & 31) >= 30 ||
          (((mul >> 5) & 31) != (w & 31) && ((mul >> 16) & 31) != (w & 31)) ||
          (add & 0xff800000u) != 0x91000000u ||  // ADD Xd,Xn,#imm{,LSL #12}
          (add & 31) >= 30 || ((add >> 5) & 31) != (mul & 31) ||
          body[3] != 0xd65f03c0u) break;
      r.pc = pc;
      r.count = 3;
      r.words[0] = w;
      r.words[1] = mul;
      r.words[2] = add;
      return r;
    }
    r.words[i]=w;
  }
  return {};
}
void RememberArm64Leaf(Arm64LeafRecipe r, uintptr_t slot, uint32_t host_entry) {
  r.slot = slot;
  r.expected = host_entry;
  const unsigned slot_id = LeafSlot(r.pc);
  const uint8_t index = next_leaf++;
  const auto& oldest = leaves[index];
  // A payload displaced earlier by a PC collision is already retired.
  // Never reinsert its stale copy when the ring eventually wraps.
  if (oldest.count && oldest.pc != r.pc && leaf_index[LeafSlot(oldest.pc)] == index) {
    victims[VictimSlot(oldest.pc)] = oldest;
  }
  // Uninitialized or stale indices may point at an unrelated live recipe.
  const auto& displaced = leaves[leaf_index[slot_id]];
  if (displaced.count && displaced.pc != r.pc && LeafSlot(displaced.pc) == slot_id &&
      leaf_index[slot_id] != index) {
    victims[VictimSlot(displaced.pc)] = displaced;
  }
  leaves[index] = r;
  leaf_index[slot_id] = index;
}

// Returns the success status and
// - in case of success, the pc of the next instruction past the translated region
// - in case of failure, the pc of the failed instruction
// Specifically, returns input pc if we cannot translate even the first instruction.
template <bool kSnapshot>
static std::tuple<bool, GuestAddr> TranslateLiteInput(GuestAddr start_pc,
                                                       MachineCode* machine_code,
                                                       LiteTranslateParams params,
                                                       const uint32_t* snapshot) {
  CHECK_LT(start_pc, params.end_pc);
  if (params.allow_in_region_loops && !params.enable_self_profiling) {
    // MachineCode cannot be reset, so the probing passes write scratch code.
    // Pass 1 identifies a possible local back edge and captures the
    // register state at that edge. Pass 2 checks that the region still
    // translates with that state preloaded (all mappings live from the start
    // leave fewer temps to early instructions). Only then is the looping
    // version written to machine_code.
    MachineCode probe_code;
    auto probe = TranslatePass<kSnapshot>(start_pc, &probe_code, params, nullptr, snapshot);
    if (probe.success && probe.saw_local_back_edge) {
      MachineCode check_code;
      auto check = TranslatePass<kSnapshot>(start_pc, &check_code, params, &probe.loop_entry, snapshot);
      if (check.success && check.stop_pc == probe.stop_pc) {
        auto looped = TranslatePass<kSnapshot>(start_pc, machine_code, params, &probe.loop_entry, snapshot);
        if constexpr (kSnapshot) {
          if (!looped.success || looped.stop_pc != probe.stop_pc) return {false, start_pc};
        } else {
          CHECK(looped.success);
          CHECK_EQ(looped.stop_pc, probe.stop_pc);
        }
        return {true, looped.stop_pc};
      }
    }
  }
  params.allow_in_region_loops = false;
  auto result = TranslatePass<kSnapshot>(start_pc, machine_code, params, nullptr, snapshot);
  return {result.success, result.stop_pc};
}

std::tuple<bool, GuestAddr> TryLiteTranslateRegion(GuestAddr start_pc,
                                                   MachineCode* machine_code,
                                                   LiteTranslateParams params) {
  return TranslateLiteInput<false>(start_pc, machine_code, params, nullptr);
}

bool TranslateLiteSnapshot(GuestAddr pc, const uint32_t* snapshot, MachineCode* code,
                           LiteTranslateParams params) {
  params.enable_self_profiling = false;
  params.counter_location = nullptr;
  auto [success, stop] = TranslateLiteInput<true>(pc, code, params, snapshot);
  return success && stop == params.end_pc && code->install_size() != 0;
}

}  // namespace berberis
