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

#include "berberis/heavy_optimizer/arm64/heavy_optimize_region.h"

#include <cstddef>
#include <cstdint>
#include <tuple>

#include <new>

#include "berberis/assembler/machine_code.h"
#include "berberis/backend/x86_64/code_gen.h"
#include "berberis/backend/x86_64/machine_ir.h"
#include "berberis/base/arena_alloc.h"
#include "berberis/base/checks.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/tracing.h"
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"

#include "frontend.h"

namespace berberis {

// Optimizing (second-gear) translation of the ARM64 region at `pc`. Drives the
// ARM64 decoder through the SemanticsPlayer into the HeavyOptimizerFrontend,
// then lowers the resulting x86_64 MachineIR with x86_64::GenCode. Mirrors
// heavy_optimizer/riscv64/heavy_optimize_region.cc.
//
// Any instruction the frontend does not lower makes it bail (success_ = false),
// so the loop stops and the caller falls back to the lite translator /
// interpreter for that region.
namespace {

struct RegionResult {
  GuestAddr stop;
  bool complete;
  size_t insns;
  bool backedge;
  bool emitted;
  bool entry_loop;
};

// A null threshold callback keeps the unconditional frontend/test API intact.
template <bool kSnapshot = false>
RegionResult BuildRegion(GuestAddr pc, x86_64::MachineIR& machine_ir,
                         const HeavyOptimizeParams& params, size_t (*get_min_insns)(),
                         const uint32_t* snapshot = nullptr) {
  HeavyOptimizerFrontend frontend(&machine_ir, pc);
  SemanticsPlayer sem_player(&frontend);
  Decoder decoder(&sem_player);
  size_t number_of_instructions = 0;

  while (number_of_instructions != params.max_number_of_instructions &&
         frontend.GetInsnAddr() < params.end_pc && !frontend.IsRegionEndReached()) {
    frontend.StartInsn();
    const uint16_t* input;
    if constexpr (kSnapshot) {
      // ARM64 Decode consumes exactly four bytes and advances by four.
      const auto* word = snapshot + number_of_instructions;
      frontend.SetSnapshotInsn(word);
      input = reinterpret_cast<const uint16_t*>(word);
    } else {
      input = ToHostAddr<const uint16_t>(frontend.GetInsnAddr());
    }
    auto size = decoder.Decode(input);
    if (!frontend.success()) {
      // Do not increment the insn counter if we could not generate the instruction.
      break;
    }
    frontend.IncrementInsnAddr(size);
    number_of_instructions++;
  }

  auto stop_pc = frontend.GetInsnAddr();
  frontend.Finalize(stop_pc);

  if (IsConfigFlagSet(kVerboseTranslation) || IsConfigFlagSet(kPrintTranslatedAddrs)) {
    // Trace only after all the potential failure points.
    TRACE("Heavy optimizing 0x%lx (%lu bytes)", pc, stop_pc - pc);
  }

  // ResolveJumps in Finalize discovers backedges. Decide after that, but
  // before register allocation and machine-code generation. A complete tiny
  // loop and an incomplete prefix with a loop deliberately use different rules.
  const bool complete = frontend.success();
  const bool backedge = frontend.has_in_region_backedge();
  const bool emit = !get_min_insns ||
                    (complete ? number_of_instructions >= get_min_insns()
                              : (backedge && stop_pc > pc));
  return {stop_pc, complete, number_of_instructions, backedge, emit, frontend.jumps_to_entry()};
}

RegionResult OptimizeRegion(GuestAddr pc, MachineCode* machine_code,
                            const HeavyOptimizeParams& params, size_t (*get_min_insns)()) {
  Arena arena;
  x86_64::MachineIR machine_ir(&arena);
  auto result = BuildRegion(pc, machine_ir, params, get_min_insns);
  if (result.emitted) x86_64::GenCode(&machine_ir, machine_code);
  return result;
}

}  // namespace

bool TranslateHeavySnapshot(GuestAddr pc, GuestAddr end, const uint32_t* snapshot,
                            MachineCode* code) {
  HeavyOptimizeParams params{.end_pc = end};
  const size_t insns = (end - pc) / sizeof(uint32_t);
  if (insns > params.max_number_of_instructions) return false;
  Arena arena;
  x86_64::MachineIR ir(&arena);
  const auto r = BuildRegion<true>(pc, ir, params, nullptr, snapshot);
  // The cache can retain the union of the previous and current guest spans.
  // A partial loop or early terminator cannot prove exact coverage here.
  if (!r.complete || r.stop != end || r.insns != insns) return false;
  x86_64::GenCode(&ir, code);
  return code->install_size() != 0;
}

struct PreparedHeavyRegion {
  Arena arena;
  x86_64::MachineIR ir{&arena};
};

void PreparedHeavyDeleter::operator()(PreparedHeavyRegion* plan) const {
  delete plan;
}

PreparedHeavyPtr PrepareHeavyRegion(GuestAddr pc,
                                    const HeavyOptimizeParams& params,
                                    size_t (*get_min_insns)(),
                                    GuestAddr* end_pc,
                                    bool* immediate) {
  CHECK(get_min_insns);
  PreparedHeavyPtr plan(new (std::nothrow) PreparedHeavyRegion);
  if (!plan) return {};
  auto r = BuildRegion(pc, plan->ir, params, get_min_insns);
  if (!r.emitted) return {};
  *end_pc = r.stop;
  *immediate = r.entry_loop;
  return plan;
}

void EmitPreparedHeavy(PreparedHeavyRegion& plan, MachineCode* code) {
  x86_64::GenCode(&plan.ir, code);
}

std::tuple<GuestAddr, bool, size_t> HeavyOptimizeRegion(GuestAddr pc,
                                                        MachineCode* machine_code,
                                                        const HeavyOptimizeParams& params,
                                                        bool* out_has_in_region_backedge) {
  const auto r = OptimizeRegion(pc, machine_code, params, nullptr);
  if (out_has_in_region_backedge) {
    *out_has_in_region_backedge = r.backedge;
  }
  return {r.stop, r.complete, r.insns};
}

std::optional<GuestAddr> GenerateHeavyRegionForGearUp(
    GuestAddr pc, MachineCode* machine_code, const HeavyOptimizeParams& params,
    size_t (*get_min_insns)()) {
  CHECK(get_min_insns);
  const auto r = OptimizeRegion(pc, machine_code, params, get_min_insns);
  if (!r.emitted) {
    return std::nullopt;
  }
  return r.stop;
}

}  // namespace berberis
