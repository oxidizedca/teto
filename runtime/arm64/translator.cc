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

#include "berberis/runtime/translator.h"
#include "translator.h"

#include <cstdint>
#include <cstdlib>
#include <tuple>

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/profiler_interface.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/runtime_primitives/virtual_guest_call_frame.h"

#include "berberis/runtime_primitives/jit_retire.h"

namespace berberis {

namespace {

// Use aligned address of this variable as the default stop address for guest execution.
// It should never coincide with any guest address or address of a wrapped host symbol.
// Unwinder might examine nearby insns.
alignas(4) uint32_t g_native_bridge_call_guest[] = {
    // <native_bridge_call_guest>:
    0xd503'201f,  // nop
    0xd503'201f,  // nop  <--
    0xd503'201f,  // nop
};

}  // namespace

HostCodePiece InstallTranslated(MachineCode* machine_code,
                                GuestAddr pc,
                                size_t size,
                                const char* prefix,
                                bool counted,
                                bool hot) {
  HostCodeAddr host_code = jit_retire::InstallIfMutable(machine_code, pc);
  // Only counted first-gear code is transient. Keep promoted Lite and
  // Heavy together, preserving both the mutable pool and the normal fallback.
  if (!host_code && counted) {
    if (auto* pool = GetColdCodePoolInstance()) host_code = pool->Add(machine_code);
  }
  if (!host_code && !counted && hot && !hot_profile::adaptive_mode.load(std::memory_order_relaxed)) {
    const bool verified = hot_profile::verified::Match(pc);
    host_code = TryInstallHot(machine_code, verified || hot_profile::FilePredicted(pc));
    if (verified) {
      hot_profile::verified::used.fetch_add(1, std::memory_order_relaxed);
      if (host_code) hot_profile::verified::installed.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (!host_code) host_code = GetDefaultCodePoolInstance()->Add(machine_code);
  ProfilerLogGeneratedCode(AsHostCode(host_code), machine_code->install_size(), pc, size, prefix);
  return {host_code, machine_code->install_size()};
}

// Check whether the given guest program counter is executable.
// ARM64 instructions are always 4 bytes aligned.
std::tuple<bool, uint8_t> IsPcExecutable(GuestAddr pc, GuestMapShadow* guest_map_shadow) {
  constexpr uint8_t kInsnSize = 4;
  if (!guest_map_shadow->IsExecutable(pc, kInsnSize)) {
    return {false, kInsnSize};
  }
  return {true, kInsnSize};
}

void InitTranslator() {
  InitTranslatorArch();
  InitVirtualGuestCallFrameReturnAddress(ToGuestAddr(g_native_bridge_call_guest + 1));
  InitInterpreter();
}

}  // namespace berberis
