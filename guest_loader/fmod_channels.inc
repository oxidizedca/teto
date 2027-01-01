// SPDX-License-Identifier: Apache-2.0
// Included only in the ARM64-to-x86_64 guest linker observer.
#include <android/log.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <string_view>

#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/x86_64.h"
#include "berberis/code_gen_lib/code_gen_lib.h"
#include "berberis/guest_abi/guest_arguments.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/tiny_loader/tiny_loader.h"

namespace berberis {
namespace fmod_channels {
namespace {

constexpr int kDefault = 32;
constexpr int kMaximum = 64;

int Target() {
  char value_text[PROP_VALUE_MAX]{};
  const char* text = std::getenv("DROIDLOOM_FMOD_CHANNELS");
  if (!text) {
    __system_property_get("debug.dl.fmod.channels", value_text);
    text = value_text;
  }
  if (!*text) return kDefault;
  int value = 0;
  for (; *text; ++text) {
    if (*text < '0' || *text > '9') return kDefault;
    value = std::min(kMaximum, value * 10 + *text - '0');
  }
  return value;
}

struct Api {
  GuestAddr initialize = 0;
  GuestAddr get_core = 0;  // Studio only
  GuestAddr get_channels = 0;
  GuestAddr set_channels = 0;
};

// Separate release and logging builds. No addresses survive removal of the
// corresponding object from the link map.
struct Group {
  const link_map* core = nullptr;
  const link_map* studio = nullptr;
  std::array<Api, 4> entries{};
};

std::mutex mutex;
Group groups[2];

int Invoke(GuestAddr fn, GuestAddr system, GuestAddr argument) {
  GuestArgumentBuffer args{};
  args.argc = 2;
  args.resc = 1;
  args.argv[0] = system;
  args.argv[1] = argument;
  RunGuestCall(fn, &args);
  return static_cast<int>(args.argv[0]);
}

void Configure(const Api& api, const CPUState& cpu) {
  int limit = static_cast<int>(cpu.x[1]);
  if (!cpu.x[0] || limit <= 0) return;
  int target = std::min(Target(), limit);
  if (!target) return;
  GuestAddr core = cpu.x[0];
  if (api.get_core && (Invoke(api.get_core, cpu.x[0], ToGuestAddr(&core)) || !core)) return;

  int before = 0;
  if (Invoke(api.get_channels, core, ToGuestAddr(&before)) || before <= 0) return;
  int result = 0;
  if (before < target) result = Invoke(api.set_channels, core, target);

  char trace[PROP_VALUE_MAX]{};
  if (__system_property_get("debug.dl.fmod.trace", trace) == 1 && trace[0] == '1') {
    int actual = -1;
    int query = Invoke(api.get_channels, core, ToGuestAddr(&actual));
    __android_log_print(ANDROID_LOG_INFO, "DLFmod",
                        "%s logical=%d original=%d target=%d actual=%d set=%d read=%d",
                        api.get_core ? "studio" : "core", limit, before, target, actual,
                        result, query);
  }
}

void BeforeInit(ThreadState* state, const Api* binding) {
  const int saved_errno = errno;
  const CPUState saved = state->cpu;
  Api api;
  {
    std::lock_guard guard(mutex);
    api = *binding;
  }
  // The guest API can call back into the loader. Never hold the lock here.
  if (api.initialize == saved.insn_addr) Configure(api, saved);
  state->cpu = saved;
  errno = saved_errno;
  // Execute the actual first instruction, including argument checks and
  // branches, then resume normal translation at the resulting guest PC.
  InterpretInsn(state);
}

void Install(const Api* api) {
  auto* cache = TranslationCache::GetInstance();
  auto* entry = cache->AddAndLockForWrapping(api->initialize);
  if (!entry) return;
  MachineCode mc;
  x86_64::Assembler as(&mc);
  constexpr int pc = offsetof(ThreadState, cpu.insn_addr);
  constexpr int where = offsetof(ThreadState, residence);
  as.Movq(as.rdi, api->initialize);
  as.Movq({.base = as.rbp, .disp = pc}, as.rdi);
  as.Movq({.base = as.rbp, .disp = where}, kOutsideGeneratedCode);
  as.Movq(as.rdi, as.rbp);
  as.Movq(as.rsi, reinterpret_cast<intptr_t>(api));
  as.Call(AsHostCode(BeforeInit));
  as.Movq(as.rdx, {.base = as.rbp, .disp = pc});
  as.Movq({.base = as.rbp, .disp = where}, kInsideGeneratedCode);
  EmitIndirectDispatch(&as, as.rdx);
  as.Finalize();
  cache->SetWrappedAndUnlock(api->initialize, entry, false,
                             {GetDefaultCodePoolInstance()->Add(&mc), mc.install_size()});
}

bool Load(const link_map* map, LoadedElfFile* elf) {
  // The Android linker has already loaded the object. Check the header in
  // the first page and use Teto's GNU/SysV export resolver.
  if (!map || !map->l_addr || !map->l_ld) return false;
  auto* header = ToHostAddr<Elf64_Ehdr>(map->l_addr);
  return header->e_machine == EM_AARCH64 && header->e_type == ET_DYN &&
         TinyLoader::LoadFromMemory(map->l_name, header, 4096, elf, nullptr) &&
         elf->load_bias() == map->l_addr && elf->dynamic() == map->l_ld;
}

GuestAddr Function(const LoadedElfFile& elf, const char* name) {
  if (!elf.is_loaded()) return 0;
  auto addr = ToGuestAddr(elf.FindSymbol(name));
  if (!addr || (addr & 3)) return 0;
  for (size_t i = 0; i < elf.phdr_count(); ++i) {
    const auto& ph = elf.phdr_table()[i];
    if (ph.p_type == PT_LOAD && (ph.p_flags & (PF_R | PF_X)) == (PF_R | PF_X) &&
        ph.p_filesz >= 4 && addr - (elf.load_bias() + ph.p_vaddr) <= ph.p_filesz - 4)
      return addr;
  }
  return 0;
}

void Update(Group& group, const link_map* core, const link_map* studio) {
  if (core == group.core && studio == group.studio) return;
  group = {core, studio};
  LoadedElfFile lib, studio_lib;
  // Some Studio builds export Core from the same shared object.
  if (!Load(core ? core : studio, &lib)) return;
  bool have_studio = Load(studio, &studio_lib);
  for (int cpp = 0; cpp <= 1; ++cpp) {
    auto get = Function(lib, cpp ? "_ZN4FMOD6System19getSoftwareChannelsEPi"
                                 : "FMOD_System_GetSoftwareChannels");
    auto set = Function(lib, cpp ? "_ZN4FMOD6System19setSoftwareChannelsEi"
                                 : "FMOD_System_SetSoftwareChannels");
    if (!get || !set) continue;
    auto& direct = group.entries[cpp];
    direct = {Function(lib, cpp ? "_ZN4FMOD6System4initEijPv" : "FMOD_System_Init"), 0, get, set};
    if (direct.initialize) Install(&direct);
    if (!have_studio) continue;
    auto& via_studio = group.entries[2 + cpp];
    via_studio = {
        Function(studio_lib, cpp ? "_ZN4FMOD6Studio6System10initializeEijjPv"
                                 : "FMOD_Studio_System_Initialize"),
        Function(studio_lib, cpp ? "_ZNK4FMOD6Studio6System13getCoreSystemEPPNS_6SystemE"
                                 : "FMOD_Studio_System_GetCoreSystem"),
        get, set};
    if (via_studio.initialize && via_studio.get_core) Install(&via_studio);
  }
}

void OnLinkMap(const link_map* link) {
  const link_map* core[2]{};
  const link_map* studio[2]{};
  bool ambiguous[2]{};
  for (auto* p = link; p; p = p->l_next) {
    if (!p->l_name) continue;
    std::string_view name(p->l_name);
    auto slash = name.rfind('/');
    if (slash != std::string_view::npos) name.remove_prefix(slash + 1);
    const int i = name.ends_with("L.so");
    if (name == "libfmod.so" || name == "libfmodL.so") {
      if (core[i]) ambiguous[i] = true;
      core[i] = p;
    } else if (name == "libfmodstudio.so" || name == "libfmodstudioL.so") {
      if (studio[i]) ambiguous[i] = true;
      studio[i] = p;
    }
  }
  std::lock_guard guard(mutex);
  for (int i = 0; i < 2; ++i) {
    if (ambiguous[i]) {
      groups[i] = {};
    } else {
      Update(groups[i], core[i], studio[i]);
    }
  }
}

}  // namespace
}  // namespace fmod_channels
}  // namespace berberis
