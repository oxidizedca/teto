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

#include "translator.h"

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <bit>
#include <ctime>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <tuple>
#include <utility>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/tracing.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/gettid.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/jit_retire.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/heavy_optimizer/arm64/heavy_optimize_region.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/jit_pages.h"
#include "berberis/runtime_primitives/compiler_fork.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

namespace {

// Syntax sugar.
GuestCodeEntry::Kind kSpecialHandler = GuestCodeEntry::Kind::kSpecialHandler;
GuestCodeEntry::Kind kInterpreted = GuestCodeEntry::Kind::kInterpreted;
GuestCodeEntry::Kind kLiteTranslated = GuestCodeEntry::Kind::kLiteTranslated;
GuestCodeEntry::Kind kHeavyOptimized = GuestCodeEntry::Kind::kHeavyOptimized;

// Translation strategy. The default is the two-gear tier: lite-translate every
// region first, then re-translate hot regions (those crossing the hotness
// counter) with the heavy optimizer (integer, branch, load/store, scalar FP,
// NEON integer). Instructions the heavy frontend does not yet handle make it
// bail, and a bailed region re-lite-translates rather than dropping to the
// interpreter. The single-gear lite tier and interpret-only remain available,
// opt-in via `berberis.mode=<name>` / BERBERIS_MODE (e.g. for bisection).
enum class TranslationMode {
  kInterpretOnly,
  kLiteTranslateOrFallbackToInterpret,
  kTwoGear,
  kNumModes,
};

TranslationMode g_translation_mode = TranslationMode::kTwoGear;

void InitHeavyWorkers();

// A placement hint only. Counted bodies have unique 32-byte aligned
// host addresses. Store the entire identity with a monotonic ms stamp
// in one atomic word. A collision only forgets an old candidate.
constexpr size_t kStampCount = 32768;
static_assert(sizeof(HostCodeAddr) == 4 && std::atomic<uint64_t>::is_always_lock_free);
constinit std::atomic<uint64_t> stamps[kStampCount]{};
constexpr uint64_t kStampBits = 27;

unsigned HotWindowMs() {
  static const unsigned window = []() -> unsigned {
    ConfigStr config("BERBERIS_HOT_MS", "berberis.hot_ms");
    const char* text = config.get();
    if (!text) return hot_profile::adaptive_mode.load() ? 100 : 0;
    char* end;
    unsigned long n = strtoul(text, &end, 10);
    return end != text && !*end && n <= 60000 ? n : 0;
  }();
  return window;
}

uint64_t NowMs() {
  ScopedErrno preserve;
  timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
  return uint64_t(t.tv_sec) * 1000 + t.tv_nsec / 1000000;
}

bool MayPredict(HostCodeAddr addr) {
  if (!addr || (addr & 31)) return false;
  if (hot_profile::adaptive_mode.load(std::memory_order_relaxed))
    return hot_profile::sampling_tid.load(std::memory_order_relaxed) &&
           !hot_profile::fast_paused.load(std::memory_order_relaxed) && HotWindowMs();
  return !hot_profile::live_mode.load(std::memory_order_relaxed) && HotWindowMs() &&
         !hot_pool_closed.load(std::memory_order_relaxed) &&
         !speculative_closed.load(std::memory_order_relaxed);
}

void RememberCounted(HostCodeAddr addr) {
  if (!MayPredict(addr)) return;
  const auto now = NowMs();
  if (!now || (now >> (64 - kStampBits))) return;
  stamps[(addr >> 6) % kStampCount].store((now << kStampBits) | (addr >> 5),
                                          std::memory_order_relaxed);
}

bool FastPromotion(HostCodeAddr addr) {
  if (!MayPredict(addr)) return false;
  // Check the triggering thread here, never in a Heavy worker. The counter
  // itself is shared, so this is a weak prior, not a per-thread hit count.
  if (hot_profile::adaptive_mode.load(std::memory_order_relaxed) &&
      hot_profile::sampling_tid.load(std::memory_order_relaxed) != GettidSyscall()) return false;
  const auto stamp = stamps[(addr >> 6) % kStampCount].load(std::memory_order_relaxed);
  if ((stamp & ((1ULL << kStampBits) - 1)) != (addr >> 5)) return false;
  const auto start = stamp >> kStampBits;
  const auto now = NowMs();
  return start && now >= start && now - start <= HotWindowMs();
}

void UpdateTranslationMode() {
  // Indices must match the TranslationMode enum order.
  constexpr const char* kTranslationModeNames[] = {
      "interpret-only",
      "lite-translate-or-interpret",
      "two-gear",
  };
  static_assert(static_cast<int>(TranslationMode::kNumModes) ==
                sizeof(kTranslationModeNames) / sizeof(char*));

  const char* config_mode = GetTranslationModeConfig();
  if (!config_mode) {
    return;
  }
  for (int i = 0; i < static_cast<int>(TranslationMode::kNumModes); i++) {
    if (0 == strcmp(config_mode, kTranslationModeNames[i])) {
      g_translation_mode = TranslationMode(i);
      TRACE("translation mode is manually set to '%s'", config_mode);
      return;
    }
  }
  LOG_ALWAYS_FATAL("Unrecognized translation mode '%s'", config_mode);
}

enum class TranslationGear {
  kFirst,
  kSecond,
};

// A hot first-gear region can end in a strided key-range scan, either
// directly at its entry or following a short setup. Use its recorded size
// only as a hint. The Lite passes still decode and verify the entire loop.
bool EndsInRangeScan(GuestAddr pc, uint32_t size, const uint32_t* snapshot = nullptr) {
  constexpr unsigned kBody = 7 * sizeof(uint32_t);
  // The region entry is executable. Do not probe beyond that same 4 KiB page.
  if (size < kBody || size > 20 * sizeof(uint32_t) || ((pc | size) & 3) != 0 ||
      (pc & 4095) + size > 4096) return false;
  const auto* w = snapshot ? snapshot + (size - kBody) / sizeof(uint32_t)
                           : ToHostAddr<const uint32_t>(pc + size - kBody);
  // B.NE back six words, with a forward B.LO out of the loop.
  if (w[6] != 0x54ffff41u || (w[3] & 0xff80001fu) != 0x54000003u ||
      ((w[3] >> 5) & 0x7ffff) < 4) return false;

  // LDUR Wkey,[Xp,#off]; SUB Wkey,Wkey,Wlo; CMP Wkey,Wwidth.
  const unsigned key = w[0] & 31, ptr = (w[0] >> 5) & 31;
  const unsigned lo = (w[1] >> 16) & 31, width = (w[2] >> 16) & 31;
  if ((w[0] & 0xffe00c00u) != 0xb8400000u ||
      (w[1] & 0xffe0ffffu) != (0x4b000000u | (key << 5) | key) ||
      (w[2] & 0xffe0ffffu) != (0x6b00001fu | (key << 5))) return false;

  // SUBS Xleft,Xleft,#step; ADD Xp,Xp,#step. Keep independent live
  // inputs, so a later load fault can reconstruct the prior SUBS flags.
  const unsigned left = w[4] & 31, step = (w[4] >> 10) & 4095;
  if (!step || w[4] != (0xf1000000u | (step << 10) | (left << 5) | left) ||
      w[5] != (0x91000000u | (step << 10) | (ptr << 5) | ptr)) return false;
  const uint32_t regs = (1u << key) | (1u << ptr) | (1u << lo) | (1u << width) | (1u << left);
  return (regs & (1u << 31)) == 0 && std::popcount(regs) == 5;
}

size_t GetExecutableRegionSize(GuestAddr pc) {
  // With kGuestPageSize>=4k we scan at least 1k instructions, which should be enough for a single
  // region.
  auto [is_exec, exec_size] =
      GuestMapShadow::GetInstance()->GetExecutableRegionSize(pc, config::kGuestPageSize);
  // Must be called on pc which is already proven to be executable.
  CHECK(is_exec);
  return exec_size;
}

}  // namespace

// Rebuild without reading or publishing the guest mapping. Caller owns a
// bounded private copy and discards the entire MachineCode on any rejection.
bool RecompileSnapshot(GuestAddr pc, const uint32_t* words, uint32_t bytes, bool heavy,
                       MachineCode* code) {
  if (!words || !code || code->install_size() || !bytes || bytes > 4096 ||
      ((pc | bytes | reinterpret_cast<uintptr_t>(words)) & 3) ||
      pc > GetGuestAddrRangeEnd() - bytes) return false;
  const GuestAddr end = pc + bytes;
  if (heavy) return TranslateHeavySnapshot(pc, end, words, code);

  LiteTranslateParams params{.end_pc = end};
  params.enable_reg_mapping = !IsConfigFlagSet(kDisableRegMap);
  params.allow_in_region_loops = params.enable_reg_mapping && EndsInRangeScan(pc, bytes, words);
  // Bypass InstallLiteRegion: no live-guest probing, leaf capture,
  // registration, counter, code-pool reservation or publication here.
  return TranslateLiteSnapshot(pc, words, code, params);
}

void InitTranslatorArch() {
  // Install Berberis's host SIGSEGV/SIGBUS handler. This used to live in
  // runtime/berberis.cc inside `#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)`,
  // but that file is compiled into the host-agnostic libberberis_runtime which
  // does not get the ARM64 cflag — the call was silently elided. Hooking it
  // here (the arm64-specific translator) ensures the host fault signals are
  // claimed for arm64 guest processes.
  ClaimHostFaultSignals();
  UpdateTranslationMode();
  if (g_translation_mode == TranslationMode::kTwoGear) hot_profile::Init();
  InitHeavyWorkers();
}

static std::tuple<bool, HostCodePiece, size_t, GuestCodeEntry::Kind> InstallLiteRegion(
    GuestAddr pc, LiteTranslateParams params, uint32_t previous_size, bool hot = false) {
  MachineCode machine_code;

  params.end_pc = pc + GetExecutableRegionSize(pc);
  // enable direct dispatch
  // JIT is stable (16 breaks total, all register pressure). Enable direct
  // dispatch so regions chain directly through the translation cache instead
  // of returning to the ExecuteGuest loop on every region boundary.
  params.allow_dispatch = true;
  // Diagnostic knob: BERBERIS_FLAGS=disable-reg-map (or
  // `setprop berberis.flags disable-reg-map`) turns off cross-instruction
  // guest->host register mapping so every guest register read/write goes
  // through ThreadState memory. Mirrors the riscv64 translator; used to bisect
  // register-mapping codegen bugs from the interpreter-equivalent path.
  if (IsConfigFlagSet(kDisableRegMap)) {
    params.enable_reg_mapping = false;
  }
  // Probe only the hot fallback, after rechecking this translation's
  // executable extent. Leave the initial counting pass untouched.
  if (previous_size && params.enable_reg_mapping && previous_size <= params.end_pc - pc) {
    params.allow_in_region_loops = EndsInRangeScan(pc, previous_size);
  }
  // Capture recipes after first-gear profiling, when dispatch is enabled.
  // The callee slot supplies the expected host entry. The inline path uses
  // the recipe while the slot still contains that entry.
  Arm64LeafRecipe leaf{};
  if (!params.enable_self_profiling && params.allow_dispatch)
    leaf = CaptureArm64Leaf(pc, params.end_pc);
  auto [success, stop_pc] = TryLiteTranslateRegion(pc, &machine_code, params);

  size_t size = stop_pc - pc;


  if (success) {
    // region digitalis
    // A null install means the code pool could not get an executable region
    // (memory pressure). Report failure so the caller installs an interpreted
    // entry -- never kill the app over a JIT allocation.
    HostCodePiece piece =
        InstallTranslated(&machine_code, pc, size, "lite", params.enable_self_profiling, hot);
    if (piece.code == kNullHostCodeAddr) {
      return {false, {}, 0, {}};
    }
    if (leaf.count && size == (leaf.count+1)*4u) {
      auto slot=TranslationCache::GetInstance()->GetHostCodePtr(pc);
      RememberArm64Leaf(leaf,reinterpret_cast<uintptr_t>(slot),piece.code);
    }
    // Never move initial counting bodies or leaf identities captured by callers.
    const bool eligible = previous_size && !params.enable_self_profiling &&
                          !(leaf.count && size == (leaf.count+1)*4u) &&
                          hot_profile::live_mode.load(std::memory_order_relaxed);
    if (eligible && hot && hot_profile::adaptive_mode.load(std::memory_order_relaxed))
      piece = hot_profile::StageHot(&machine_code, pc, size, piece, false);
    return {true, piece, size, eligible ? GuestCodeEntry::Kind::kFinalLite : kLiteTranslated};
    // endregion
  }

  if (size == 0) {
    // Cannot translate even single instruction - the attempt failed.
    return {false, {}, 0, {}};
  }

  // Partial success: re-translate up to the point of failure with end_pc clamped.
  MachineCode another_machine_code;
  params.end_pc = stop_pc;
  std::tie(success, stop_pc) = TryLiteTranslateRegion(pc, &another_machine_code, params);
  CHECK(success);
  CHECK_EQ(stop_pc, params.end_pc);

  // region digitalis
  HostCodePiece range_piece = InstallTranslated(
      &another_machine_code, pc, size, "lite_range", params.enable_self_profiling, hot);
  if (range_piece.code == kNullHostCodeAddr) {
    return {false, {}, 0, {}};
  }
  // endregion
  return {true, range_piece, size, kLiteTranslated};
}

// Preserve the existing test entry point and its explicit loop policy.
std::tuple<bool, HostCodePiece, size_t, GuestCodeEntry::Kind> TryLiteTranslateAndInstallRegion(
    GuestAddr pc,
    LiteTranslateParams params = LiteTranslateParams()) {
  return InstallLiteRegion(pc, params, /*previous_size=*/0);
}

// Minimum guest-instruction count for a region to be worth gearing up to the
// heavy optimizer. Below this, the optimizing tier's global passes (register
// allocation, loop-invariant hoisting, flag folding) have too little scope to
// recoup their higher per-instruction codegen overhead, so the heavy region
// runs no faster — and on tiny flag-heavy regions, slower — than the lite tier's
// tight single-pass output. Declining gear-up keeps the lite region, which is
// always correct and never slower than lite. Tunable via BERBERIS_GEARUP_MIN_INSNS
// for measurement sweeps.
constexpr size_t kDefaultGearUpMinInsns = 20;

size_t GetGearUpMinInsns() {
  static const size_t value = []() -> size_t {
    static ConfigStr config("BERBERIS_GEARUP_MIN_INSNS", "berberis.gearup_min_insns");
    const char* str = config.get();
    if (str) {
      char* end = nullptr;
      unsigned long parsed = strtoul(str, &end, 10);
      if (end != str && (*end == '\0' || *end == '\n')) {
        return static_cast<size_t>(parsed);
      }
    }
    return kDefaultGearUpMinInsns;
  }();
  return value;
}

// A first-gear span alone cannot bound Heavy: it may cross an unconditional
// jump if an earlier branch targets the following word. Only rule out a
// straight-line prefix ending in a real transfer. The executable first word
// has already been checked; never inspect another 4 KiB page here.
static bool BelowHeavyThreshold(GuestAddr pc, uint32_t size) {
  if (!size || ((pc | size) & 3) || size > 19 * sizeof(uint32_t) ||
      (pc & 4095) + size > 4096 || size / sizeof(uint32_t) >= GetGearUpMinInsns()) {
    return false;
  }
  const auto* words = ToHostAddr<const uint32_t>(pc);
  const unsigned last = size / sizeof(uint32_t) - 1;
  const uint32_t tail = words[last];
  // B/BL to the next instruction keeps Heavy decoding. Leave interior
  // backward jumps and loops to the normal front end too.
  if ((tail & 0x7c000000u) == 0x14000000u) {
    const unsigned imm = tail & 0x03ffffffu;
    if (imm <= 1 || imm >= (1u << 26) - last) return false;
  } else {
    const uint32_t op = tail & 0xfffffc1fu;
    if (op != 0xd61f0000u && op != 0xd63f0000u && op != 0xd65f0000u) return false;
  }
  for (unsigned i = 0; i < last; ++i) {
    // Entire branch, exception and system class, including conditional
    // branches. A failed prefix without any backedge cannot be promoted.
    if ((words[i] & 0x1c000000u) == 0x14000000u) return false;
  }
  return true;
}

// Optimizing (second-gear) translation install. The heavy optimizer translates
// the region; if it bails on an instruction it does not yet handle, this returns
// {false, ...} and the caller re-lite-translates the whole region.
static std::tuple<bool, HostCodePiece, size_t, GuestCodeEntry::Kind> InstallHeavyRegion(
    GuestAddr pc, bool hot) {
  MachineCode machine_code;
  const auto stop = GenerateHeavyRegionForGearUp(
      pc, &machine_code, {.end_pc = pc + GetExecutableRegionSize(pc)}, GetGearUpMinInsns);
  if (!stop) {
    return {false, {}, 0, {}};
  }
  const size_t size = *stop - pc;
  HostCodePiece piece = InstallTranslated(&machine_code, pc, size, "heavy", false, hot);
  if (piece.code == kNullHostCodeAddr) {
    return {false, {}, 0, {}};
  }
  if (hot && hot_profile::adaptive_mode.load(std::memory_order_relaxed))
    piece = hot_profile::StageHot(&machine_code, pc, size, piece, true);
  return {true, piece, size, kHeavyOptimized};
}

// Preserve the one-argument test entry point.
std::tuple<bool, HostCodePiece, size_t, GuestCodeEntry::Kind> HeavyOptimizeAndInstallRegion(
    GuestAddr pc) {
  return InstallHeavyRegion(pc, false);
}

namespace {

// The foreground performs decoding, including every guest-memory read and
// the normal cost/eligibility check. Each job exclusively owns its finalized
// IR and arena. Workers never fetch guest instructions or own a cache entry.
struct HeavyJob {
  GuestAddr pc = 0;
  uint32_t size = 0;
  HostCodeAddr expected_lite = kNullHostCodeAddr;
  PreparedHeavyPtr plan;
  bool hot;
};

HostCodePiece CompilePrepared(HeavyJob& job, const char* tag) {
  MachineCode code;
  EmitPreparedHeavy(*job.plan, &code);
  // Avoid consuming code-pool space if the mapping changed during
  // codegen. The definitive generation check is still under the cache
  // lock, after installation.
  if (job.expected_lite != kNullHostCodeAddr &&
      TranslationCache::GetInstance()->GetHostCodePtr(job.pc)->load() != job.expected_lite) {
    return {kNullHostCodeAddr, 0};
  }
  const auto piece = InstallTranslated(&code, job.pc, job.size, tag, false, job.hot);
  if (job.hot && hot_profile::adaptive_mode.load(std::memory_order_relaxed))
    return hot_profile::StageHot(&code, job.pc, job.size, piece, true);
  return piece;
}

class HeavyWorkers {
 public:
  explicit HeavyWorkers(unsigned limit) : limit_(limit) {}

  // A true return consumes the caller's translating entry, including
  // when the cache has already invalidated this mapping.
  bool Submit(HeavyJob& job, GuestCodeEntry* entry, HostCodePiece fallback) {
    // Do not block guest threads behind other producers or a fork.
    if (pthread_mutex_trylock(&mutex_) != 0) return false;
    // Absorb a short burst without making the submitting thread run the
    // backend. The queue stays bounded even with a single worker.
    if (stopping_ || count_ >= kQueueCapacity || !StartLocked()) {
      pthread_mutex_unlock(&mutex_);
      return false;
    }

    job.expected_lite = fallback.code;
    auto* cache = TranslationCache::GetInstance();
    if (cache->PublishTranslation(job.pc, entry, job.size,
                                  GuestCodeEntry::Kind::kPendingHeavy, fallback) &&
        cache->GetHostCodePtr(job.pc)->load() == fallback.code) {
      queue_[(head_ + count_) % kQueueCapacity] = std::move(job);
      ++count_;
      pthread_cond_signal(&wake_);
    }
    pthread_mutex_unlock(&mutex_);
    return true;
  }

  // Stop and join all workers before copying the address space. The
  // queue lock stays held until fork returns in the parent and child.
  // No worker is joined while holding a lock it may need.
  void BeforeFork() {
    pthread_mutex_lock(&fork_mutex_);
    pthread_mutex_lock(&mutex_);
    stopping_ = true;
    pthread_cond_broadcast(&wake_);
    pthread_mutex_unlock(&mutex_);
    for (unsigned i = 0; i < started_; ++i) {
      CHECK_EQ(pthread_join(threads_[i], nullptr), 0);
    }
    pthread_mutex_lock(&mutex_);
    jit_pages::queue.Pause();
    CHECK_EQ(count_, 0u);
    started_ = 0;
  }

  void AfterFork(bool shutting_down = false) {
    jit_pages::queue.Resume(shutting_down);
    disabled_ |= shutting_down;
    stopping_ = disabled_;
    pthread_mutex_unlock(&mutex_);
    pthread_mutex_unlock(&fork_mutex_);
  }

 private:
  static constexpr unsigned kQueueCapacity = 16;
  static constexpr unsigned kMaxThreads = 4;

  bool StartLocked() {
    if (started_) return true;
    // Inherit a blocked guest signal mask. Compiler threads have no
    // ThreadState and must never become recipients of guest signals.
    sigset_t block, old;
    sigfillset(&block);
    if (pthread_sigmask(SIG_SETMASK, &block, &old) != 0) return false;
    while (started_ < limit_) {
      if (pthread_create(&threads_[started_], nullptr, WorkerEntry, this) != 0) break;
      ++started_;
    }
    CHECK_EQ(pthread_sigmask(SIG_SETMASK, &old, nullptr), 0);
    return started_ != 0;
  }

  static void* WorkerEntry(void* context) {
    pthread_setname_np(pthread_self(), "DigitalisHeavy");
    // Lower only this worker's priority. A denied request is harmless.
    nice(5);
    static_cast<HeavyWorkers*>(context)->Run();
    return nullptr;
  }

  void Run() {
    auto* cache = TranslationCache::GetInstance();
    for (;;) {
      pthread_mutex_lock(&mutex_);
      while (!count_ && !stopping_) pthread_cond_wait(&wake_, &mutex_);
      if (!count_) {
        pthread_mutex_unlock(&mutex_);
        return;
      }
      HeavyJob job = std::move(queue_[head_]);
      head_ = (head_ + 1) % kQueueCapacity;
      --count_;
      pthread_mutex_unlock(&mutex_);

      // Early rejection avoids work on an invalidated mapping. The
      // definitive check and switch are together under the cache lock.
      if (cache->GetHostCodePtr(job.pc)->load() != job.expected_lite) continue;
      const auto result = CompilePrepared(job, "heavy_async");
      cache->FinishBackgroundTranslation(job.pc, job.expected_lite, job.size, result);
      jit_pages::queue.MaybeStart();
    }
  }

  const unsigned limit_;
  pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_t fork_mutex_ = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t wake_ = PTHREAD_COND_INITIALIZER;
  pthread_t threads_[kMaxThreads]{};
  HeavyJob queue_[kQueueCapacity];
  unsigned head_ = 0;
  unsigned count_ = 0;
  unsigned started_ = 0;
  bool stopping_ = false;
  bool disabled_ = false;
};

// Process lifetime. The runtime can still be called by native destructors
// after the exit handler has disabled submissions.
HeavyWorkers* workers = nullptr;

void PauseHeavyWorkers() { workers->BeforeFork(); }
void ResumeHeavyWorkers() { workers->AfterFork(); }
void StopHeavyWorkers() {
  workers->BeforeFork();
  workers->AfterFork(/*shutting_down=*/true);
}

void InitHeavyWorkers() {
  if (g_translation_mode != TranslationMode::kTwoGear) return;
  ConfigStr config("BERBERIS_HEAVY_WORKERS", "berberis.heavy_workers");
  const char* value = config.get();
  if (!value) value = "1";
  if (value[0] < '1' || value[0] > '4' || value[1] != '\0') return;
  auto* pool = new (std::nothrow) HeavyWorkers(value[0] - '0');
  if (!pool) return;
  workers = pool;
  if (pthread_atfork(PauseHeavyWorkers, ResumeHeavyWorkers, ResumeHeavyWorkers) != 0) {
    workers = nullptr;
    delete pool;
    return;
  }
  static const CompilerForkHooks hooks{PauseHeavyWorkers, ResumeHeavyWorkers};
  compiler_fork_hooks.store(&hooks, std::memory_order_release);
  if (std::atexit(StopHeavyWorkers) != 0) StopHeavyWorkers();
}

}  // namespace

template <TranslationGear kGear = TranslationGear::kFirst>
void TranslateRegion(GuestAddr pc) {
  TranslationCache* cache = TranslationCache::GetInstance();

  HostCodePiece previous{};
  HostCodeAddr source = kNullHostCodeAddr;
  GuestCodeEntry* entry;
  if constexpr (kGear == TranslationGear::kFirst) {
    entry = cache->AddAndLockForTranslation(pc, 0);
  } else {
    CHECK(g_translation_mode == TranslationMode::kTwoGear);
    entry = cache->LockForGearUpTranslation(pc, workers ? &previous : nullptr, &source);
  }
  if (!entry) {
    return;
  }

  GuestMapShadow* guest_map_shadow = GuestMapShadow::GetInstance();
  auto [is_executable, first_insn_size] = IsPcExecutable(pc, guest_map_shadow);
  if (!is_executable) {
    cache->SetTranslatedAndUnlock(pc, entry, first_insn_size, kSpecialHandler, {kEntryNoExec, 0});
    return;
  }

  bool success = false;
  HostCodePiece host_code_piece{kEntryInterpret, 0};
  size_t size = first_insn_size;
  GuestCodeEntry::Kind kind = kInterpreted;

  if (g_translation_mode == TranslationMode::kInterpretOnly) {
    // berberis.mode=interpret-only: install the interpreter for every region,
    // bypassing the JIT. Diagnostic knob to bisect a JIT codegen bug (correct
    // under interpret-only) from an interpreter/syscall/proxy bug (still wrong).
    // success stays false -> counts as a jit_failure below, as before.
  } else if (g_translation_mode == TranslationMode::kTwoGear &&
             kGear == TranslationGear::kSecond) {
    // Hot region gearing up: try the optimizing tier; if the heavy frontend
    // bails on an instruction it does not yet handle, re-lite so the hot region
    // stays JIT-compiled; only then interpret.
    // Proven short blocks still get normal hot Lite installation, including
    // leaf capture and guarded call inlining, without the counting prologue.
    // Make the decision before preparing IR or handing a job to a worker.
    const bool hot = hot_profile::Predicted(pc) || FastPromotion(source);
    const bool try_heavy = !BelowHeavyThreshold(pc, entry->guest_size);
    if (try_heavy && !workers) {
      std::tie(success, host_code_piece, size, kind) = InstallHeavyRegion(pc, hot);
    } else if (try_heavy) {
      GuestAddr end = pc;
      bool immediate = false;
      auto plan = PrepareHeavyRegion(pc, {.end_pc = pc + GetExecutableRegionSize(pc)},
                                     GetGearUpMinInsns, &end, &immediate);
      if (plan) {
        HeavyJob job{pc, static_cast<uint32_t>(end - pc), kNullHostCodeAddr, std::move(plan), hot};
        // A captured loop that jumps straight back to this entry
        // can immediately benefit from the optimized back edge. Finish it
        // here to avoid entering or translating additional loop fragments.
        // Very short regions have little backend work to overlap. Avoid
        // waking a worker and executing more Lite fragments in the meantime.
        // This gate only changes where the backend runs, never eligibility.
        constexpr unsigned kMinQueuedInsns = 32;
        if (!immediate && job.size >= kMinQueuedInsns * sizeof(uint32_t) &&
            workers->Submit(job, entry, previous)) {
          return;
        }
        // Keep the synchronous path for a saturated or unavailable pool.
        // The preparation work is still usable on this thread.
        host_code_piece = CompilePrepared(job, "heavy");
        success = host_code_piece.code != kNullHostCodeAddr;
        kind = kHeavyOptimized;
        size = job.size;
      }
    }
    if (!success) {
      std::tie(success, host_code_piece, size, kind) =
          InstallLiteRegion(pc, LiteTranslateParams{}, entry->guest_size, hot);
    }
  } else {
    // First gear: lite-translate, falling back to the interpreter. In two-gear
    // mode enable self-profiling so the hotness counter can trigger the gear-up
    // (berberis_HandleLiteCounterThresholdReached); the default mode leaves it
    // off, preserving the historical single-gear behaviour exactly.
    LiteTranslateParams params;
    if (g_translation_mode == TranslationMode::kTwoGear && cache->CounterBudgetAvailable()) {
      params.enable_self_profiling = true;
      params.counter_location = &entry->invocation_counter;
    }
    std::tie(success, host_code_piece, size, kind) = TryLiteTranslateAndInstallRegion(pc, params);
    if (success && kind == kLiteTranslated && params.enable_self_profiling) {
      RememberCounted(host_code_piece.code);
    }
    if (success && kind == kLiteTranslated && !params.enable_self_profiling) {
      kind = GuestCodeEntry::Kind::kUncountedLite;
    }
  }

  if (!success) {
    host_code_piece = {kEntryInterpret, 0};
    size = first_insn_size;
    kind = kInterpreted;
  }
  cache->SetTranslatedAndUnlock(pc, entry, size, kind, host_code_piece);

}

// ATTENTION: This symbol gets called directly, without PLT. To keep text
// sharable we should prevent preemption of this symbol, so do not export it!
extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleNotTranslated(
    ThreadState* state) {
  TranslateRegion(state->cpu.insn_addr);
}

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleInterpret(
    ThreadState* state) {
  // This permanent entry only compares successor slot values. The actual
  // callable address is loaded afresh by berberis_GetDispatchAddress.
  const bool park = hot_profile::live_mode.load(std::memory_order_relaxed);
  if (park) jit_retire::Park(state);
  InterpretDispatchBatch(state, 500, TranslationCache::GetInstance(),
                         g_translation_mode != TranslationMode::kInterpretOnly);
  if (park) jit_retire::Resume(state);
}

extern "C" __attribute__((used, __visibility__("hidden"))) const void* berberis_GetDispatchAddress(
    ThreadState* state) {
  CHECK(state);
  if (ArePendingSignalsPresent(*state)) {
    return AsHostCode(kEntryExitGeneratedCode);
  }
  return AsHostCode(TranslationCache::GetInstance()->GetHostCodePtr(state->cpu.insn_addr)->load());
}

extern "C" __attribute__((used, __visibility__("hidden"))) void
berberis_HandleLiteCounterThresholdReached(ThreadState* state) {
  // Only reachable in two-gear mode: the hotness counter is only emitted when
  // self-profiling is enabled, which the default (single-gear) mode never does.
  CHECK(g_translation_mode == TranslationMode::kTwoGear);
  TranslateRegion<TranslationGear::kSecond>(state->cpu.insn_addr);
}

}  // namespace berberis
