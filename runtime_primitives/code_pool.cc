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

#include "berberis/runtime_primitives/code_pool.h"

#include <atomic>
#include <cstring>
#include <new>
#include <mutex>

#include "berberis/base/forever_alloc.h"
#include "berberis/runtime_primitives/exec_region_anonymous.h"

#if defined(__BIONIC__)
#include "berberis/runtime_primitives/exec_region_elf_backed.h"
#endif

#include "jit_retire.inc"
#include "berberis/runtime_primitives/hot_profile.h"

namespace berberis {

void* DataPool::AddRaw(const void* ptr, uint32_t size) {
  void* result;
  // Take the lock to allocate in arena.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    result = arena_.Alloc(size, /* align = */ 16);
  }
  memcpy(result, ptr, size);
  return result;
}

namespace {
using HotPool = CodePool<ExecRegionAnonymousFactory>;
constexpr size_t kHotBytes = 4 * 1024 * 1024;
static_assert(std::atomic<HotPool*>::is_always_lock_free);
constinit std::atomic<HotPool*> published_hot{nullptr};
uintptr_t hot_begin = 0;
size_t hot_size = 0;
}  // namespace

// Invoked for raw guest clone and host pthread_atfork. Both have
// drained installers, so the published pointer is stable across fork.
void PrepareHotPoolFork() {
  if (auto* pool = published_hot.load(std::memory_order_acquire)) pool->LockSingleRegionForFork();
}

void FinishHotPoolFork(bool child) {
  if (auto* pool = published_hot.load(std::memory_order_acquire)) {
    if (child) hot_pool_closed.store(true, std::memory_order_relaxed);
    pool->UnlockSingleRegionAfterFork(child);
  }
}

namespace {
size_t remaining[2] = {1u << 20, 3u << 20};  // protected by the hot pool mutex
std::atomic<bool> predicted_closed{false};
HotPool* GetHotPool() {
  static HotPool* const pool = []() -> HotPool* {
    hot_size = hot_profile::live_mode.load() ? (3u << 20) : kHotBytes;
    auto first = ExecRegionAnonymousFactory::TryCreate(hot_size);
    if (!first.begin()) return nullptr;
    alignas(HotPool) static unsigned char storage[sizeof(HotPool)];
    hot_begin = reinterpret_cast<uintptr_t>(first.begin());
    auto* result = new (storage) HotPool(std::move(first));
    published_hot.store(result, std::memory_order_release);
    return result;
  }();
  if (!pool) {
    hot_pool_closed.store(true, std::memory_order_relaxed);
    return nullptr;
  }
  return pool;
}
}  // namespace

HotAppend TryAppendHistory(MachineCode* code, HotCommit commit, void* context) {
  if (!hot_profile::live_mode.load() || predicted_closed.load() || hot_pool_closed.load() ||
      !code->install_size() || code->install_size() > (3u << 20)) return HotAppend::kFull;
  auto* pool = GetHotPool();
  return pool ? pool->TryAppend(code, &remaining[1], commit, context) : HotAppend::kFull;
}

HostCodeAddr TryInstallHot(MachineCode* code, bool predicted) {
  auto& closed = predicted ? predicted_closed : speculative_closed;
  if (closed.load(std::memory_order_relaxed)) return kNullHostCodeAddr;
  if (!code->install_size() || code->install_size() > kHotBytes ||
      hot_pool_closed.load(std::memory_order_relaxed)) return kNullHostCodeAddr;
  auto* pool = GetHotPool();
  if (!pool) return kNullHostCodeAddr;
  auto addr = pool->Add</*kCanGrow=*/false>(code, &remaining[predicted]);
  // Do not let a startup burst close the historical quota.
  if (!addr) closed.store(true, std::memory_order_relaxed);
  return addr;
}

bool InHistoryPool(HostCodeAddr addr) {
  return published_hot.load(std::memory_order_acquire) && addr - hot_begin < hot_size;
}
uintptr_t LookupHotRecovery(uintptr_t fault_addr) {
  auto* pool = published_hot.load(std::memory_order_acquire);
  if (!pool || fault_addr - hot_begin >= hot_size) return 0;
  return pool->FindRecoveryCode(fault_addr);
}

void ResetAllExecRegions() {
  // The optional hot pool never grows. Its Add rejects an inherited mapping.
  GetDefaultCodePoolInstance()->ResetExecRegion();
  if (auto* cold = GetColdCodePoolInstance()) cold->ResetExecRegion();
  GetFunctionWrapperCodePoolInstance()->ResetExecRegion();
}

CodePool<ExecRegionAnonymousFactory>* GetDefaultCodePoolInstance() {
  static auto* g_code_pool = NewForever<CodePool<ExecRegionAnonymousFactory>>();
  return g_code_pool;
}

CodePool<ExecRegionAnonymousFactory>* GetColdCodePoolInstance() {
  // The first counted translation can arrive under address-space pressure.
  // A second pool is optional. Do not require an extra low mapping to run.
  using Pool = CodePool<ExecRegionAnonymousFactory>;
  static auto* g_cold_code_pool = []() -> Pool* {
    auto first = ExecRegionAnonymousFactory::TryCreate(ExecRegionAnonymousFactory::kExecRegionSize);
    if (!first.begin()) return nullptr;
    return new (AllocateForever(sizeof(Pool), alignof(Pool))) Pool(std::move(first));
  }();
  return g_cold_code_pool;
}

#if defined(__BIONIC__)
CodePool<ExecRegionElfBackedFactory>* GetFunctionWrapperCodePoolInstance() {
  static auto* g_code_pool = NewForever<CodePool<ExecRegionElfBackedFactory>>();
  return g_code_pool;
}
#else
CodePool<ExecRegionAnonymousFactory>* GetFunctionWrapperCodePoolInstance() {
  return GetDefaultCodePoolInstance();
}
#endif

DataPool* DataPool::GetInstance() {
  static auto* g_data_pool = NewForever<DataPool>();
  return g_data_pool;
}

}  // namespace berberis
