// SPDX-License-Identifier: Apache-2.0
// Included by translation_cache.cc. File-only v1 and separately validated v2 are little-endian.
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/fd.h"
#include "berberis/base/gettid.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <algorithm>
#include <bit>
#include <compare>
#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <new>

namespace berberis::hot_profile {
static constexpr size_t kLimit = 4096;
static constexpr size_t kMinHits = 3;
static constexpr size_t kAreas = 2048;
static constexpr size_t kSamples = 32768;
struct File {
  uint64_t device, inode, size, mtime, ctime;
  auto operator<=>(const File&) const = default;
};
struct Key {
  File file;
  uint64_t offset;
  auto operator<=>(const Key&) const = default;
};
struct Record {
  Key key;
  uint32_t hits, reserved;
};
struct Header {
  char magic[8];
  uint32_t count, checksum;
};
static_assert(sizeof(Record) == 56 && sizeof(Header) == 16 &&
              std::endian::native == std::endian::little);
struct Area {
  uint64_t begin, end, offset;
  File file;
  bool selected;
  bool executable;
};
static Area areas[kAreas];
static size_t area_count;
static Record history[kLimit];
static size_t count;
static bool standalone;
static bool diagnostic;
static char dir[1024];
// Sampling is opt-in. The fork hooks cancel it before taking any Teto locks.
static std::atomic<uint32_t> cancelled{0};
static_assert(sizeof(cancelled) == sizeof(uint32_t) && decltype(cancelled)::is_always_lock_free);
static std::atomic<bool> incomplete{false};
static std::atomic<bool> training{false};

static constexpr char kName[] = "teto-pgo.bin";

class LocalFd {
 public:
  explicit LocalFd(int fd) : fd_(fd) {
    if (fd_ >= 0) TagHostOwnedFdUnsafe(fd_);
  }
  ~LocalFd() { if (fd_ >= 0) CloseHostOwnedFdUnsafe(fd_); }
  LocalFd(const LocalFd&) = delete;
  LocalFd& operator=(const LocalFd&) = delete;
  int get() const { return fd_; }
 private:
  int fd_;
};

static int OpenDir() {
  return open(dir, O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_RDONLY);
}

static uint32_t Checksum(const Record* r, size_t n) {
  const auto* data = reinterpret_cast<const uint8_t*>(r);
  uint32_t sum = 2166136261U;
  for (size_t i = 0; i < n * sizeof(*r); ++i) sum = (sum ^ data[i]) * 16777619U;
  return sum;
}

static bool Transfer(int fd, void* buf, size_t bytes, bool writing) {
  auto* pos = static_cast<uint8_t*>(buf);
  while (bytes) {
    auto n = writing ? write(fd, pos, bytes) : read(fd, pos, bytes);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    pos += n;
    bytes -= n;
  }
  return true;
}

static size_t Load(int parent, Record* output) {
  LocalFd fd(openat(parent, kName, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
  Header h{};
  struct stat st{};
  if (fd.get() < 0 || fstat(fd.get(), &st) || !S_ISREG(st.st_mode) ||
      !Transfer(fd.get(), &h, sizeof(h), false) || memcmp(h.magic, "TETOPG01", 8) ||
      !h.count || h.count > kLimit ||
      st.st_size != static_cast<off_t>(sizeof(h) + h.count * sizeof(Record)) ||
      !Transfer(fd.get(), output, h.count * sizeof(Record), false) ||
      h.checksum != Checksum(output, h.count)) return 0;
  for (size_t i = 0; i < h.count; ++i) {
    const auto& r = output[i];
    if (r.hits < kMinHits || r.reserved || !r.key.file.inode ||
        (r.key.offset & 3) || r.key.offset >= r.key.file.size ||
        (i && !(output[i-1].key < r.key))) return 0;
  }
  return h.count;
}

static size_t First(const Key& key) {
  return std::lower_bound(history, history + count, key,
                         [](const Record& r, const Key& k) { return r.key < k; }) - history;
}

static void Index(const Area& a) {
  for (size_t j = First({a.file, a.offset}); j < count; ++j) {
    const auto& k = history[j].key;
    if (k.file != a.file || k.offset - a.offset >= a.end - a.begin) break;
    const auto pc = a.begin + (k.offset - a.offset);
    const auto i = Bucket(pc);
    for (size_t n = 0; n < 32; ++n) {
      auto& slot = hints[(i + n) % kSlots];
      if (slot.load(std::memory_order_relaxed) == 0) {
        slot.store(pc, std::memory_order_relaxed);
        break;
      }
    }
  }
}

#include "profile_maps.inc"
static bool IsFileHit(const Area& a, GuestAddr pc, size_t span) {
  return a.executable && a.file.inode && pc >= a.begin && pc < a.end && span &&
         span <= a.end - pc && a.offset < a.file.size &&
         pc - a.begin < a.file.size - a.offset &&
         span <= (a.file.size - a.offset) - (pc - a.begin);
}

// Opt-in, bounded, aggregate-only diagnostics from the controller. The app
// must provide a private regular file. No probing in generated code, no
// retained file handles. Removing this file stops reporting immediately.
[[gnu::format(printf, 1, 2)]]
static void Report(const char* format, ...) {
  if (standalone && !diagnostic) return;
  char line[768];
  // Most applications have no diagnostic file. Skip all formatting and
  // bound failed open attempts to once per second on the controller.
  static int64_t retry_at;
  timespec ts{};
  if (!standalone && clock_gettime(CLOCK_MONOTONIC, &ts) == 0 && ts.tv_sec < retry_at) return;
  LocalFd parent(standalone ? -1 : OpenDir());
  if (!standalone && parent.get() < 0) return;
  LocalFd fd(standalone ? -1 : openat(parent.get(), "teto-pgo.stats",
                    O_WRONLY | O_NONBLOCK | O_APPEND | O_NOFOLLOW | O_CLOEXEC));
  if (!standalone && fd.get() < 0) {
    if (errno == ENOENT) retry_at = ts.tv_sec + 1;
    return;
  }
  va_list args;
  va_start(args, format);
  const int n = vsnprintf(line, sizeof(line), format, args);
  va_end(args);
  if (n <= 0 || size_t(n) >= sizeof(line)) return;
  if (standalone) {
    fputs(line, stderr);
    return;
  }
  struct stat st{};
  if (fd.get() < 0 || fstat(fd.get(), &st) || !S_ISREG(st.st_mode) ||
      st.st_uid != geteuid() || st.st_nlink != 1 || (st.st_mode & 077) ||
      st.st_size > 256 * 1024 - n) return;
  auto written = write(fd.get(), line, n);
  (void)written;
}

static int Command() {
  if (cancelled.load(std::memory_order_relaxed)) return -1;
  LocalFd parent(OpenDir());
  if (parent.get() < 0) return -1;
  LocalFd fd(openat(parent.get(), "teto-pgo.control",
                    O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
  if (fd.get() < 0) return -1;
  struct stat st{};
  char c;
  if (fstat(fd.get(), &st) || !S_ISREG(st.st_mode) || read(fd.get(), &c, 1) != 1) return -1;
  return c >= '0' && c <= '3' ? c - '0' : -1;
}
}  // namespace berberis::hot_profile

#include "hot_sampler.inc"

namespace berberis::hot_profile {
struct Scratch {
  uint32_t ips[kSamples];
  Record records[kSamples / kMinHits];
  Area ranges[kAreas];
};

static bool Saving() {
  int cmd = Command();
  return cmd == 1 || cmd == 2;
}

static bool Save(Record* entries, size_t size) {
  if (!size || size > kLimit || incomplete.load() || !Saving()) return false;
  Header h{{'T','E','T','O','P','G','0','1'}, uint32_t(size), Checksum(entries, size)};
  LocalFd parent(OpenDir());
  if (parent.get() < 0) return false;
  char tmp[80];
  snprintf(tmp, sizeof(tmp), ".teto-pgo-%d-%d", GetpidSyscall(), GettidSyscall());
  LocalFd fd(openat(parent.get(), tmp, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600));
  if (fd.get() < 0) return false;
  if (Transfer(fd.get(), &h, sizeof(h), true) &&
      Transfer(fd.get(), entries, size * sizeof(Record), true) &&
      fsync(fd.get()) == 0 && Saving() &&
      renameat(parent.get(), tmp, parent.get(), kName) == 0) return true;
  unlinkat(parent.get(), tmp, 0);
  return false;
}

static size_t Resolve(Scratch& scratch, size_t n) {
  // Installations never reuse an executable address. Only keep sampled
  // host PCs still published in the cache at the end of the window.
  std::sort(scratch.ips, scratch.ips + n);
  size_t ranges = 0;
  for (int retry = 0; retry < 40; ++retry) {
    std::unique_lock lock(GuestMapShadow::MappingMutex(), std::try_to_lock);
    if (!lock) {
      if (cancelled.load()) return 0;
      usleep(250);
      continue;
    }
    ranges = area_count;
    std::copy_n(areas, ranges, scratch.ranges);
    break;
  }
  if (!ranges || incomplete.load()) return 0;
  auto* cache = TranslationCache::GetInstance();
  GuestAddr cursor = 0;
  size_t total = 0;
  bool done = false;
  for (unsigned tries = 0; !done && tries < 65536; ++tries) {
    if (cancelled.load(std::memory_order_relaxed)) return 0;
    TranslationCache::SampleEntry batch[64];
    size_t used = 0;
    if (!cache->TryCopySampleEntries(&cursor, batch, &used, &done)) {
      usleep(200);
      continue;
    }
    for (size_t i = 0; i < used; ++i) {
      const auto& b = batch[i];
      auto* p = std::lower_bound(scratch.ips, scratch.ips + n, b.host);
      if (p == scratch.ips + n || *p - b.host >= b.length) continue;
      auto* end = p + 1;
      while (end < scratch.ips + n && *end - b.host < b.length) ++end;
      if (end - p < kMinHits) continue;
      for (size_t j = 0; j < ranges; ++j) {
        const auto& a = scratch.ranges[j];
        if (!IsFileHit(a, b.pc, b.span)) continue;
        const uint64_t off = a.offset + (b.pc - a.begin);
        if (off < a.file.size && total < std::size(scratch.records)) {
          scratch.records[total++] = {{a.file, off}, uint32_t(end - p), 0};
        }
        break;
      }
    }
  }
  if (!done || !total) return 0;
  auto* r = scratch.records;
  auto by_key = [](const Record& a, const Record& b) { return a.key < b.key; };
  std::sort(r, r + total, by_key);
  size_t unique = 0;
  for (size_t i = 0; i < total; ++i) {
    if (unique && r[unique - 1].key == r[i].key) r[unique - 1].hits += r[i].hits;
    else r[unique++] = r[i];
  }
  if (unique > kLimit) {
    std::partial_sort(r, r + kLimit, r + unique, [](const Record& a, const Record& b) {
      return a.hits > b.hits || (a.hits == b.hits && a.key < b.key);
    });
    unique = kLimit;
    std::sort(r, r + unique, by_key);
  }
  return unique;
}

}  // namespace berberis::hot_profile
namespace berberis::hot_profile {
#include "adaptive_history.inc"
}
#include "live_store.inc"
#include "live_windows.inc"
#include "history_migration.inc"
namespace berberis::hot_profile {
// The worker owns the temporary buffer. Only swap in a validated roster.
// mmap hooks and updates to the file index share the same mapping gate.
// No IO, allocator or code generator runs under that gate.
static bool Activate(const Record* entries, size_t size) {
  if (!size || size > kLimit) return false;
  for (unsigned retry = 0; retry < 200 && !cancelled.load(); ++retry) {
    std::unique_lock gate(GuestMapShadow::MappingMutex(), std::try_to_lock);
    if (!gate) {
      usleep(200);
      continue;
    }
    loaded.store(false, std::memory_order_release);
    std::copy_n(entries, size, history);
    count = size;
    ReindexLocked();
    loaded.store(true, std::memory_order_release);
    return true;
  }
  return false;
}

static bool SaveFiles(online::Tracker& t, Record* rows, size_t& size) {
  size = t.Reduce(rows);
  const bool saved = size && RememberHistory(t.ledger, "teto-pgo-v1.ledger", history, count,
      rows, size, Save, [](const Record& r) {
        return r.hits >= kMinHits && r.key.file.inode && !(r.key.offset & 3) &&
               r.key.offset < r.key.file.size;
      });
  if (saved) t.checkpointed = t.trained;
  return saved;
}

// Persist a rolling snapshot without swapping hints, ending perf, changing
// admission tokens or aging the four-session ledger a second time.
static void Checkpoint(size_t consumed) {
  auto* t = online::worker;
  if (!t || consumed < 128 || t->overflow || incomplete.load() || !Saving()) return;
  auto& v = t->validation;
  const bool files = t->trained != t->checkpointed;
  const bool verified_rows = v.n != v.checkpointed;
  if (!files && !verified_rows) return;
  const auto start = sample_detail::Nanos(), cpu = online::WorkerCPU();
  // Only one scratch image is resident at a time. Both input rings are
  // immutable during this operation, including when either write fails.
  size_t rows = 0;
  bool first = false, second = false;
  if (files) {
    auto* copy = static_cast<Record*>(mmap(nullptr, sizeof(t->history), PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (copy != MAP_FAILED) {
      std::copy_n(t->history, std::min(t->trained, kSamples), copy);
      first = SaveFiles(*t, copy, rows);
      munmap(copy, sizeof(t->history));
    }
  }
  if (verified_rows && Saving()) {
    auto* copy = static_cast<verified::Observation*>(mmap(nullptr, sizeof(v.events),
        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (copy != MAP_FAILED) {
      std::copy_n(v.events, std::min(v.n, kSamples), copy);
      second = v.Finish(copy, false);
      munmap(copy, sizeof(v.events));
    }
  }
  Report("CHECKPOINT reason=periodic low=%zu v1=%d v2=%d cpu_us=%lld wall_us=%lld\n",
         consumed, first, second, (long long)((online::WorkerCPU() - cpu) / 1000),
         (long long)((sample_detail::Nanos() - start) / 1000));
}

static void Session(int cmd, unsigned round) {
  withdraw = false;
  sample_detail::finished = false;
  const bool live = live_mode.load();
  const size_t bytes = cmd != 3 && live ? sizeof(online::Tracker) : sizeof(Scratch);
  void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) return;
  if (madvise(mem, bytes, MADV_DONTFORK)) {
    munmap(mem, bytes);
    return;
  }
  size_t used = 0, size = 0;
  bool saved = false, applied = false;
  const auto* prior_roster = verified::roster;
  if (cmd == 3) {
    LocalFd parent(OpenDir());
    auto* scratch = new (mem) Scratch;
    if (parent.get() >= 0) size = Load(parent.get(), scratch->records);
    if (size && !cancelled.load()) applied = Activate(scratch->records, size);
    if (live && verified::sha256 && !cancelled.load()) verified::LoadRoster();
  } else if (live) {
    online::worker = new (mem) online::Tracker;
    auto& t = *online::worker;
    if (Collect(t.ips, kSamples, &used) && used >= 128 && !t.overflow) {
      saved = SaveFiles(t, t.history, size);
      if (saved) applied = Activate(t.history, size);
      t.validation.Finish(t.validation.events, true);
    }
    if (!adaptive_mode.load() && withdraw && !cancelled.load()) {
      if (auto* p = online::pool.load()) p->Withdraw();
    }
    online::worker = nullptr;
    TranslationCache::GetInstance()->ReleaseSampleIndex();
  } else {
    auto& scratch = *new (mem) Scratch;
    if (Collect(scratch.ips, kSamples, &used) && used >= 128) {
      size = Resolve(scratch, used);
      if (size) saved = Save(scratch.records, size);
      if (saved) applied = Activate(scratch.records, size);
    }
  }
  munmap(mem, bytes);
  Report("PGO samples=%zu rows=%zu saved=%d applied=%d round=%u cmd=%d current=%zu\n",
                          used, size, saved, applied, round, cmd, count);
  // A successful v2 Apply swaps the two images exactly once per session.
  // Independent v1 and v2 failures must not schedule the previous roster.
  // Saving already changed the live working set via sampled admissions.
  // Explicit reload still has to cover pre-existing, unobserved code.
  if (adaptive_mode.load() && !withdraw && !cancelled.load() && Command() >= 0)
    online::BeginAdaptive(0);
  if (live && !withdraw && (!adaptive_mode.load() || cmd == 3))
    migration::Run(cmd == 3 ? 3 : 2, applied, prior_roster != verified::roster);
}

static void* Train(void*) {
  pthread_setname_np(pthread_self(), "TetoPGOIdle");
  nice(8);
  if (live_mode.load() && verified::sha256) verified::LoadRoster();
  // Already verified hints can place new final code before UnityMain exists
  // or perf is available. The sampling thread alone may grant a fast prior.
  if (adaptive_mode.load()) online::BeginAdaptive(0);
  unsigned round = 0;
  int previous = -1;
  // Keep only the controller between sessions. A level held at 1 after
  // errors cannot immediately retry perf or save the same window twice.
  while (!cancelled.load()) {
    int cmd = Command();
    if (cmd < 0) break;
    verified::Poll();
    if (auto* store = online::pool.load()) {
      // Drain an aborted reservation even if training stopped while the
      // final background compiler was publishing.
      std::lock_guard lock(online::store_gate);
      store->Idle();
    }
    if (cmd != previous && (cmd == 1 || cmd == 3)) {
      previous = cmd;
      pthread_setname_np(pthread_self(), "TetoProfile");
      Session(cmd, ++round);
      pthread_setname_np(pthread_self(), "TetoPGOIdle");
      if (cancelled.load()) break;
      // A successful save/abort consumed the command even if a new
      // request has arrived while finishing the previous operation.
      if (cmd == 1 && (sample_detail::finished || withdraw)) previous = 2;
      continue;
    }
    previous = cmd;
    if (!sample_detail::SleepUntil(sample_detail::Nanos() + sample_detail::kTick)) break;
  }
  if (adaptive_mode.load() && online::session.load()) online::EndAdaptive(false);
  if (!count && !verified::nrows) tracking.store(false);
  training.store(false);
  return nullptr;
}

void Init() {
  ScopedErrno save;
  ConfigStr option("BERBERIS_PGO", "debug.berberis.pgo");
  const char* mode = option.get();
  observe = mode && !strcmp(mode, "observe");
  append_only = mode && !strcmp(mode, "move");
  const bool adaptive = mode && !strcmp(mode, "adaptive");
  const bool rolling = adaptive || observe || append_only || (mode && !strcmp(mode, "live"));
  const bool arm = rolling || (mode && !strcmp(mode, "learn"));
  if (!arm && (!mode || strcmp(mode, "use"))) return;
  auto* app = GetAppPrivateDir();
  standalone = !app;
  const char* path = app ? app : getenv("BERBERIS_PGO_DIR");
  if (!path || path[0] != '/') return;
  auto len = snprintf(dir, sizeof(dir), "%s%s", path, app ? "/code_cache" : "");
  if (len <= 0 || size_t(len) >= sizeof(dir)) return;
  auto* diag = getenv("BERBERIS_PGO_DIAG");
  diagnostic = standalone && diag && !strcmp(diag, "1");
  LocalFd parent(OpenDir());
  if (parent.get() < 0) return;
  count = Load(parent.get(), history);
  if (count) {
    tracking.store(true);
    loaded.store(true);
  }
  if (diagnostic) fprintf(stderr, "PGO loaded=%zu\n", count);
  if (!arm) return;
  // A property alone must not arm every application on the system.
  struct stat st{};
  if (fstatat(parent.get(), "teto-pgo.control", &st, AT_SYMLINK_NOFOLLOW) ||
      !S_ISREG(st.st_mode)) return;
  const int cmd = Command();
  if (cmd < 0) return;
  // Training is explicitly armed per process. Leave normal execution alone.
  sigset_t all, old;
  sigfillset(&all);
  if (pthread_sigmask(SIG_SETMASK, &all, &old)) return;
  const char* fast = standalone ? getenv("BERBERIS_LIVE_FAST") : nullptr;
  fast_tick = rolling && fast && !strcmp(fast, "1");
  // Resolve the platform SHA-256 implementation once before launching
  // the worker. Never acquire loader locks from a mapping callback.
  if (rolling) {
    auto* lib=dlopen("libcrypto.so",RTLD_NOW|RTLD_LOCAL);
    if (lib) verified::sha256=reinterpret_cast<verified::Hash>(dlsym(lib,"SHA256"));
    if (!verified::sha256) Report("V2 disabled=sha256-unavailable\n");
  }
  // Drain the detached controller before library teardown. Never launch a
  // worker if there is no exit callback available for this process.
  if (std::atexit(Stop) != 0) {
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    return;
  }
  adaptive_mode.store(adaptive);
  live_mode.store(rolling);
  tracking.store(true);
  training.store(true);
  pthread_t worker;
  bool started = pthread_create(&worker, nullptr, Train, nullptr) == 0;
  if (started) pthread_detach(worker);
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  if (!started) {
    training.store(false);
    if (!count && !verified::nrows) tracking.store(false);
  }
}

void Stop() {
  if (!training.load()) return;
  cancelled.store(1);
  syscall(__NR_futex, &cancelled, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  // Executed at exit or fork in an explicitly armed trainer, before mapping,
  // compiler or cache locks. Do not inherit live perf/comm FDs or a writer.
  while (training.load()) usleep(250);
}

void AfterForkChild() {
  // There is no sampling thread in a fork child.
  if (!count && !verified::nrows) tracking.store(false);
}
}  // namespace berberis::hot_profile
