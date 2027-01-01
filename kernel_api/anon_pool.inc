// SPDX-License-Identifier: Apache-2.0
// Included once by sys_mman_emulation.cc. The observer never dereferences
// guest memory or changes a guest mapping. Only the caller moves pages
// after a successful mmap or mprotect under GuestMapShadow::MappingMutex.
#ifdef __ANDROID__
#include "berberis/base/fd.h"
#include "berberis/base/gettid.h"
#endif

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

namespace berberis::anon_pool {
#if ((defined(__BIONIC__) && defined(__x86_64__)) || defined(BERBERIS_ANON_POOL_TEST)) && \
    defined(SYS_userfaultfd) && defined(UFFD_USER_MODE_ONLY) && defined(UFFD_FEATURE_MOVE) && \
    defined(UFFDIO_MOVE) && defined(MADV_POPULATE_WRITE) && defined(PROCMAP_QUERY)
namespace {
constexpr size_t kPage = reservations::kPage;
constexpr size_t kBytes = reservations::kChunk;
constexpr uint32_t kMax = 4;
constexpr uint32_t kMagic = 0x32504c54;
constexpr int64_t kEarlyUs = 16000;
constexpr int64_t kMiddleUs = 80000;
constexpr int64_t kSampleUs = 160000;
constexpr int64_t kHistoryUs = 120000000;
constexpr int64_t kSliceIdleUs = 10000;
constexpr char kSocket[] = "/droidloom/layers/teto-pool";
constexpr int64_t kReportUs = 200000;

int64_t NowUs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t{ts.tv_sec} * 1000000 + ts.tv_nsec / 1000;
}

struct Stats {
  uint32_t opens, hits, misses, pages, partial, failures;
  uint32_t refills, trims, growths, probes, dense, rejected, refill_us;
  uint32_t direct_samples, direct_dense, direct_opens, direct_hits;
  uint32_t reopen_opens, reopen_hits, large_opens, large_hits;
};

struct Request {
  uint32_t magic, want, held;
  Stats counters;
};
struct Reply {
  uint32_t magic, grant, flags, reserved;
};
static_assert(sizeof(Request) == 96 && sizeof(Reply) == 16);

// Long-lived fds must survive guest close_range sweeps. Use the same
// ownership protocol as the translator's memfd-backed code cache.
int OwnFd(int fd) {
#ifdef __ANDROID__
  if (fd >= 0) TagHostOwnedFdUnsafe(fd);
#endif
  return fd;
}

void ReleaseFd(int fd) {
  if (fd < 0) return;
#ifdef __ANDROID__
  CloseHostOwnedFdUnsafe(fd);
#else
  close(fd);
#endif
}

// A raw CLONE_VM guest can inherit the caller's host TLS but have its
// own descriptor table. Such a thread may invalidate, never claim or close
// the parent worker's handles or consume its thread-local history.
bool HostThread() {
#ifdef __BIONIC__
  return gettid() == GettidSyscall();
#else
  return true;
#endif
}

// mincore also reports shared zero pages. Require corroborating growth in
// resident private pages. This process-wide signal is a conservative hint,
// never authority to modify any existing PTE.
long PrivatePages() {
  const int fd = OwnFd(open("/proc/self/statm", O_RDONLY | O_CLOEXEC));
  if (fd < 0) return -1;
  char buf[128];
  const ssize_t n = TEMP_FAILURE_RETRY(read(fd, buf, sizeof(buf) - 1));
  ReleaseFd(fd);
  if (n <= 0) return -1;
  buf[n] = 0;
  long rss = 0, shared = 0;
  if (sscanf(buf, "%*s %ld %ld", &rss, &shared) != 2 || shared < 0 || rss < shared) return -1;
  return rss - shared;
}

struct Observation {
  void* addr = nullptr;
  int fd = -1;
  long faults = 0;
  int64_t opened = 0;
  long private_pages = -1;
  long process_faults = -1;
  int64_t due = 0;
  uint64_t prepared = 0;
  void Retire() {
    if (fd < 0) return;
    if (HostThread()) Cancel();
    else addr = nullptr;  // Only the owning worker can close this fd now.
  }
  void Cancel() {
    ReleaseFd(fd);
    *this = {};
  }
};

// Per-thread evidence is a prediction only. No guest address survives a
// completed sample. A TLS serial avoids granting credits to a recycled TID.
struct History {
  uint64_t owner = 0;
  int flags = 0;
  bool hinted = false;
  int64_t expires = 0;
  bool qualified = false;
  Observation pending;
};

thread_local uint64_t direct_owner;
uint64_t owner_serial;  // Protected by pool_lock.

// Process-local ownership. There is exactly one replenisher. The state lock
// never spans manager I/O or a large allocation. The fork gate excludes the
// short interval before DONTFORK and protects the worker's descriptor table.
struct State {
  pthread_t thread{};
  bool running = false, stopping = false, paused = false;
  int wake = -1, manager = -1, uffd = -1;
  uint32_t want = 0, grant = 0, count = 0;
  void* ready[kMax]{};
  // At most ready[0] can be partly consumed. Keep charging the whole slot
  // until all its slices have moved or the unused suffix has been dropped.
  size_t consumed = 0;
  int64_t slice_deadline = 0;
  void* filling = nullptr;
  int64_t last = 0, evidence = 0;
  Observation sample;
  uint64_t prepared = 0;
  History histories[8];
  Stats stats{};
};
std::mutex fork_gate;
std::mutex pool_lock;
State pool;
std::atomic<int> enabled{0};
bool exit_registered = false;

void Wake() {
  uint64_t one = 1;
  if (pool.wake >= 0) {
    ssize_t ignored = TEMP_FAILURE_RETRY(write(pool.wake, &one, sizeof(one)));
    (void)ignored;
  }
}

int Connect() {
  int fd = OwnFd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
  if (fd < 0) return -1;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  static_assert(sizeof(kSocket) <= sizeof(addr.sun_path));
  memcpy(addr.sun_path, kSocket, sizeof(kSocket));
  ucred cred{};
  socklen_t size = sizeof(cred);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) ||
      getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &size) || size != sizeof(cred) ||
      cred.uid != 0) {
    ReleaseFd(fd);
    return -1;
  }
  return fd;
}

bool Report(int fd, const Request& req, Reply* reply) {
  if (TEMP_FAILURE_RETRY(send(fd, &req, sizeof(req), MSG_NOSIGNAL)) != sizeof(req)) return false;
  pollfd p{fd, POLLIN, 0};
  return TEMP_FAILURE_RETRY(poll(&p, 1, 150)) == 1 && (p.revents & POLLIN) &&
         TEMP_FAILURE_RETRY(recv(fd, reply, sizeof(*reply), MSG_TRUNC)) == sizeof(*reply) &&
         reply->magic == kMagic && reply->grant <= req.want && !(reply->flags & ~3U) &&
         !reply->reserved;
}

// Register WP capability only. Never arm write protection or intercept missing
// faults. Existing PTEs win, including writes that raced the opening. A short
// move transfers ownership of just its prefix. Never replay over the suffix.
struct Transfer {
  size_t moved;
  bool fatal;
};

Transfer Move(int fd, void* src, void* dst, size_t len) {
  uffdio_register reg{};
  reg.range.start = reinterpret_cast<uintptr_t>(dst);
  reg.range.len = len;
  reg.mode = UFFDIO_REGISTER_MODE_WP;
  if (ioctl(fd, UFFDIO_REGISTER, &reg)) return {0, errno != EBUSY && errno != EINVAL};
  uffdio_move move{};
  move.src = reinterpret_cast<uintptr_t>(src);
  move.dst = reg.range.start;
  move.len = len;
  const int rc = ioctl(fd, UFFDIO_MOVE, &move);
  const int error = rc ? errno : 0;
  const bool unregistered = TEMP_FAILURE_RETRY(ioctl(fd, UFFDIO_UNREGISTER, &reg.range)) == 0;
  const bool invalid = move.move > static_cast<int64_t>(len) || move.move % kPage != 0;
  const bool fatal = !unregistered || (error && error != EEXIST && error != EAGAIN &&
                                      error != EBUSY && error != ENOENT && error != EINVAL);
  return {move.move > 0 && !invalid ? static_cast<size_t>(move.move) : 0,
          fatal || (move.move > 0 && invalid)};
}

void* Reserve(size_t len) {
  void* addr = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                    MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
  if (addr == MAP_FAILED) return nullptr;
  if (addr && !madvise(addr, len, MADV_DONTFORK)) return addr;
  munmap(addr, len);
  return nullptr;
}

// Probe on two disposable pages before spending a slot. No version-string
// tests, privileged userfaultfd mode, MAP_FIXED fallback or app page writes.
int Probe() {
  int fd = OwnFd(syscall(SYS_userfaultfd, O_NONBLOCK | O_CLOEXEC | UFFD_USER_MODE_ONLY));
  if (fd < 0) return -1;
  uffdio_api api{};
  api.api = UFFD_API;
  api.features = UFFD_FEATURE_MOVE | UFFD_FEATURE_PAGEFAULT_FLAG_WP;
  if (!ioctl(fd, UFFDIO_API, &api)) {
    void* p = Reserve(kPage * 2);
    if (p) {
      auto* q = static_cast<unsigned char*>(p) + kPage;
      bool ok = !madvise(p, kPage, MADV_POPULATE_WRITE);
      if (ok) {
        Transfer t = Move(fd, p, q, kPage);
        ok = t.moved == kPage && !t.fatal;
      }
      munmap(p, kPage * 2);
      if (ok) return fd;
    }
  }
  ReleaseFd(fd);
  return -1;
}

void DropReady(size_t index, bool trimmed) {
  munmap(pool.ready[index], kBytes);
  pool.ready[index] = pool.ready[--pool.count];
  if (!index) pool.consumed = 0;
  if (trimmed) ++pool.stats.trims;
}

void Trim(uint32_t limit) {
  while (pool.count > limit) DropReady(pool.consumed ? 0 : pool.count - 1, true);
}

void Sample(Observation& s, void* addr, int64_t now) {
  s.Cancel();
  rusage usage{};
  int fd = OwnFd(open("/proc/thread-self/stat", O_RDONLY | O_CLOEXEC));
  if (fd >= 0) {
    if (!getrusage(RUSAGE_THREAD, &usage)) {
      s = {addr, fd, usage.ru_minflt, now};
    } else {
      ReleaseFd(fd);
    }
  }
}

long MinorFaults(int fd) {
  char buf[512];
  const ssize_t n = TEMP_FAILURE_RETRY(pread(fd, buf, sizeof(buf) - 1, 0));
  if (n <= 0) return -1;
  buf[n] = 0;
  const char* tail = strrchr(buf, ')');
  long faults = -1;
  if (!tail || sscanf(tail + 1, "%*s %*s %*s %*s %*s %*s %*s %ld", &faults) != 1) return -1;
  return faults;
}

long ProcessFaults() {
  const int fd = OwnFd(open("/proc/self/stat", O_RDONLY | O_CLOEXEC));
  if (fd < 0) return -1;
  const long result = MinorFaults(fd);
  ReleaseFd(fd);
  return result;
}

// Inspect only cold, unmodified ranges. mincore alone also counts shared
// zero pages. Corroborate activity with the opening thread's fault delta.
bool Dense(const Observation& s, bool direct) {
  if (!s.addr) return false;
  const long delta = MinorFaults(s.fd) - s.faults;
  unsigned char vec[kBytes / kPage];
  if (delta < (direct ? 1024 : 192) || mincore(s.addr, kBytes, vec)) return false;
  unsigned touched = 0;
  for (auto entry : vec) touched += entry & 1;
  // Direct mappings commonly see a single write fault per page. Reservation
  // growth instead requires evidence of both a read and a later write fault.
  if (direct) {
    // The writer can keep running between the stat and mincore snapshots.
    if (touched < 1024 || delta < (3L * touched + 3) / 4 ||
        s.private_pages < 0 || pool.filling) return false;
    long pages = PrivatePages();
    const long process = ProcessFaults();
    if (pages < s.private_pages || process < s.process_faults) return false;
    // Discount activity outside the opener, including the worker's own
    // refills. Neither the process RSS nor mincore proves a page was written.
    long concurrent = process - s.process_faults - delta;
    uint64_t discount = concurrent > 0 ? static_cast<uint64_t>(concurrent) : 0;
    if (discount < pool.prepared - s.prepared) discount = pool.prepared - s.prepared;
    return static_cast<uint64_t>(pages - s.private_pages) >= discount + (3 * touched + 3) / 4;
  }
  return touched >= 128 && delta >= (3L * touched + 1) / 2;
}

void Observe(int64_t now) {
  auto& s = pool.sample;
  if (s.fd >= 0 && now >= s.opened + 2000) {
    ++pool.stats.probes;
    if (now - s.opened <= 8000 && Dense(s, false)) {
      pool.evidence = s.opened;
      ++pool.stats.dense;
    }
    s.Cancel();
  }
  for (auto& h : pool.histories) {
    if (h.pending.fd < 0 || now < h.pending.due) continue;
    const int64_t age = now - h.pending.opened;
    const bool dense = age <= 2 * kSampleUs && Dense(h.pending, true);
    if (!dense && h.pending.addr && age < kSampleUs) {
      // Recheck a slow writer before the next allocation in a burst.
      // Missed deadlines skip directly to the next future observation.
      h.pending.due = h.pending.opened + (age < kMiddleUs ? kMiddleUs : kSampleUs);
      continue;
    }
    ++pool.stats.direct_samples;
    if (dense) {
      ++pool.stats.direct_dense;
      h.qualified = true;
      h.expires = now + kHistoryUs;
      if (!pool.want) pool.want = 1;
      pool.last = now;
    }
    h.pending.Cancel();
  }
}

void ForgetDemand() {
  pool.evidence = 0;
  pool.want = 0;
  pool.sample.Cancel();
  for (auto& h : pool.histories) {
    h.pending.Cancel();
    h = {};
  }
}

void ShutdownLocked() {
  Trim(0);
  ForgetDemand();
  ReleaseFd(pool.uffd);
  ReleaseFd(pool.manager);
  pool.manager = pool.uffd = -1;
  pool.stopping = true;
  enabled.store(-1, std::memory_order_relaxed);
}

// Invalidation runs under MappingMutex and may need the fork gate. Never
// wait for MappingMutex in reverse order. A failed try-lock drops both locks
// and backs off before retrying the reservation from scratch.
void RetryLater(std::unique_lock<std::mutex>& gate, std::unique_lock<std::mutex>& lock) {
  lock.unlock();
  gate.unlock();
  usleep(500);
}

void* Worker(void*) {
  pthread_setname_np(pthread_self(), "TetoPagePool");
  // Only the worker touches the manager socket. A disconnect drops the
  // cache; foreground mappings always keep their ordinary kernel behavior.
  int64_t next_report = 0;
  bool dirty = true;
  uint32_t last_want = 0, last_opens = 0;
  for (;;) {
    int delay = 0;
    {
      std::unique_lock<std::mutex> lifecycle(fork_gate);
      std::unique_lock<std::mutex> lock(pool_lock);
      if (pool.stopping) break;
      if (pool.manager < 0) {
        {
          std::unique_lock<std::mutex> mapping(GuestMapShadow::MappingMutex(), std::try_to_lock);
          if (!mapping) {
            RetryLater(lifecycle, lock);
            continue;
          }
          pool.uffd = Probe();
          if (pool.uffd < 0) break;
        }
        lock.unlock();
        int channel = Connect();
        lock.lock();
        pool.manager = channel;
        if (channel < 0 || pool.stopping) break;
      }
      int64_t now = NowUs();
      Observe(now);
      if (pool.want && now - pool.last > 2000000 && pool.want > 1) {
        pool.want = 1;
        dirty = true;
      }
      if (pool.want && now - pool.last > 180000000) {
        ForgetDemand();
        dirty = true;
      }
      if (dirty || now >= next_report || last_want != pool.want || last_opens != pool.stats.opens) {
        const Request req{kMagic, pool.want, pool.count, pool.stats};
        Reply reply{};
        // Only this worker can close the parent's socket. A child drops
        // its copy without touching the parent, even during a delayed reply.
        const int fd = pool.manager;
        lock.unlock();
        lifecycle.unlock();
        bool ok = Report(fd, req, &reply);
        lifecycle.lock();
        lock.lock();
        last_want = req.want;
        last_opens = req.counters.opens;
        if (!ok || pool.stopping) break;
        now = NowUs();
        next_report = now + kReportUs;
        pool.paused = reply.flags != 0;
        if (pool.paused) ForgetDemand();
        pool.grant = pool.paused ? 0 : reply.grant;
        uint32_t old = pool.count;
        Trim(pool.grant);
        dirty = old != pool.count || pool.want != req.want;
        if (dirty) continue;
      }
      const bool refill_slice = pool.consumed && now >= pool.slice_deadline;
      if (!pool.paused && (refill_slice ||
                           (pool.count < pool.grant && pool.count < pool.want))) {
        // Publish only after the whole block is zero-backed and ready.
        // Never replenish a block still being handed off by Open.
        std::unique_lock<std::mutex> mapping(GuestMapShadow::MappingMutex(), std::try_to_lock);
        if (!mapping) {
          RetryLater(lifecycle, lock);
          continue;
        }
        void* p;
        size_t bytes = kBytes;
        if (refill_slice) {
          // The prefix is empty after successful MOVE. Fill only its holes
          // in the same DONTFORK mapping. Withdraw the donor until complete.
          p = pool.ready[0];
          pool.ready[0] = pool.ready[--pool.count];
          bytes = pool.consumed;
          pool.consumed = 0;
        } else {
          p = Reserve(kBytes);
          if (!p) break;
        }
        pool.filling = p;
        mapping.unlock();
        lock.unlock();
        int64_t start = NowUs();
        int rc = madvise(p, bytes, MADV_POPULATE_WRITE);
        int64_t completed = NowUs();
        lock.lock();
        pool.filling = nullptr;
        if (rc || pool.stopping || completed >= next_report) {
          munmap(p, kBytes);
          if (rc || pool.stopping) break;
          continue;
        }
        pool.prepared += bytes / kPage;
        pool.ready[pool.count++] = p;
        pool.stats.refill_us = static_cast<uint32_t>(completed - start);
        ++pool.stats.refills;
        continue;
      }
      int64_t due = next_report;
      if (pool.consumed && pool.slice_deadline < due) due = pool.slice_deadline;
      for (const auto& h : pool.histories) {
        if (h.pending.fd >= 0 && h.pending.due < due) due = h.pending.due;
      }
      if (pool.sample.fd >= 0 && pool.sample.opened + 2000 < due) due = pool.sample.opened + 2000;
      int64_t remaining = due - NowUs();
      delay = remaining > 0 ? (remaining + 999) / 1000 : 0;
    }
    pollfd fds[] = {{pool.wake, POLLIN, 0}, {pool.manager, 0, 0}};
    int rc = poll(fds, 2, delay);
    if ((rc < 0 && errno != EINTR) || (rc > 0 && (fds[1].revents || (fds[0].revents & ~POLLIN)))) break;
    if (rc > 0 && fds[0].revents & POLLIN) {
      uint64_t counter;
      ssize_t ignored = read(pool.wake, &counter, sizeof(counter));
      (void)ignored;
    }
  }
  std::lock_guard<std::mutex> lifecycle(fork_gate);
  std::lock_guard<std::mutex> lock(pool_lock);
  ShutdownLocked();
  return nullptr;
}

void Stop() {
  {
    std::lock_guard<std::mutex> lock(pool_lock);
    if (!pool.running) return;
    pool.stopping = true;
    Wake();
  }
  pthread_join(pool.thread, nullptr);
  std::lock_guard<std::mutex> lock(pool_lock);
  ReleaseFd(pool.wake);
  pool.wake = -1;
  pool.running = false;
}

bool StartLocked(bool demand = true) {
  if (pool.stopping || pool.paused) return false;
  if (!pool.running) {
    if (!exit_registered) {
      if (std::atexit(Stop)) return false;
      exit_registered = true;
    }
    pool.wake = OwnFd(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
    if (pool.wake < 0) return false;
    sigset_t block, old;
    sigfillset(&block);
    if (pthread_sigmask(SIG_SETMASK, &block, &old) == 0) {
      pool.running = pthread_create(&pool.thread, nullptr, Worker, nullptr) == 0;
      pthread_sigmask(SIG_SETMASK, &old, nullptr);
    }
    if (!pool.running) {
      ReleaseFd(pool.wake);
      pool.wake = -1;
      pool.stopping = true;
      return false;
    }
  }
  if (!demand) return true;
  pool.last = NowUs();
  if (!pool.want) {
    pool.want = 1;
    Wake();
  }
  return true;
}

bool Intersects(void* addr, size_t len, void* block) {
  if (!block) return false;
  auto start = reinterpret_cast<uintptr_t>(addr);
  auto b = reinterpret_cast<uintptr_t>(block);
  return start < b + kBytes && b < start + len;
}
}  // namespace

bool Enabled() {
  int value = enabled.load(std::memory_order_relaxed);
  if (!value) {
    ScopedErrno saved;
    const uid_t id = getuid() % 100000;
    const char* off = getenv("BERBERIS_DISABLE_ANON_POOL");
    value = id >= 10000 && id < 20000 && (!off || strcmp(off, "1")) &&
                    access(kSocket, F_OK) == 0 ? 1 : -1;
    int initial = 0;
    if (!enabled.compare_exchange_strong(initial, value, std::memory_order_relaxed)) {
      value = initial;
    }
  }
  return value == 1;
}

void Warm() {
  if (!HostThread()) return;
  std::lock_guard<std::mutex> lock(pool_lock);
  StartLocked();
}

namespace {
enum class Kind { kChunk, kReopen, kLarge, kDirect };

// Called with the mapping and pool locks held. A 2 MiB reopen borrows a
// disjoint slice of one donor. Never reuse a partially transferred piece or
// try a second move over an occupied destination.
void Deliver(void* addr, size_t len, Kind kind) {
  const int64_t now = NowUs();
  ++pool.stats.opens;
  if (kind == Kind::kDirect) ++pool.stats.direct_opens;
  if (kind == Kind::kReopen) ++pool.stats.reopen_opens;
  if (kind == Kind::kLarge) ++pool.stats.large_opens;
  if (kind == Kind::kChunk) {
    if (pool.evidence && now - pool.evidence <= 64000 && pool.count <= 1 &&
        pool.want < kMax) {
      ++pool.want;
      ++pool.stats.growths;
    }
    pool.evidence = 0;
  }

  const bool slice = kind == Kind::kReopen;
  if (!slice && pool.count == 1 && kBytes - pool.consumed < len) DropReady(0, true);
  if (!pool.count) {
    ++pool.stats.misses;
    if (kind == Kind::kChunk) Sample(pool.sample, addr, now);
    Wake();
    return;
  }

  const size_t index = slice ? 0 : pool.count - 1;
  auto* donor = static_cast<unsigned char*>(pool.ready[index]);
  Transfer t = Move(pool.uffd, donor + (!index ? pool.consumed : 0), addr, len);
  if (slice && !t.fatal && t.moved == len && pool.consumed + len < kBytes) {
    pool.consumed += len;
    pool.slice_deadline = now + kSliceIdleUs;
  } else {
    // The application owns the moved prefix. A 3073-page request releases
    // the entire unused tail, including the unaligned final subrange.
    DropReady(index, false);
  }
  pool.stats.pages += t.moved / kPage;
  if (t.moved == len) {
    ++pool.stats.hits;
    if (kind == Kind::kDirect) ++pool.stats.direct_hits;
    if (kind == Kind::kReopen) ++pool.stats.reopen_hits;
    if (kind == Kind::kLarge) ++pool.stats.large_hits;
  } else if (t.moved) {
    ++pool.stats.partial;
  } else {
    ++pool.stats.rejected;
  }
  if (t.fatal) {
    ReleaseFd(pool.uffd);
    pool.uffd = -1;
    pool.stopping = true;
    ++pool.stats.failures;
  }
  Wake();
}

History* ForThread(int flags, int64_t now, bool hinted) {
  if (!direct_owner) direct_owner = ++owner_serial;
  History* free = nullptr;
  History* oldest = nullptr;
  for (auto& h : pool.histories) {
    if (h.owner == direct_owner && h.flags == flags && h.hinted == hinted) return &h;
    if (h.pending.fd >= 0) continue;
    if (!h.qualified || now >= h.expires) free = &h;
    if (!oldest || h.expires < oldest->expires) oldest = &h;
  }
  if (!free) free = oldest;
  if (free) {
    *free = {};
    free->owner = direct_owner;
    free->flags = flags;
    free->hinted = hinted;
  }
  return free;
}
}  // namespace

void Open(void* addr, size_t len) {
  if (!HostThread()) return;
  if (len != kBytes && len != reservations::kSlice && len != reservations::kLarge) return;
  std::lock_guard<std::mutex> lock(pool_lock);
  if (!StartLocked()) return;
  const Kind kind = len == kBytes ? Kind::kChunk :
                    len == reservations::kSlice ? Kind::kReopen : Kind::kLarge;
  Deliver(addr, len, kind);
}

void DirectMapped(void* result, void* hint, size_t len, int prot, int flags, int fd, off64_t offset) {
  // The kernel has already selected the destination. A non-fixed hint
  // can refer to an unrelated mapping. Never inspect or alter it, even if
  // the kernel chose a different address. Keep the two histories apart.
  if (len != kBytes || !result || result == MAP_FAILED || fd != -1 || offset ||
      prot != (PROT_READ | PROT_WRITE) ||
      (flags & ~MAP_NORESERVE) != (MAP_PRIVATE | MAP_ANONYMOUS)) return;
  ScopedErrno saved;
  if (!HostThread() || !reservations::Supported() ||
      !reservations::IsMapping(reinterpret_cast<uintptr_t>(result), len,
                               PROCMAP_QUERY_VMA_READABLE | PROCMAP_QUERY_VMA_WRITABLE)) return;
  reservations::table.active = true;
  std::lock_guard<std::mutex> lock(pool_lock);
  if (!StartLocked(false)) return;
  const int64_t now = NowUs();
  auto* h = ForThread(flags, now, hint != nullptr);
  if (!h || h->pending.fd >= 0) return;
  if (h->qualified && now < h->expires) {
    // Spend even on a miss. The next cold sample must be uncontaminated by
    // previously prefaulted pages, and demand cannot extend its own lease.
    h->qualified = false;
    if (StartLocked()) Deliver(result, len, Kind::kDirect);
  } else {
    h->qualified = false;
    const long process = ProcessFaults();
    const long pages = PrivatePages();
    if (pages >= 0 && process >= 0) {
      Sample(h->pending, result, now);
      h->pending.due = now + kEarlyUs;
      h->pending.process_faults = process;
      h->pending.private_pages = pages;
      h->pending.prepared = pool.prepared;
      Wake();
    }
  }
}

void Invalidate(void* addr, size_t len) {
  // Only an overlap with the internal donor can wait for its fill.
  // MappingMutex excludes a new reservation until the guest syscall ends.
  std::unique_lock<std::mutex> lock(pool_lock);
  while (Intersects(addr, len, pool.filling)) {
    lock.unlock();
    { std::lock_guard<std::mutex> sync(fork_gate); }
    lock.lock();
  }
  if (Intersects(addr, len, pool.sample.addr)) pool.sample.Retire();
  for (auto& h : pool.histories) {
    if (Intersects(addr, len, h.pending.addr)) h.pending.Retire();
  }
  for (size_t i = pool.count; i-- > 0;) {
    if (Intersects(addr, len, pool.ready[i])) {
      DropReady(i, true);
    }
  }
}

void ForkPrepare() {
  fork_gate.lock();
  pool_lock.lock();
}

void ForkParent() {
  pool_lock.unlock();
  fork_gate.unlock();
}

void ForkChild(bool shared_files) {
  // Only DONTFORK donors existed at fork. Never unmap their old addresses
  // or join a vanished worker. CLONE_FILES shares the parent's descriptors.
  if (!shared_files) {
    for (auto& h : pool.histories) ReleaseFd(h.pending.fd);
    for (int fd : {pool.wake, pool.manager, pool.uffd, pool.sample.fd}) {
      ReleaseFd(fd);
    }
  }
  pool = {};
  enabled.store(shared_files ? -1 : 0, std::memory_order_relaxed);
  ForkParent();
}
#else
bool Enabled() { return false; }
void Warm() {}
void Open(void*, size_t) {}
void DirectMapped(void*, void*, size_t, int, int, int, off64_t) {}
void Invalidate(void*, size_t) {}
void ForkPrepare() {}
void ForkParent() {}
void ForkChild(bool) {}
#endif
}  // namespace berberis::anon_pool
