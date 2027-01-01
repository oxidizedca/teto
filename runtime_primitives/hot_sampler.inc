// SPDX-License-Identifier: Apache-2.0
// Included at global scope, after hot_profile::Command and standalone.
#include <dirent.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "berberis/base/fd.h"
#include "berberis/base/gettid.h"
#include "berberis/base/scoped_errno.h"

namespace berberis::hot_profile {
static bool observe, append_only, fast_tick, withdraw;
static void Checkpoint(size_t consumed);
static bool Tick(uint32_t* ips, size_t n, bool partial);
namespace verified { static void Poll(bool immediate); }
namespace online { static void BeginAdaptive(pid_t); static void EndAdaptive(bool); }
namespace sample_detail {
static bool finished;

constexpr int64_t kSecond = 1000000000;
constexpr int64_t kTick = kSecond / 10;
constexpr size_t kRingPages = 8;

static int64_t Nanos() {
  timespec t{};
  if (clock_gettime(CLOCK_MONOTONIC, &t)) return -1;
  return t.tv_sec * kSecond + t.tv_nsec;
}

static bool SleepUntil(int64_t ns) {
  const timespec deadline{ns / kSecond, ns % kSecond};
  for (;;) {
    if (cancelled.load()) return false;
    auto rc = syscall(__NR_futex, &cancelled, FUTEX_WAIT_BITSET_PRIVATE, 0, &deadline,
                      nullptr, FUTEX_BITSET_MATCH_ANY);
    if (rc < 0 && errno == ETIMEDOUT) return true;
    if (rc < 0 && errno != EAGAIN && errno != EINTR) return false;
  }
}

// Keep the original /proc task file through the window. A replacement
// thread with the same number and name cannot revive this proc inode.
struct OwnedFd {
  int fd = -1;
  FdIdentity id{};

  OwnedFd() = default;
  OwnedFd(const OwnedFd&) = delete;
  OwnedFd& operator=(const OwnedFd&) = delete;
  ~OwnedFd() { Reset(); }

  bool Matches() const { return fd >= 0 && FdIdentityMatches(id, GetFdIdentityUnsafe(fd)); }
  void Reset() {
    if (Matches()) CloseHostOwnedFdUnsafe(fd);
    fd = -1;
  }
  bool Take(int value) {
    if (value < 0) return false;
    TagHostOwnedFdUnsafe(value);
    id = GetFdIdentityUnsafe(value);
    if (!id.valid) {
      CloseHostOwnedFdUnsafe(value);
      return false;
    }
    fd = value;
    return true;
  }
};

static bool SameThread(const OwnedFd& comm) {
  if (!comm.Matches()) return false;
  char name[32];
  const ssize_t n = pread(comm.fd, name, sizeof(name), 0);
  constexpr char expected[] = "UnityMain\n";
  return n > 0 && (standalone || (n == sizeof(expected) - 1 &&
                                 !memcmp(name, expected, sizeof(expected) - 1)));
}

static bool OpenThread(pid_t tid, OwnedFd& comm) {
  char path[64];
  snprintf(path, sizeof(path), "/proc/self/task/%d/comm", tid);
  if (!comm.Take(open(path, O_RDONLY | O_CLOEXEC))) return false;
  if (SameThread(comm)) return true;
  comm.Reset();
  return false;
}

// Several Android workers can inherit the UnityMain name. Compare recent
// CPU time only when ambiguous. Keep the actual comm handle open across
// the comparison to exclude a dead or recycled task. No task list persists.
static bool Runtime(pid_t tid, uint64_t* ns) {
  char path[64], buf[96];
  snprintf(path, sizeof(path), "/proc/self/task/%d/schedstat", tid);
  OwnedFd fd;
  if (!fd.Take(open(path, O_RDONLY | O_CLOEXEC))) return false;
  auto n = read(fd.fd, buf, sizeof(buf) - 1);
  if (n <= 0) return false;
  buf[n] = 0;
  char* end;
  *ns = strtoull(buf, &end, 10);
  return end > buf && *end == ' ';
}

static pid_t FindThread(OwnedFd& comm) {
  if (standalone) {
    const pid_t pid = GetpidSyscall();
    return OpenThread(pid, comm) ? pid : -1;
  }
  struct Task {
    OwnedFd name;
    pid_t tid;
    uint64_t start;
    bool timed;
  } tasks[64];
  size_t used = 0;
  DIR* dir = opendir("/proc/self/task");
  if (!dir) return -1;
  while (auto* item = readdir(dir)) {
    char* end;
    long id = strtol(item->d_name, &end, 10);
    if (*end || id <= 0 || id > INT32_MAX) continue;
    auto& t = tasks[used];
    if (!OpenThread(static_cast<pid_t>(id), t.name)) continue;
    t.tid = static_cast<pid_t>(id);
    t.timed = Runtime(t.tid, &t.start);
    if (++used == std::size(tasks)) break;
  }
  closedir(dir);
  if (!used || (used > 1 && !SleepUntil(Nanos() + kTick))) return -1;
  Task* chosen = nullptr;
  uint64_t best = 0;
  for (size_t i = 0; i < used; ++i) {
    auto& t = tasks[i];
    if (!SameThread(t.name)) continue;
    uint64_t value = 0;
    uint64_t delta = t.timed && Runtime(t.tid, &value) && value >= t.start ? value - t.start : 0;
    if (!chosen || delta > best) {
      best = delta;
      chosen = &t;
    }
  }
  if (!chosen) return -1;
  comm.fd = chosen->name.fd;
  comm.id = chosen->name.id;
  chosen->name.fd = -1;
  return chosen->tid;
}

struct Window {
  OwnedFd comm, event;
  void* mapping = MAP_FAILED;
  size_t bytes = 0;
  bool enabled = false;
  uint64_t tail = 0;
  int64_t start = 0;
  int64_t end = 0;
  size_t count = 0;
  size_t records = 0, consumed = 0;
  int error = 0;

  ~Window() { Close(); }
  void Close() {
    if (enabled && event.Matches()) ioctl(event.fd, PERF_EVENT_IOC_DISABLE, 0);
    if (mapping != MAP_FAILED) munmap(mapping, bytes);
    comm.Reset();
    event.Reset();
    mapping=MAP_FAILED;
    enabled=false;
    tail=count=records=0;
  }

  const char* SysError(const char* why) {
    error = errno;
    return why;
  }

  // The kernel publishes complete records with data_head. Do not return
  // space through data_tail before copying their payloads. IP-only samples
  // occupy 16 bytes, so each fits in this power-of-two ring without wrapping.
  const char* Drain(uint32_t* ips, size_t limit) {
    auto* meta = static_cast<perf_event_mmap_page*>(mapping);
    const uint64_t head = __atomic_load_n(&meta->data_head, __ATOMIC_ACQUIRE);
    const size_t offset = bytes / (kRingPages + 1);
    const size_t size = bytes - offset;
    const auto* data = static_cast<const uint8_t*>(mapping) + offset;
    struct Record {
      perf_event_header header;
      uint64_t ip;
    };
    static_assert(sizeof(Record) == 16);
    if (head < tail || head - tail > size) return "ring-overrun";
    while (tail < head) {
      const size_t pos = tail & (size - 1);
      if (head - tail < sizeof(perf_event_header)) return "short-header";
      perf_event_header h;
      memcpy(&h, data + pos, sizeof(h));
      if (h.type == PERF_RECORD_LOST || h.type == PERF_RECORD_LOST_SAMPLES) return "lost";
      if (h.type == PERF_RECORD_THROTTLE || h.type == PERF_RECORD_UNTHROTTLE) return "throttled";
      if (h.type != PERF_RECORD_SAMPLE || (h.misc & PERF_RECORD_MISC_CPUMODE_MASK) != PERF_RECORD_MISC_USER)
        return "unexpected-record";
      if (h.size != sizeof(Record) || head - tail < h.size || pos + h.size > size)
        return "short-record";
      uint64_t ip;
      memcpy(&ip, data + pos + sizeof(h), sizeof(ip));
      ++records;
      // Teto's x86-64 dispatch table holds 32-bit host code addresses.
      // Never alias a high native IP to a low JIT slot by truncation.
      if (ip && ip <= UINT32_MAX) {
        if (count == limit) return "capacity";
        ips[count++] = static_cast<uint32_t>(ip);
      }
      tail += h.size;
    }
    __atomic_store_n(&meta->data_tail, tail, __ATOMIC_RELEASE);
    return nullptr;
  }

  static bool Job(const OwnedFd& file) {
    char name[32];
    return file.Matches() && pread(file.fd,name,sizeof(name),0)>=10 &&
           !memcmp(name,"Job.Worker",10);
  }
  const char* OpenEvent(pid_t tid,bool job) {
    perf_event_attr attr{};
    attr.size = PERF_ATTR_SIZE_VER0;
    attr.type = PERF_TYPE_SOFTWARE;
    attr.config = PERF_COUNT_SW_CPU_CLOCK;
    attr.sample_period = job ? 15608992 : 3902248;
    attr.sample_type = PERF_SAMPLE_IP;
    attr.read_format = PERF_FORMAT_LOST;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    // No inherit, signal delivery, system-wide event or call-chain collection.
    // Revalidate the original thread while the new event is still disabled.
    if (!event.Take(static_cast<int>(syscall(__NR_perf_event_open, &attr, tid, -1, -1,
                                              PERF_FLAG_FD_CLOEXEC)))) return SysError("open");
    const size_t page = getpagesize();
    bytes = page * (kRingPages + 1);
    mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, event.fd, 0);
    if (mapping == MAP_FAILED) return SysError("mmap");
    if (madvise(mapping, bytes, MADV_DONTFORK)) return SysError("dontfork");
    auto* meta = static_cast<perf_event_mmap_page*>(mapping);
    if (meta->data_offset != page || meta->data_size != bytes - page || meta->data_tail)
      return "ring-layout";
    if (!(job ? Job(comm) : SameThread(comm)) || !event.Matches()) return "target-changed";
    return nullptr;
  }
  static bool WorkersEnabled() {
    LocalFd dirfd(OpenDir());
    if(dirfd.get()<0) return false;
    LocalFd flag(openat(dirfd.get(),"teto-pgo.workers",O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK));
    if(flag.get()<0) return !standalone && errno==ENOENT;
    char c;
    struct stat st{};
    return !fstat(flag.get(),&st) && S_ISREG(st.st_mode) && st.st_uid==geteuid() &&
           read(flag.get(),&c,1)==1 && c=='1';
  }
  // Exactly one auxiliary event, owned by the same controller. Thread
  // departure or lost records discard only that worker's current interval.
  pid_t previous=0;
  unsigned rotations=0, faults=0;
  size_t low=0;
  int64_t rotate_at=0;
  void Rotate(int64_t now) {
    if(now<rotate_at) return;
    rotate_at=now+2*kSecond;
    Close();
    if(!WorkersEnabled()) return;
    DIR* dir=opendir("/proc/self/task");
    if(!dir) return;
    pid_t first=0,next=0;
    while(auto* item=readdir(dir)) {
      char* end;
      const long id=strtol(item->d_name,&end,10);
      if(*end || id<=0 || id>INT32_MAX) continue;
      char path[64];
      snprintf(path,sizeof(path),"/proc/self/task/%ld/comm",id);
      OwnedFd file;
      if(!file.Take(open(path,O_RDONLY|O_CLOEXEC)) || !Job(file)) continue;
      if(!first || id<first) first=id;
      if(id>previous && (!next || id<next)) next=id;
    }
    closedir(dir);
    if(!first) return;
    const pid_t chosen=next?next:first;
    char path[64];
    snprintf(path,sizeof(path),"/proc/self/task/%d/comm",chosen);
    previous=chosen;
    if(!comm.Take(open(path,O_RDONLY|O_CLOEXEC)) || !Job(comm) || OpenEvent(chosen,true)) {
      ++faults;
      Close();
      return;
    }
    ++rotations;
  }
  void StartJob() {
    Rotate(Nanos());
    if(mapping==MAP_FAILED) return;
    if(!Job(comm) || !event.Matches() || ioctl(event.fd,PERF_EVENT_IOC_ENABLE,0)) {
      ++faults;
      Close();
      return;
    }
    enabled=true;
  }
  size_t PauseJob(uint32_t* ips,size_t available) {
    if(!enabled) return 0;
    uint64_t totals[2]{};
    count=0;
    if(!event.Matches() || ioctl(event.fd,PERF_EVENT_IOC_DISABLE,0) ||
       !Job(comm) || Drain(ips,std::min(available,size_t{96})) ||
       read(event.fd,totals,sizeof(totals))!=sizeof(totals) || totals[1]) {
      ++faults;
      Close();
      return 0;
    }
    enabled=false;
    low+=count;
    return count;
  }

  const char* Run(uint32_t* ips, size_t limit) {
    const int64_t began = Nanos();
    if (began < 0) return SysError("clock");
    const int64_t deadline = began + 300 * kSecond;
    pid_t tid;
    for (;;) {
      const int64_t now = Nanos();
      if (now < 0) return SysError("clock");
      if (now >= deadline) return "wait-timeout";
      const int cmd = Command();
      if (cmd != 1) {
        withdraw = cmd == 0 && live_mode.load();
        finished = cmd == 2;
        return "cancelled-before-start";
      }
      if (live_mode.load()) verified::Poll(false);
      if (cmd == 1 && (tid = FindThread(comm)) > 0) break;
      if (!SleepUntil(now + kTick)) return "sleep";
    }

    if(const char* failure=OpenEvent(tid,false)) return failure;
    const int start_cmd = Command();
    if (start_cmd != 1) {
      withdraw = start_cmd == 0 && live_mode.load();
      finished = start_cmd == 2;
      return "cancelled-before-enable";
    }
    start = Nanos();
    if (start < 0) return SysError("clock");
    if (ioctl(event.fd, PERF_EVENT_IOC_ENABLE, 0)) return SysError("enable");
    enabled = true;
    const bool adaptive = adaptive_mode.load();
    Window side;
    struct Summary {
      Window& w;
      ~Summary() {
        if(w.rotations || w.faults)
          Report("JOBS rotations=%u low=%zu dropped=%u period_ns=15608992\n",w.rotations,w.low,w.faults);
      }
    } summary{side};
    if (adaptive) {
      online::BeginAdaptive(tid);
      side.StartJob();
    }
    const bool rolling = live_mode.load();
    const int64_t period = (adaptive || fast_tick ? 1 : 5) * kSecond;
    const int64_t finish = rolling ? INT64_MAX : start + 75 * kSecond;
    // A shorter clock is available exclusively to the isolated guest harness.
    const int64_t interval = standalone && getenv("BERBERIS_TEST_CHECKPOINT")
                                 ? 2 * kSecond : 60 * kSecond;
    int64_t checkpoint = start + interval;
    int64_t next = start + period;
    int64_t tick = start;
    for (;;) {
      tick += kTick;
      if (!SleepUntil(tick < finish ? tick : finish)) return "sleep";
      const int cmd = Command();
      if (cmd != 1 && cmd != 2) {
        withdraw = rolling && cmd == 0;
        return "cancelled";
      }
      if (!SameThread(comm) || !event.Matches()) return "target-changed";
      pollfd check{event.fd, 0, 0};
      if (poll(&check, 1, 0) != 0) return "event-gone";
      const auto now = Nanos();
      if (now < 0) return SysError("clock");
      if (now >= finish || cmd == 2) {
        finished = cmd == 2;
        break;
      }
      if (rolling) verified::Poll(false);
      if (const char* failure = Drain(ips, limit)) return failure;
      // Adaptive feedback follows traffic. A one-second maximum delay
      // allows a small pending batch to drain even on a quiet main thread.
      if (rolling && (adaptive ? (count >= (fast_tick ? 32u : 128u) || now >= next)
                               : now >= next)) {
        // Resolve the old addresses before publishing any new generation.
        if (ioctl(event.fd, PERF_EVENT_IOC_DISABLE, 0)) return SysError("pause");
        enabled = false;
        if (const char* failure = Drain(ips, limit)) return failure;
        uint64_t loss[2]{};
        if (read(event.fd, loss, sizeof(loss)) != sizeof(loss) || loss[1]) return "lost-window";
        const size_t extra=side.PauseJob(ips+count,limit-count);
        if (!Tick(ips, count+extra, false)) return "incomplete-window";
        consumed += count;
        count = 0;
        if (!SameThread(comm) || !event.Matches()) return "target-changed";
        if (cancelled.load()) return "cancelled";
        if (ioctl(event.fd, PERF_EVENT_IOC_ENABLE, 0)) return SysError("resume");
        enabled = true;
        if (adaptive) {
          side.StartJob();
          // Perf is running again. No mapping, cache or store gate spans IO.
          if (now >= checkpoint) {
            Checkpoint(consumed);
            checkpoint = Nanos() + interval;
          }
        }
        next = Nanos() + period;
        tick = next - period;
        continue;
      }
      // Skip missed ticks after a scheduling delay.
      if (now - tick >= kTick) tick = now;
    }
    if (ioctl(event.fd, PERF_EVENT_IOC_DISABLE, 0)) return SysError("disable");
    enabled = false;
    end = Nanos();
    if (end < 0) return SysError("clock");
    if (end - start < kSecond) return "too-short";
    if (const char* failure = Drain(ips, limit)) return failure;
    // A full ring can lose its final samples with no space for a LOST record.
    uint64_t totals[2]{};
    if (read(event.fd, totals, sizeof(totals)) != sizeof(totals)) return SysError("read-count");
    if (totals[1]) return "lost-at-end";
    if (!SameThread(comm)) return "target-gone";
    if (rolling) {
      const size_t extra=side.PauseJob(ips+count,limit-count);
      if (count+extra && !Tick(ips, count+extra, true)) return "incomplete-tail";
      count += consumed;
    }
    return count ? nullptr : "no-low-ip";
  }
};
}  // namespace sample_detail

static bool Collect(uint32_t* ips, size_t capacity, size_t* used) {
  ScopedErrno preserve;
  if (!used) return false;
  *used = 0;
  sample_detail::Window window;
  constexpr size_t kMaxIps = 32 * 1024;
  const char* failure = ips && capacity ? window.Run(ips, capacity < kMaxIps ? capacity : kMaxIps)
                                        : "bad-buffer";
  if (adaptive_mode.load()) online::EndAdaptive(withdraw);
  if (failure && cancelled.load()) failure = "fork-stop";
  if (!failure) *used = window.count;
  if (!standalone || diagnostic) {
    const auto until = window.end > 0 ? window.end : sample_detail::Nanos();
    const auto ns = window.start > 0 && until >= window.start ? until - window.start : 0;
    Report("PGO sample=%zu low=%zu ms=%lld result=%s errno=%d\n",
            window.records, window.count + (failure ? window.consumed : 0), static_cast<long long>(ns / 1000000),
            failure ? failure : "ok", window.error);
  }
  return !failure;
}
}  // namespace berberis::hot_profile
