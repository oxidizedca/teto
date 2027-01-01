// SPDX-License-Identifier: Apache-2.0
// The controller is the sole writer of disk data. Mapping callbacks only
// change sources and revoke bindings. No guest address or code leaves memory.
namespace verified {
using Sample = TranslationCache::SampleEntry;
using Kind = GuestCodeEntry::Kind;
static constexpr char kPath[] = "teto-pgo-v2.bin";
static constexpr char kMagic[] = "TETOPG02";
static constexpr unsigned kBatch = 32;
static_assert(kProbes>=kTop && kTagCount>kTop);
using Hash = uint8_t* (*)(const uint8_t*, size_t, uint8_t*);
static Hash sha256;

static uint32_t Sum(const Row* rows, size_t size) {
  const auto* p = reinterpret_cast<const uint8_t*>(rows);
  uint32_t sum = 2166136261U;
  for (size_t i=0;i<size*sizeof(Row);++i) sum = (sum ^ p[i])*16777619U;
  return sum;
}

static bool Valid(const Row& r) {
  return r.key.file.inode && r.hits>=kMinHits && r.span && r.span<=4096 &&
         r.ahead<=64 && r.ahead<=4096-r.span && !r.reserved &&
         !((r.key.offset | r.span | r.ahead)&3) && r.key.offset<r.key.file.size &&
         r.span+r.ahead <= r.key.file.size-r.key.offset;
}

static size_t Read(Row* out) {
  LocalFd parent(OpenDir());
  if (parent.get()<0) return 0;
  LocalFd fd(openat(parent.get(), kPath, O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK));
  Header h{};
  struct stat st{};
  if (fd.get()<0 || fstat(fd.get(),&st) || !S_ISREG(st.st_mode) ||
      st.st_uid!=geteuid() || st.st_nlink!=1 || (st.st_mode&077) ||
      !Transfer(fd.get(),&h,sizeof(h),false) || memcmp(h.magic,kMagic,8) ||
      !h.count || h.count>kTop || st.st_size!=off_t(sizeof(h)+h.count*sizeof(Row)) ||
      !Transfer(fd.get(),out,h.count*sizeof(Row),false) || h.checksum!=Sum(out,h.count))
    return 0;
  for (size_t i=0;i<h.count;++i)
    if (!Valid(out[i]) || (i && !(out[i-1].key<out[i].key))) return 0;
  return h.count;
}

static bool Write(const Row* rows, size_t n) {
  if (!n || n>kTop || !Saving() || incomplete.load()) return false;
  LocalFd parent(OpenDir());
  if (parent.get()<0) return false;
  Header h{{},uint32_t(n),Sum(rows,n)};
  memcpy(h.magic,kMagic,8);
  char tmp[80];
  snprintf(tmp,sizeof(tmp),".teto-pgo-v2-%d-%d",GetpidSyscall(),GettidSyscall());
  LocalFd fd(openat(parent.get(),tmp,O_CREAT|O_EXCL|O_WRONLY|O_NOFOLLOW|O_CLOEXEC,0600));
  if (fd.get()<0) return false;
  if (Transfer(fd.get(),&h,sizeof(h),true) &&
      Transfer(fd.get(),const_cast<Row*>(rows),n*sizeof(Row),true) &&
      !fsync(fd.get()) && Saving() &&
      !renameat(parent.get(),tmp,parent.get(),kPath)) return true;
  unlinkat(parent.get(),tmp,0);
  return false;
}

struct Request {
  Row row;
  uint64_t pc, generation;
  Sample sample;
  size_t index;
};
static bool Current(Request& q, bool training_pass, bool before_copy) {
  const uint64_t pc = q.pc;
  const size_t len = q.row.span+q.row.ahead;
  const size_t j = map_detail::FirstOverlap(sources,nsources,pc);
  if (j==nsources || !LiveReadableLocked(pc,len)) return false;
  const auto& s = sources[j];
  if (pc<s.begin || !s.rx || len>s.end-pc || s.generation!=q.generation ||
      s.file!=q.row.key.file || s.offset+pc-s.begin!=q.row.key.offset) return false;
  // A cold demotion or live placement may have changed the host address.
  // Within the sampled mapping generation, pin the current numeric identity
  // with the same final tier and span, then check it again after the read.
  // At startup there need not be an installation. Only create a placement
  // hint for future codegen. Never move, decode or execute saved bytes.
  if (!training_pass) return true;
  auto* cache=TranslationCache::GetInstance();
  return before_copy ? cache->TryCaptureProfile(&q.sample)
                     : cache->TrySwapLive(q.sample,{})==TranslationCache::Swap::kOk;
}

static bool Bind(const Request& q) {
  if (bindings[q.index].pc) return false;
  for (size_t i=0;i<kProbes;++i) {
    auto at = Tag(q.pc,i);
    const auto key=tags[at].load(std::memory_order_relaxed);
    if (key && key!=UINT64_MAX) continue;
    bindings[q.index] = {q.pc,q.generation,at};
    if (depth.load(std::memory_order_relaxed)<=i)
      depth.store(i+1,std::memory_order_release);
    tags[at].store(q.pc,std::memory_order_release);
    present.store(true,std::memory_order_release);
    ++active;
    return true;
  }
  return false;
}

struct Input {
  uint8_t magic[8];
  uint64_t offset;
  uint32_t span,ahead;
  uint8_t data[4096];
};
static_assert(offsetof(Input,data)==24);
struct Stats {
  unsigned checked=0, match=0, mismatch=0, stale=0, busy=0, failed=0, bytes=0, read_errno=0;
};
// Only the single controller touches these bounded buffers. Clear the
// guest copy after hashing. Two iovecs suffice even for a cross-page block.
static Input scratch[kBatch];
static Request requests[kSamples/kMinHits];
static Row* output=images[1];
static size_t Process(size_t n, bool learning, Stats& d) {
  size_t done=0;
  online::Slice slice(sample_detail::Nanos());
  for (size_t pos=0;pos<n && !cancelled.load();pos+=kBatch) {
    if (pos && !slice.Check()) break;
    iovec src[2*kBatch], dst[2*kBatch];
    size_t ids[kBatch], nr=0, vectors=0, bytes=0;
    for (size_t i=pos;i<std::min(n,pos+kBatch);++i) {
      auto& q=requests[i];
      {
        std::unique_lock gate(GuestMapShadow::MappingMutex(),std::try_to_lock);
        if (!gate) { ++d.busy; continue; }
        if (!Current(q,learning,true)) { ++d.stale; continue; }
      }
      auto& in=scratch[nr];
      ids[nr++]=i;
      memcpy(in.magic,kMagic,8);
      in.offset=q.row.key.offset;
      in.span=q.row.span;
      in.ahead=q.row.ahead;
      for (size_t j=0;j<in.span+in.ahead;) {
        const size_t len=std::min<size_t>(in.span+in.ahead-j,4096-((q.pc+j)&4095));
        src[vectors]={ToHostAddr<void>(q.pc+j),len};
        dst[vectors++]={in.data+j,len};
        bytes+=len;
        j+=len;
      }
    }
    if (!nr) continue;
    // flags is the sixth syscall argument. Pass a full unsigned long also
    // on the variadic stack path. A short copy never authenticates a row.
    const long copied=syscall(__NR_process_vm_readv,GetpidSyscall(),dst,vectors,src,vectors,0UL);
    if (copied!=ssize_t(bytes)) {
      d.read_errno=copied<0 ? errno : EIO;
      d.failed+=nr;
    } else {
      d.bytes+=bytes;
      for (size_t j=0;j<nr && !cancelled.load();++j) {
        auto& q=requests[ids[j]];
        uint8_t digest[32];
        if (!sha256(reinterpret_cast<const uint8_t*>(&scratch[j]),
                    offsetof(Input,data)+q.row.span+q.row.ahead,digest)) {
          ++d.failed;
          continue;
        }
        std::unique_lock gate(GuestMapShadow::MappingMutex(),std::try_to_lock);
        if (!gate) { ++d.busy; continue; }
        if (!Current(q,learning,false)) { ++d.stale; continue; }
        ++d.checked;
        if (learning) {
          memcpy(q.row.digest,digest,sizeof(digest));
          output[done++]=q.row;
        } else if (memcmp(q.row.digest,digest,sizeof(digest))) {
          ++d.mismatch;
        } else if (Bind(q)) {
          ++d.match;
        } else {
          ++d.failed;
        }
      }
    }
    for (size_t j=0;j<nr;++j)
      memset(scratch[j].data,0,scratch[j].span+scratch[j].ahead);
  }
  return done;
}

// Use a stable local snapshot to find matching origins without holding
// MappingMutex over the search, the memory reads, or the hash computation.
static Source snapshot[kSources];
static bool pending;
static unsigned attempts;
static void Verify() {
  if (!nrows || cancelled.load()) return;
  size_t size;
  bool bound[kTop];
  {
    std::unique_lock gate(GuestMapShadow::MappingMutex(),std::try_to_lock);
    if (!gate) { pending=true; return; }
    size=nsources;
    std::copy_n(sources,size,snapshot);
    for (size_t i=0;i<nrows;++i) bound[i]=bindings[i].pc!=0;
  }
  pending=false;
  const auto cpu=online::WorkerCPU(), start=sample_detail::Nanos();
  rusage before{},after{};
  syscall(__NR_getrusage,RUSAGE_THREAD,&before);
  size_t n=0;
  for (size_t i=0;i<nrows;++i) {
    if (bound[i]) continue;
    const auto& r=roster[i];
    const Source* target=nullptr;
    for (size_t j=0;j<size;++j) {
      const auto& s=snapshot[j];
      if (!s.rx || s.file!=r.key.file || r.key.offset<s.offset ||
          r.key.offset-s.offset>=s.end-s.begin) continue;
      if (target) { target=nullptr; break; }  // ambiguous alias
      target=&s;
    }
    if (!target) continue;
    const uint64_t pc=target->begin+(r.key.offset-target->offset);
    if (r.span+r.ahead>target->end-pc) continue;
    requests[n++]={r,pc,target->generation,{},i};
  }
  if (!n) return;
  Stats d;
  Process(n,false,d);
  size_t enabled=0;
  unsigned drops=0;
  {
    std::lock_guard lock(GuestMapShadow::MappingMutex());
    enabled=active;
    drops=revoked;
  }
  if ((d.busy || d.read_errno) && attempts++<3) pending=true;
  syscall(__NR_getrusage,RUSAGE_THREAD,&after);
  Report("V2 checked=%u match=%u mismatch=%u active=%zu stale=%u busy=%u failed=%u "
         "bytes=%u read_errno=%u revoked=%u wall_us=%lld minflt=%ld majflt=%ld depth=%u cpu_us=%lld\n",d.checked,d.match,d.mismatch,enabled,d.stale,
         d.busy,d.failed,d.bytes,d.read_errno,drops,(long long)((sample_detail::Nanos()-start)/1000),
         after.ru_minflt-before.ru_minflt,after.ru_majflt-before.ru_majflt,depth.load(),
         (long long)((online::WorkerCPU()-cpu)/1000));
}

static void Poll(bool immediate=false) {
  if (!nrows) return;
  if (changed.exchange(false,std::memory_order_acq_rel)) {
    const bool already_pending=pending;
    pending=true;
    attempts=0;
    if (!immediate && !already_pending) return; // coalesce short RX intervals until the next tick
  }
  if (pending) Verify();
  static unsigned old_used,old_installed,old_revoked;
  unsigned u=used.load(std::memory_order_relaxed), k=installed.load(std::memory_order_relaxed);
  unsigned drops;
  size_t enabled;
  {
    std::unique_lock gate(GuestMapShadow::MappingMutex(),std::try_to_lock);
    if (!gate) return;
    drops=revoked;
    enabled=active;
  }
  if (u!=old_used || k!=old_installed || drops!=old_revoked) {
    old_used=u;
    old_installed=k;
    old_revoked=drops;
    Report("V2 used=%u installed=%u revoked=%u active=%zu\n",u,k,drops,enabled);
  }
}

static bool Apply(size_t n) {
  if (!n || !sha256) return false;
  {
    std::lock_guard gate(GuestMapShadow::MappingMutex());
    Revoke({0,UINT64_MAX});
    std::swap(roster,output);
    nrows=n;
    changed.store(true,std::memory_order_release);
  }
  // All old tags were revoked under the gate and the only binder runs here.
  for (auto& tag:tags) tag.store(0,std::memory_order_relaxed);
  depth.store(1,std::memory_order_relaxed);
  Poll(true);
  return true;
}
static void LoadRoster() {
  const size_t n=Read(output);
  if (n) {
    const bool ok=Apply(n);
    Report("V2 loaded=%zu applied=%d\n",n,ok);
  }
}

// This is part of the existing anonymous, DONTFORK, per-session workspace.
// Keep an identity for the latest observed installation in each generation.
struct Observation {
  Sample sample;
  uint64_t generation;
  uint32_t hits, window;
};
struct Training {
  size_t n=0, nranges=0;
  Source ranges[kSources];
  Observation events[kSamples];
  Ledger<Row> ledger;
  size_t checkpointed = 0;
  bool overflow=false;
  void CaptureLocked() {
    nranges=nsources;
    std::copy_n(sources,nranges,ranges);
  }
  void Add(const Sample& s, uint32_t hits, uint32_t window) {
    if (!sha256 || !nranges || !s.span || s.span>4096 || ((s.pc|s.span)&3) ||
        (s.kind!=Kind::kFinalLite && s.kind!=Kind::kHeavyOptimized)) return;
    const auto i=map_detail::FirstOverlap(ranges,nranges,s.pc);
    if (i==nranges || !ranges[i].rx || s.pc<ranges[i].begin ||
        s.span>ranges[i].end-s.pc) return;
    if (!adaptive_mode.load() && n==kSamples) { overflow=true; return; }
    events[n++ % kSamples]={s,ranges[i].generation,hits,window};
  }
  bool Finish(Observation* data, bool activate) {
    if (!n || overflow || cancelled.load()) return false;
    const auto cpu=online::WorkerCPU();
    const bool rolling = adaptive_mode.load();
    const size_t size = std::min(n, kSamples);
    const uint32_t end_ms = sample_detail::Nanos() / 1000000;
    std::sort(data,data+size,[](const Observation& a,const Observation& b) {
      if (a.sample.pc!=b.sample.pc) return a.sample.pc<b.sample.pc;
      if (a.generation!=b.generation) return a.generation<b.generation;
      return a.window<b.window;
    });
    {
      std::unique_lock gate(GuestMapShadow::MappingMutex(),std::try_to_lock);
      if (!gate) { Report("V2 skipped=busy\n"); return false; }
      CaptureLocked();
    }
    size_t candidates=0;
    for (size_t i=0;i<size;) {
      Observation e=data[i++];
      float score = rolling ? SaveWeight(end_ms, e.window, e.hits) : 0;
      while (i<size && data[i].sample.pc==e.sample.pc &&
             data[i].generation==e.generation) {
        if (rolling) score += SaveWeight(end_ms, data[i].window, data[i].hits);
        e.hits+=data[i].hits;
        e.sample=data[i++].sample;
      }
      if (e.hits<kMinHits || (rolling && score < adaptive::kCold)) continue;
      const auto& s=e.sample;
      const auto j=map_detail::FirstOverlap(ranges,nranges,s.pc);
      if (j==nranges) continue;
      const auto& src=ranges[j];
      if (src.generation!=e.generation || !src.rx || s.pc<src.begin) continue;
      const uint32_t ahead=std::min<uint32_t>(64,(0u-uint32_t(s.pc+s.span))&4095u);
      if (s.span+ahead>src.end-s.pc || s.span+ahead>4096) continue;
      Row row{{src.file,src.offset+(s.pc-src.begin)},e.hits,s.span,ahead,0,{}};
      if (!Valid(row)) continue;
      if (candidates==std::size(requests)) {
        Report("V2 skipped=capacity\n");
        return false;
      }
      requests[candidates++]={row,s.pc,e.generation,s,0};
    }
    std::sort(requests,requests+candidates,[](const Request& a,const Request& b) {
      return a.row.key<b.row.key;
    });
    size_t unique=0;
    for (size_t i=0;i<candidates;) {
      size_t next=i+1;
      while (next<candidates && requests[next].row.key==requests[i].row.key) ++next;
      if (next==i+1) requests[unique++]=requests[i];
      i=next;
    }
    // Process every qualifying entry. The disk format shares v1's 4096-row
    // capacity. Only if that limit is exceeded rank by the observed hits.
    if (unique>kTop) {
      std::partial_sort(requests,requests+kTop,requests+unique,[](const Request& a,const Request& b) {
        return a.row.hits!=b.row.hits ? a.row.hits>b.row.hits : a.row.key<b.row.key;
      });
      unique=kTop;
    }
    Stats d;
    size_t rows=Process(unique,true,d);
    std::sort(output,output+rows,[](const Row& a,const Row& b){return a.key<b.key;});
    const bool saved=rows && !cancelled.load() &&
        RememberHistory(ledger,"teto-pgo-v2.ledger",roster,nrows,output,rows,Write,Valid);
    if (saved) checkpointed = n;
    const bool applied=saved && activate && !cancelled.load() && Apply(rows);
    Report("V2 trained=%zu saved=%d applied=%d candidates=%zu selected=%zu stale=%u busy=%u "
           "failed=%u bytes=%u read_errno=%u cpu_us=%lld\n",rows,saved,applied,candidates,unique,
           d.stale,d.busy,d.failed,d.bytes,d.read_errno,(long long)((online::WorkerCPU()-cpu)/1000));
    return saved;
  }
};
}  // namespace verified
