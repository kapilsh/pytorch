// CUDAAllocator over the Rust port of the CUDA caching allocator (rust-cca).
//
// The Rust library owns all allocator state and talks to the CUDA driver
// itself; this file adapts its C interface (cca.h) to CUDAAllocator. PyTorch
// stays the source of configuration (CUDAAllocatorConfig), streams, profiler
// reporting, free-memory callbacks and Python contexts, which the library
// reaches through the cca_host callbacks below.

#ifdef USE_RUST_CCA

#include <c10/cuda/impl/RustCachingAllocator.h>

#include <c10/core/impl/GPUTrace.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/driver_api.h>
#include <c10/util/CallOnce.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <c10/util/env.h>
#include <c10/util/flat_hash_map.h>
#include <c10/util/static_tracepoint.h>

#include <cca.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

TORCH_SDT_DECLARE_SEMAPHORE(malloc);
TORCH_SDT_DECLARE_SEMAPHORE(free);

namespace c10::cuda::CUDACachingAllocator::Rust {

namespace {

using c10::CachingAllocator::Stat;
using c10::CachingAllocator::StatArray;
using c10::CachingDeviceAllocator::AnnotationEntry;
using Context = std::shared_ptr<GatheredContext>;

// An exception thrown by a host callback. Callbacks must not unwind into
// Rust, so they park it here and the C++ caller rethrows it once the library
// call returns, as if the callback had thrown through the allocator.
thread_local std::exception_ptr pending_exception;
// A MemPool allocator's failed free, kept apart: the library logs it and
// carries on, except in cca_empty_cache, which reports CCA_CALLBACK_ERROR.
thread_local std::exception_ptr pending_free_exception;
thread_local std::string pending_free_message;

template <typename R, typename F>
R guarded(R fallback, const F& f) noexcept {
  try {
    return f();
  } catch (...) {
    if (!pending_exception) {
      pending_exception = std::current_exception();
    }
    return fallback;
  }
}

template <typename F>
void guarded(const F& f) noexcept {
  guarded(0, [&] {
    f();
    return 0;
  });
}

void rethrowPending() {
  if (pending_exception) {
    std::rethrow_exception(std::exchange(pending_exception, nullptr));
  }
}

void check(cca_status status) {
  auto free_exception = std::exchange(pending_free_exception, nullptr);
  rethrowPending();
  if (status == CCA_OK) {
    return;
  }
  if (status == CCA_CALLBACK_ERROR && free_exception) {
    std::rethrow_exception(free_exception);
  }
  std::string msg = cca_last_error();
  TORCH_CHECK_WITH(OutOfMemoryError, status != CCA_OUT_OF_MEMORY, msg);
  TORCH_CHECK(
      status != CCA_INVALID_ARGUMENT && status != CCA_CALLBACK_ERROR, msg);
  if (status == CCA_BACKEND_ERROR) {
    throw c10::AcceleratorError(
        {__func__, __FILE__, static_cast<uint32_t>(__LINE__)},
        cca_last_error_code(),
        std::move(msg));
  }
  TORCH_INTERNAL_ASSERT(false, msg);
}

// Owns an array the library allocated with malloc.
struct FreeDeleter {
  void operator()(void* p) const {
    std::free(p); // NOLINT(cppcoreguidelines-no-malloc)
  }
};
using Malloced = std::unique_ptr<void, FreeDeleter>;

Malloced own(void* p) {
  return Malloced(p);
}

cca_mempool_id pool(const MempoolId_t& id) {
  return {id.first, id.second};
}

cca_str str(const std::string& s) {
  return {s.data(), s.size()};
}

std::string str(cca_str s) {
  return s.len ? std::string(s.data, s.len) : std::string();
}

uintptr_t raw(cudaStream_t stream) {
  return reinterpret_cast<uintptr_t>(stream);
}

cudaStream_t stream(uintptr_t raw) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return reinterpret_cast<cudaStream_t>(raw);
}

Context context(void* p) {
  return p ? *static_cast<Context*>(p) : nullptr;
}

c10::DeviceIndex currentDevice() {
  c10::DeviceIndex device = 0;
  C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
  return device;
}

// Matches the C++ allocator: PYTORCH_NO_CUDA_MEMORY_CACHING bypasses the
// cache, with plain cudaMalloc/cudaFree.
bool forceUncachedAllocator() {
  static bool force_uncached =
      c10::utils::check_env("PYTORCH_NO_CUDA_MEMORY_CACHING") == true;
  return force_uncached;
}

void* uncached_allocate(size_t size) {
  void* devPtr = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&devPtr, size));
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_memory_allocation(
        c10::kCUDA, reinterpret_cast<uintptr_t>(devPtr));
  }
  return devPtr;
}

void uncached_delete(void* ptr) {
  if (TORCH_SDT_IS_ENABLED(free)) {
    TORCH_SDT_WITH_SEMAPHORE(free, ptr);
  }
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_memory_deallocation(
        c10::kCUDA, reinterpret_cast<uintptr_t>(ptr));
  }
  C10_CUDA_CHECK(cudaFree(ptr));
}

void local_raw_delete(void* ptr);

// ---- host callbacks ----

using AcceleratorConfig = c10::CachingAllocator::AcceleratorAllocatorConfig;

uintptr_t hostCurrentStream(void* /*user*/, int8_t device) {
  return guarded<uintptr_t>(
      0, [&] { return raw(getCurrentCUDAStream(device).stream()); });
}

bool hostFreeMemoryCallbacks(void* /*user*/) {
  return guarded(false, [] {
    bool freed = false;
    for (const auto& name : FreeCudaMemoryCallbacksRegistry()->Keys()) {
      freed |= FreeCudaMemoryCallbacksRegistry()->Create(name)->Execute();
    }
    return freed;
  });
}

void hostReportMemoryUsage(
    void* /*user*/,
    uintptr_t ptr,
    int64_t delta,
    size_t total_allocated,
    size_t total_reserved,
    int8_t device) {
  guarded([&] {
    c10::reportMemoryUsageToProfiler(
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        reinterpret_cast<void*>(ptr),
        delta,
        total_allocated,
        total_reserved,
        c10::Device(c10::DeviceType::CUDA, device));
  });
}

void hostReportOutOfMemory(
    void* /*user*/,
    int64_t alloc_size,
    size_t total_allocated,
    size_t total_reserved,
    int8_t device) {
  guarded([&] {
    c10::reportOutOfMemoryToProfiler(
        alloc_size,
        total_allocated,
        total_reserved,
        c10::Device(c10::DeviceType::CUDA, device));
  });
}

void hostReleaseContext(void* /*user*/, void* ctx) {
  guarded([&] { delete static_cast<Context*>(ctx); });
}

size_t hostExpandableSegmentReserve(
    void* /*user*/,
    bool has_stream,
    uintptr_t raw_stream,
    size_t total_memory,
    size_t full_reserve) {
  return guarded(full_reserve, [&] {
    if (!has_stream) {
      return full_reserve;
    }
    const std::string reserve_class =
        getExpandableSegmentReserveClassForStream(stream(raw_stream));
    const auto decision =
        CUDAAllocatorConfig::expandable_segments_reserve_decision(
            reserve_class, total_memory);
    if (decision.reserve_bytes.has_value() && !reserve_class.empty() &&
        !decision.class_known) {
      static std::mutex warn_mutex;
      static ska::flat_hash_set<std::string> warned;
      std::lock_guard<std::mutex> lock(warn_mutex);
      if (warned.insert(reserve_class).second) {
        TORCH_WARN(
            "expandable_segments reserve class '",
            reserve_class,
            "' has no configured reserve in "
            "expandable_segments_reserve_by_class; using the default reserve.");
      }
    }
    return CUDAAllocatorConfig::clamp_reserve_bytes(decision, full_reserve);
  });
}

size_t hostExpandableSegmentReserveClass(
    void* /*user*/,
    uintptr_t raw_stream,
    char* buf,
    size_t cap) {
  return guarded<size_t>(0, [&] {
    const std::string name =
        getExpandableSegmentReserveClassForStream(stream(raw_stream));
    name.copy(buf, cap);
    return name.size();
  });
}

void hostLog(void* /*user*/, int level, cca_str message) {
  guarded([&] {
    if (level == CCA_LOG_INFO) {
      LOG(INFO) << str(message);
    } else if (level == CCA_LOG_WARNING) {
      LOG(WARNING) << str(message);
    } else {
      LOG(ERROR) << str(message);
    }
  });
}

// A configuration getter as a host callback.
template <auto Getter>
auto setting(void* /*user*/) {
  return guarded(decltype(Getter()){}, Getter);
}

cca_host makeHost() {
  cca_host h{};
  h.current_stream = hostCurrentStream;
  h.free_memory_callbacks = hostFreeMemoryCallbacks;
  h.report_memory_usage = hostReportMemoryUsage;
  h.report_out_of_memory = hostReportOutOfMemory;
  h.release_context = hostReleaseContext;
  h.max_split_size = setting<&AcceleratorConfig::max_split_size>;
  h.max_non_split_rounding_size =
      setting<&AcceleratorConfig::max_non_split_rounding_size>;
  h.roundup_power2_divisions = [](void*, size_t size) {
    return guarded<size_t>(
        0, [&] { return AcceleratorConfig::roundup_power2_divisions(size); });
  };
  h.garbage_collection_threshold =
      setting<&AcceleratorConfig::garbage_collection_threshold>;
  h.large_segment_size = setting<&AcceleratorConfig::large_segment_size>;
  h.expandable_segments = setting<&CUDAAllocatorConfig::expandable_segments>;
  h.release_lock_on_cudamalloc =
      setting<&CUDAAllocatorConfig::release_lock_on_cudamalloc>;
  h.graph_capture_record_stream_reuse =
      setting<&CUDAAllocatorConfig::graph_capture_record_stream_reuse>;
  h.throw_on_cudamalloc_oom =
      setting<&CUDAAllocatorConfig::throw_on_cudamalloc_oom>;
  h.per_process_memory_fraction =
      setting<&CUDAAllocatorConfig::per_process_memory_fraction>;
  h.expandable_segment_reserve = hostExpandableSegmentReserve;
  h.expandable_segment_reserve_class = hostExpandableSegmentReserveClass;
  h.log = hostLog;
  return h;
}

// A heap-held std::function handed to the library with a matching drop.
template <typename Fn>
void dropFunction(void* p) {
  delete static_cast<Fn*>(p);
}

Stat stat(const cca_stat& s) {
  Stat out;
  out.current = s.current;
  out.peak = s.peak;
  out.allocated = s.allocated;
  out.freed = s.freed;
  return out;
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
StatArray stats(const cca_stat (&a)[3]) {
  return {stat(a[0]), stat(a[1]), stat(a[2])};
}

// The caller still owns s.pools.
DeviceStats deviceStats(const cca_device_stats& s) {
  DeviceStats out;
  out.allocation = stats(s.allocation);
  out.segment = stats(s.segment);
  out.active = stats(s.active);
  out.inactive_split = stats(s.inactive_split);
  out.allocated_bytes = stats(s.allocated_bytes);
  out.reserved_bytes = stats(s.reserved_bytes);
  out.active_bytes = stats(s.active_bytes);
  out.inactive_split_bytes = stats(s.inactive_split_bytes);
  out.requested_bytes = stats(s.requested_bytes);
  out.num_alloc_retries = s.num_alloc_retries;
  out.num_ooms = s.num_ooms;
  out.oversize_allocations = stat(s.oversize_allocations);
  out.oversize_segments = stat(s.oversize_segments);
  out.num_sync_all_streams = s.num_sync_all_streams;
  out.num_device_alloc = s.num_device_alloc;
  out.num_device_free = s.num_device_free;
  out.num_oom_rejections = s.num_oom_rejections;
  out.max_split_size = s.max_split_size;
  for (size_t i = 0; i < s.num_pools; i++) {
    const auto& p = s.pools[i];
    out.reserved_bytes_by_private_pools[{p.id.first, p.id.second}] =
        stats(p.reserved_bytes);
  }
  return out;
}

TraceEntry traceEntry(const cca_trace_entry& e) {
  TraceEntry te(
      static_cast<TraceEntry::Action>(e.action),
      e.device,
      e.addr,
      e.size,
      stream(e.stream),
      {e.mempool.first, e.mempool.second},
      0,
      context(e.context),
      str(e.compile_context),
      str(e.user_metadata));
  te.time_.t_ = e.time_us;
  te.internal_metadata_ = str(e.internal_metadata);
  return te;
}

struct RustPoolState : AllocatorState {
  explicit RustPoolState(cca_pool_state* s) : state(s) {}
  ~RustPoolState() override {
    cca_pool_state_free(state);
  }
  RustPoolState(const RustPoolState&) = delete;
  RustPoolState(RustPoolState&&) = delete;
  RustPoolState& operator=(const RustPoolState&) = delete;
  RustPoolState& operator=(RustPoolState&&) = delete;
  cca_pool_state* state;
};

class RustCachingAllocator : public CUDAAllocator {
 public:
  // The library is created on first use, so that loading libc10_cuda does not
  // touch the CUDA driver.
  cca_allocator* a() {
    c10::call_once(create_once_, [this] {
    // One driver table per process: the library calls the entry points it
    // shares with c10's DriverAPI through that table.
#define BIND_DRIVER_ENTRY(name, version) \
  cca_bind_driver_entry(                 \
      #name, reinterpret_cast<void* const*>(&DriverAPI::get()->name##_));
      C10_LIBCUDA_DRIVER_API_REQUIRED(BIND_DRIVER_ENTRY)
#undef BIND_DRIVER_ENTRY
      cca_host host = makeHost();
      cca_allocator* created = nullptr;
      check(cca_create(&host, &created));
      a_.store(created);
    });
    return a_.load();
  }

  // The library if it exists, for calls that are no-ops before init.
  cca_allocator* created() const {
    return a_.load();
  }

  void init(int device_count) override {
    // The configuration is parsed on first use; parse it here so that a bad
    // PYTORCH_CUDA_ALLOC_CONF raises now rather than inside the library.
    CUDAAllocatorConfig::per_process_memory_fraction();
    AcceleratorConfig::max_split_size();
    check(cca_init(a(), device_count));
  }

  bool initialized() override {
    auto* x = created();
    return x && cca_device_count(x) > 0;
  }

  void malloc(
      void** devPtr,
      c10::DeviceIndex device,
      size_t size,
      cudaStream_t s) {
    check(cca_malloc(a(), device, size, raw(s), devPtr));
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_memory_allocation(
          c10::kCUDA, reinterpret_cast<uintptr_t>(*devPtr));
    }
  }

  void free(void* ptr) {
    if (!ptr) {
      return;
    }
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp && cca_owns(a(), ptr)) [[unlikely]] {
      (*interp)->trace_gpu_memory_deallocation(
          c10::kCUDA, reinterpret_cast<uintptr_t>(ptr));
    }
    check(cca_free(a(), ptr));
  }

  bool mappedBySelf(const void* ptr) {
    auto* x = created();
    return x && cca_mapped_by_self(x, ptr);
  }

  DataPtr allocate(size_t size) override {
    constexpr size_t one_exa_bytes = 1152921504606846976ULL;
    TORCH_CHECK_WITH(
        OutOfMemoryError,
        size < one_exa_bytes,
        "CUDA out of memory. Tried to allocate more than 1EB memory.");
    c10::DeviceIndex device = currentDevice();
    void* devPtr = nullptr;
    void (*deleteFunc)(void*) = &local_raw_delete;
    CUDAStream s = cuda::getCurrentCUDAStream(device);
    if (!isEnabled()) {
      deleteFunc = &uncached_delete;
      devPtr = uncached_allocate(size);
    } else if (size != 0) {
      malloc(&devPtr, device, size, s);
    }
    if (size && TORCH_SDT_IS_ENABLED(malloc)) {
      TORCH_SDT_WITH_SEMAPHORE(malloc, devPtr, device, size, s.id());
    }
    return {devPtr, devPtr, deleteFunc, Device(DeviceType::CUDA, device)};
  }

  DataPtr allocateWithAddress(size_t size, void* addr) override {
    c10::DeviceIndex device = currentDevice();
    TORCH_CHECK(
        !forceUncachedAllocator() && isEnabled(),
        "Exact-address allocation is only supported by the native CUDA caching allocator");
    void* devPtr = nullptr;
    CUDAStream s = cuda::getCurrentCUDAStream(device);
    if (size != 0) {
      check(cca_malloc_with_address(
          a(),
          device,
          size,
          raw(s.stream()),
          reinterpret_cast<uintptr_t>(addr),
          &devPtr));
      const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
      if (interp) [[unlikely]] {
        (*interp)->trace_gpu_memory_allocation(
            c10::kCUDA, reinterpret_cast<uintptr_t>(devPtr));
      }
    }
    if (size && TORCH_SDT_IS_ENABLED(malloc)) {
      TORCH_SDT_WITH_SEMAPHORE(malloc, devPtr, device, size, s.id());
    }
    return {
        devPtr, devPtr, &local_raw_delete, Device(DeviceType::CUDA, device)};
  }

  DeleterFnPtr raw_deleter() const override {
    return isEnabled() ? &local_raw_delete : &uncached_delete;
  }

  void* raw_alloc(size_t nbytes) override {
    if (nbytes == 0) {
      return nullptr;
    }
    if (!isEnabled()) {
      return uncached_allocate(nbytes);
    }
    void* r = nullptr;
    c10::DeviceIndex device = currentDevice();
    malloc(&r, device, nbytes, cuda::getCurrentCUDAStream(device));
    return r;
  }

  void* raw_alloc_with_stream(size_t nbytes, cudaStream_t s) override {
    if (nbytes == 0) {
      return nullptr;
    }
    if (!isEnabled()) {
      return uncached_allocate(nbytes);
    }
    void* r = nullptr;
    malloc(&r, currentDevice(), nbytes, s);
    return r;
  }

  void raw_delete(void* ptr) override {
    if (!isEnabled()) {
      uncached_delete(ptr);
    } else {
      free(ptr);
    }
  }

  void copy_data(void* dest, const void* src, std::size_t count) const final {
    C10_CUDA_CHECK(cudaMemcpyAsync(
        dest,
        src,
        count,
        cudaMemcpyDeviceToDevice,
        cuda::getCurrentCUDAStream()));
  }

  double getMemoryFraction(c10::DeviceIndex device) override {
    double out = 0;
    check(cca_memory_fraction(a(), device, &out));
    return out;
  }

  void setMemoryFraction(double fraction, c10::DeviceIndex device) override {
    check(cca_set_memory_fraction(a(), fraction, device));
  }

  std::vector<StreamSegmentSize> getExpandableSegmentSizes(
      c10::DeviceIndex device) override {
    cca_stream_segment_size* sizes = nullptr;
    size_t len = 0;
    check(cca_expandable_segment_sizes(a(), device, &sizes, &len));
    const auto owner = own(sizes);
    std::vector<StreamSegmentSize> out;
    out.reserve(len);
    for (size_t i = 0; i < len; i++) {
      out.emplace_back(
          stream(sizes[i].stream), sizes[i].is_small_pool, sizes[i].total_size);
    }
    return out;
  }

  void enable(bool value) override {
    enable_ = value;
  }

  bool isEnabled() const override {
    return enable_ && !forceUncachedAllocator();
  }

  void cacheInfo(c10::DeviceIndex device, size_t* largestBlock) override {
    check(cca_cache_info(a(), device, largestBlock));
  }

  void* getBaseAllocation(void* ptr, size_t* size) override {
    void* base = nullptr;
    check(cca_base_allocation(a(), ptr, &base, size));
    return base;
  }

  void recordStream(const DataPtr& ptr, CUDAStream s) override {
    // Null for empty tensors; other deleters are memory this allocator does
    // not own, such as tensors shared from another process.
    if (!ptr.get() || ptr.get_deleter() != &local_raw_delete) {
      return;
    }
    check(cca_record_stream(a(), ptr.get(), raw(s.stream()), s.device_index()));
  }

  void emptyCache(MempoolId_t mempool_id) override {
    if (auto* x = created()) {
      check(cca_empty_cache(x, pool(mempool_id)));
    }
  }

  DeviceStats getDeviceStats(c10::DeviceIndex device) override {
    cca_device_stats s{};
    check(cca_device_stats_get(a(), device, &s));
    const auto owner = own(s.pools);
    return deviceStats(s);
  }

  void resetAccumulatedStats(c10::DeviceIndex device) override {
    check(cca_reset_accumulated_stats(a(), device));
  }

  void resetPeakStats(c10::DeviceIndex device) override {
    check(cca_reset_peak_stats(a(), device));
  }

  // ---- history and snapshots ----

  void recordHistory(
      bool enabled,
      CreateContextFn context_recorder,
      size_t alloc_trace_max_entries,
      RecordContext when,
      bool clearHistory,
      const std::vector<std::string>& skip_actions) override {
    std::vector<cca_str> skip;
    skip.reserve(skip_actions.size());
    for (const auto& s : skip_actions) {
      skip.push_back(str(s));
    }
    cca_context_recorder recorder = nullptr;
    if (context_recorder) {
      recorder = [](void* fn) -> void* {
        return guarded<void*>(nullptr, [&]() -> void* {
          Context ctx = reinterpret_cast<CreateContextFn>(fn)();
          return ctx ? new Context(std::move(ctx)) : nullptr;
        });
      };
    }
    check(cca_record_history(
        a(),
        enabled,
        recorder,
        reinterpret_cast<void*>(context_recorder),
        alloc_trace_max_entries,
        static_cast<int>(when),
        clearHistory,
        skip.data(),
        skip.size()));
    record_history_ = enabled;
  }

  bool isHistoryEnabled() override {
    bool out = false;
    check(cca_is_history_enabled(a(), currentDevice(), &out));
    return out;
  }

  void recordAnnotation(
      const std::vector<std::pair<std::string, std::string>>& md) override {
    if (!record_history_) {
      return;
    }
    std::vector<cca_str_pair> pairs;
    pairs.reserve(md.size());
    for (const auto& [k, v] : md) {
      pairs.push_back({str(k), str(v)});
    }
    cca_record_annotation(a(), currentDevice(), pairs.data(), pairs.size());
    rethrowPending();
  }

  // As in the C++ allocator, compile contexts are only kept while history is
  // recorded.
  void pushCompileContext(std::string& md) override {
    if (record_history_) {
      cca_push_compile_context(str(md));
    }
  }

  void popCompileContext() override {
    if (record_history_) {
      cca_pop_compile_context();
    }
  }

  bool supportsUserMetadata() override {
    return true;
  }

  void setUserMetadata(const std::string& metadata) override {
    cca_set_user_metadata(str(metadata));
  }

  std::string getUserMetadata() override {
    std::string out(cca_user_metadata(nullptr, 0), '\0');
    cca_user_metadata(out.data(), out.size());
    return out;
  }

  void annotateMemory(const void* ptr, const std::string& metadata) override {
    check(cca_annotate_memory(a(), ptr, str(metadata)));
  }

  std::shared_ptr<GatheredContext> getContextForPointer(
      const void* ptr) override {
    auto* x = created();
    if (!x) {
      return nullptr;
    }
    Context out;
    cca_context_for_pointer(
        x,
        ptr,
        [](void* out, void* ctx) {
          *static_cast<Context*>(out) = context(ctx);
        },
        &out);
    return out;
  }

  SnapshotInfo snapshot(MempoolId_t mempool_id, bool include_traces) override {
    SnapshotInfo result;
    if (auto* x = created()) {
      std::unique_ptr<cca_snapshot, void (*)(cca_snapshot*)> s(
          cca_snapshot_take(x, pool(mempool_id), include_traces),
          cca_snapshot_free);
      TORCH_INTERNAL_ASSERT(s, cca_last_error());
      for (size_t i = 0; i < cca_snapshot_num_annotations(s.get()); i++) {
        const auto& an = *cca_snapshot_annotation(s.get(), i);
        AnnotationEntry ae(an.device, 0);
        ae.time_.t_ = an.time_us;
        for (size_t j = 0; j < an.len; j++) {
          ae.recordUserMetadata(
              str(an.metadata[j].key), str(an.metadata[j].value));
        }
        result.external_annotations.push_back(std::move(ae));
      }
      for (size_t d = 0; d < cca_snapshot_num_traces(s.get()); d++) {
        auto& trace = result.device_traces.emplace_back();
        for (size_t i = 0; i < cca_snapshot_trace_len(s.get(), d); i++) {
          trace.push_back(traceEntry(*cca_snapshot_trace_entry(s.get(), d, i)));
        }
      }
      for (size_t i = 0; i < cca_snapshot_num_segments(s.get()); i++) {
        const auto& seg = *cca_snapshot_segment(s.get(), i);
        SegmentInfo& si = result.segments.emplace_back();
        si.device = seg.device;
        si.registration_counter = seg.registration_counter;
        si.address = seg.address;
        si.total_size = seg.total_size;
        si.requested_size = seg.requested_size;
        si.allocated_size = seg.allocated_size;
        si.active_size = seg.active_size;
        si.stream = stream(seg.stream);
        si.is_large = seg.is_large;
        si.is_expandable = seg.is_expandable;
        si.expandable_segment_base = seg.expandable_segment_base;
        si.expandable_reservation_size = seg.expandable_reservation_size;
        si.expandable_segment_size = seg.expandable_segment_size;
        si.expandable_segment_handle_type = seg.expandable_segment_handle_type;
        si.owner_private_pool_id = {
            seg.owner_private_pool_id.first, seg.owner_private_pool_id.second};
        si.context_when_allocated = context(seg.context_when_allocated);
        for (size_t j = 0; j < seg.num_blocks; j++) {
          const auto& b = seg.blocks[j];
          BlockInfo& bi = si.blocks.emplace_back();
          bi.size = b.size;
          bi.requested_size = b.requested_size;
          bi.allocated = b.allocated;
          bi.active = b.active;
          bi.context_when_allocated = context(b.context_when_allocated);
        }
      }
    }

    auto& md = result.config_metadata;
    md.garbage_collection_threshold =
        AcceleratorConfig::garbage_collection_threshold();
    md.max_split_size = AcceleratorConfig::max_split_size();
    md.pinned_num_register_threads =
        CUDAAllocatorConfig::pinned_num_register_threads();
    md.expandable_segments = CUDAAllocatorConfig::expandable_segments();
    md.release_lock_on_malloc =
        CUDAAllocatorConfig::release_lock_on_cudamalloc();
    md.pinned_use_host_register =
        CUDAAllocatorConfig::pinned_use_cuda_host_register();
    md.last_allocator_settings = AcceleratorConfig::last_allocator_settings();
    md.graph_capture_record_stream_reuse =
        CUDAAllocatorConfig::graph_capture_record_stream_reuse();
    md.roundup_power2_divisions = AcceleratorConfig::roundup_power2_divisions();
    md.max_round_threshold = AcceleratorConfig::pinned_max_round_threshold();
    md.max_cached_size = AcceleratorConfig::pinned_max_cached_size();
    return result;
  }

  // ---- observers and hooks ----

  void attachOutOfMemoryObserver(OutOfMemoryObserver observer) override {
    using Fn = OutOfMemoryObserver;
    cca_attach_oom_observer(
        a(),
        [](void* f,
           int64_t device,
           size_t size,
           size_t total,
           size_t device_free) {
          guarded([&] {
            (*static_cast<Fn*>(f))(device, size, total, device_free);
          });
        },
        new Fn(std::move(observer)),
        dropFunction<Fn>);
  }

  void attachOomRejectionObserver(OomRejectionObserver observer) override {
    using Fn = OomRejectionObserver;
    cca_attach_oom_rejection_observer(
        a(),
        [](void* f,
           int64_t device,
           size_t size,
           size_t allocated,
           size_t total) {
          // Runs on a library thread: there is no caller to rethrow to.
          try {
            (*static_cast<Fn*>(f))(device, size, allocated, total);
          } catch (const std::exception& e) {
            LOG(ERROR) << "Exception in OOM rejection observer: " << e.what();
          } catch (...) {
            LOG(ERROR) << "Unknown exception in OOM rejection observer";
          }
        },
        new Fn(std::move(observer)),
        dropFunction<Fn>);
  }

  void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) override {
    using Fn = AllocatorTraceTracker;
    cca_attach_trace_tracker(
        a(),
        [](void* f, const cca_trace_entry* e) {
          guarded([&] { (*static_cast<Fn*>(f))(traceEntry(*e)); });
        },
        new Fn(std::move(tracker)),
        dropFunction<Fn>);
  }

  void setAllocFailReclaimHook(AllocFailReclaimHook hook) override {
    using Fn = AllocFailReclaimHook;
    if (!hook) {
      cca_set_reclaim_hook(a(), nullptr, nullptr, nullptr);
      return;
    }
    cca_set_reclaim_hook(
        a(),
        [](void* f,
           const cca_reclaim_context* c,
           const cca_reclaim_candidate* cands,
           size_t num,
           size_t* out_ids,
           size_t* num_out) {
          *num_out = 0;
          // As in the C++ allocator, a failing hook means the full release.
          try {
            DeviceStats stats = deviceStats(*c->stats);
            ReclaimContext ctx{
                c->device,
                stream(c->stream),
                c->requested_size,
                c->alloc_size,
                c->total_reserved,
                c->has_allowed_memory_maximum
                    ? std::optional<size_t>(c->allowed_memory_maximum)
                    : std::nullopt,
                &stats,
                c->device_total_memory,
                c->is_small_pool,
                c->is_expandable_segments_active};
            std::vector<ReclaimCandidate> candidates;
            candidates.reserve(num);
            for (size_t i = 0; i < num; i++) {
              const auto& k = cands[i];
              candidates.push_back(
                  {k.id,
                   stream(k.stream),
                   k.size,
                   k.reclaimable_bytes,
                   k.age,
                   k.is_expandable,
                   k.is_small_pool,
                   k.is_whole_segment});
            }
            auto ids = (*static_cast<Fn*>(f))(ctx, candidates);
            *num_out = std::min(ids.size(), num);
            std::copy_n(ids.begin(), *num_out, out_ids);
          } catch (const std::exception& e) {
            TORCH_WARN_ONCE(
                "Alloc-fail reclaim hook threw; falling back to the full cache "
                "release: ",
                e.what());
          } catch (...) {
            TORCH_WARN_ONCE(
                "Alloc-fail reclaim hook threw; falling back to the full cache "
                "release.");
          }
        },
        new Fn(std::move(hook)),
        dropFunction<Fn>);
  }

  // ---- private pools and graph capture ----

  void createOrIncrefPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::shared_ptr<CUDAAllocator> allocator) override {
    if (!allocator) {
      check(cca_create_or_incref_pool(a(), device, pool(mempool_id), nullptr));
      return;
    }
    using Owner = std::shared_ptr<CUDAAllocator>;
    cca_pool_allocator pa{};
    pa.user = new Owner(std::move(allocator));
    pa.alloc = [](void* u, size_t size, int8_t, uintptr_t s) {
      return guarded<void*>(nullptr, [&] {
        return (*static_cast<Owner*>(u))
            ->raw_alloc_with_stream(size, stream(s));
      });
    };
    pa.free = [](void* u, void* ptr, int8_t, uintptr_t) -> const char* {
      try {
        (*static_cast<Owner*>(u))->raw_delete(ptr);
        return nullptr;
      } catch (...) {
        if (!pending_free_exception) {
          pending_free_exception = std::current_exception();
        }
        try {
          throw;
        } catch (const std::exception& e) {
          pending_free_message = e.what();
        } catch (...) {
          pending_free_message = "Unknown exception";
        }
        return pending_free_message.c_str();
      }
    };
    pa.drop = dropFunction<Owner>;
    check(cca_create_or_incref_pool(a(), device, pool(mempool_id), &pa));
  }

  void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) override {
    check(cca_release_pool(a(), device, pool(mempool_id)));
  }

  int getPoolUseCount(c10::DeviceIndex device, MempoolId_t mempool_id)
      override {
    int out = 0;
    check(cca_pool_use_count(a(), device, pool(mempool_id), &out));
    return out;
  }

  void setUseOnOOM(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      bool use_on_oom) override {
    check(cca_set_use_on_oom(a(), device, pool(mempool_id), use_on_oom));
  }

  void setNoSplit(c10::DeviceIndex device, MempoolId_t mempool_id) override {
    check(cca_set_no_split(a(), device, pool(mempool_id)));
  }

  void beginAllocateToPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) override {
    beginAllocate(device, mempool_id, std::move(filter), false);
  }

  void beginAllocateToPoolNoGrow(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) override {
    beginAllocate(device, mempool_id, std::move(filter), true);
  }

  void endAllocateToPool(c10::DeviceIndex device, MempoolId_t mempool_id)
      override {
    check(cca_end_allocate_to_pool(a(), device, pool(mempool_id)));
  }

  void markCaptureBegin(c10::DeviceIndex device) override {
    check(cca_mark_capture_begin(a(), device, nullptr));
  }

  void markCaptureBegin(
      c10::DeviceIndex device,
      const CUDAGraphMemory::CaptureRegistration& r) {
    cca_capture_registration reg{
        r.capture_id,
        r.parent_capture_id.has_value(),
        r.parent_capture_id.value_or(0),
        raw(r.primary_stream),
        raw(r.parent_dependency_stream)};
    check(cca_mark_capture_begin(a(), device, &reg));
  }

  void markCaptureEnd(c10::DeviceIndex device) override {
    check(cca_mark_capture_end(a(), device, false, 0, nullptr));
  }

  size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id) {
    size_t invalid_frees = 0;
    check(cca_mark_capture_end(a(), device, true, capture_id, &invalid_frees));
    return invalid_frees;
  }

  bool isCaptureContext(c10::DeviceIndex device) override {
    auto* x = created();
    // Before init() no CUDAGraph can have begun a capture.
    if (!x || device < 0 || device >= cca_device_count(x)) {
      return false;
    }
    bool out = false;
    check(cca_is_capture_context(x, device, &out));
    return out;
  }

  bool checkPoolLiveAllocations(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      const std::unordered_set<void*>& expected_live_allocations,
      bool include_in_flight) override {
    std::vector<uintptr_t> expected;
    expected.reserve(expected_live_allocations.size());
    for (void* p : expected_live_allocations) {
      expected.push_back(reinterpret_cast<uintptr_t>(p));
    }
    bool out = false;
    check(cca_check_pool_live_allocations(
        a(),
        device,
        pool(mempool_id),
        expected.data(),
        expected.size(),
        include_in_flight,
        &out));
    return out;
  }

  std::shared_ptr<AllocatorState> getCheckpointState(
      c10::DeviceIndex device,
      MempoolId_t id) override {
    cca_pool_state* s = nullptr;
    check(cca_checkpoint_state(a(), device, pool(id), &s));
    return std::make_shared<RustPoolState>(s);
  }

  CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex device,
      std::shared_ptr<AllocatorState> as) override {
    auto pps = std::dynamic_pointer_cast<RustPoolState>(as);
    TORCH_CHECK(pps, "Expected PrivatePoolState");
    void** freed = nullptr;
    void** allocated = nullptr;
    size_t num_freed = 0;
    size_t num_allocated = 0;
    check(cca_set_checkpoint_state(
        a(),
        device,
        pps->state,
        &freed,
        &num_freed,
        &allocated,
        &num_allocated));
    const auto freed_owner = own(static_cast<void*>(freed));
    const auto allocated_owner = own(static_cast<void*>(allocated));
    CheckpointDelta cpd;
    cpd.ptrs_freed.assign(freed, freed + num_freed);
    for (size_t i = 0; i < num_allocated; i++) {
      cpd.dataptrs_allocd.emplace_back(
          allocated[i],
          allocated[i],
          &local_raw_delete,
          Device(DeviceType::CUDA, device));
    }
    return cpd;
  }

  void restoreExpandableSegment(
      c10::DeviceIndex device,
      cudaStream_t s,
      MempoolId_t mempool_id,
      bool is_small,
      size_t address,
      size_t reserve_size,
      size_t segment_size,
      Expandable_Segments_Handle_Type handle_type,
      const std::vector<std::pair<size_t, size_t>>& mapped_ranges) override {
    std::vector<size_t> ranges;
    ranges.reserve(2 * mapped_ranges.size());
    for (const auto& [offset, length] : mapped_ranges) {
      ranges.push_back(offset);
      ranges.push_back(length);
    }
    check(cca_restore_expandable_segment(
        a(),
        device,
        raw(s),
        pool(mempool_id),
        is_small,
        address,
        reserve_size,
        segment_size,
        static_cast<int>(handle_type),
        ranges.data(),
        mapped_ranges.size()));
  }

  // ---- IPC and peers ----

  ShareableHandle getShareIpcHandle(void* ptr) override {
    ptrdiff_t offset = 0;
    uint8_t* bytes = nullptr;
    size_t len = 0;
    check(cca_share_ipc_handle(a(), ptr, &offset, &bytes, &len));
    const auto owner = own(bytes);
    return {offset, std::string(reinterpret_cast<char*>(bytes), len)};
  }

  ShareableHandle shareIpcHandle(void* ptr) override {
    return getShareIpcHandle(ptr);
  }

  std::shared_ptr<void> getIpcDevPtr(std::string handle) override {
    cca_ipc_mapping* mapping = nullptr;
    void* ptr = nullptr;
    check(cca_ipc_open(
        a(),
        currentDevice(),
        reinterpret_cast<const uint8_t*>(handle.data()),
        handle.size(),
        &mapping,
        &ptr));
    return std::shared_ptr<void>(
        ptr, [mapping](void*) { cca_ipc_close(mapping); });
  }

  void enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex dev_to_access)
      override {
    check(cca_enable_peer_access(a(), dev, dev_to_access));
  }

  cudaError_t memcpyAsync(
      void* dst,
      int dstDevice,
      const void* src,
      int srcDevice,
      size_t count,
      cudaStream_t s,
      bool p2p_enabled) override {
    if (p2p_enabled || srcDevice == dstDevice ||
        (!hasExpandableSegments(dstDevice) &&
         !hasExpandableSegments(srcDevice))) {
      return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, s);
    }
    // Without p2p, only cudaMemcpyPeerAsync handles memory not from cudaMalloc.
    return cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, s);
  }

  std::optional<AllocationStreamInfo> allocation_stream_info(
      const void* ptr) const override {
    auto* x = created();
    uintptr_t s = 0;
    int8_t device = 0;
    uint64_t capture_id = 0;
    bool is_private_pool = false;
    if (!ptr || !x ||
        !cca_allocation_stream_info(
            x, ptr, &s, &device, &capture_id, &is_private_pool)) {
      return std::nullopt;
    }
    return AllocationStreamInfo{
        cuda::getStreamFromExternal(stream(s), device),
        capture_id,
        is_private_pool};
  }

  std::string name() override {
    return "native";
  }

 private:
  void beginAllocate(
      c10::DeviceIndex device,
      const MempoolId_t& mempool_id,
      std::function<bool(cudaStream_t)> filter,
      bool no_grow) {
    using Fn = std::function<bool(cudaStream_t)>;
    check(cca_begin_allocate_to_pool(
        a(),
        device,
        pool(mempool_id),
        [](void* f, uintptr_t s) {
          return guarded(
              false, [&] { return (*static_cast<Fn*>(f))(stream(s)); });
        },
        new Fn(std::move(filter)),
        dropFunction<Fn>,
        no_grow));
  }

  bool hasExpandableSegments(int device) {
    bool out = false;
    check(cca_has_allocated_expandable_segments(
        a(), static_cast<int8_t>(device), &out));
    return out;
  }

  c10::once_flag create_once_;
  std::atomic<cca_allocator*> a_{nullptr};
  bool enable_ = true;
  std::atomic<bool> record_history_{false};
};

// Constructed on first use (BackendStaticInitializer runs in another
// translation unit) and intentionally leaked, like the library state.
RustCachingAllocator& instance() {
  static auto* allocator = new RustCachingAllocator();
  return *allocator;
}

void local_raw_delete(void* ptr) {
  if (TORCH_SDT_IS_ENABLED(free)) {
    TORCH_SDT_WITH_SEMAPHORE(free, ptr);
  }
  instance().free(ptr);
}

} // namespace

CUDAAllocator* allocator() {
  return &instance();
}

bool enabledByEnv() {
  return c10::utils::get_env("PYTORCH_CUDA_RUST_ALLOCATOR") == "1";
}

bool mappedBySelf(const void* ptr) {
  return instance().mappedBySelf(ptr);
}

void markCaptureBegin(
    c10::DeviceIndex device,
    const CUDAGraphMemory::CaptureRegistration& registration) {
  instance().markCaptureBegin(device, registration);
}

size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id) {
  return instance().markCaptureEnd(device, capture_id);
}

size_t expandableSegmentsReservedBytes() {
  return cca_expandable_segments_reserved_bytes();
}

size_t expandableSegmentsCount() {
  return cca_expandable_segments_count();
}

} // namespace c10::cuda::CUDACachingAllocator::Rust

#endif // USE_RUST_CCA
