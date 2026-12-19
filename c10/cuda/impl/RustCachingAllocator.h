#pragma once

// Hooks into the Rust CUDA caching allocator (rust-cca), built when
// USE_RUST_CCA is set. CUDACachingAllocator.cpp selects it on
// request and routes the native-only free functions to it; nothing else
// should include this header.

#ifdef USE_RUST_CCA

#include <c10/cuda/CUDACachingAllocator.h>

namespace c10::cuda::CUDACachingAllocator::Rust {

// The allocator instance; it reports name() "native".
CUDAAllocator* allocator();

// True when PYTORCH_CUDA_RUST_ALLOCATOR=1 selects this allocator.
bool enabledByEnv();

// isMappedByNativeAllocator for this allocator.
bool mappedBySelf(const void* ptr);

// Process-wide expandable segment gauges.
size_t expandableSegmentsReservedBytes();
size_t expandableSegmentsCount();

} // namespace c10::cuda::CUDACachingAllocator::Rust

#endif // USE_RUST_CCA
