#pragma once
#include <algorithm>
#include <cstdint>

namespace sentryward::frontend::ptx {
// The target device's per-SM resources, in one place: NVIDIA B200
// (compute capability 10.0). Used only to decide whether two CTAs of a launch can be resident on one SM
// at the same time (SmCoResidency, config.cpp), which decides the value model of %smid.
// Sources: CUDA C++ Programming Guide, "Compute Capabilities" table (technical specifications per
// compute capability 10.0): 32 resident blocks / 2048 resident threads / 64K 32-bit registers per SM,
// 228 KB shared memory per SM, 227 KB maximum per block, 1 KB of shared memory reserved by the system
// per block; B200 has 148 SMs; tensor memory is 512 columns per SM (PTX ISA tcgen05).
struct DeviceModel {
  std::uint32_t sm_count;
  std::uint32_t max_ctas_per_sm;
  std::uint32_t max_threads_per_sm;
  std::uint64_t shared_bytes_per_sm;
  std::uint64_t max_shared_bytes_per_cta;
  std::uint64_t reserved_shared_bytes_per_cta;
  std::uint32_t registers_per_sm;
  std::uint32_t tmem_columns_per_sm;
};
inline constexpr DeviceModel kB200{148, 32, 2048, 228 * 1024, 227 * 1024, 1024, 65536, 512};
// How many CTAs using `shared_bytes` (static + dynamic) and `threads` threads fit on one SM, from the
// limits the PTX fixes (blocks, threads, shared memory). Register use is decided by ptxas and is not
// in the PTX; tensor memory does not bound residency (tcgen05.alloc blocks a resident CTA until
// columns are free). Both are left out, so the count is an upper bound: co-residency is assumed
// whenever these limits allow it (a strict choice: a shared %smid slot is then reported as a race).
inline std::uint64_t SmCoResidency(const DeviceModel &d, std::uint64_t shared_bytes, std::uint64_t threads) {
  if (!threads) return 0;
  const std::uint64_t warps_threads = (threads + 31) / 32 * 32;
  std::uint64_t n = d.max_ctas_per_sm;
  n = std::min<std::uint64_t>(n, d.max_threads_per_sm / warps_threads);
  const std::uint64_t per_cta = shared_bytes + d.reserved_shared_bytes_per_cta;
  if (shared_bytes > d.max_shared_bytes_per_cta) return 0;  // not launchable
  n = std::min<std::uint64_t>(n, d.shared_bytes_per_sm / per_cta);
  return n;
}
}  // namespace sentryward::frontend::ptx
