// Default allocator build (CMake option SENTRYWARD_LINK_JEMALLOC, on by default on Linux):
// the executable is linked against jemalloc, which then serves malloc/free and, through them,
// operator new/delete. The verifier calls two glibc-specific allocator functions; with jemalloc
// serving the heap, glibc's versions would see an almost empty glibc heap. This file answers them
// from jemalloc instead, so both keep their meaning:
// - malloc_trim(pad): "return free memory to the system" (after the execution loop, a restart,
//   founder planning): purge the dirty pages of every jemalloc arena (arena.<ALL>.purge).
// - mallinfo2(): read only by AllocatedBytes (class mode's look-ahead window sizing), which uses
//   uordblks + hblkhd as "bytes handed out": uordblks = jemalloc's stats.allocated after an
//   epoch refresh, every other field 0.
// Callers keep the glibc calls: definitions in the executable take precedence over libc's.
#include <malloc.h>

#include <cstddef>
#include <cstdint>

extern "C" int mallctl(const char *name, void *oldp, std::size_t *oldlenp, void *newp, std::size_t newlen);

extern "C" int malloc_trim(std::size_t) __THROW {
  // MALLCTL_ARENAS_ALL is 4096 in jemalloc 5.
  return mallctl("arena.4096.purge", nullptr, nullptr, nullptr, 0) == 0 ? 1 : 0;
}

extern "C" struct mallinfo2 mallinfo2(void) __THROW {
  struct mallinfo2 info {};
  std::uint64_t epoch = 1;
  std::size_t epoch_size = sizeof(epoch);
  mallctl("epoch", &epoch, &epoch_size, &epoch, epoch_size);
  std::size_t allocated = 0, size = sizeof(allocated);
  if (mallctl("stats.allocated", &allocated, &size, nullptr, 0) == 0) info.uordblks = allocated;
  return info;
}
