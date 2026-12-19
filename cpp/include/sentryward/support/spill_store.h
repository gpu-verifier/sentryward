#pragma once
// Disk spill store: payload bytes that a stage no longer reads in memory are written to one spill
// file and read back, in order, when a later step needs them (time for space).
//
// Where. Each store makes its own directory, `<parent>/.spill-<pid>-<n>`, inside the parent the run
// names (the report's directory, or --spill-dir), and creates its one file inside it with O_TMPFILE
// (or, where the file system lacks it, creates and unlinks it at once). The directory is removed
// right after the file is open. From then on the file has no name: the kernel frees its blocks when
// the descriptor is closed, on every exit path (normal return, the monitor's _Exit at a time or
// memory limit, a crash, a kill). Nothing is left on disk afterwards, and no other process can open
// the file. No environment variable or inherited descriptor is involved.
//
// Bound. A byte quota (--spill-limit-mib; default the smaller of 400 GiB and the volume's free space
// minus a 50 GiB reserve, measured when the file is created) bounds the live spilled bytes; the free
// space is checked again (fstatvfs) before each write, keeping the reserve. Exceeding either calls
// the store's stop callback, which ends the run as a memory limit with resource origin spill_quota
// (run_resources.hpp, Monitor::SpillQuotaExceeded); without a callback it throws QuotaExceeded.
//
// Exactness. Only payload bytes move. A reload returns the same bytes: every extent carries a
// 64-bit checksum computed on write and checked on read (a mismatch is an internal error, never a
// verdict). Callers keep their ids, orders and indexes in memory.
//
// Memory. Writes go from the caller's buffer with pwrite; the store holds no copy and maps nothing,
// so spilled bytes count in the resident set only while a caller holds them. Released extents are
// punched out of the file (FALLOC_FL_PUNCH_HOLE), so disk use follows the live bytes.
//
// Threads. Write, Read and Release may be called from several threads; the bookkeeping takes the
// store's mutex, and reads and writes of distinct extents use positional I/O.
//
// Cost: one sequential write per byte spilled and one sequential read per byte reloaded.
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/falloc.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace sentryward::spill {

inline constexpr std::uint64_t kGiB = std::uint64_t(1) << 30;
// The default quota's fixed share and the free space a store always leaves on the volume.
inline constexpr std::uint64_t kDefaultQuotaBytes = 400 * kGiB;
inline constexpr std::uint64_t kVolumeReserveBytes = 50 * kGiB;

// Why a store stopped: the quota or the volume's reserve; the bytes then live and requested.
struct QuotaStop {
  const char *cause = "spill_quota";  // or "volume_reserve"
  std::uint64_t limit_bytes = 0, live_bytes = 0, requested_bytes = 0;
};

struct QuotaExceeded : std::runtime_error {
  QuotaStop stop;
  explicit QuotaExceeded(const QuotaStop &s) : std::runtime_error("spill quota exceeded"), stop(s) {}
};

// A run's spill settings (one shared owner: the run creates one Store from them).
struct Settings {
  std::string parent;            // directory in which the per-run directory is made
  std::optional<std::uint64_t> quota_bytes;  // none: the default quota (0 allows no spill)
  // Ends the run (it does not return there); empty: QuotaExceeded is thrown instead.
  std::function<void(const QuotaStop &)> on_stop;
};

// 64-bit FNV-1a over the bytes, folded 8 bytes at a time. O(bytes).
inline std::uint64_t Checksum(const void *data, std::uint64_t bytes) {
  const auto *p = static_cast<const unsigned char *>(data);
  std::uint64_t h = 1469598103934665603ULL;
  std::uint64_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    std::uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 1099511628211ULL;
  }
  for (; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
  return h ^ bytes;
}

class Store {
 public:
  struct Extent {
    std::uint64_t offset = 0, bytes = 0, checksum = 0;
  };
  struct Stats {
    std::uint64_t written = 0, read = 0, released = 0, live = 0, peak_live = 0, writes = 0, reads = 0;
    std::uint64_t quota = 0;
    std::string directory;  // the per-run directory the file was created in (removed at once)
    bool file_created = false;
  };

  explicit Store(Settings settings) : settings_(std::move(settings)) {}
  Store(const Store &) = delete;
  Store &operator=(const Store &) = delete;
  ~Store() {
#ifdef __linux__
    if (fd_ >= 0) ::close(fd_);
#endif
  }

  // Writes `bytes` from `data` at the end of the file and returns its extent. O(bytes).
  Extent Write(const void *data, std::uint64_t bytes) {
    std::uint64_t offset;
    {
      std::lock_guard lock(mutex_);
      Open();
      CheckRoom(bytes);
      offset = end_;
      end_ += bytes;
    }
    Extent extent{offset, bytes, Checksum(data, bytes)};
    WriteAll(data, bytes, offset);
    std::lock_guard lock(mutex_);
    stats_.written += bytes;
    ++stats_.writes;
    stats_.live += bytes;
    stats_.peak_live = std::max(stats_.peak_live, stats_.live);
    return extent;
  }

  // Reads the extent into `out` (extent.bytes bytes) and checks its checksum. O(bytes).
  void Read(const Extent &extent, void *out) const {
    ReadAll(out, extent.bytes, extent.offset);
    if (Checksum(out, extent.bytes) != extent.checksum)
      throw std::runtime_error("spill store: a reloaded extent differs from the bytes written");
    std::lock_guard lock(mutex_);
    stats_.read += extent.bytes;
    ++stats_.reads;
  }

  // Frees the extent's disk blocks; its bytes no longer count against the quota. O(1) calls.
  void Release(const Extent &extent) {
    if (!extent.bytes) return;
#ifdef __linux__
    (void)::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off_t(extent.offset), off_t(extent.bytes));
#endif
    std::lock_guard lock(mutex_);
    stats_.live -= std::min(stats_.live, extent.bytes);
    stats_.released += extent.bytes;
  }

  void Release(const std::vector<Extent> &extents) {
    for (const auto &extent : extents) Release(extent);
  }

  Stats stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
  }

 private:
  static std::uint64_t FreeBytes(int fd) {
#ifdef __linux__
    struct statvfs v{};
    if (::fstatvfs(fd, &v) == 0) return std::uint64_t(v.f_bavail) * std::uint64_t(v.f_frsize);
#endif
    (void)fd;
    return UINT64_MAX;
  }
  // Creates the per-run directory and the unnamed file in it, then removes the directory.
  void Open() {
    if (stats_.file_created) return;
#ifdef __linux__
    static std::atomic<unsigned> serial{0};
    const std::string parent = settings_.parent.empty() ? std::string(".") : settings_.parent;
    const std::string dir = parent + "/.spill-" + std::to_string(::getpid()) + "-" + std::to_string(serial++);
    if (::mkdir(dir.c_str(), 0700) != 0)
      throw std::system_error(errno, std::generic_category(), "spill store: cannot create " + dir);
    int fd = ::open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {
      const std::string file = dir + "/spill";
      fd = ::open(file.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
      if (fd >= 0) ::unlink(file.c_str());
    }
    const int open_errno = errno;
    ::rmdir(dir.c_str());
    if (fd < 0) throw std::system_error(open_errno, std::generic_category(), "spill store: cannot create a file in " + dir);
    fd_ = fd;
    stats_.directory = dir;
    stats_.file_created = true;
    const std::uint64_t free = FreeBytes(fd_);
    const std::uint64_t room = free > kVolumeReserveBytes ? free - kVolumeReserveBytes : 0;
    stats_.quota = settings_.quota_bytes ? *settings_.quota_bytes : std::min(kDefaultQuotaBytes, room);
#else
    throw std::runtime_error("spill store: only supported on Linux");
#endif
  }
  // Under mutex_: the quota and the volume's reserve allow `bytes` more.
  void CheckRoom(std::uint64_t bytes) {
    QuotaStop stop;
    if (stats_.live + bytes > stats_.quota) {
      stop = {"spill_quota", stats_.quota, stats_.live, bytes};
    } else {
      const std::uint64_t free = FreeBytes(fd_);
      if (free >= bytes + kVolumeReserveBytes) return;
      stop = {"volume_reserve", stats_.quota, stats_.live, bytes};
    }
    if (settings_.on_stop) settings_.on_stop(stop);
    throw QuotaExceeded(stop);
  }
  void WriteAll(const void *data, std::uint64_t bytes, std::uint64_t offset) {
#ifdef __linux__
    const auto *p = static_cast<const char *>(data);
    while (bytes) {
      const auto n = ::pwrite(fd_, p, std::min<std::uint64_t>(bytes, 1u << 30), off_t(offset));
      if (n < 0 && errno == EINTR) continue;
      if (n < 0 && errno == ENOSPC) {
        QuotaStop stop{"volume_reserve", stats().quota, stats().live, bytes};
        if (settings_.on_stop) settings_.on_stop(stop);
        throw QuotaExceeded(stop);
      }
      if (n <= 0) throw std::system_error(errno, std::generic_category(), "spill store: write failed");
      p += n;
      bytes -= std::uint64_t(n);
      offset += std::uint64_t(n);
    }
#else
    (void)data; (void)bytes; (void)offset;
#endif
  }
  void ReadAll(void *out, std::uint64_t bytes, std::uint64_t offset) const {
#ifdef __linux__
    auto *p = static_cast<char *>(out);
    while (bytes) {
      const auto n = ::pread(fd_, p, std::min<std::uint64_t>(bytes, 1u << 30), off_t(offset));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) throw std::system_error(errno, std::generic_category(), "spill store: read failed");
      p += n;
      bytes -= std::uint64_t(n);
      offset += std::uint64_t(n);
    }
#else
    (void)out; (void)bytes; (void)offset;
#endif
  }

  Settings settings_;
  mutable std::mutex mutex_;
  mutable Stats stats_;
  int fd_ = -1;
  std::uint64_t end_ = 0;
};

}  // namespace sentryward::spill
