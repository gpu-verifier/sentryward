#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace sentryward {

// task(i) for every i < count, on up to `threads` threads (the calling one among them); the first
// exception is rethrown after every thread has stopped. Tasks must write disjoint results.
inline void ParallelFor(std::size_t count, std::size_t threads,
                        const std::function<void(std::size_t)>& task) {
  threads = std::min(threads, count);
  if (threads <= 1) {
    for (std::size_t i = 0; i < count; ++i) task(i);
    return;
  }
  std::atomic<std::size_t> next = 0;
  std::atomic<bool> failed = false;
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&] {
    for (std::size_t i; !failed && (i = next.fetch_add(1)) < count;) {
      try {
        task(i);
      } catch (...) {
        std::lock_guard lock(error_mutex);
        if (!error) error = std::current_exception();
        failed = true;
      }
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(work);
  work();
  for (auto& thread : pool) thread.join();
  if (error) std::rethrow_exception(error);
}

// range(begin, end) over `threads` contiguous chunks of [0, count) of ceil(count / threads) ids
// each, one new thread per chunk; with threads <= 1 the calling thread runs range(0, count). The
// first exception is rethrown after every thread has joined. Chunks must write disjoint results.
template <class Range>
void ParallelForRanges(std::size_t count, std::size_t threads, Range&& range) {
  if (threads <= 1) {
    range(std::size_t{0}, count);
    return;
  }
  std::vector<std::thread> pool;
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto chunk = (count + threads - 1) / threads;
  for (std::size_t t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      try {
        range(std::min(count, t * chunk), std::min(count, (t + 1) * chunk));
      } catch (...) {
        std::lock_guard lock(error_mutex);
        if (!error) error = std::current_exception();
      }
    });
  for (auto& thread : pool) thread.join();
  if (error) std::rethrow_exception(error);
}

}  // namespace sentryward
