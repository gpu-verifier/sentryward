#pragma once

namespace sentryward {

// Returns the pages freed so far to the operating system (glibc keeps freed pages in its arenas,
// one per thread that allocated); a no-op without glibc. O(heap pages) once per call.
void TrimHeap();

}  // namespace sentryward
