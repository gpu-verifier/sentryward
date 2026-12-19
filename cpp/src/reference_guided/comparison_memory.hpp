#pragma once
// The per-node vectors of a comparison segment's Arena, counted for the segment bound. segment_bytes
// (below) weighs every Arena node at a fixed 800 bytes. A node's argument, coefficient and
// free-variable vectors are not fixed: a flattened sum stores one Id and one
// Rational per term, and importing a chain of additions interns every prefix of it, so their total grows
// with the square of the chain length and can far exceed the fixed per-node weight.
#include "checker.hpp"

namespace rg {
// Bytes of the Arena nodes' args, data and free vectors (their sizes times the element sizes), summed
// incrementally: each call scans only the nodes added since the previous call (nodes are never removed
// or changed during a segment, and the Arena is new for each segment, so one counter lives for one
// segment). Deterministic (sizes only), so where a comparison is segmented does not depend on the
// host or allocator. O(new nodes) per call, O(nodes) per segment.
struct SegmentNodeVectors {
  size_t scanned = 0, bytes = 0;
  size_t operator()(const Arena &a) {
    for (; scanned < a.nodes.size(); ++scanned) {
      const auto &n = a.nodes[scanned];
      bytes += n.args.size() * sizeof(Id) + n.data.size() * sizeof(Q) + n.free.size() * sizeof(Id);
    }
    return bytes;
  }
};
// Per-entry weights of segment_bytes, in bytes.
constexpr size_t kArenaNodeBytes = 800, kPatternNodeBytes = 800, kMatchCacheEntryBytes = 150, kPieceBytes = 64,
                 kReadAnchorMatchBytes = 150, kBodyInstanceBytes = 100, kKnownBitsEntryBytes = 110,
                 kNormalFormCacheEntryBytes = 48;
// The estimated bytes of a comparison segment's growing state: entry counts of the structures
// that grow with the compared families, times a per-entry footprint on a 64-bit libstdc++ build
// (node or map entry plus its heap parts). The node weight also covers the per-node memos that are
// not counted here (normal forms, EP and importer memos). Fitted to measured segment growth (one
// segment dominated by Arena nodes, one by the match memo) and rounded up, so the estimate stays
// above it. Deterministic (counts only), so where a
// comparison is segmented does not depend on the host or allocator. O(1).
inline size_t segment_bytes(const Arena &a, const Checker &checker) {
  return a.nodes.size() * kArenaNodeBytes + checker.patterns.nodes.size() * kPatternNodeBytes +
         checker.match_cache.size() * kMatchCacheEntryBytes + checker.pieces.size() * kPieceBytes +
         checker.read_anchor_matches.size() * kReadAnchorMatchBytes +
         checker.body_instance_cache.size() * kBodyInstanceBytes + a.known_bits_cache.size() * kKnownBitsEntryBytes +
         (checker.canonical_cache.size() + checker.call_definition_cache.size() + checker.opt_cache.size()) *
             kNormalFormCacheEntryBytes;
}
}  // namespace rg
