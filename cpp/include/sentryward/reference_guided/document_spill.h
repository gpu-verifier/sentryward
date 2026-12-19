#pragma once
// A comparison input Document written to the spill store and read back.
// Used for inputs the pipeline keeps for a later comparison and does not read meanwhile (the copies
// fallback's kept reference and member-family expression, run_pipeline.hpp): written once in order,
// read once in order. Exact: every field of every node (kind, name, type, attributes, operands with
// their conversion, converted type and pointer provenance, level, count, reducer, instruction bits)
// and the meta JSON are restored as written, in the same order; spill_store.h checks every extent's
// checksum on the way back.
#include "sentryward/reference_guided/document.h"
#include "sentryward/support/spill_store.h"
#include <cstring>

namespace rg {
struct SpilledDocument {
  std::vector<sentryward::spill::Store::Extent> extents;
  uint64_t nodes = 0, bytes = 0;
};

namespace document_spill {
inline constexpr size_t kChunk = size_t(64) << 20;  // one write or read per 64 MiB
inline void put(std::string &b, const void *p, size_t n) { b.append(static_cast<const char *>(p), n); }
template <class T> void put_int(std::string &b, T v) { put(b, &v, sizeof v); }
inline void put_string(std::string &b, const std::string &s) {
  put_int<uint64_t>(b, s.size());
  b.append(s);
}
struct Reader {
  const char *p, *end;
  void need(size_t n) const {
    if (size_t(end - p) < n) throw std::runtime_error("spilled document: truncated record");
  }
  template <class T> T get_int() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p, sizeof v);
    p += sizeof v;
    return v;
  }
  std::string get_string() {
    const auto n = get_int<uint64_t>();
    need(n);
    std::string s(p, n);
    p += n;
    return s;
  }
};
inline void put_node(std::string &b, const RawNode &n) {
  put_string(b, n.kind); put_string(b, n.name); put_string(b, n.type); put_string(b, n.attributes);
  put_string(b, n.reducer);
  put_int<uint64_t>(b, n.level);
  put_int<uint64_t>(b, n.count);
  put_int<uint8_t>(b, n.instruction);
  put_int<uint64_t>(b, n.operands.size());
  for (const auto &e : n.operands) {
    put_int<uint64_t>(b, e.node);
    put_string(b, e.conversion); put_string(b, e.converted_type); put_string(b, e.pointer_provenance);
  }
}
inline RawNode get_node(Reader &r) {
  RawNode n;
  n.kind = r.get_string(); n.name = r.get_string(); n.type = r.get_string(); n.attributes = r.get_string();
  n.reducer = r.get_string();
  n.level = static_cast<Id>(r.get_int<uint64_t>());
  n.count = r.get_int<uint64_t>();
  n.instruction = r.get_int<uint8_t>();
  const auto operands = r.get_int<uint64_t>();
  n.operands.reserve(operands);
  for (uint64_t k = 0; k < operands; ++k) {
    const auto node = static_cast<Id>(r.get_int<uint64_t>());
    auto conversion = r.get_string(), type = r.get_string(), pointer = r.get_string();
    n.operands.emplace_back(node, std::move(conversion), std::move(type), std::move(pointer));
  }
  return n;
}
}  // namespace document_spill

// The bytes the document's records take (the spill's size), without writing. O(nodes + operands).
inline uint64_t spilledDocumentBytes(const Document &d) {
  uint64_t bytes = 8 + d.meta.dump().size() + 8;
  for (const auto &n : d.nodes) {
    bytes += 5 * 8 + n.kind.size() + n.name.size() + n.type.size() + n.attributes.size() + n.reducer.size() + 8 + 8 + 1 + 8;
    for (const auto &e : n.operands)
      bytes += 8 + 3 * 8 + e.conversion.size() + e.converted_type.size() + e.pointer_provenance.size();
  }
  return bytes;
}

// Writes the document in records of at most kChunk bytes (a larger record alone), then frees it.
// O(document bytes); resident: one chunk.
inline SpilledDocument spillDocument(sentryward::spill::Store &store, Document &&d) {
  using namespace document_spill;
  SpilledDocument s;
  s.nodes = d.nodes.size();
  std::string b;
  b.reserve(kChunk);
  const auto flush = [&] {
    if (b.empty()) return;
    s.extents.push_back(store.Write(b.data(), b.size()));
    s.bytes += b.size();
    b.clear();
  };
  put_string(b, d.meta.dump());
  put_int<uint64_t>(b, d.nodes.size());
  flush();
  std::string record;
  for (const auto &n : d.nodes) {
    record.clear();
    put_node(record, n);
    if (b.size() + record.size() > kChunk) flush();
    b.append(record);
  }
  flush();
  Document().nodes.swap(d.nodes);
  d.meta = J();
  return s;
}

// Reads the document back in order and releases its extents. O(document bytes); resident: the
// document plus one chunk.
inline Document loadDocument(sentryward::spill::Store &store, const SpilledDocument &s) {
  using namespace document_spill;
  Document d;
  std::string b;
  bool head = true;
  for (const auto &extent : s.extents) {
    b.resize(extent.bytes);
    store.Read(extent, b.data());
    Reader r{b.data(), b.data() + b.size()};
    if (head) {
      d.meta = J::parse(r.get_string());
      d.nodes.reserve(r.get_int<uint64_t>());
      head = false;
    }
    while (r.p != r.end) d.nodes.push_back(get_node(r));
    store.Release(extent);
  }
  if (d.nodes.size() != s.nodes) throw std::runtime_error("spilled document: node count differs");
  return d;
}
}  // namespace rg
