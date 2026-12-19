#pragma once
#include <optional>
#include <string>
#include <unordered_map>
#include "execution.h"
#include "tensor_maps.h"
#include <deque>
#include <map>
#include <set>
#include <tuple>

namespace sentryward::frontend::ptx {
struct SharedBlocked {};
using SharedActor = std::uint64_t;
// Byte `offset` of a bounded integer (not a table atom) that one store wrote with `bytes`
// bytes: the store keeps the value's low-order bytes, little-endian.
struct BoundedFragment {
  BoundedInteger value;
  unsigned offset{}, bytes{};
  bool operator==(const BoundedFragment &other) const {
    return value == other.value && offset == other.offset && bytes == other.bytes;
  }
};
using SharedByte=std::optional<std::variant<std::uint8_t,PointerBits,DescriptorFragment,BoundedFragment>>;
struct SharedConstantRead {
  Scalar value;
  std::vector<SharedValueSite> sources;
};
class SharedConstants {
public:
  void Write(const SharedValueSite &, std::uint64_t, const std::vector<SharedByte> &);
  void Invalidate(std::uint64_t, std::uint64_t);
  void Clear() { bytes_.clear(); }
  // The value a load of `width` bytes reads (signed when `sign`): an integer, pointer or
  // descriptor fragment reassembled from its bytes, or a bounded integer when every byte is
  // its byte k at address + k from a store of exactly `width` bytes and its range fits the
  // loaded type (as a .local slot: LocalLoaded); otherwise UNKNOWN with no sources.
  [[nodiscard]] SharedConstantRead Read(std::uint64_t, unsigned, bool sign = false) const;
  [[nodiscard]] std::size_t size() const { return bytes_.size(); }
  // The instructions whose stores hold bytes of [address, address + width) now.
  [[nodiscard]] std::set<std::uint32_t> Writers(std::uint64_t address, std::uint64_t width) const;
private:
  struct Byte { SharedByte value; SharedValueSite source; };
  std::map<std::uint64_t,Byte> bytes_;
};
struct SharedWrite {
  SharedValueSite source;
  std::uint64_t address;
  std::vector<SharedByte> bytes;
};
struct SharedPhase {
  std::int64_t expected{}, pending{}, tx{}, generation{};
  void Update(std::int64_t arrivals, std::int64_t bytes);
};
class SharedExecution {
public:
  std::map<std::uint64_t, SharedPhase> barriers;
  std::map<std::uint64_t,TensorMapFields> tensor_fields;
  std::map<std::uint64_t,nlohmann::json> tensor_templates;
  // The instructions whose stores held a shared tensor map's bytes at its first tensormap.replace
  // (the replace forgets the bytes' values): the evidence of tensor_map_uninitialized_bytes.
  std::map<std::uint64_t,std::set<std::uint32_t>> tensor_writers;
  nlohmann::json tensor_maps=nlohmann::json::object();
  std::map<std::string, SharedPhase> collectives;
  std::map<std::tuple<std::string, SharedActor, DynamicKey>, std::int64_t> tickets;
  std::map<SharedActor, DynamicKey> cluster_tickets;
  std::map<SharedActor, std::vector<SharedWrite>> pending_copies;
  std::map<SharedActor, std::deque<std::vector<SharedWrite>>> copy_groups;
  std::uint64_t revision = 0;
  // Blocking watches (template scheduler, RunTemplateTask): every throw of SharedBlocked by this
  // runtime names the one object whose state decides it, a barrier phase (by address) or a
  // collective (by key); the object's version changes whenever its state can (Init, inval, Update,
  // a deferred completion, a collective arrival). A blocked operation whose object has the same
  // version blocks again on its retry. O(1) per state change and per watch check.
  struct BlockWatch {
    bool collective = false;
    std::uint64_t address = 0;
    std::string key;
  };
  std::optional<BlockWatch> blocked_on;
  void TouchBarrier(std::uint64_t address) { ++barrier_versions_[address]; }
  [[nodiscard]] std::uint64_t BarrierVersion(std::uint64_t address) const {
    const auto found = barrier_versions_.find(address);
    return found == barrier_versions_.end() ? 0 : found->second;
  }
  [[nodiscard]] std::uint64_t CollectiveVersion(const std::string &key) const {
    const auto found = collective_versions_.find(key);
    return found == collective_versions_.end() ? 0 : found->second;
  }
  SharedConstants constants;
  void Write(const SharedWrite &);
  void Invalidate(std::uint64_t, std::uint64_t);
  void Clear();
  Scalar Read(const SharedValueSite &, std::uint64_t, unsigned, bool sign = false);
  void Export(ExecutionProgram &) const;
  // Initialized bytes: every shared byte some write of this run
  // has written (stores, asynchronous copies' and TMA's destinations, untracked writers' targets),
  // as merged intervals; a write to an unknown address sets `unknown_write` (then nothing is known
  // to be unwritten).
  [[nodiscard]] std::vector<std::pair<std::uint64_t,std::uint64_t>> Unwritten(std::uint64_t address,
                                                                            std::uint64_t width) const;
  // A tensor map published (tensormap.cp_fenceproxy at PTX `line`) from the shared slot `slot` while
  // some of its 128 bytes were unwritten; CheckTensorMapInitialization reports the first one whose
  // bytes are unwritten as undefined behavior (called at the publish and at the end of the run).
  struct UninitializedPublish {
    std::uint64_t slot{};
    std::uint32_t line{};
    std::vector<std::uint32_t> writer_lines;
  };
  void NotePublish(UninitializedPublish publish) { publishes_.push_back(std::move(publish)); }
  void CheckTensorMapInitialization() const;
  void Init(std::uint64_t, std::int64_t);
  std::int64_t Update(std::uint64_t, std::int64_t, std::int64_t, SharedActor);
  void Wait(std::uint64_t, std::int64_t, SharedActor, bool parity);
  void Collective(std::string, std::int64_t, SharedActor, DynamicKey, bool blocking = true);
  void Defer(std::uint64_t, std::int64_t arrivals, std::int64_t tx,
             std::vector<SharedWrite> writes = {});
  void Progress();
private:
  std::unordered_map<std::uint64_t, std::uint64_t> barrier_versions_;
  std::unordered_map<std::string, std::uint64_t> collective_versions_;
  void BlockOnBarrier(std::uint64_t address) { blocked_on = BlockWatch{false, address, {}}; }
  struct Completion { std::uint64_t address; std::int64_t arrivals, tx; std::vector<SharedWrite> writes; };
  std::vector<Completion> completions_;
  std::map<std::uint64_t,std::uint64_t> written_;  // begin -> end, merged
  bool unknown_write_ = false;
  std::vector<UninitializedPublish> publishes_;
  void MarkWritten(std::uint64_t address, std::uint64_t width);
  std::map<Coordinates,std::set<SharedValueSite>> writes_;
  std::map<Coordinates,std::set<SharedValueDependency>> dependencies_;
  // Statistics only: the write sites that stored a bounded fragment, and the dependencies
  // whose read reassembled a bounded integer (a subset of dependencies_).
  std::map<Coordinates,std::set<SharedValueSite>> bounded_writes_;
  std::map<Coordinates,std::set<SharedValueDependency>> bounded_dependencies_;
};
std::vector<SharedByte> SharedBytes(const Scalar &, unsigned);
} // namespace sentryward::frontend::ptx
