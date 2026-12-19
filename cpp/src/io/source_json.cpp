#include "sentryward/algorithm/io/source_decode.h"

#include <algorithm>
#include <initializer_list>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>

namespace sentryward::algorithm {
namespace {
using Json = nlohmann::json;

[[noreturn]] void Fail(const std::string& message) {
  throw SourceIrError(message);
}

void Fields(const Json& value, std::initializer_list<const char*> names,
            std::initializer_list<const char*> optional = {}) {
  if (!value.is_object()) Fail("expected an object");
  std::set<std::string> expected;
  for (const auto* name : names) expected.insert(name);
  std::set<std::string> allowed;
  for (const auto* name : optional) allowed.insert(name);
  for (const auto& [key, unused] : value.items()) {
    (void)unused;
    if (!expected.erase(key) && !allowed.contains(key)) Fail("unexpected field: " + key);
  }
  if (!expected.empty()) Fail("missing field: " + *expected.begin());
}

const Json& Array(const Json& value) {
  if (!value.is_array()) Fail("expected an array");
  return value;
}

std::string String(const Json& value) {
  if (!value.is_string()) Fail("expected a string");
  return value.get<std::string>();
}

template <typename T>
T UInt(const Json& value) {
  if (!value.is_number_unsigned() &&
      !(value.is_number_integer() && value.get<std::int64_t>() >= 0)) {
    Fail("expected an unsigned integer");
  }
  const auto number = value.get<std::uint64_t>();
  if (number > std::numeric_limits<T>::max()) Fail("integer out of range");
  return static_cast<T>(number);
}

template <typename T>
T Id(const Json& value) { return T{UInt<std::uint32_t>(value)}; }

template <typename T>
std::optional<T> OptionalId(const Json& value) {
  return value.is_null() ? std::nullopt : std::optional<T>{Id<T>(value)};
}

using SharedTextPool = std::map<std::string, SharedString, std::less<>>;
SharedString SharedText(const Json& value, SharedTextPool& texts) {
  const auto text = String(value);
  auto [entry, inserted] = texts.try_emplace(text);
  if (inserted) entry->second = text;
  return entry->second;
}

SourceLocation Location(const Json& value, SharedTextPool& texts) {
  Fields(value, {"file", "line", "column"});
  return {SharedText(value.at("file"), texts), UInt<std::uint32_t>(value.at("line")),
          UInt<std::uint32_t>(value.at("column"))};
}

MilestoneRef Reference(const Json& value) {
  Fields(value, {"instruction", "milestone", "effect_index"});
  const auto name = String(value.at("milestone"));
  const auto milestone = name == "issue" ? Milestone::kIssue
      : name == "reads_complete" ? Milestone::kReadsComplete
      : name == "complete" ? Milestone::kComplete
      : name == "effect" ? Milestone::kEffect
      : throw std::invalid_argument("unknown milestone: " + name);
  const auto effect = UInt<std::uint32_t>(value.at("effect_index"));
  if (milestone != Milestone::kEffect && effect != 0) {
    Fail("effect_index requires an effect milestone");
  }
  return {Id<InstId>(value.at("instruction")), milestone, effect};
}

std::vector<MilestoneRef> References(const Json& value) {
  std::vector<MilestoneRef> result;
  for (const auto& item : Array(value)) result.push_back(Reference(item));
  return result;
}

MemoryEndpoint Endpoint(const Json& value) {
  const auto kind = String(value.at("kind"));
  if (kind == "memory") {
    Fields(value, {"kind", "address"});
    return Id<AddressId>(value.at("address"));
  }
  if (kind == "register") {
    Fields(value, {"kind", "actor", "name"});
    return RegisterAddress{Id<ActorId>(value.at("actor")), String(value.at("name"))};
  }
  Fail("unknown memory endpoint: " + kind);
}

MemoryEffect Access(const Json& value) {
  Fields(value, {"mode", "endpoint", "bytes"}, {"atomic_scope"});
  const auto mode = String(value.at("mode"));
  if (mode != "read" && mode != "write") Fail("unknown access mode: " + mode);
  std::optional<AtomicScope> atomic;
  if (value.contains("atomic_scope") && !value.at("atomic_scope").is_null()) {
    const auto scope = String(value.at("atomic_scope"));
    if (scope == "cta") atomic = AtomicScope::kCta;
    else if (scope == "gpu") atomic = AtomicScope::kGpu;
    else if (scope == "sys") atomic = AtomicScope::kSys;
    else Fail("unsupported atomic scope: " + scope);
  }
  return {mode == "read" ? AccessMode::kRead : AccessMode::kWrite,
          Endpoint(value.at("endpoint")), value.at("bytes").is_null() ? std::nullopt
              : std::optional{UInt<std::uint64_t>(value.at("bytes"))}, atomic};
}

std::optional<CompletionAction> Action(const Json& value) {
  if (value.is_null()) return std::nullopt;
  Fields(value, {"kind", "barrier", "arrivals", "bytes"});
  const auto kind = String(value.at("kind"));
  const auto barrier = Id<BarrierLifetimeId>(value.at("barrier"));
  const auto arrivals = UInt<std::uint32_t>(value.at("arrivals"));
  const auto bytes = UInt<std::uint64_t>(value.at("bytes"));
  if (kind == "arrive" && bytes == 0) return ArriveEffect{barrier, arrivals};
  if (kind == "complete_tx" && arrivals == 0) return CompleteTxEffect{barrier, bytes};
  Fail("invalid completion action");
}

SourceOp Operation(const Json& value) {
  const auto kind = String(value.at("kind"));
  if (kind == "load" || kind == "store") {
    Fields(value, {"kind", "address", "bytes"});
    const auto address = Id<AddressId>(value.at("address"));
    const auto bytes = UInt<std::uint32_t>(value.at("bytes"));
    if (kind == "load") return ImmediateLoad{address, bytes};
    return ImmediateStore{address, bytes};
  }
  if (kind == "async_op") {
    Fields(value, {"kind", "async_id", "effects", "completion_requires"});
    AsyncOp result{Id<AsyncOpId>(value.at("async_id")), {},
                   References(value.at("completion_requires"))};
    for (const auto& effect : Array(value.at("effects"))) {
      Fields(effect, {"accesses", "completion", "predecessors"});
      AsyncEffect item{{}, Action(effect.at("completion")), References(effect.at("predecessors"))};
      const auto& encoded_accesses = Array(effect.at("accesses"));
      std::vector<MemoryEffect> accesses;
      accesses.reserve(encoded_accesses.size());
      for (const auto& access : encoded_accesses) accesses.push_back(Access(access));
      item.accesses = std::move(accesses);
      result.effects.push_back(std::move(item));
    }
    return result;
  }
  if (kind == "await") {
    Fields(value, {"kind", "requirements"});
    return Await{References(value.at("requirements"))};
  }
  if (kind == "sync_threads") {
    Fields(value, {"kind", "sync_id"});
    return SyncThreads{Id<SyncId>(value.at("sync_id"))};
  }
  if (kind == "sync_warp") {
    Fields(value, {"kind", "sync_id", "lane_mask"}, {"memory_ordering"});
    return SyncWarp{Id<SyncId>(value.at("sync_id")), UInt<std::uint32_t>(value.at("lane_mask")),
                    value.value("memory_ordering", true)};
  }
  const auto barrier = Id<BarrierLifetimeId>(value.at("barrier"));
  if (kind == "mbarrier.init") {
    Fields(value, {"kind", "barrier", "expected_arrivals"});
    return MBarrierInit{barrier, UInt<std::uint32_t>(value.at("expected_arrivals"))};
  }
  if (kind == "named_barrier.arrive" || kind == "named_barrier.sync") {
    Fields(value, {"kind", "barrier", "expected_arrivals"});
    const auto count = UInt<std::uint32_t>(value.at("expected_arrivals"));
    if (kind == "named_barrier.arrive") return NamedBarrierArrive{barrier, count};
    return NamedBarrierSync{barrier, count};
  }
  if (kind == "mbarrier.arrive") {
    Fields(value, {"kind", "barrier", "arrivals", "result"});
    return MBarrierArrive{barrier, UInt<std::uint32_t>(value.at("arrivals")), OptionalId<StateId>(value.at("result"))};
  }
  if (kind == "mbarrier.add_arrivals") {
    Fields(value, {"kind", "barrier", "arrivals"});
    return MBarrierAddArrivals{barrier, UInt<std::uint32_t>(value.at("arrivals"))};
  }
  if (kind == "mbarrier.arrive_expect_tx") {
    Fields(value, {"kind", "barrier", "arrivals", "bytes", "result"});
    return MBarrierArriveExpectTx{barrier, UInt<std::uint32_t>(value.at("arrivals")),
        UInt<std::uint64_t>(value.at("bytes")), OptionalId<StateId>(value.at("result"))};
  }
  if (kind == "mbarrier.expect_tx" || kind == "mbarrier.complete_tx") {
    Fields(value, {"kind", "barrier", "bytes"});
    const auto bytes = UInt<std::uint64_t>(value.at("bytes"));
    if (kind == "mbarrier.expect_tx") return MBarrierExpectTx{barrier, bytes};
    return MBarrierCompleteTx{barrier, bytes};
  }
  if (kind == "mbarrier.wait_state") {
    Fields(value, {"kind", "barrier", "state"});
    return MBarrierWaitState{barrier, Id<StateId>(value.at("state"))};
  }
  if (kind == "mbarrier.wait_parity") {
    Fields(value, {"kind", "barrier", "parity"});
    return MBarrierWaitParity{barrier, UInt<std::uint8_t>(value.at("parity"))};
  }
  Fail("unknown source operation: " + kind);
}

enum class RecordKind {
  kNone, kActor, kInstruction, kEdge, kCollective, kDependency, kBinding,
  kRequiredOrder, kVerificationLimitation, kSourceViolation, kExitGate,
};

void DecodeRecord(SourceArtifact& result, RecordKind kind, const Json& item,
                  SharedTextPool& texts);

// Keep the small envelope and one record, not a second full program DOM.
class StrictJsonSax final : public nlohmann::json_sax<Json> {
 public:
  ParsedSourceArtifact result;

  bool null() override { Append(nullptr); return true; }
  bool boolean(bool value) override { Append(value); return true; }
  bool number_integer(number_integer_t value) override { Append(value); return true; }
  bool number_unsigned(number_unsigned_t value) override { Append(value); return true; }
  bool number_float(number_float_t value, const string_t&) override { Append(value); return true; }
  bool string(string_t& value) override { Append(std::move(value)); return true; }
  bool binary(binary_t& value) override { Append(Json::binary(std::move(value))); return true; }
  bool start_object(std::size_t) override {
    const auto role = DiscardNext() ? Role::kDiscard : stack_.empty() ? Role::kRoot
        : stack_.back().role == Role::kRoot && stack_.back().key == "program" ? Role::kProgram
        : stack_.back().role == Role::kRoot && stack_.back().key == "memory_model" ? Role::kMemory
        : stack_.back().role == Role::kRoot && stack_.back().key == "metadata" ? Role::kMetadata
        : Role::kOther;
    stack_.push_back({Append(Json::object(), true), {}, role, RecordKind::kNone, {}});
    return true;
  }
  bool start_array(std::size_t) override {
    const auto kind = ArrayKind();
    const auto role = DiscardNext() ? Role::kDiscard : Role::kOther;
    stack_.push_back({Append(Json::array(), true), {}, role, kind, {}});
    return true;
  }
  bool key(string_t& value) override {
    auto& frame = stack_.back();
    const bool duplicate = frame.role == Role::kDiscard || frame.role == Role::kMetadata
        ? !frame.keys.insert(value).second : frame.value->contains(value);
    if (duplicate) Fail("duplicate JSON field: " + value);
    frame.key = std::move(value);
    return true;
  }
  bool end_object() override { EndContainer(); return true; }
  bool end_array() override { EndContainer(); return true; }
  bool parse_error(std::size_t, const std::string&, const Json::exception& error) override {
    Fail(error.what());
  }

 private:
  enum class Role { kOther, kRoot, kProgram, kMemory, kMetadata, kDiscard };
  struct Frame {
    Json* value;
    std::string key;
    Role role = Role::kOther;
    RecordKind records = RecordKind::kNone;
    std::set<std::string> keys;
  };
  std::vector<Frame> stack_;
  Json record_;
  SharedTextPool texts_;

  bool DiscardNext() const {
    return !stack_.empty() && (stack_.back().role == Role::kDiscard
        || (stack_.back().role == Role::kMetadata && stack_.back().key != "semantic_assumptions"
            && stack_.back().key != "frontend_assumptions"
            && stack_.back().key != "mma_operand_ordering"));
  }

  RecordKind ArrayKind() const {
    if (stack_.empty()) return RecordKind::kNone;
    const auto& frame = stack_.back();
    if (frame.role == Role::kProgram) {
      if (frame.key == "actors") return RecordKind::kActor;
      if (frame.key == "instructions") return RecordKind::kInstruction;
      if (frame.key == "edges") return RecordKind::kEdge;
      if (frame.key == "collectives") return RecordKind::kCollective;
      if (frame.key == "dependencies") return RecordKind::kDependency;
      if (frame.key == "exit_gates") return RecordKind::kExitGate;
    }
    if (frame.role == Role::kMemory && frame.key == "bindings") return RecordKind::kBinding;
    if (frame.role == Role::kRoot) {
      if (frame.key == "required_orders") return RecordKind::kRequiredOrder;
      if (frame.key == "verification_limitations") return RecordKind::kVerificationLimitation;
      if (frame.key == "source_violations") return RecordKind::kSourceViolation;
    }
    return RecordKind::kNone;
  }

  void FinishRecord() {
    // Unsupported frontend envelopes retain their diagnostics-only API behavior.
    if (result.record_error.empty()) {
      if ((stack_.back().records == RecordKind::kInstruction || stack_.back().records == RecordKind::kEdge) &&
          record_.is_object() && record_.contains("cache_block")) result.cached_records = true;
      try { DecodeRecord(result.records, stack_.back().records, record_, texts_); }
      catch (const Json::exception& error) { result.record_error = error.what(); }
      catch (const std::invalid_argument& error) { result.record_error = error.what(); }
    }
    record_ = nullptr;
  }

  void EndContainer() {
    stack_.pop_back();
    if (!stack_.empty() && stack_.back().records != RecordKind::kNone) FinishRecord();
  }

  Json* Append(Json value, bool container = false) {
    if (stack_.empty()) { result.root = std::move(value); return &result.root; }
    if (DiscardNext()) return nullptr;
    auto& frame = stack_.back();
    if (frame.records != RecordKind::kNone) {
      record_ = std::move(value);
      if (!container) FinishRecord();
      return &record_;
    }
    if (frame.value->is_array()) {
      frame.value->push_back(std::move(value));
      return &frame.value->back();
    }
    auto& slot = (*frame.value)[frame.key];
    slot = std::move(value);
    return &slot;
  }
};

template <typename Input>
ParsedSourceArtifact Parse(Input&& input) {
  StrictJsonSax reader;
  if (!Json::sax_parse(std::forward<Input>(input), &reader)) Fail("invalid JSON");
  return std::move(reader.result);
}

void DecodeRecord(SourceArtifact& result, RecordKind kind, const Json& item,
                  SharedTextPool& texts) {
  if ((kind == RecordKind::kInstruction || kind == RecordKind::kEdge) && item.contains("cache_block")) {
    Fields(item, {"cache_block", "width", "members", "cohort", "columns"});
    if (item.at("cache_block") != true) Fail("invalid cache block marker");
    std::optional<std::pair<std::uint64_t,std::uintptr_t>> cohort;
    if (!item.at("cohort").is_null()) {
      const auto& values = Array(item.at("cohort"));
      if (values.size() != 2) Fail("invalid cache cohort");
      cohort = {UInt<std::uint64_t>(values[0]), UInt<std::uintptr_t>(values[1])};
    }
    const auto restore = [&](auto& records, auto get, auto decodeDelta) {
      using Records = std::decay_t<decltype(records)>;
      std::vector<typename Records::CachedColumn> columns;
      for (const auto& run : Array(item.at("columns"))) {
        Fields(run, {"column", "begin", "count", "delta", "value"});
        if (run.at("value").contains("cache_block")) Fail("nested cache block");
        SourceArtifact one;
        DecodeRecord(one, kind, run.at("value"), texts);
        columns.push_back({UInt<std::size_t>(run.at("column")), UInt<std::size_t>(run.at("begin")),
            UInt<std::size_t>(run.at("count")), get(one), decodeDelta(run.at("delta"))});
      }
      records.appendCachedBlock(UInt<std::size_t>(item.at("width")),
          UInt<std::size_t>(item.at("members")), columns, cohort);
    };
    if (kind == RecordKind::kInstruction)
      restore(result.program.instructions, [](const auto& s) { return s.program.instructions.at(0); },
          [](const Json& d) {
            Fields(d, {"fields", "operands"});
            SourceRecordCodec::Delta delta;
            delta.fields = d.at("fields").get<std::array<std::int64_t,4>>();
            delta.operands = d.at("operands").get<std::vector<std::int64_t>>();
            return delta;
          });
    else restore(result.program.edges, [](const auto& s) { return s.program.edges.at(0); },
        [](const Json& d) { return d.get<SourceEdgeCodec::Delta>(); });
    return;
  }
  switch (kind) {
  case RecordKind::kActor:
    Fields(item, {"id", "cta", "warp", "lane"});
    result.program.actors.push_back({Id<ActorId>(item.at("id")), Id<CtaId>(item.at("cta")),
        Id<WarpId>(item.at("warp")), UInt<std::uint32_t>(item.at("lane"))});
    return;
  case RecordKind::kInstruction: {
    Fields(item, {"id", "actor", "location", "op"}, {"ptx_origin"});
    std::optional<PtxOrigin> origin;
    if (item.contains("ptx_origin") && !item.at("ptx_origin").is_null()) {
      const auto& value = item.at("ptx_origin");
      Fields(value, {"file", "instruction_index", "occurrence", "opcode"});
      origin = PtxOrigin{SharedText(value.at("file"), texts),
          UInt<std::uint32_t>(value.at("instruction_index")),
          UInt<std::uint32_t>(value.at("occurrence")), SharedText(value.at("opcode"), texts)};
      if (origin->file.empty() || origin->opcode.empty()) {
        Fail("PTX origin file and opcode must be nonempty");
      }
    }
    result.program.instructions.push_back({Id<InstId>(item.at("id")), Id<ActorId>(item.at("actor")),
        Location(item.at("location"), texts), Operation(item.at("op")), std::move(origin)});
    return;
  }
  case RecordKind::kEdge: {
    Fields(item, {"from_instruction", "to_instruction", "kind"});
    const auto kind = String(item.at("kind"));
    if (kind != "program_order" && kind != "complete_before_issue") Fail("unknown source edge kind");
    result.program.edges.push_back({Id<InstId>(item.at("from_instruction")), Id<InstId>(item.at("to_instruction")),
        kind == "program_order" ? SourceEdgeKind::kProgramOrder : SourceEdgeKind::kCompleteBeforeIssue});
    return;
  }
  case RecordKind::kCollective: {
    Fields(item, {"sync_id", "expected_participants", "lane_mask"});
    CollectiveSpec spec{Id<SyncId>(item.at("sync_id")), {}, std::nullopt};
    for (const auto& actor : Array(item.at("expected_participants"))) spec.expected_participants.push_back(Id<ActorId>(actor));
    if (!item.at("lane_mask").is_null()) spec.lane_mask = UInt<std::uint32_t>(item.at("lane_mask"));
    result.program.collectives.push_back(std::move(spec));
    return;
  }
  case RecordKind::kDependency:
    Fields(item, {"from_ref", "to_ref"});
    result.program.dependencies.push_back({Reference(item.at("from_ref")), Reference(item.at("to_ref"))});
    return;
  case RecordKind::kExitGate:
    Fields(item, {"barrier", "phase", "exit_instruction"});
    result.program.exit_gates.push_back({Id<BarrierLifetimeId>(item.at("barrier")),
        UInt<std::uint32_t>(item.at("phase")), Id<InstId>(item.at("exit_instruction"))});
    return;
  case RecordKind::kBinding:
    Fields(item, {"address", "address_space", "allocation", "offset"}, {"alias_scope", "expression"});
    result.addresses.push_back({Id<AddressId>(item.at("address")), String(item.at("address_space")),
        String(item.at("allocation")), UInt<std::uint64_t>(item.at("offset")),
        item.contains("alias_scope") ? String(item.at("alias_scope")) : "",
        item.contains("expression") && !item.at("expression").is_null()
            ? item.at("expression").dump() : ""});
    return;
  case RecordKind::kRequiredOrder: {
    Fields(item, {"kind", "from_ref", "to_ref", "message"}, {"from_effects", "target_domain"});
    result.required_orders.push_back({SharedText(item.at("kind"), texts), Reference(item.at("from_ref")),
        Reference(item.at("to_ref")), SharedText(item.at("message"), texts)});
    if (item.contains("from_effects") && !item.at("from_effects").is_null()) {
      auto& order = result.required_orders.back();
      if (order.from.milestone != Milestone::kComplete)
        Fail("grouped effect order requires the complete milestone");
      std::vector<std::uint32_t> effects;
      std::set<std::uint32_t> seen;
      for (const auto& value : Array(item.at("from_effects"))) {
        const auto index = UInt<std::uint32_t>(value);
        if (!seen.insert(index).second) Fail("duplicate required effect index");
        effects.push_back(index);
      }
      order.from_effects = std::move(effects);
    }
    if(item.contains("target_domain") && !item.at("target_domain").is_null()) {
      std::vector<MilestoneRef> targets;
      std::set<std::tuple<InstId,Milestone,std::uint32_t>> seen;
      for(const auto& value:Array(item.at("target_domain"))) {
        auto ref=Reference(value);
        if(!seen.emplace(ref.instruction,ref.milestone,ref.effect_index).second)
          Fail("duplicate required target endpoint");
        targets.push_back(ref);
      }
      if(targets.empty() || targets.front()!=result.required_orders.back().to)
        Fail("required target domain must start with to_ref");
      result.required_orders.back().target_domain=std::move(targets);
    }
    return;
  }
  case RecordKind::kVerificationLimitation: {
      Fields(item, {"code", "message"});
      VerificationLimitation limitation{String(item.at("code")), String(item.at("message"))};
      if (limitation.code.empty() || limitation.message.empty()) Fail("empty verification limitation");
      result.verification_limitations.push_back(std::move(limitation));
      return;
  }
  case RecordKind::kSourceViolation: {
    Fields(item, {"code", "message"});
    SourceViolation violation{String(item.at("code")), String(item.at("message"))};
    if (violation.code.empty() || violation.message.empty()) Fail("empty source violation");
    result.source_violations.push_back(std::move(violation));
    return;
  }
  case RecordKind::kNone: Fail("invalid streamed record kind");
  }
}

}  // namespace

void ValidateRequiredEffectGroups(const SourceArtifact& source, bool check_memory) {
  std::unordered_map<std::uint32_t, std::optional<AsyncOp>> operations;
  for (const auto& order : source.required_orders)
    if (order.from_effects) operations.emplace(order.from.instruction.value(), std::nullopt);
  if (operations.empty()) return;
  for (std::size_t i = 0; i < source.program.instructions.size(); ++i) {
    const auto found = operations.find(source.program.instructions.id(i).value());
    if (found == operations.end()) continue;
    const auto instruction = source.program.instructions[i];
    if (const auto* op = std::get_if<AsyncOp>(&instruction.op)) found->second = *op;
  }
  std::unordered_map<std::uint32_t, std::string_view> spaces;
  std::unordered_set<std::uint32_t> checked_empty;
  for (const auto& order : source.required_orders) {
    if (!order.from_effects) continue;
    const auto& operation = operations.at(order.from.instruction.value());
    if (!operation) Fail("grouped effect order requires an async_op instruction");
    for (const auto index : *order.from_effects)
      if (index >= operation->effects.size()) Fail("required effect index out of range");
    if (!check_memory || !order.from_effects->empty() ||
        !checked_empty.insert(order.from.instruction.value()).second) continue;
    if (spaces.empty())
      for (const auto& binding : source.addresses)
        spaces.emplace(binding.address.value(), binding.address_space);
    for (const auto& effect : operation->effects) {
      for (const auto& access : effect.accesses) {
        const auto* address = std::get_if<AddressId>(&access.endpoint);
        if (!address || access.bytes == 0) continue;
        const auto binding = spaces.find(address->value());
        if (binding == spaces.end()) Fail("empty effect group has an unknown memory binding");
        if (binding->second == "tensor") Fail("empty effect group omits a nonzero TMEM footprint");
      }
    }
  }
}

namespace {
SourceArtifact Decode(ParsedSourceArtifact parsed) {
  const auto& root = parsed.root;
  Fields(root, {"schema", "status", "program", "memory_model", "diagnostics", "metadata", "required_orders"},
         {"verification_limitations", "source_violations"});
  if (String(root.at("schema")) != "spverify.source-program/v1" &&
      String(root.at("schema")) != "spverify.source-cache/v1") Fail("unsupported schema");
  if (parsed.cached_records && String(root.at("schema")) != "spverify.source-cache/v1")
    Fail("compressed blocks require the internal source-cache schema");
  if (String(root.at("status")) != "ready" || !Array(root.at("diagnostics")).empty()) {
    Fail("frontend did not produce a complete supported program");
  }
  if (!root.at("metadata").is_object()) Fail("metadata must be an object");
  const auto& metadata = root.at("metadata");
  parsed.records.frontend_assumptions_json = metadata.value("frontend_assumptions", Json::object()).dump();
  parsed.records.mma_operand_ordering_json = metadata.value("mma_operand_ordering", Json::object()).dump();
  if (metadata.contains("semantic_assumptions")) {
    const auto& flags = metadata.at("semantic_assumptions");
    if (!flags.is_object()) Fail("semantic_assumptions must be an object");
    PtxAssumptions overrides;
    for (const auto& [name, value] : flags.items()) {
      if (!value.is_boolean()) Fail("semantic assumption flags must be Boolean");
      overrides.emplace(name, value.get<bool>());
    }
    OverridePtxAssumptions(parsed.records.semantic_assumptions, overrides);
  }
  const auto& program = root.at("program");
  Fields(program, {"actors", "instructions", "edges", "collectives", "dependencies"}, {"exit_gates"});
  if (program.contains("exit_gates")) (void)Array(program.at("exit_gates"));
  for (const auto* name : {"actors", "instructions", "edges", "collectives", "dependencies"}) {
    (void)Array(program.at(name));
  }
  const auto& memory = root.at("memory_model");
  Fields(memory, {"kind", "bindings"}, {"address_invariants", "solver"});
  const auto kind = String(memory.at("kind"));
  if (kind != "constant" && kind != "symbolic") Fail("unsupported memory model");
  (void)Array(memory.at("bindings"));
  if (memory.contains("address_invariants")) {
    if (kind != "symbolic") Fail("address invariants require the symbolic memory model");
    parsed.records.address_invariants_json = Json(Array(memory.at("address_invariants"))).dump();
  }
  if (memory.contains("solver")) {
    const auto& solver = memory.at("solver");
    Fields(solver, {"rlimit"});
    parsed.records.address_solver.rlimit = UInt<unsigned>(solver.at("rlimit"));
    if (parsed.records.address_solver.rlimit == 0) Fail("solver rlimit must be positive");
  }
  (void)Array(root.at("required_orders"));
  if (root.contains("verification_limitations")) (void)Array(root.at("verification_limitations"));
  if (root.contains("source_violations")) (void)Array(root.at("source_violations"));
  if (!parsed.record_error.empty()) Fail(parsed.record_error);
  ValidateRequiredEffectGroups(parsed.records);
  return std::move(parsed.records);
}

}  // namespace

SourceArtifact ReadSourceArtifact(std::string_view text) {
  try { return Decode(Parse(text)); }
  catch (const Json::exception& error) { throw std::invalid_argument(error.what()); }
}

SourceArtifact ReadSourceArtifact(std::istream& input) {
  try { return Decode(Parse(input)); }
  catch (const Json::exception& error) { throw std::invalid_argument(error.what()); }
}

ParsedSourceArtifact ParseSourceArtifact(std::string_view text) { return Parse(text); }
ParsedSourceArtifact ParseSourceArtifact(std::istream& input) { return Parse(input); }
SourceArtifact DecodeSourceArtifact(ParsedSourceArtifact parsed) { return Decode(std::move(parsed)); }
}  // namespace sentryward::algorithm
