#include "sentryward/scalar_fold/graph.h"
#include "sentryward/support/hash.h"
#include "sentryward/support/analysis_scope.h"

#include <algorithm>
#include <array>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sentryward::scalar_fold {
namespace {
constexpr Id kNoNode = std::numeric_limits<Id>::max();
// Mix every hash bit into the probe start of a power-of-two table.
std::size_t homeSlot(std::size_t hash, std::size_t mask) {
  const auto x = static_cast<std::uint64_t>(hash) * 0x9e3779b97f4a7c15ULL;
  return static_cast<std::size_t>(x ^ (x >> 32)) & mask;
}
void hashString(std::size_t& h, const std::string& value) {
  // Most use strings are empty: their (unchanged) hash without a call per string.
  static const std::size_t empty = std::hash<std::string>{}(std::string());
  HashCombine(h, value.empty() ? empty : std::hash<std::string>{}(value));
}
// A node's hash has two parts. fieldHash covers everything a collection never changes: the
// node's kind, strings and index level, and the use strings (conversion, converted type, pointer
// provenance) of its operand edges, in operand order. hashEdges continues it with what a
// collection renumbers: the operand IDs, and the fold. Graph keeps fieldHash per node
// (field_hashes_), so a collection rehashes no string of a retained node. The hash only places a
// node in the index; a lookup still compares whole nodes (findNode), so every node, its ID and
// the creation order are those of any other consistent hash.
std::size_t fieldHash(const Node& n) {
  std::size_t h = static_cast<std::size_t>(n.kind);
  hashString(h, n.type);
  hashString(h, n.name);
  hashString(h, n.attributes);
  HashCombine(h, n.index_level);
  HashCombine(h, n.operands.size());
  for (const auto& ref : n.operands) {
    hashString(h, ref.conversion);
    hashString(h, ref.converted_type);
    hashString(h, ref.pointer_provenance);
  }
  return h;
}
std::size_t hashEdges(std::size_t h, const Node& n) {
  for (const auto& ref : n.operands) HashCombine(h, ref.node);
  HashCombine(h, n.fold.has_value());
  if (n.fold) {
    HashCombine(h, static_cast<std::size_t>(n.fold->reducer));
    HashCombine(h, n.fold->binder_level);
    HashCombine(h, std::hash<std::uint64_t>{}(n.fold->count));
  }
  return h;
}
// validateRoots visits a node once per lexical binder depth.
struct Visit {
  Id id;
  std::uint32_t depth;
  bool operator==(const Visit&) const = default;
};
struct VisitHash {
  std::size_t operator()(const Visit& v) const {
    std::size_t h = v.id;
    HashCombine(h, v.depth);
    return h;
  }
};
// Insert-only open addressing over visits: the membership answers of an
// unordered_set, without a heap node per visit. Power-of-two capacity at
// load <= 1/2, linear probing; an id of kNoNode marks an empty slot. Its size
// is bounded by the visits of one call, never by the graph.
class VisitSet {
 public:
  bool insert(const Visit& v) {
    if (2 * (size_ + 1) > slots_.size()) grow();
    const auto mask = slots_.size() - 1;
    for (auto i = homeSlot(VisitHash{}(v), mask);; i = (i + 1) & mask) {
      if (slots_[i].id == kNoNode) {
        slots_[i] = v;
        ++size_;
        return true;
      }
      if (slots_[i] == v) return false;
    }
  }

 private:
  void grow() {
    std::vector<Visit> old(slots_.empty() ? std::size_t{64} : 2 * slots_.size(), Visit{kNoNode, 0});
    old.swap(slots_);
    size_ = 0;
    for (const auto& v : old)
      if (v.id != kNoNode) insert(v);
  }
  std::vector<Visit> slots_;
  std::size_t size_ = 0;
};
std::vector<Id> reachable(const Graph& graph, std::span<const Ref> roots,std::uint32_t outer_binders,
                          std::span<const std::uint32_t> root_binders) {
  graph.validateRoots(roots,outer_binders,root_binders);
  std::unordered_set<Id> seen;
  std::vector<Id> pending;
  for (const auto& root : roots) pending.push_back(root.node);
  while (!pending.empty()) {
    const auto id = pending.back();
    pending.pop_back();
    if (!seen.insert(id).second) continue;
    for (const auto& child : graph.node(id).operands) pending.push_back(child.node);
  }
  std::vector<Id> result(seen.begin(), seen.end());
  std::sort(result.begin(), result.end());
  return result;
}
}  // namespace

std::size_t RefHash::operator()(const Ref& r) const {
  std::size_t h = std::hash<Id>{}(r.node);
  HashCombine(h, std::hash<std::uint64_t>{}(r.owner));
  hashString(h, r.conversion);
  hashString(h, r.converted_type);
  hashString(h, r.pointer_provenance);
  return h;
}

Graph::Graph() : owner_(AnalysisScope::Current().Next(AnalysisScope::Ids::kScalarFoldGraph)) {}
void Graph::validateRef(const Ref& ref) const {
  if (ref.owner != owner_)
    throw std::invalid_argument("scalar-fold reference belongs to another graph");
  if (ref.node >= nodes_.size())
    throw std::out_of_range("scalar-fold reference node does not exist");
  if (ref.conversion.empty() != ref.converted_type.empty())
    throw std::invalid_argument("scalar-fold reference has incomplete conversion");
}
Ref Graph::ref(Id id) const {
  node(id);
  return Ref{id, {}, {}, owner_, {}};
}
const Node& Graph::node(Id id) const {
  if (id >= nodes_.size())
    throw std::out_of_range("scalar-fold node does not exist");
  return nodes_[id];
}
const Node& Graph::node(const Ref& ref) const {
  validateRef(ref);
  return nodes_[ref.node];
}
const std::string& Graph::type(const Ref& ref) const {
  validateRef(ref);
  return ref.converted_type.empty() ? nodes_[ref.node].type : ref.converted_type;
}
std::size_t Graph::collect(std::span<Ref> roots,std::span<std::optional<Id>> weak_nodes,
    const RemapObserver& observer) {
  for(const auto& id:weak_nodes)if(id)node(*id);
  std::vector<bool> live(nodes_.size(),false);
  std::size_t live_count=0;
  for(const auto& root:roots){validateRef(root);live[root.node]=true;}
  // IDs are topological (intern appends a node after its operands; collection keeps the
  // order), so one descending sweep marks every descendant of a root: it reads the live
  // nodes in storage order instead of chasing them depth first. O(nodes + live edges).
  for(Id id=nodes_.size();id-->0;)if(live[id]) {
    ++live_count;
    for(const auto& child:nodes_[id].operands)live[child.node]=true;
  }
  Graph retained;
  if(live_count==nodes_.size()) {
    if(observer) {
      std::vector<Id> identity(nodes_.size());
      for(Id i=0;i<identity.size();++i)identity[i]=i;
      observer(identity,retained.owner_);
    }
    owner_=retained.owner_;
    for(auto& node:nodes_)for(auto& child:node.operands)child.owner=owner_;
    for(auto& root:roots)root.owner=owner_;
    return 0;
  }
  // Allocate first and move nodes only after the observer: any throw still
  // leaves this graph intact. Retained IDs keep live order. The nodes compact in
  // place (a live node moves to its rank, never above itself) and the index
  // storage is reused when it has the capacity a fresh index of the retained
  // nodes would get, so no second node array or index is allocated.
  std::vector<Id> map(nodes_.size(),kNoNode);
  Id last_marked=kNoNode;
  for(Id id=0,next=0;id<map.size();++id)if(live[id]) {
    map[id]=next++;
    if(id<instructions_.size() && instructions_[id])last_marked=map[id];
  }
  // The capacity reserveIndex(live_count) gives an empty graph.
  std::size_t capacity=0;
  if(live_count){capacity=16;while(capacity<2*live_count)capacity*=2;}
  const bool reuse_index=capacity && index_.size()==capacity;
  if(!reuse_index)retained.reserveIndex(live_count);
  if(last_marked!=kNoNode)retained.instructions_.resize(last_marked+1);
  const auto removed=nodes_.size()-live_count;
  for(auto& root:roots){root.node=map[root.node];root.owner=retained.owner_;}
  for(auto& id:weak_nodes)if(id) {
    if(live[*id])*id=map[*id];
    else id.reset();
  }
  if(observer)observer(map,retained.owner_);
  if(reuse_index) {
    retained.index_=std::move(index_);
    std::fill(retained.index_.begin(),retained.index_.end(),IndexSlot{0,kNoNode});
  }
  for(Id id=0;id<instructions_.size();++id)if(live[id] && instructions_[id])
    retained.instructions_[map[id]]=instructions_[id];
  // Injective ID remapping preserves structural uniqueness. Moves within the
  // node storage and inserts into the reserved index cannot throw. Random home
  // slots dominate the index rebuild: a node is indexed `ahead` moves after its
  // hash is known and its slot prefetched. Inserts keep new-ID order, so the
  // index is the one direct insertion builds; the pipeline holds only `ahead` hashes.
  constexpr std::size_t ahead=8;
  std::array<std::size_t,ahead> hashes{};
  const auto mask=retained.index_.size()-1;
  std::size_t moved=0;
  for(Id id=0;id<map.size();++id)if(live[id]) {
    auto& node=nodes_[moved];
    if(moved!=id){node=std::move(nodes_[id]);field_hashes_[moved]=field_hashes_[id];}
    for(auto& child:node.operands){child.node=map[child.node];child.owner=retained.owner_;}
    // The node's strings are unchanged: only its operand IDs are rehashed (fieldHash above).
    const auto hash=hashEdges(field_hashes_[moved],node);
    __builtin_prefetch(&retained.index_[homeSlot(hash,mask)]);
    if(moved>=ahead)retained.indexNode({hashes[moved%ahead],moved-ahead});
    hashes[moved%ahead]=hash;++moved;
  }
  for(auto next=moved>ahead?moved-ahead:0;next<moved;++next)retained.indexNode({hashes[next%ahead],next});
  nodes_.resize(moved);
  field_hashes_.resize(moved);
  retained.nodes_=std::move(nodes_);
  retained.field_hashes_=std::move(field_hashes_);
  *this=std::move(retained);
  return removed;
}
Id Graph::findNode(std::size_t hash, const Node& n) const {
  if (index_.empty()) return kNoNode;
  const auto mask = index_.size() - 1;
  for (auto i = homeSlot(hash, mask);; i = (i + 1) & mask) {
    const auto& slot = index_[i];
    if (slot.id == kNoNode) return kNoNode;
    if (slot.hash == hash && nodes_[slot.id] == n) return slot.id;
  }
}
void Graph::reserveIndex(std::size_t nodes) {
  // O(1) unless the table grows; growth rehashes the stored hashes only.
  if (2 * nodes <= index_.size()) return;
  auto capacity = index_.empty() ? std::size_t{16} : 2 * index_.size();
  while (capacity < 2 * nodes) capacity *= 2;
  std::vector<IndexSlot> grown(capacity, IndexSlot{0, kNoNode});
  grown.swap(index_);
  for (const auto& slot : grown)
    if (slot.id != kNoNode) indexNode(slot);
}
void Graph::indexNode(IndexSlot slot) noexcept {
  const auto mask = index_.size() - 1;
  auto i = homeSlot(slot.hash, mask);
  while (index_[i].id != kNoNode) i = (i + 1) & mask;
  index_[i] = slot;
}

Ref Graph::intern(Node n) {
  for (const auto& child : n.operands) validateRef(child);
  // Nodes are unique, so any exact match is the one existing ID.
  const auto fields = fieldHash(n);
  const auto hash = hashEdges(fields, n);
  if (const auto found = findNode(hash, n); found != kNoNode) return ref(found);
  reserveIndex(nodes_.size() + 1);
  // Grown geometrically before the node is appended, so the push below cannot throw and the two
  // arrays keep one entry per node.
  if (field_hashes_.size() == field_hashes_.capacity())
    field_hashes_.reserve(std::max<std::size_t>(64, 2 * field_hashes_.capacity()));
  const Id id = nodes_.size();
  nodes_.push_back(std::move(n));
  field_hashes_.push_back(fields);
  indexNode({hash, id});
  return ref(id);
}
Ref Graph::constant(std::string type, std::string literal) {
  Node n;
  n.kind = Kind::Constant;
  n.type = std::move(type);
  n.name = std::move(literal);
  return intern(std::move(n));
}
Ref Graph::inputParameter(std::string type, std::string symbol) {
  if (symbol.empty()) throw std::invalid_argument("empty scalar parameter symbol");
  Node n;
  n.kind = Kind::InputParameter;
  n.type = std::move(type);
  n.name = std::move(symbol);
  return intern(std::move(n));
}
Ref Graph::inputValue(std::string allocation, Ref offset, std::string type) {
  if (allocation.empty()) throw std::invalid_argument("empty initial allocation");
  Node n;
  n.kind = Kind::InputValue;
  n.type = std::move(type);
  n.name = std::move(allocation);
  n.operands.push_back(std::move(offset));
  return intern(std::move(n));
}
Ref Graph::index(std::uint32_t level) {
  Node n;
  n.kind = Kind::Index;
  n.type = "u64";
  n.index_level = level;
  return intern(std::move(n));
}
Ref Graph::operation(std::string name, std::string type,
                     std::vector<Ref> operands, std::string attributes) {
  if (name.empty()) throw std::invalid_argument("empty scalar operation name");
  Node n;
  n.kind = Kind::Operation;
  n.type = std::move(type);
  n.name = std::move(name);
  n.operands = std::move(operands);
  n.attributes = std::move(attributes);
  return intern(std::move(n));
}
void Graph::markInstruction(const Ref& ref, std::uint8_t modes) {
  validateRef(ref);
  if (!modes || nodes_[ref.node].kind != Kind::Operation) return;
  if (instructions_.size() <= ref.node) instructions_.resize(ref.node + 1);
  if (ref.node < mark_watch_ && (instructions_[ref.node] | modes) != instructions_[ref.node]) ++mark_changes_;
  instructions_[ref.node] |= modes;
}
Ref Graph::fold(Reducer reducer, Ref initial, Ref body,
                std::uint32_t binder_level, std::uint64_t count,
                std::string type_name) {
  reducerName(reducer);
  validateRef(initial);
  validateRef(body);
  if ((!type(initial).empty() && !type_name.empty() && type(initial) != type_name) ||
      (!type(body).empty() && !type_name.empty() && type(body) != type_name))
    throw std::invalid_argument("scalar-fold operand and result types differ");
  if (count == 0) return initial;
  Node n;
  n.kind = Kind::Fold;
  n.type = std::move(type_name);
  n.operands = {std::move(initial), std::move(body)};
  n.fold = FoldInfo{reducer, binder_level, count};
  return intern(std::move(n));
}
Ref Graph::convert(Ref value, std::string target_type, std::string step) {
  const auto source_type = type(value);
  if (target_type.empty() || step.empty())
    throw std::invalid_argument("scalar conversion requires type and operation");
  const auto bitWidth = [](const std::string& type) -> unsigned {
    if (type == "bf16") return 16;
    if (type.size() < 2 || std::string("fbsu").find(type[0]) == std::string::npos) return 0;
    unsigned width = 0;
    for (std::size_t i = 1; i < type.size(); ++i) {
      if (type[i] < '0' || type[i] > '9' || width > 1024) return 0;
      width = width * 10 + unsigned(type[i] - '0');
    }
    return width;
  };
  if (step == "Bitcast" && bitWidth(source_type) &&
      bitWidth(source_type) == bitWidth(target_type)) {
    if (source_type == target_type) return value;
    // An initial raw-bit read followed by a floating bitcast is a typed read
    // of those same bytes, not a numeric conversion or an address rewrite.
    // Computed integers, pointers, and floating-to-bits uses keep their edges.
    const auto& producer=node(value);
    const bool floating_read=(producer.type=="b16" && (target_type=="f16" || target_type=="bf16")) ||
      (producer.type=="b32" && target_type=="f32") || (producer.type=="b64" && target_type=="f64");
    if(producer.kind==Kind::InputValue && value.conversion.empty() &&
        value.pointer_provenance.empty() && floating_read)
      return inputValue(producer.name,producer.operands.at(0),std::move(target_type));
    const auto inverse = "Bitcast(" + target_type + " -> " + source_type + ")";
    if (value.conversion == inverse && node(value).type == target_type) {
      value.conversion.clear();
      value.converted_type.clear();
      return value;
    }
    const auto suffix = "; " + inverse;
    if (value.conversion.ends_with(suffix)) {
      value.conversion.resize(value.conversion.size() - suffix.size());
      value.converted_type = std::move(target_type);
      return value;
    }
  }
  if (!value.conversion.empty()) value.conversion += "; ";
  value.conversion += step + "(" + source_type + " -> " + target_type + ")";
  value.converted_type = std::move(target_type);
  return value;
}

Ref Graph::withPointer(Ref value, std::string provenance) {
  validateRef(value);
  value.pointer_provenance = std::move(provenance);
  return value;
}

// The validation walk, depth first from the roots. It names the first violation it meets.
void Graph::validateRootsByWalk(std::span<const Ref> roots, std::uint32_t outer_binders,
                                std::span<const std::uint32_t> root_binders) const {
  if(!root_binders.empty() && root_binders.size()!=roots.size())
    throw std::invalid_argument("root binder count mismatch");
  std::vector<Visit> pending;
  VisitSet seen;
  for (std::size_t i=0;i<roots.size();++i) {
    const auto& root=roots[i];
    validateRef(root);
    pending.push_back({root.node, root_binders.empty()?outer_binders:root_binders[i]});
  }
  while (!pending.empty()) {
    const auto v = pending.back();
    pending.pop_back();
    if (!seen.insert(v)) continue;
    const auto& n = node(v.id);
    if (n.kind == Kind::Index && n.index_level >= v.depth)
      throw std::invalid_argument("free scalar-fold index k" +
                                  std::to_string(n.index_level));
    if (n.kind == Kind::Fold) {
      if (n.fold->binder_level != v.depth)
        throw std::invalid_argument("scalar-fold binder has wrong lexical level");
      if (v.depth == std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("scalar-fold nesting overflow");
      pending.push_back({n.operands[0].node, v.depth});
      pending.push_back({n.operands[1].node, v.depth + 1});
    } else {
      for (const auto& child : n.operands)
        pending.push_back({child.node, v.depth});
    }
  }
}
void Graph::validateRoots(std::span<const Ref> roots, std::uint32_t outer_binders,
                          std::span<const std::uint32_t> root_binders) const {
  if(!root_binders.empty() && root_binders.size()!=roots.size())
    throw std::invalid_argument("root binder count mismatch");
  // The same checks on the same (node, depth) visits as the walk, made by one descending
  // sweep: IDs are topological, so every visit of a node is known before the sweep reaches
  // it. A node usually has one depth (`depth`); further depths are kept in `more`. On any
  // violation the walk runs instead, so the error is the one the walk names. O(nodes +
  // visited edges), reading nodes in storage order.
  constexpr std::uint32_t none=std::numeric_limits<std::uint32_t>::max();
  std::vector<std::uint32_t> depth(nodes_.size(),none);
  std::unordered_map<Id,std::vector<std::uint32_t>> more;
  Id high=0;bool any=false;
  const auto visit=[&](Id id,std::uint32_t d) {
    if(depth[id]==none){depth[id]=d;}
    else if(depth[id]!=d) {
      auto& extra=more[id];
      if(std::find(extra.begin(),extra.end(),d)==extra.end())extra.push_back(d);
    }
    if(!any || id>high){high=id;any=true;}
  };
  for (std::size_t i=0;i<roots.size();++i) {
    validateRef(roots[i]);
    const auto d=root_binders.empty()?outer_binders:root_binders[i];
    if(d==none)return validateRootsByWalk(roots,outer_binders,root_binders);
    visit(roots[i].node,d);
  }
  if(!any)return;
  bool violated=false;
  const auto check=[&](const Node& n,Id,std::uint32_t d) {
    if (n.kind == Kind::Index && n.index_level >= d){violated=true;return;}
    if (n.kind == Kind::Fold) {
      if (n.fold->binder_level != d || d == none-1){violated=true;return;}
      visit(n.operands[0].node, d);
      visit(n.operands[1].node, d + 1);
    } else {
      for (const auto& child : n.operands) visit(child.node, d);
    }
  };
  for(Id id=high+1;id-->0 && !violated;) {
    if(depth[id]==none)continue;
    const auto& n=nodes_[id];
    check(n,id,depth[id]);
    if(!more.empty())if(const auto found=more.find(id);found!=more.end()) {
      // A reference: visits below insert other keys, which may rehash (element addresses stay).
      const auto& extra=found->second;
      for(std::size_t k=0;k<extra.size() && !violated;++k)check(n,id,extra[k]);
    }
  }
  if(violated)validateRootsByWalk(roots,outer_binders,root_binders);
}

std::string kindName(Kind kind) {
  switch (kind) {
    case Kind::Constant: return "Constant";
    case Kind::InputParameter: return "InputParameter";
    case Kind::InputValue: return "InputValue";
    case Kind::Index: return "Index";
    case Kind::Operation: return "Operation";
    case Kind::Fold: return "Fold";
  }
  throw std::invalid_argument("invalid scalar-fold node kind");
}
std::string reducerName(Reducer reducer) {
  switch (reducer) {
    case Reducer::Sum: return "Sum";
    case Reducer::Product: return "Product";
    case Reducer::Max: return "Max";
    case Reducer::Min: return "Min";
  }
  throw std::invalid_argument("invalid scalar-fold reducer");
}
Statistics statistics(const Graph& graph, std::span<const Ref> roots,std::uint32_t outer_binders,
                      std::span<const std::uint32_t> root_binders) {
  Statistics s;
  std::unordered_set<Ref, RefHash> bodies;
  std::unordered_map<Id, std::size_t> nesting;
  for (auto id : reachable(graph, roots,outer_binders,root_binders)) {
    const auto& n = graph.node(id);
    ++s.nodes;
    s.edges += n.operands.size();
    std::size_t depth = 0;
    for (const auto& child : n.operands) depth = std::max(depth, nesting.at(child.node));
    switch (n.kind) {
      case Kind::Constant: ++s.constants; break;
      case Kind::InputParameter: ++s.parameters; break;
      case Kind::InputValue: ++s.initial_cells; break;
      case Kind::Index: ++s.indices; break;
      case Kind::Operation: ++s.operations; break;
      case Kind::Fold: {
        ++s.folds;
        ++s.range_descriptions;
        bodies.insert(n.operands[1]);
        depth = std::max(nesting.at(n.operands[0].node),
                         nesting.at(n.operands[1].node) + 1);
        if (n.fold->count > std::numeric_limits<std::uint64_t>::max() -
                            s.logical_iterations) {
          s.logical_iterations = std::numeric_limits<std::uint64_t>::max();
          s.logical_iterations_overflow = true;
        } else {
          s.logical_iterations += n.fold->count;
        }
        break;
      }
    }
    nesting.emplace(id, depth);
    s.max_fold_nesting = std::max(s.max_fold_nesting, depth);
  }
  s.unique_fold_bodies = bodies.size();
  return s;
}
}  // namespace sentryward::scalar_fold
