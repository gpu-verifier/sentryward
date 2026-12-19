#pragma once
#include "value_ir_impl.hpp"

namespace sentryward::frontend::ptx {
namespace {
bool ValueTemplateExtractor::Shuffle() {
  const auto& i = *instruction_;
  const auto key = [&](std::uint32_t lane) {
    return ShuffleKey{facts_.Warp(lane_), i.id, record_->occurrence(), lane};
  };
  const auto binary = [&](v::BinaryOpcode op, Expression x, Expression y) {
    return Expression{Add(std::make_unique<v::BinaryOp>(op, U32().value), {x.value, y.value}, origin_).result(), U32()};
  };
  if (!shuffle_source_) {
    if (i.operands.size() != 5 || !Has(i, "sync") || !Has(i, "b32") ||
        !(Has(i, "idx") || Has(i, "bfly") || Has(i, "up") || Has(i, "down")))
      throw std::invalid_argument("Unsupported shuffle form");
    auto b = Known(std::string(module_.view(i.operands[2])));
    auto c = Known(std::string(module_.view(i.operands[3])));
    auto mask = Known(std::string(module_.view(i.operands[4])));
    if (!b || !c || !mask) throw std::invalid_argument("Shuffle lane selector/clamp/membermask is dynamic");
    const auto lane = facts_.LaneId(lane_);
    const auto members = (*mask & 0xffffffff).convert_to<std::uint32_t>();
    const auto amount = (*b & 31).convert_to<std::uint32_t>();
    const auto segment = ((*c >> 8) & 31).convert_to<std::uint32_t>();
    const auto maximum = (lane & segment) | ((*c & 31).convert_to<std::uint32_t>() & ~segment);
    int source = (lane & segment) | (amount & ~segment);
    if (Has(i, "bfly")) source = lane ^ amount;
    if (Has(i, "up")) source = int(lane) - int(amount);
    if (Has(i, "down")) source = lane + amount;
    shuffle_valid_ = Has(i, "up") ? source >= int(maximum) : source <= int(maximum);
    if (!shuffle_valid_) source = lane;
    // PTX ISA shfl.sync: an executing thread outside membermask is undefined behavior (the executor
    // reports it); a source lane that is inactive or outside membermask makes only the result undefined.
    if (!(members & (1u << lane))) throw std::invalid_argument("Shuffle issuer is outside the membermask");
    const bool undefined = source < 0 || source >= 32 || !(members & (1u << source));
    // A cohort reads either only defined or only undefined results (the value view's partition gives
    // each lane whose source is outside membermask its own cohort); anything else is refused. O(members)
    // facts reads, only when the mask leaves lanes out.
    if (members != UINT32_MAX)
      for (const auto member : this->members)
        if (ShuffleSourceUndefined(facts_, {member, cursor_}) != undefined)
          throw std::invalid_argument("Shuffle cohort mixes defined and undefined source lanes");
    if (undefined && demand_mode)
      throw std::invalid_argument("Undefined shfl.sync result: no value to reconstruct");
    if (demand_mode) {
      const auto valid = shuffle_valid_;
      auto result = demand_peer(source, record_->Key(), std::string(module_.view(i.operands[1])));
      if (!result) { Invalidate(); return true; }
      result = Reinterpret(*result, *PtxType("b32"));
      if (!result) { Invalidate(); return true; }
      const auto destinations = Split(module_.view(i.operands[0]), '|');
      Bind(destinations[0], *result);
      if (destinations.size() == 2) Bind(destinations[1], Constant(Pred(), valid ? "true" : "false"));
      return true;
    }
    auto value = Operand(std::string(module_.view(i.operands[1])), *PtxType("b32"));
    if (value) value = Reinterpret(*value, *PtxType("b32"));
    if (!value) { Invalidate(); return true; }
    if (this->members.empty()) shuffle_values->insert_or_assign(key(lane),*value);
    else for (const auto member:this->members)
      shuffle_values->insert_or_assign(ShuffleKey{facts_.Warp(member),i.id,record_->occurrence(),facts_.LaneId(member)},*value);
    if (undefined) {
      // The result is an unconstrained value. It is one OpaqueValue thread
      // template (one independent instance per member, as an unassigned register's value): the value
      // passes carry it, and a projection whose value depends on it is refused naming this shuffle
      // (undefined_shuffle_result_dependence); a result no output reads leaves no trace. The
      // predicate depends only on the lane arithmetic and stays defined (valid, as source is in range).
      // The own operand is still published above for the lanes that read it.
      const auto destinations = Split(module_.view(i.operands[0]), '|');
      std::ostringstream text;
      text << v::OpaqueValueOp::kUndefinedShuffleResult << ": lane " << lane << " reads source lane " << source
           << " outside membermask 0x" << std::hex << std::setw(8) << std::setfill('0') << members
           << " (PTX ISA shfl.sync: the result is undefined)";
      Bind(destinations[0], {Add(std::make_unique<v::OpaqueValueOp>(U32().value, text.str()), {}, origin_).result(), U32()});
      if (destinations.size() == 2) Bind(destinations[1], Constant(Pred(), shuffle_valid_ ? "true" : "false"));
      ++publications;
      return true;
    }
    shuffle_source_ = *value;
    shuffle_from_ = source;
    auto linear = LinearThread();
    if (!shuffle_valid_) shuffle_selector_ = linear;
    else if (Has(i, "bfly")) shuffle_selector_ = binary(v::BinaryOpcode::BitXor, linear, Constant(U32(), std::to_string(amount)));
    else if (Has(i, "up") || Has(i, "down"))
      shuffle_selector_ = binary(Has(i, "up") ? v::BinaryOpcode::Subtract : v::BinaryOpcode::Add, linear, Constant(U32(), std::to_string(amount)));
    else {
      auto retained = binary(v::BinaryOpcode::BitAnd, linear, Constant(U32(), std::to_string((~31u) | segment)));
      shuffle_selector_ = binary(v::BinaryOpcode::BitOr, retained, Constant(U32(), std::to_string(amount & ~segment)));
    }
    ++publications;
    return false;
  }
  // Each member reads its own source lane: ShuffleSource is its PTX source and
  // validity. Members whose validity differs keep one cohort; the selector then
  // falls back to the member's own thread where the source is invalid.
  shuffle_from_=ShuffleSource(facts_,{lane_,cursor_}).first;
  const std::vector<LaneRef> self{lane_};
  const auto& readers = members.empty() ? self : members;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> sources;
  sources.reserve(readers.size());
  bool mixed = false;
  for (const auto member:readers) {
    const auto [source, valid] = ShuffleSource(facts_,{member,cursor_});
    if (!shuffle_values->contains({facts_.Warp(member),i.id,record_->occurrence(),source})) return false;
    sources.emplace_back(facts_.Warp(member), source);
    mixed |= valid != shuffle_valid_;
  }
  const auto base = SourceValue(i.id, record_->occurrence(), sources);
  if (!base) return false;
  const auto destinations = Split(module_.view(i.operands[0]), '|');
  auto result = shuffle_values->find(key(shuffle_from_))->second;
  Expression selector = *shuffle_selector_, valid = Constant(Pred(), shuffle_valid_ ? "true" : "false");
  if (mixed) {
    auto b = Known(std::string(module_.view(i.operands[2])));
    auto c = Known(std::string(module_.view(i.operands[3])));
    if (!b || !c) throw std::invalid_argument("Shuffle lane selector/clamp is dynamic");
    const auto amount = (*b & 31).convert_to<std::uint32_t>();
    const auto segment = ((*c >> 8) & 31).convert_to<std::uint32_t>();
    const auto clamp = (*c & 31).convert_to<std::uint32_t>() & ~segment;
    const auto compare = [&](v::ComparePredicate op, Expression x, Expression y) {
      return Expression{Add(std::make_unique<v::CompareOp>(op, Pred().value), {x.value, y.value}, origin_).result(), Pred()};
    };
    const auto constant = [&](std::uint32_t n) { return Constant(U32(), std::to_string(n)); };
    // PTX shfl.sync: maxLane = (lane & segmask) | (c & ~segmask); up is valid when
    // lane - b >= maxLane, the other modes when their source lane <= maxLane.
    const auto linear = LinearThread();
    const auto lane = binary(v::BinaryOpcode::BitAnd, linear, constant(31));
    const auto maximum = binary(v::BinaryOpcode::BitOr, binary(v::BinaryOpcode::BitAnd, lane, constant(segment)), constant(clamp));
    if (Has(i, "up")) valid = compare(v::ComparePredicate::GreaterEqual, lane, binary(v::BinaryOpcode::Add, maximum, constant(amount)));
    else {
      const auto source_lane = Has(i, "down") ? binary(v::BinaryOpcode::Add, lane, constant(amount)) :
          Has(i, "bfly") ? binary(v::BinaryOpcode::BitXor, lane, constant(amount)) :
          binary(v::BinaryOpcode::BitOr, binary(v::BinaryOpcode::BitAnd, lane, constant(segment)), constant(amount & ~segment));
      valid = compare(v::ComparePredicate::LessEqual, source_lane, maximum);
    }
    // The selector a valid lane uses (as the first phase builds it for a valid leader).
    Expression source_thread = Has(i, "bfly") ? binary(v::BinaryOpcode::BitXor, linear, constant(amount)) :
        Has(i, "up") ? binary(v::BinaryOpcode::Subtract, linear, constant(amount)) :
        Has(i, "down") ? binary(v::BinaryOpcode::Add, linear, constant(amount)) :
        binary(v::BinaryOpcode::BitOr, binary(v::BinaryOpcode::BitAnd, linear, constant((~31u) | segment)), constant(amount & ~segment));
    selector = Expression{Add(std::make_unique<v::SelectOp>(U32().value), {valid.value, source_thread.value, linear.value}, origin_).result(), U32()};
  }
  result.value = graph_.fromThread(*base, selector.value);
  Bind(destinations[0], result);
  if (destinations.size() == 2) Bind(destinations[1], valid);
  return true;
}

std::optional<v::Value> ValueTemplateExtractor::SourceValue(
    std::uint32_t instruction, std::uint64_t occurrence, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sources) {
  const auto warp_size = facts_.launch().warp_size();
  std::vector<std::uint64_t> threads;
  std::vector<v::Value> values;
  std::set<std::uint64_t> seen;
  for (const auto [warp, lane] : sources) {
    const auto thread = std::uint64_t(warp) * warp_size + lane;
    if (!seen.insert(thread).second) continue;
    const auto found = shuffle_values->find({warp, instruction, occurrence, lane});
    if (found == shuffle_values->end()) return std::nullopt;
    threads.push_back(thread);
    values.push_back(found->second.value);
  }
  if (threads.empty()) return std::nullopt;
  return SelectableSource(std::move(threads), std::move(values));
}

v::Value ValueTemplateExtractor::SelectableSource(std::vector<std::uint64_t> threads, std::vector<v::Value> values) {
  const auto cta = *origin_.cta;
  // A publication is its cohort's prototype at that cohort's leader: rebinding it
  // from there to thread t gives t's own value (unchanged outside its domain).
  const auto own = [&](const v::Value& value) { return graph_.instanceOrigin(value).thread.value_or(0); };
  const auto at = [&](const v::Value& value, std::uint64_t thread) { return graph_.bindThread(value, cta, own(value), thread); };
  // One producer template: every publication is the first one rebound, and its node
  // (no selector or view in the way) holds each source thread.
  const auto& first = values.front();
  bool single = !first.threadSelector() && !first.conversion();
  for (std::size_t k = 1; single && k < values.size(); ++k) single = at(values[k], own(first)) == first;
  if (single) {
    const auto& node = graph_.definingNode(first);
    for (const auto thread : threads)
      if (!node.memberIndex(thread)) { single = false; break; }
  }
  if (single) return first;
  for (std::size_t k = 0; k < values.size(); ++k) values[k] = at(values[k], threads[k]);
  return graph_.addThreadUnion(origin_, threads, std::move(values));
}

bool ValueTemplateExtractor::MatrixMemory() {
  const auto& i = *instruction_;
  const bool store = i.opcode == "stmatrix";
  const auto shape = DecodeMatrixShape(module_, i, store);
  const ShuffleKey collective{facts_.Warp(lane_),i.id,record_->occurrence(),0};
  auto& state=(*matrix_addresses)[collective];
  if (!matrix_pending_) {
    auto address = Address(shape.address);
    if (!address) { Invalidate(); return true; }
    for (const auto member:members) {
      state.addresses[facts_.LaneId(member)]=*address;
      state.arrived |= std::uint32_t{1} << facts_.LaneId(member);
    }
    matrix_pending_ = true;
    ++publications;
    return false;
  }
  if (state.arrived != UINT32_MAX) return false;
  const auto binary=[&](v::BinaryOpcode op,v::Value a,v::Value b) {
    return Add(std::make_unique<v::BinaryOp>(op,U32().value),{a,b},origin_).result();
  };
  const auto thread=LinearThread().value;
  const auto lane=binary(v::BinaryOpcode::Remainder,thread,Constant(U32(),"32").value);
  const auto warp_base=binary(v::BinaryOpcode::Subtract,thread,lane);
  const auto four=Constant(U32(),"4").value;
  const auto lane_row=binary(v::BinaryOpcode::Divide,lane,four);
  const auto lane_col=binary(v::BinaryOpcode::Remainder,lane,four);
  const auto text = Trim(module_.view(i.operands[store ? 1 : 0]));
  const auto names = Split(std::string_view(text).substr(1, text.size()-2), ',');
  const std::vector<LaneRef> self{lane_};
  const auto& readers = members.empty() ? self : members;
  for (unsigned matrix = 0; matrix < shape.count; ++matrix) {
    std::optional<Expression> data;
    if (store) { data = Operand(names[matrix], *PtxType("b32")); if (!data) return true; }
    std::vector<Expression> parts;
    for (unsigned half = 0; half < (shape.transpose ? 2u : 1u); ++half) {
      const auto peer_of = [&](LaneRef member) {
        return 8*matrix + (shape.transpose ? 2*(facts_.LaneId(member)%4)+half : facts_.LaneId(member)/4);
      };
      auto address = *state.addresses[peer_of(lane_)];
      // Every member reads its own peer's address: one selectable source over the members' peers,
      // whichever cohorts published them (SelectableSource), so the members stay one template.
      std::vector<std::uint64_t> threads;
      std::vector<v::Value> sources;
      std::uint32_t seen = 0;
      const auto warp = std::uint64_t(facts_.Warp(lane_)) * facts_.launch().warp_size();
      for (const auto member : readers) {
        const auto peer = peer_of(member);
        if (seen & (std::uint32_t{1} << peer)) continue;
        seen |= std::uint32_t{1} << peer;
        const auto& published = *state.addresses[peer];
        if (!published.components.empty() || published.missing_definition || published.type.value != address.type.value)
          throw std::invalid_argument("Matrix peer addresses differ in form");
        threads.push_back(warp + peer);
        sources.push_back(published.value);
      }
      address.value = SelectableSource(std::move(threads), std::move(sources));
      const auto relative=shape.transpose ? binary(v::BinaryOpcode::Multiply,lane_col,Constant(U32(),"2").value) : lane_row;
      const auto selector=binary(v::BinaryOpcode::Add,warp_base,
          binary(v::BinaryOpcode::Add,relative,Constant(U32(),std::to_string(8*matrix+half)).value));
      address.value = graph_.fromThread(address.value, selector);
      auto offset_value=binary(v::BinaryOpcode::Multiply,shape.transpose ? lane_row : lane_col,
          Constant(U32(),shape.transpose ? "2" : "4").value);
      if (address.type.value != U32().value) offset_value=graph_.convert(offset_value,address.type.value,{});
      const Expression offset{offset_value,address.type};
      address.value = Operation("ptx.address_add", "byte offset", {address.type}, {address, offset}).result();
      const auto type = *PtxType(shape.transpose ? "b16" : "b32");
      if (store) {
        auto part = shape.transpose ? Part(*data, type, 16*half) : Reinterpret(*data, type);
        if (!part) return true;
        Add(std::make_unique<v::StoreOp>(), {address.value, part->value}, origin_);
      } else parts.emplace_back(Add(std::make_unique<v::LoadOp>(type.value), {address.value}, origin_).result(), type);
    }
    if (!store) Bind(names[matrix], shape.transpose ? Expression{{}, *PtxType("b32"), std::move(parts)} : parts[0]);
  }
  for (const auto member:members) state.consumed |= std::uint32_t{1} << facts_.LaneId(member);
  if (state.consumed == UINT32_MAX) matrix_addresses->erase(collective);
  matrix_pending_ = false;
  return true;
}

bool ValueTemplateExtractor::WarpMma() {
  const auto& i=*instruction_;
  const auto element=i.modifiers.size()==9 ? i.modifiers[6] : std::string();
  // Integer m16n8k32 .s8/.u8 with .s32 accumulation (no .satfinite) has the m16n8k32 fragment
  // layout of the 8-bit floating types (PTX ISA, mma.m16n8k32 fragments).
  const bool integer=element=="s8" || element=="u8";
  const bool eight=element=="e4m3" || element=="e5m2" || integer;
  const std::string accumulator=integer ? "s32" : "f32";
  // f16 and FP8 operands may also use .f16 C and/or D (PTX ISA, mma: .dtype/.ctype in {.f16, .f32}):
  // each .f16x2 register holds two consecutive accumulator elements, the first in its low half, so
  // C and D keep the element coordinates of the f32 fragments in two registers instead of four. Under
  // the ideal-real contract the accumulation is the same exact real sum as with
  // .f32, C widened exactly from f16 and D converted to f16 (precision is outside the model).
  const std::string dtype=i.modifiers.size()==9 ? i.modifiers[5] : std::string();
  const std::string ctype=i.modifiers.size()==9 ? i.modifiers[8] : std::string();
  const bool half_types=In(element,{"f16","e4m3","e5m2"});
  const auto accumulator_ok=[&](const std::string& type) {
    return type==accumulator || (half_types && type=="f16");
  };
  // .tf32 m16n8k8 (f32 C and D): one tf32 element per A/B register, the same lane/register layout as
  // m16n8k16 with 4-byte elements (PTX ISA, mma.m16n8k8 fragments for .tf32). A tf32 operand is the
  // real value of its f32 source register (the tf32 truncation/rounding is one more float rounding
  // under the ideal-real contract, not a modeled step).
  const bool tf32=element=="tf32";
  const std::vector<std::string> expected{"sync","aligned",eight ? "m16n8k32" : tf32 ? "m16n8k8" : "m16n8k16","row","col",dtype,
      element,element,ctype};
  if (!In(element,{"f16","bf16","e4m3","e5m2","s8","u8","tf32"}) || i.modifiers!=expected || i.operands.size()!=4 ||
      !accumulator_ok(dtype) || !accumulator_ok(ctype))
    throw std::invalid_argument("Unsupported warp MMA shape, layout or arithmetic type");
  const bool half_c=ctype=="f16", half_d=dtype=="f16";
  const auto names=[&](std::size_t operand,std::size_t count) {
    const auto text=Trim(module_.view(i.operands.at(operand)));
    if (!text.starts_with('{') || !text.ends_with('}')) throw std::invalid_argument("Warp MMA needs register tuples");
    auto result=Split(std::string_view(text).substr(1,text.size()-2),',');
    if (result.size()!=count) throw std::invalid_argument("Warp MMA register tuple width mismatch");
    return result;
  };
  const auto destinations=names(0,half_d ? 2 : 4);
  const ShuffleKey collective{facts_.Warp(lane_),i.id,record_->occurrence(),0};
  auto& state=(*warp_mma_inputs)[collective];
  if (!warp_mma_pending_) {
    std::vector<v::Value> values;
    for (unsigned operand=1;operand<4;++operand)
      for (const auto& name:names(operand,operand==2 ? 2 : operand==3 && half_c ? 2 : 4)) {
        const bool half=operand==3 && half_c;
        const auto type=*PtxType(operand==3 && !half ? accumulator : "b32");
        auto value=Operand(name,type);
        if (value) value=Reinterpret(*value,type);
        if (!value) { Invalidate(); return true; }
        if (!half) { values.push_back(value->value); continue; }
        // An .f16x2 C register: its low then high half, each widened exactly to f32.
        for (std::uint32_t bit=0;bit<32;bit+=16) {
          auto part=Part(*value,*PtxType("f16"),bit);
          if (!part) { Invalidate(); return true; }
          values.push_back(Add(std::make_unique<v::ConvertOp>(PtxType("f32")->value),{part->value},origin_).result());
        }
      }
    for (const auto member:members) {
      state.inputs[facts_.LaneId(member)]=values;
      auto origin=origin_;
      const auto thread=SetThread(origin,facts_,member);
      for (auto& value:state.inputs[facts_.LaneId(member)])
        value=graph_.bindThread(value,cta_,*origin_.thread,thread);
      state.origins[facts_.LaneId(member)]=origin;
      state.arrived |= std::uint32_t{1} << facts_.LaneId(member);
    }
    warp_mma_pending_=true;
    ++publications;
    return false;
  }
  if (state.arrived != UINT32_MAX) return false;
  if (!state.result) {
    // One numerical matrix per collective; memory occurrences remain per thread. The lane selectors
    // (thread constants warp x 32 + lane) are built once per warp of the CTA (warp_mma_selectors).
    std::array<v::Value,32> fresh;
    auto* cached=warp_mma_selectors ? &(*warp_mma_selectors)[facts_.Warp(lane_)] : nullptr;
    if (!cached || !cached->first) {
      auto constant_origin=origin_;
      constant_origin.thread.reset(); constant_origin.warp.reset(); constant_origin.lane.reset();
      constant_origin.thread_coordinates.reset();
      for (unsigned lane=0;lane<32;++lane)
        fresh[lane]=graph_.add(std::make_unique<v::ConstantOp>(U32().value,
            std::to_string(facts_.Warp(lane_)*32+lane)),{},constant_origin).result();
      if (cached) *cached={true,fresh};
    }
    const auto& selectors=cached ? cached->second : fresh;
    std::vector<v::Value> operands;
    operands.reserve(320);
    for (unsigned role=0;role<3;++role) {
      const unsigned begin=role==0 ? 0 : role==1 ? 4 : 6;
      const unsigned count=role==1 ? 2 : 4;
      for (unsigned lane=0;lane<32;++lane) {
        const auto& values=state.inputs[lane];
        for (unsigned reg=0;reg<count;++reg)
          operands.push_back(graph_.fromThread(values[begin+reg],selectors[lane]));
      }
    }
    state.result=graph_.addCollective(std::make_unique<v::WarpMmaOp>(element),std::move(operands),
        {state.origins.begin(),state.origins.end()}).result();
    for (auto& values:state.inputs) std::vector<v::Value>().swap(values);
  }
  // The fragment coordinates of each destination register, (lane / 4 + 8 (reg / 2), 2 (lane % 4) +
  // reg % 2) of the lane's thread: built once per cohort (mma_fragment_), reused by every warp MMA.
  if (!mma_fragment_) {
    const auto binary=[&](v::BinaryOpcode op,v::Value a,unsigned b) {
      return Add(std::make_unique<v::BinaryOp>(op,U32().value),{a,Constant(U32(),std::to_string(b)).value},origin_).result();
    };
    const auto lane=binary(v::BinaryOpcode::Remainder,LinearThread().value,32);
    auto& fragment=mma_fragment_.emplace();
    for (unsigned reg=0;reg<4;++reg)
      fragment[reg]={binary(v::BinaryOpcode::Add,binary(v::BinaryOpcode::Divide,lane,4),(reg/2)*8),
                     binary(v::BinaryOpcode::Add,binary(v::BinaryOpcode::Multiply,binary(v::BinaryOpcode::Remainder,lane,4),2),reg%2)};
  }
  const auto result=graph_.node(state.result->nodeId()).result(0,facts_.LaneId(lane_));
  if (half_d) {
    // An .f16x2 D register: elements 2 reg (low half) and 2 reg + 1 (high half), each converted to f16.
    const auto half=*PtxType("f16");
    for (unsigned reg=0;reg<2;++reg) {
      Expression packed{{},*PtxType("f16x2")};
      for (unsigned element=2*reg;element<2*reg+2;++element) {
        const auto& [row,col]=(*mma_fragment_)[element];
        packed.components.push_back({Add(std::make_unique<v::ConvertOp>(half.value),
            {graph_.component(result,{row,col})},origin_).result(),half});
      }
      Bind(destinations[reg],packed);
    }
  } else for (unsigned reg=0;reg<4;++reg) {
    const auto& [row,col]=(*mma_fragment_)[reg];
    Bind(destinations[reg],{graph_.component(result,{row,col}),*PtxType(accumulator)});
  }
  for (const auto member:members) state.consumed |= std::uint32_t{1} << facts_.LaneId(member);
  if (state.consumed == UINT32_MAX) warp_mma_inputs->erase(collective);
  warp_mma_pending_=false;
  return true;
}

// vote.sync.{ballot.b32,any.pred,all.pred,uni.pred} d, {!}a, membermask and
// redux.sync.op.type d, a, membermask: each member lane publishes its operand as
// for shfl; once every lane of the membermask has published, each member reads
// lane j's operand as an idx shuffle from lane j (selector (thread & ~31) | j) and
// combines them. A lane that never publishes leaves its readers unresolved.
// Partition keys the members by the membermask's value (BuildPartitionSpec); the
// sources, from whichever cohorts published them, are one SourceValue.
// redux.sync (https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-redux-sync)
// "performs a reduction operation .op of the 32 bit source register src across all
// non-exited threads in the membermask"; "For the .add operation result is truncated
// to 32 bits" (the type's wrapping Add). For .f32, "+0.0 > -0.0", .abs reduces the
// inputs' absolute values, and with .NaN "the result of the reduction operation is
// canonical NaN if the input to the reduction operation from any participating thread
// is NaN": exactly min.NaN/max.NaN (propagate_nan), associative and commutative on that
// order, so a balanced tree over the lanes is exact; a single lane is reduced with
// itself, which makes its NaN canonical. Without .NaN "the result will be canonical NaN
// when all inputs are NaNs", which plain Minimum/Maximum do not state: refused.
bool ValueTemplateExtractor::LaneReduction() {
  const auto& i = *instruction_;
  const bool redux = i.opcode == "redux";
  const auto mode = i.modifiers.size() >= 3 ? i.modifiers[1] : std::string();
  const bool ballot = !redux && mode == "ballot";
  std::optional<Type> type;
  bool absolute = false, propagate_nan = false;
  if (redux) {
    std::size_t at = 2;
    if (at < i.modifiers.size() && i.modifiers[at] == "abs") { absolute = true; ++at; }
    if (at < i.modifiers.size() && i.modifiers[at] == "NaN") { propagate_nan = true; ++at; }
    const auto spelling = at + 1 == i.modifiers.size() ? i.modifiers[at] : std::string();
    const bool floating = spelling == "f32";
    if (i.operands.size() != 3 || i.modifiers.empty() || i.modifiers[0] != "sync" ||
        !((In(mode, {"add", "min", "max"}) && In(spelling, {"u32", "s32"})) ||
          (In(mode, {"and", "or", "xor"}) && spelling == "b32") || (In(mode, {"min", "max"}) && floating)) ||
        (!floating && (absolute || propagate_nan)))
      throw std::invalid_argument("Unsupported redux form");
    // .f32 without .NaN: NaN inputs are ignored, and the result is the canonical NaN only when
    // every input is NaN (PTX ISA redux.sync). A tree of pairwise min.f32/max.f32 (Minimum/Maximum
    // without propagate_nan) has exactly that value: a pair is NaN only when both are. One lane
    // pairs with itself, so a NaN input still gives the canonical NaN.
    type = PtxType(spelling);
  } else if (i.operands.size() != 3 || i.modifiers.size() != 3 || i.modifiers[0] != "sync" ||
             !In(mode, {"ballot", "any", "all", "uni"}) || i.modifiers[2] != (ballot ? "b32" : "pred"))
    throw std::invalid_argument("Unsupported vote form");
  const auto raw = Known(std::string(module_.view(i.operands[2])));
  if (!raw || *raw < -(Integer(1) << 31) || *raw > UINT32_MAX || !(*raw & 0xffffffff))
    throw std::invalid_argument(std::string(redux ? "Redux" : "Vote") + " membermask is invalid or not statically determined");
  const auto named = (*raw & 0xffffffff).convert_to<std::uint32_t>();
  // The member lanes that exist (FrontendConfig::ExistingLanes): all of them in a full warp. A lane
  // of a partial last warp that does not exist is undefined behavior, reported by the executor; the
  // members of one template must share their warps' existing lanes (else refused). O(members).
  std::uint32_t mask = named;
  for (const auto member : members) {
    const auto present = named & facts_.launch().ExistingLanes(facts_.Warp(member));
    if (present != named)
      throw std::invalid_argument(std::string(redux ? "Redux" : "Vote") + " membermask names a nonexistent lane");
    if (member == members.front()) mask = present;
    else if (present != mask)
      throw std::invalid_argument(std::string(redux ? "Redux" : "Vote") + " members have different existing lanes");
  }
  if (!mask) throw std::invalid_argument(std::string(redux ? "Redux" : "Vote") + " membermask has no existing lane");
  if (!reduction_pending_) {
    auto operand = Operand(std::string(module_.view(i.operands[1])), type ? *type : Pred());
    if (operand && type) operand = Reinterpret(*operand, *type);
    if (!operand) { Invalidate(); return true; }
    for (const auto member:members) {
      const auto lane = facts_.LaneId(member);
      if (lane >= 32 || !(mask & (std::uint32_t{1} << lane)))
        throw std::invalid_argument(std::string(redux ? "Redux" : "Vote") + " issuer is outside the membermask");
      shuffle_values->insert_or_assign(ShuffleKey{facts_.Warp(member),i.id,record_->occurrence(),lane},*operand);
    }
    reduction_pending_ = true;
    ++publications;
    return false;
  }
  std::vector<std::pair<std::uint32_t, std::uint32_t>> sources;
  for (const auto member:members)
    for (unsigned lane = 0; lane < 32; ++lane)
      if (mask & (std::uint32_t{1} << lane)) {
        if (!shuffle_values->contains({facts_.Warp(member),i.id,record_->occurrence(),lane})) return false;
        sources.emplace_back(facts_.Warp(member), lane);
      }
  const auto base = SourceValue(i.id, record_->occurrence(), sources);
  if (!base) return false;
  const auto binary = [&](v::BinaryOpcode op, const Type& type, v::Value a, v::Value b) {
    return Add(std::make_unique<v::BinaryOp>(op, type.value), {a, b}, origin_).result();
  };
  const auto warp_base = binary(v::BinaryOpcode::BitAnd, U32(), LinearThread().value, Constant(U32(), std::to_string(~31u)).value);
  std::optional<v::Value> any, all, none;
  std::vector<v::Value> lanes;
  for (unsigned lane = 0; lane < 32; ++lane) {
    if (!(mask & (std::uint32_t{1} << lane))) continue;
    const auto selector = binary(v::BinaryOpcode::BitOr, U32(), warp_base, Constant(U32(), std::to_string(lane)).value);
    const auto value = graph_.fromThread(*base, selector);
    if (redux) { lanes.push_back(value); continue; }
    if (ballot) {
      const auto bit = Add(std::make_unique<v::SelectOp>(U32().value), {value,
          Constant(U32(), std::to_string(std::uint32_t{1} << lane)).value, Constant(U32(), "0").value}, origin_).result();
      any = any ? binary(v::BinaryOpcode::BitOr, U32(), *any, bit) : bit;
      continue;
    }
    any = any ? binary(v::BinaryOpcode::BitOr, Pred(), *any, value) : value;
    all = all ? binary(v::BinaryOpcode::BitAnd, Pred(), *all, value) : value;
    if (mode == "uni") {
      const auto negated = Add(std::make_unique<v::UnaryOp>(v::UnaryOpcode::BitNot, Pred().value), {value}, origin_).result();
      none = none ? binary(v::BinaryOpcode::BitAnd, Pred(), *none, negated) : negated;
    }
  }
  const auto destination = Trim(module_.view(i.operands[0]));
  if (redux) {
    const auto opcode = mode == "add" ? v::BinaryOpcode::Add : mode == "min" ? v::BinaryOpcode::Minimum :
        mode == "max" ? v::BinaryOpcode::Maximum : mode == "and" ? v::BinaryOpcode::BitAnd :
        mode == "or" ? v::BinaryOpcode::BitOr : v::BinaryOpcode::BitXor;
    v::ArithmeticAttributes attributes;
    attributes.propagate_nan = propagate_nan;
    if (absolute)
      for (auto& value : lanes)
        value = Add(std::make_unique<v::UnaryOp>(v::UnaryOpcode::Absolute, type->value), {value}, origin_).result();
    if (lanes.size() == 1 && type->value.element().kind() == v::ElementKind::Floating) lanes.push_back(lanes.front());
    // Pairs of adjacent lanes, then pairs of those results: log2 of the lane count levels.
    while (lanes.size() > 1) {
      std::vector<v::Value> level;
      for (std::size_t k = 0; k + 1 < lanes.size(); k += 2)
        level.push_back(Add(std::make_unique<v::BinaryOp>(opcode, type->value, attributes),
                            {lanes[k], lanes[k + 1]}, origin_).result());
      if (lanes.size() % 2) level.push_back(lanes.back());
      lanes = std::move(level);
    }
    Bind(destination, Expression{lanes.front(), *type});
  } else if (ballot) {
    auto result = Reinterpret(Expression{*any, U32()}, *PtxType("b32"));
    if (!result) { Invalidate(); return true; }
    Bind(destination, *result);
  } else {
    // The issuing lane's own term in front of each chain (ArithmeticAttributes::lane_own): it is one
    // of the chain's terms, so the value is the chain's; the scalar fold takes it as the initial of
    // one reduction over the lanes. O(1) nodes per vote.
    v::ArithmeticAttributes own_term;
    own_term.lane_own = true;
    const auto own = graph_.fromThread(*base, LinearThread().value);
    const auto with_own = [&](v::BinaryOpcode op, v::Value mine, v::Value chain) {
      return Add(std::make_unique<v::BinaryOp>(op, Pred().value, own_term), {mine, chain}, origin_).result();
    };
    v::Value result = *any;
    if (mode == "any") result = with_own(v::BinaryOpcode::BitOr, own, *any);
    else if (mode == "all") result = with_own(v::BinaryOpcode::BitAnd, own, *all);
    else {
      const auto not_own = Add(std::make_unique<v::UnaryOp>(v::UnaryOpcode::BitNot, Pred().value), {own}, origin_).result();
      result = binary(v::BinaryOpcode::BitOr, Pred(), with_own(v::BinaryOpcode::BitAnd, own, *all),
                      with_own(v::BinaryOpcode::BitAnd, not_own, *none));
    }
    Bind(destination, Expression{result, Pred()});
  }
  return true;
}

} // namespace
} // namespace sentryward::frontend::ptx
