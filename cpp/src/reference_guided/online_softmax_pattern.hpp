#pragma once
#include "checker.hpp"
#include "linear_reduction_pattern.hpp"
#include "zero_denominator_split.hpp"

namespace rg {

// A proof of a positive exponential scale on complete reference reductions.
// Quotients require both mass and moment; logarithmic outputs require mass
// and exact cancellation with the output pivot. The finite pivot need not be
// the maximum (threshold-delayed rescaling is permitted).
struct OnlineSoftmaxProof {
  Id replacement = invalid;
  Id numerator_spec = invalid, denominator_spec = invalid;
  Id common_scale = invalid;
  std::vector<Id> numerator_parameters, denominator_parameters;
  uint64_t visited_nodes = 0, contribution_pieces = 0;
  bool logarithmic = false, base2_pivot = false;
  Id pivot = invalid;
};

struct OnlineSoftmaxBudget {
  uint64_t nodes = 100000, pieces = 30000;
  size_t maximum_specs = 8, maximum_candidates = 8;
};

class OnlineSoftmaxPattern {
  Checker &checker;
  Arena &arena;
  OnlineSoftmaxBudget budget;
  uint64_t visits = 0, made_pieces = 0;
  bool exhausted = false;
  // Only maxima certified in this attempt may justify a weight bound.
  std::unordered_set<Id> certified_maxima;
  // Case D > 0 of the zero-denominator case split (prove_by_denominator_cases): the reference mass Call D
  // that this attempt treats as positive by the case hypothesis, else invalid.
  Id positive_by_case = invalid;
  // Rule (score maxima): the reference Calls whose exponential body may supply a score
  // template (score_template) in this attempt (the mass first), the derived maximum spec of the retry with the
  // parameters of its Call, and whether this attempt is the retry.
  std::vector<std::pair<Id, std::vector<Id>>> score_sources;
  Id score_spec = invalid;
  std::vector<Id> score_parameters;
  bool score_mode = false;
  // Whether the derived maximum spec of this retry has a summed score template (summed_score_template): its
  // leaves are then sums of Calls or reads, so a kernel Add may be a leaf of a Max (canonicalize_pivots).
  bool summed_score = false;
  // Rule (lane cover of a warp ballot): whether forces() may read a ballot's zero test
  // (lane_cover_forces) in this attempt (the retry of prove), and whether an attempt met such a test.
  bool lane_cover_mode = false, lane_cover_seen = false;
  // Rule (additive mass term): whether this attempt reads the reference mass as a Call D
  // plus one further term E (an attention sink: N / (E + D)); see prove().
  bool sink_mode = false;
  // Rule (-inf-masked keys, reduction): whether this reduction pass reads an exponential of an exponent that
  // is exactly -inf as the contribution 0 (neginf_mode, the second pass only), and whether the first pass met
  // an exponential with a non-finite exponent that it could not read (neginf_seen).
  bool neginf_mode = false, neginf_seen = false;

  bool tick() {
    arena.check();
    if (++visits > budget.nodes) { if (!exhausted) sentryward::work_bounds::Hit(); exhausted = true; }
    return !exhausted;
  }
  bool piece_budget() {
    if (++made_pieces > budget.pieces) { if (!exhausted) sentryward::work_bounds::Hit(); exhausted = true; }
    return !exhausted;
  }
  Id leaf(Id index) {
    return piece_budget() ? checker.leaf(index) : invalid;
  }
  Id concat(Id left, Id right) {
    if (left == invalid || right == invalid || !piece_budget()) return invalid;
    return checker.concat(left, right);
  }
  Id bind(Id piece, Id variable, const Z &count) {
    if (piece == invalid || !piece_budget()) return invalid;
    return checker.bind_piece(piece, variable, count);
  }
  Id whole_domain(Id sid) {
    const auto &spec = checker.specs[sid];
    Id variable = arena.var("online-softmax-domain:" + std::to_string(sid),
                        0, Q(spec.count - 1));
    return bind(leaf(variable), variable, spec.count);
  }
  // assignment: values of free coordinates (not bound in the piece) that
  // are substituted into each leaf index before its box is built.
  std::optional<std::vector<Box>> bounded_boxes(Id piece, const std::map<Id, Q> *assignment = nullptr) {
    struct Work { Id piece; bool leave; };
    std::vector<Work> todo{{piece, false}};
    std::vector<std::pair<Id, Z>> domains;
    std::vector<Box> result;
    while (!todo.empty()) {
      if (!tick()) return {};
      auto work = todo.back(); todo.pop_back();
      if (work.piece == invalid || work.piece >= checker.pieces.size()) return {};
      const auto &node = checker.pieces[work.piece];
      if (work.leave) {
        domains.pop_back();
      } else if (node.kind == PieceNode::Concat) {
        todo.push_back({node.right, false});
        todo.push_back({node.left, false});
      } else if (node.kind == PieceNode::Bind) {
        domains.emplace_back(node.var, node.count);
        todo.push_back({work.piece, true});
        todo.push_back({node.left, false});
      } else {
        Id index = node.index;
        if (assignment) {
          std::vector<Id> terms;
          for (const auto &[term, coefficient] : arena.terms(index)) {
            auto value = assignment->find(term);
            terms.push_back(value != assignment->end() ? arena.constant(coefficient * value->second)
                                                       : arena.mul({arena.constant(coefficient), term}));
          }
          index = arena.add(std::move(terms));
        }
        auto box = checker.box(index, domains);
        if (!box) return {};
        result.push_back(std::move(*box));
      }
    }
    return result;
  }
  // The free integer coordinates of the leaf indices of a piece: variables
  // of an index that no enclosing Bind of the piece binds. Nothing when an
  // index is not an integral affine form or a coordinate is unbounded.
  std::optional<std::vector<Id>> free_coordinates(Id piece) {
    struct Work { Id piece; bool leave; };
    std::vector<Work> todo{{piece, false}};
    std::vector<Id> bound;
    std::set<Id> free;
    while (!todo.empty()) {
      if (!tick()) return {};
      auto work = todo.back(); todo.pop_back();
      if (work.piece == invalid || work.piece >= checker.pieces.size()) return {};
      const auto &node = checker.pieces[work.piece];
      if (work.leave) bound.pop_back();
      else if (node.kind == PieceNode::Concat) {
        todo.push_back({node.right, false});
        todo.push_back({node.left, false});
      } else if (node.kind == PieceNode::Bind) {
        bound.push_back(node.var);
        todo.push_back({work.piece, true});
        todo.push_back({node.left, false});
      } else {
        for (const auto &[term, coefficient] : arena.terms(node.index)) {
          if (term == arena.one || std::find(bound.begin(), bound.end(), term) != bound.end()) continue;
          const auto &variable = arena.nodes[term];
          if (variable.op != "var" || !variable.bounds || coefficient.denominator() != 1 ||
              variable.bounds->first.denominator() != 1 || variable.bounds->second.denominator() != 1)
            return {};
          free.insert(term);
        }
      }
    }
    return std::vector<Id>(free.begin(), free.end());
  }
  // The interval [first, first + count) when the boxes cover it exactly once; with `idempotent`, when every
  // point of it is covered at least once (union_cover).
  std::optional<std::pair<Z, Z>> interval_cover(std::vector<Box> boxes, bool idempotent = false) {
    if (boxes.empty()) return {};
    std::optional<Z> first, last;
    for (const Box &box : boxes) {
      if (!tick() || box.mult <= 0) return {};
      Z end = box.start;
      for (const auto &[stride, count] : box.axes) {
        if (stride <= 0 || count <= 0) return {};
        end += stride * (count - 1);
      }
      first = first ? std::min(*first, box.start) : box.start;
      last = last ? std::max(*last, end) : end;
    }
    Z count = *last - *first + 1;
    for (Box &box : boxes) box.start -= *first;
    if (!(idempotent ? union_cover(std::move(boxes), count) : cover_boxes(boxes, count, arena))) return {};
    return std::pair(*first, count);
  }
  // Rule (a maximum's domain is a set). max is idempotent: a leaf that occurs several
  // times in a Max tree contributes its value once, so the tree is the maximum over the union of its leaf keys,
  // whatever their multiplicities. A kernel's running maximum is a DAG that reuses earlier maxima: a tile's
  // maximum taken over lane groups g as max(m0, max_j s(...)) holds the previous tile's maximum m0 once per lane
  // group, so the keys of m0 occur several times and the exactly-once cover (cover_boxes) fails although the
  // union is the whole interval. Here every box lies inside [0, count) (interval_cover shifted them so), and the union is
  // [0, count) iff every point is covered: first identical boxes are merged (multiplicity 1, sorted, unique)
  // and the exactly-once cover is tried; otherwise every point of every box is marked in a bitmap of count bits
  // (at most 2^16 keys and 2^20 marked points, else declined). Exact: the same set of keys gives the same max.
  // Cost: O(boxes log boxes) for the merge; the bitmap O(count + points), charged to the node budget once per
  // 64 points. Runs only where the exactly-once cover failed (canonical_maximum).
  bool union_cover(std::vector<Box> boxes, const Z &count) {
    for (Box &box : boxes) box.mult = 1;
    std::sort(boxes.begin(), boxes.end(), [](const Box &x, const Box &y) {
      return std::tie(x.start, x.axes) < std::tie(y.start, y.axes);
    });
    boxes.erase(std::unique(boxes.begin(), boxes.end(), [](const Box &x, const Box &y) {
      return x.start == y.start && x.axes == y.axes;
    }), boxes.end());
    if (cover_boxes(boxes, count, arena)) return true;
    if (count <= 0 || count > Z(1) << 16) return false;
    Z points = 0;
    for (const Box &box : boxes) {
      Z size = 1;
      for (const auto &[stride, n] : box.axes) size *= n;
      points += size;
      if (points > Z(1) << 20) return false;
    }
    std::vector<bool> marked(count.convert_to<size_t>(), false);
    size_t visited = 0;
    for (const Box &box : boxes) {
      std::vector<Z> at(box.axes.size(), 0);
      for (;;) {
        if (++visited % 64 == 0 && !tick()) return false;
        Z point = box.start;
        for (size_t i = 0; i < at.size(); ++i) point += box.axes[i].first * at[i];
        if (point < 0 || point >= count) return false;
        marked[point.convert_to<size_t>()] = true;
        size_t i = 0;
        for (; i < at.size(); ++i) {
          if (++at[i] < box.axes[i].second) break;
          at[i] = 0;
        }
        if (i == at.size()) break;
      }
    }
    return std::all_of(marked.begin(), marked.end(), [](bool x) { return x; });
  }
  // Rule (maximum domain by cases on a free coordinate). A per-lane maximum
  // reached through lane exchanges has leaf indices that depend on the lane's
  // own output coordinate v (e.g. 2v + 8k + c), so no single box describes
  // them. When the key's parameters do not depend on v and, for every value
  // of v in its finite domain, the leaves cover the same interval exactly
  // once, then for every v the maximum is max over that interval of the same
  // score template: one symbol for all v. Exact: each leaf is a proved match
  // score(key, index) as an identity in v; substituting a value keeps it.
  // O(cases x leaves), at most 64 cases.
  // Every assignment of the free coordinates over their integer bounds; none
  // when there are none, a parameter depends on one, or there are more than
  // 64 assignments.
  std::optional<std::vector<std::map<Id, Q>>> coordinate_cases(const std::vector<Id> &free,
                                                               const std::vector<Id> &parameters) {
    if (free.empty()) return {};
    Z cases = 1;
    for (Id v : free) {
      for (Id parameter : parameters) if (arena.depends(parameter, v)) return {};
      const auto &bounds = *arena.nodes[v].bounds;
      if (bounds.second < bounds.first) return {};
      cases *= (bounds.second - bounds.first + 1).numerator();
      if (cases > 64) return {};
    }
    std::vector<std::map<Id, Q>> result;
    std::map<Id, Q> assignment;
    for (Id v : free) assignment[v] = arena.nodes[v].bounds->first;
    for (Z k = 0; k < cases; ++k) {
      result.push_back(assignment);
      for (Id v : free) {  // next assignment, odometer order
        if (assignment[v] < arena.nodes[v].bounds->second) { assignment[v] += 1; break; }
        assignment[v] = arena.nodes[v].bounds->first;
      }
    }
    return result;
  }
  std::optional<std::pair<Z, Z>> case_split_cover(Id piece, const std::vector<Id> &parameters, bool idempotent = false) {
    auto free = free_coordinates(piece);
    if (!free) return {};
    auto cases = coordinate_cases(*free, parameters);
    if (!cases) return {};
    std::optional<std::pair<Z, Z>> common;
    for (const auto &assignment : *cases) {
      auto boxes = bounded_boxes(piece, &assignment);
      if (!boxes) return {};
      auto cover = interval_cover(std::move(*boxes), idempotent);
      if (!cover || (common && *common != *cover)) return {};
      common = cover;
    }
    if (common) ++arena.stats["online_softmax_maximum_case_domains"];
    return common;
  }

  struct Call {
    Id sid;
    std::vector<Id> parameters;
  };
  std::optional<Call> semantic_call(Id root) const {
    const auto &node = arena.nodes[root];
    if (node.op != "call" || node.data.size() != 1 ||
        node.data[0].denominator() != 1 || node.data[0] < 0 ||
        node.data[0] >= Q(checker.specs.size())) return {};
    Id sid = node.data[0].numerator().convert_to<Id>();
    if (node.args.size() + 1 != checker.specs[sid].slots) return {};
    return Call{sid, node.args};
  }
  struct Quotient { Id numerator, denominator; };
  std::optional<Quotient> quotient(Id root) {
    const auto &node = arena.nodes[root];
    if (node.op != "mul" || node.data.size() != 1) return {};
    Id denominator = invalid;
    std::vector<Id> numerator{arena.constant(node.data[0])};
    for (Id child : node.args) {
      const auto &part = arena.nodes[child];
      if (part.op == "recip") {
        if (denominator != invalid || part.args.size() != 1) return {};
        denominator = part.args[0];
      } else numerator.push_back(child);
    }
    if (denominator == invalid || numerator.size() == 1) return {};
    return Quotient{arena.mul(std::move(numerator)), denominator};
  }

  // A maximum is summarized separately from the sum invariant.  The key omits
  // the reduced coordinate, but keeps every row/input parameter.  It therefore
  // never identifies different rows or different score functions.
  struct MaximumKey {
    Id sid;
    std::vector<Id> parameters;
    bool operator<(const MaximumKey &other) const {
      return std::tie(sid, parameters) < std::tie(other.sid, other.parameters);
    }
  };
  using MaximumCandidates = std::map<MaximumKey, Id>;
  struct MaximumEntry {
    Id rewritten = invalid;
    bool neutral = false, reducible = false;
    MaximumCandidates candidates;
  };

  MaximumCandidates join_maximum(const MaximumCandidates &left,
                                 const MaximumCandidates &right) {
    MaximumCandidates result;
    for (const auto &[key, piece] : left) {
      auto found = right.find(key);
      if (found != right.end()) result.emplace(key, concat(piece, found->second));
    }
    return result;
  }

  // Only a proved contiguous domain is assigned an opaque maximum node.  A
  // duplicate, gap, unknown coordinate, or nonrectangular domain declines this
  // optional rewrite.  No key instances are enumerated (except the bounded bitmap of union_cover).
  std::optional<Id> canonical_maximum(const MaximumCandidates &candidates) {
    if (candidates.size() != 1 || exhausted) return {};
    const auto &[key, piece] = *candidates.begin();
    if (piece == invalid) return {};
    std::optional<std::pair<Z, Z>> cover;
    auto boxes = bounded_boxes(piece);
    if (boxes) cover = interval_cover(*boxes);
    else if (!exhausted) cover = case_split_cover(piece, key.parameters);
    // Union cover (rule above): only where the exactly-once cover failed.
    if (!cover && !exhausted) {
      if (boxes) cover = interval_cover(std::move(*boxes), true);
      else cover = case_split_cover(piece, key.parameters, true);
      if (cover) ++arena.stats["online_softmax_maximum_union_domains"];
    }
    if (!cover) return {};
    const auto first = std::optional<Z>(cover->first);
    const Z count = cover->second;
    ++arena.stats["online_softmax_maximum_domains"];
    // This symbol is local proof vocabulary, not an unchecked input axiom.
    // Every construction above has proved max(score(key)) over exactly this
    // interval, and the score template is identified by sid.
    Id result = arena.intern("online_softmax_maximum", key.parameters,
                         {Q(key.sid), Q(*first), Q(count)}, "", {true, false, false});
    certified_maxima.insert(result);
    return result;
  }

  // A range certificate for one stored weight template, not an assumption
  // about all online pivots. For a proved maximum M over [first, first+count),
  // matching score(k) and checking k's entire integer range proves score(k)<=M.
  // Thus b+c*score(k)-c*M <= b for c>0. Delayed Select pivots do not satisfy
  // this certificate and are deliberately left unchanged.
  Id bounded_weight_clamp(Id root) {
    const auto &clamp = arena.nodes[root];
    if (clamp.op != "clamp" || clamp.args.size() != 1 ||
        clamp.data.size() != 2 || clamp.data[0] > 0) return root;
    Id weight = clamp.args[0];
    const auto &exponential = arena.nodes[weight];
    if (exponential.op != "exp2" || exponential.args.size() != 1 ||
        !exponential.facts.finite || !exponential.facts.pos) return root;
    const auto &exponent = arena.nodes[exponential.args[0]];
    if (exponent.op != "add" || exponent.args.size() != exponent.data.size() ||
        exponent.args.size() > 3) return root;
    Q offset = 0, score_scale = 0, maximum_scale = 0;
    Id score = invalid, maximum = invalid;
    for (size_t i = 0; i < exponent.args.size(); ++i) {
      if (!tick()) return root;
      Id term = exponent.args[i];
      Q coefficient = exponent.data[i];
      if (term == arena.one) offset += coefficient;
      else if (coefficient > 0 && arena.nodes[term].op == "call" && score == invalid) {
        score = term;
        score_scale = coefficient;
      } else if (coefficient < 0 && certified_maxima.contains(term) && maximum == invalid) {
        maximum = term;
        maximum_scale = coefficient;
      } else return root;
    }
    if (score == invalid || maximum == invalid || score_scale != -maximum_scale ||
        offset > 8 || !arena.nodes[score].facts.finite) return root;
    // Round only the *proved upper bound* upward, with a bounded exact integer
    // power. Negative offsets safely use the weaker upper bound 2^0.
    Z upper_exponent = -floorq(-offset);
    if (upper_exponent < 0) upper_exponent = 0;
    Q upper = Q(pow2(upper_exponent.convert_to<unsigned>()));
    if (clamp.data[1] < upper) return root;
    const auto &domain = arena.nodes[maximum];
    Id sid = domain.data[0].numerator().convert_to<Id>();
    Q first = domain.data[1], last = first + domain.data[2] - 1;
    for (const auto &match : checker.match_term(sid, score)) {
      if (!tick()) return root;
      if (match.coef != arena.one || match.params != domain.args) continue;
      const auto &index = arena.nodes[match.index];
      if (!index.bounds || index.bounds->first < first || index.bounds->second > last)
        continue;
      // Bounds alone would also admit fractional keys. Match the existing
      // integer-coordinate vocabulary: integral affine combinations of bounded
      // index variables. This visits stored terms, never key instances.
      bool integral = true;
      for (const auto &[term, coefficient] : arena.terms(match.index)) {
        if (!tick()) return root;
        const auto &part = arena.nodes[term];
        if (coefficient.denominator() != 1 ||
            (term != arena.one && (part.op != "var" || !part.bounds ||
              part.bounds->first.denominator() != 1 ||
              part.bounds->second.denominator() != 1))) {
          integral = false;
          break;
        }
      }
      if (!integral) continue;
      ++arena.stats["online_softmax_weight_range_proofs"];
      ++arena.stats["online_softmax_weight_clamps_removed"];
      return weight;
    }
    return root;
  }

  // Rule (select on the equality of its own arms). select([x == y], x, y) and select([x == y], y, x) are
  // y and x respectively for all values, and select([x != y], x, y) is x: where the condition decides
  // the other arm, the arms are equal. A kernel spells a pivot this way when it keeps the old maximum
  // unless the new one differs. Exact; only the condition's two operands (or their difference against
  // zero) are compared with the arms, O(terms). Returns the old arm id, or invalid.
  Id agreeing_select_arm(Id id) {
    const auto &n = arena.nodes[id];
    if (n.op != "select" || n.args.size() != 3) return invalid;
    const auto &c = arena.nodes[n.args[0]];
    if (c.op != "compare" || (c.tag != "eq" && c.tag != "ne") || c.args.size() != 2 || !c.data.empty())
      return invalid;
    const Id x = n.args[1], y = n.args[2];
    bool same = (c.args[0] == x && c.args[1] == y) || (c.args[0] == y && c.args[1] == x);
    if (!same) {
      std::map<Id, Q> condition, arms;
      for (size_t side = 0; side < 2; ++side) {
        for (const auto &[term, coefficient] : arena.terms(c.args[side])) condition[term] += side ? -coefficient : coefficient;
        for (const auto &[term, coefficient] : arena.terms(side ? y : x)) arms[term] += side ? -coefficient : coefficient;
      }
      std::erase_if(condition, [](const auto &entry) { return entry.second == 0; });
      std::erase_if(arms, [](const auto &entry) { return entry.second == 0; });
      if (arms.empty()) return invalid;
      std::map<Id, Q> negated;
      for (const auto &[term, coefficient] : arms) negated[term] = -coefficient;
      same = condition == arms || condition == negated;
    }
    if (!same) return invalid;
    ++arena.stats["online_softmax_agreeing_select_arms"];
    return c.tag == "eq" ? y : x;
  }
  // Rule (lane cover of a warp ballot). A ballot is the word S = sum_l w_l * t_l of
  // its lanes' bits (vote.sync.ballot: an OR of disjoint bits, an Add), every w_l > 0 and every t_l >= 0
  // (a comparison, or a select of a comparison between 0 and a constant k > 0). S = 0 therefore gives
  // t_l = 0 for every l, i.e. each comparison K_l its value: K_l true for select(K_l, 0, k), false for
  // select(K_l, k, 0) or t_l = K_l. When K_l then states X_l == Y_l (eq true or ne false) and (X_l, Y_l) is
  // (x, y) or (y, x) with one free integer coordinate v replaced by an expression rho_l (a structural
  // identity, unify_coordinate: the trees agree except at v), S = 0 gives x == y at v = rho_l. If for every
  // value v0 of v's finite domain some rho_l evaluates to v0 (substitution, exact constant folding), then S = 0
  // gives x == y at every v0: the issuing lane is one of the ballot's lanes. A warp's ballot read by row r has
  // rho_l = 32 idiv(r, 32) + l, and imod(r, 32) = l gives rho_l = r. Exact for all values; nothing is assumed
  // (a lane that is not covered, or a term that is not >= 0, declines). Cost: the summands of S (at most 64),
  // one unification per summand (O(nodes of x and y)), and at most |domain(v)| (<= 4096) x terms constant
  // substitutions of the small rho_l, for at most 4 candidate coordinates; charged to the node budget.
  // An affine position own = c v + rest (rest free of v, c != 0) against any other value q binds
  // rho = (q - rest) / c, accepted only when own with v := rho is the node q itself (substitute_nodes, the
  // exact constructors): a row offset of the issuing lane (128 + r against 128 + 32 idiv(r, 32) + l).
  bool unify_coordinate(Id own, Id other, Id v, Id &rho, size_t &work) {
    if (++work > 4096 || !tick()) return false;
    const auto bind = [&](Id row) { if (rho == invalid) rho = row; return rho == row; };
    if (own == v) return bind(other);
    if (!arena.depends(own, v)) return own == other;
    if (const auto &op = arena.nodes[own].op; op == "add" || op == "mul") {
      Q c = 0; bool affine = true;
      for (const auto &[term, coefficient] : arena.terms(own)) {
        if (term == v) c += coefficient;
        else if (arena.depends(term, v)) { affine = false; break; }
      }
      if (affine && c != 0) {
        const Id rest = arena.sub(own, arena.mul({arena.constant(c), v}));
        const Id solved = arena.mul({arena.constant(Q(1) / c), arena.sub(other, rest)});
        return checker.substitute_nodes(own, {{v, solved}}) == other && bind(solved);
      }
    }
    const Node p = arena.nodes[own], q = arena.nodes[other];  // copies: the constructors above grow the node store
    if (p.op != q.op || p.tag != q.tag || p.data != q.data || p.args.size() != q.args.size()) return false;
    for (size_t i = 0; i < p.args.size(); ++i)
      if (!unify_coordinate(p.args[i], q.args[i], v, rho, work)) return false;
    return true;
  }
  // The row rho with (X, Y) = (x, y)[v := rho] where the trees are not aligned operand by operand (a commutative
  // operator orders its operands by node, so another lane's Max tree may list its leaves in another order):
  // candidate rows from one v-dependent leaf of x or y (a read, Call or maximum symbol) unified with the
  // leaves of X and Y of the same kind, each accepted only when substituting it into x and y gives the nodes
  // X and Y themselves (substitute_nodes, the exact constructors). At most 256 nodes per side are visited.
  Id substituted_row(Id x, Id y, Id X, Id Y, Id v) {
    static const std::unordered_set<std::string> leaves{"read", "readbits", "packedbits", "call", "online_softmax_maximum"};
    const auto nodes_of = [&](std::vector<Id> todo) {
      std::vector<Id> out;
      std::unordered_set<Id> seen(todo.begin(), todo.end());
      for (size_t i = 0; i < todo.size() && todo.size() <= 256; ++i) {
        out.push_back(todo[i]);
        for (Id child : arena.nodes[todo[i]].args) if (seen.insert(child).second) todo.push_back(child);
      }
      return out;
    };
    Id anchor = invalid;
    for (Id id : nodes_of({x, y}))
      if (arena.depends(id, v) && leaves.contains(arena.nodes[id].op)) { anchor = id; break; }
    if (anchor == invalid) return invalid;
    std::vector<Id> candidates;
    for (Id id : nodes_of({X, Y})) {
      if (!tick()) return invalid;
      const auto &m = arena.nodes[id], &n = arena.nodes[anchor];
      if (m.op != n.op || m.tag != n.tag || m.data != n.data || m.args.size() != n.args.size()) continue;
      Id rho = invalid; size_t work = 0;
      if (unify_coordinate(anchor, id, v, rho, work) && rho != invalid &&
          std::find(candidates.begin(), candidates.end(), rho) == candidates.end()) candidates.push_back(rho);
      if (candidates.size() > 8) break;
    }
    for (Id rho : candidates) {
      if (!tick()) return invalid;
      if (checker.substitute_nodes(x, {{v, rho}}) == X && checker.substitute_nodes(y, {{v, rho}}) == Y) return rho;
    }
    return invalid;
  }
  bool lane_cover_forces(Id sum, Id x, Id y) {
    const auto terms = arena.terms(sum);
    if (terms.empty() || terms.size() > 64) return false;
    // (comparison, its value where the summand is 0) per summand; every summand must be >= 0.
    std::vector<std::pair<Id, bool>> facts;
    for (const auto &[term, weight] : terms) {
      if (!tick() || weight <= 0 || term == arena.one) return false;
      const auto &t = arena.nodes[term];
      if (t.op == "compare") { facts.emplace_back(term, false); continue; }
      if (t.op == "select" && t.args.size() == 3 && arena.nodes[t.args[0]].op == "compare") {
        const auto p = arena.value(t.args[1]), q = arena.value(t.args[2]);
        if (p && q && *p == 0 && *q > 0) { facts.emplace_back(t.args[0], true); continue; }
        if (p && q && *p > 0 && *q == 0) { facts.emplace_back(t.args[0], false); continue; }
      }
      if (!t.bounds || t.bounds->first < 0) return false;
    }
    std::vector<Id> candidates;
    for (Id side : {x, y})
      for (Id v : arena.nodes[side].free) {
        const auto &variable = arena.nodes[v];
        if (variable.op != "var" || !variable.bounds || variable.bounds->first.denominator() != 1 ||
            variable.bounds->second.denominator() != 1 || variable.bounds->second < variable.bounds->first ||
            variable.bounds->second - variable.bounds->first >= 4096) continue;
        if (std::find(candidates.begin(), candidates.end(), v) == candidates.end()) candidates.push_back(v);
      }
    if (candidates.empty() || candidates.size() > 4) return false;
    for (Id v : candidates) {
      std::vector<Id> rows;
      for (const auto &[comparison, value] : facts) {
        const auto &k = arena.nodes[comparison];
        if (k.args.size() != 2 || !k.data.empty() || !((k.tag == "eq" && value) || (k.tag == "ne" && !value))) continue;
        const Id left = k.args[0], right = k.args[1];  // copies: the row search may grow the node store
        for (unsigned swap = 0; swap < 2; ++swap) {
          const Id X = swap ? right : left, Y = swap ? left : right;
          Id rho = invalid; size_t work = 0;
          if (!(unify_coordinate(x, X, v, rho, work) && unify_coordinate(y, Y, v, rho, work) && rho != invalid))
            rho = substituted_row(x, y, X, Y, v);
          if (rho != invalid) {
            if (std::find(rows.begin(), rows.end(), rho) == rows.end()) rows.push_back(rho);
            break;
          }
        }
      }
      if (rows.empty()) continue;
      if (std::find(rows.begin(), rows.end(), v) != rows.end()) { ++arena.stats["online_softmax_lane_cover_proofs"]; return true; }
      const auto bounds = *arena.nodes[v].bounds;  // a copy: the substitutions below grow the node store
      bool covered = true;
      for (Q v0 = bounds.first; covered && v0 <= bounds.second; v0 += 1) {
        const Id at = arena.constant(v0);
        bool hit = false;
        for (Id rho : rows) {
          if (!tick()) return false;
          const Id value = checker.substitute_nodes(rho, {{v, at}});
          if (value != invalid && arena.value(value) && *arena.value(value) == v0) { hit = true; break; }
        }
        covered = hit;
      }
      if (covered) { ++arena.stats["online_softmax_lane_cover_proofs"]; return true; }
    }
    ++arena.stats["online_softmax_lane_cover_declines"];
    return false;
  }
  // Rule (a select whose false condition forces its arms equal). For select(v, A, B): when v = 0 (the
  // select takes B) forces x = y, and A and B are the same linear form, or the same-base exponential of
  // linear forms, up to k*y in A against k*x in B, then B = A wherever B is taken, so the select is A.
  // forces(t, b, upper): "t <= b" (upper) or "t >= b" (lower) forces x = y. Read structurally, every
  // step exact for all values (v = 0 is used as v <= 0):
  //   - a comparison (0 or 1): [x == y] >= b with b > 0 is [x == y] = 1; [x != y] <= b with b < 1 is
  //     [x != y] = 0; both give x = y;
  //   - select(c, p, q) with constants {p, q} = {0, 1}: <= b < 1 is the 0 arm, >= b > 0 the 1 arm; that
  //     arm fixes c false (c <= 0, read again) or, for a comparison c, true (c >= 1);
  //   - d * f_1 * ... * f_k with every f_j a comparison or in [0, 1] (node bounds): d * prod <= b with d < 0, or >= b with
  //     d > 0, gives prod >= b / d; when b / d >= 1 (or > 0 and every f_j a comparison) prod = 1, so every
  //     f_j = 1 (f_j >= 1); it forces when one f_j forces;
  //   - max(t_1, ...) <= b: every t_i <= b; a Max fold max(init, body(0..n-1)) <= b: init <= b (the body
  //     is not read);
  //   - k * c + d * w (a constant c): moves to w <= or >= (b - k c) / d, the direction flipped for d < 0;
  //   - [S == 0] >= b > 0 or [S != 0] <= b < 1 of a sum S (a warp ballot): S = 0, read by lane_cover_forces
  //     in the lane-cover retry of prove only (base first).
  // This reads a warp vote "did any lane's maximum change" (vote.sync.any: a Max fold over the lanes with
  // this lane's predicate as its initial value, or 1 - prod of 1 - predicate per lane) that guards the
  // pivot or the rescale. At most depth 16 per select.
  bool forces(Id t, const Q &bound, bool upper, Id x, Id y, unsigned depth) {
    if (depth > 16 || !tick()) return false;
    const auto &n = arena.nodes[t];
    if (n.op == "compare") {
      const bool pair = n.args.size() == 2 && n.data.empty() &&
          ((n.args[0] == x && n.args[1] == y) || (n.args[0] == y && n.args[1] == x));
      const bool holds = (n.tag == "eq" && !upper && bound > 0) || (n.tag == "ne" && upper && bound < 1);
      if (pair) return holds;
      // [S == 0] = 1 (or [S != 0] = 0) of a sum S that is not the pair: a ballot's zero test (lane_cover_forces).
      if (holds && n.args.size() == 2 && n.data.empty() && n.args[1] == arena.zero && arena.nodes[n.args[0]].op == "add") {
        if (!lane_cover_mode) { lane_cover_seen = true; return false; }
        return lane_cover_forces(n.args[0], x, y);
      }
      return false;
    }
    if (n.op == "select" && n.args.size() == 3) {
      const auto p = arena.value(n.args[1]), q = arena.value(n.args[2]);
      if (!p || !q || !((*p == 0 && *q == 1) || (*p == 1 && *q == 0))) return false;
      Q arm;
      if (upper && bound < 1) arm = 0;
      else if (!upper && bound > 0) arm = 1;
      else return false;
      // The arm is taken when the condition is nonzero; only a comparison (0 or 1) is then >= 1.
      const bool condition_true = *p == arm;
      if (condition_true && arena.nodes[n.args[0]].op != "compare") return false;
      return condition_true ? forces(n.args[0], Q(1), false, x, y, depth + 1)
                            : forces(n.args[0], Q(0), true, x, y, depth + 1);
    }
    if (n.op == "mul" && n.data.size() == 1 && n.data[0] != 0) {
      const Q d = n.data[0];
      if (upper != (d < 0)) return false;
      const Q ratio = bound / d;
      bool comparisons = true;
      for (Id f : n.args) {
        const auto &g = arena.nodes[f];
        if (g.op != "compare" && (!g.bounds || g.bounds->first < 0 || g.bounds->second > 1)) return false;
        comparisons &= g.op == "compare";
      }
      if (!(ratio >= 1 || (ratio > 0 && comparisons))) return false;
      for (Id f : n.args) if (forces(f, Q(1), false, x, y, depth + 1)) return true;
      return false;
    }
    if (n.op == "max" && upper) {
      for (Id arg : n.args) if (forces(arg, bound, true, x, y, depth + 1)) return true;
      return false;
    }
    if (n.op == "fold" && n.tag == "Max" && n.args.size() == 2 && upper)
      return forces(n.args[0], bound, true, x, y, depth + 1);
    if ((n.op == "add" || n.op == "add_raw") && n.args.size() == 2 && n.data.size() == 2)
      for (unsigned i = 0; i < 2; ++i)
        if (const auto k = arena.value(n.args[i]); k && n.data[1 - i] != 0) {
          const Q d = n.data[1 - i], moved = (bound - n.data[i] * *k) / d;
          return forces(n.args[1 - i], moved, d > 0 ? upper : !upper, x, y, depth + 1);
        }
    return false;
  }
  // The pair (x, y) with A - B = k * (y - x), k != 0, for two linear forms (or the exponents of two
  // exponentials of one base); nothing otherwise.
  std::optional<std::pair<Id, Id>> exchanged_pair(Id first, Id second) {
    const auto &f = arena.nodes[first], &g = arena.nodes[second];
    if ((f.op == "exp" || f.op == "exp2") && f.op == g.op && f.args.size() == 1 && g.args.size() == 1)
      return exchanged_pair(f.args[0], g.args[0]);
    // 1 is the exponential of 0 in either base (a rescale factor exp2(c*m1 - c*m2) against no rescale).
    if ((f.op == "exp" || f.op == "exp2") && f.args.size() == 1 && second == arena.one) return exchanged_pair(f.args[0], arena.zero);
    if ((g.op == "exp" || g.op == "exp2") && g.args.size() == 1 && first == arena.one) return exchanged_pair(arena.zero, g.args[0]);
    std::map<Id, Q> difference;
    for (const auto &[term, coefficient] : arena.terms(first)) difference[term] += coefficient;
    for (const auto &[term, coefficient] : arena.terms(second)) difference[term] -= coefficient;
    std::erase_if(difference, [](const auto &entry) { return entry.second == 0; });
    if (difference.size() != 2) return {};
    auto it = difference.begin();
    const auto [p, kp] = *it++;
    const auto [q, kq] = *it;
    if (kp != -kq || p == arena.one || q == arena.one) return {};
    return kp > 0 ? std::pair(q, p) : std::pair(p, q);  // A - B = kp * p - kp * q: y = p, x = q for kp > 0
  }
  // Mirror (lane-cover retry only): select(c, A, B) with c a comparison (0 or 1) whose
  // truth forces x = y is B: where c holds, A = B; elsewhere the select takes B. A ballot test spelled
  // select([S == 0], A, B) (the rescale skipped where no lane's maximum moved) has this polarity.
  Id equal_under_vote_arm(Id id) {
    const Node n = arena.nodes[id];  // a copy: exchanged_pair and forces may grow the node store
    if (n.op != "select" || n.args.size() != 3) return invalid;
    const auto pair = exchanged_pair(n.args[1], n.args[2]);
    if (!pair) return invalid;
    if (forces(n.args[0], Q(0), true, pair->first, pair->second, 0)) {
      ++arena.stats["online_softmax_vote_equal_arms"];
      return n.args[1];
    }
    if (arena.nodes[n.args[0]].op != "compare") return invalid;
    if (!lane_cover_mode) {
      const auto &c = arena.nodes[n.args[0]];
      if ((c.tag == "eq" || c.tag == "ne") && c.args.size() == 2 && c.args[1] == arena.zero && arena.nodes[c.args[0]].op == "add")
        lane_cover_seen = true;
      return invalid;
    }
    if (!forces(n.args[0], Q(1), false, pair->first, pair->second, 0)) return invalid;
    ++arena.stats["online_softmax_vote_equal_arms_when_true"];
    return n.args[2];
  }
  std::optional<Id> canonicalize_pivots(Id root) {
    std::vector<Id> maximum_specs;
    for (Id sid : checker.active_specs) {
      const auto &spec = checker.specs[sid];
      if (spec.maximum && spec.facts.finite && spec.count > 0 &&
          checker.patterns.nodes[spec.pattern].op == "call")
        maximum_specs.push_back(sid);
    }
    if (score_spec != invalid &&
        std::find(maximum_specs.begin(), maximum_specs.end(), score_spec) == maximum_specs.end())
      maximum_specs.push_back(score_spec);
    if (maximum_specs.size() > budget.maximum_specs) { sentryward::work_bounds::Hit(); return {}; }
    std::unordered_map<Id, MaximumEntry> memo;
    std::unordered_map<Id, Id> finished;
    auto finish = [&](Id old) {
      auto known = finished.find(old);
      if (known != finished.end()) return known->second;
      auto &entry = memo.at(old);
      Id result = entry.rewritten;
      if (entry.reducible)
        if (auto canonical = canonical_maximum(entry.candidates)) result = *canonical;
      finished.emplace(old, result);
      return result;
    };
    CaseAnalysis vote_cases(checker);  // a fresh case analysis, as a fresh LinearReductionPattern has
    VoteReadings vote_rules(vote_cases);
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      if (!tick()) return {};
      auto [old, ready] = todo.back(); todo.pop_back();
      if (memo.contains(old)) continue;
      const auto &raw = arena.nodes[old];
      if (!ready) {
        todo.emplace_back(old, true);
        for (Id child : raw.args)
          if (!memo.contains(child)) todo.emplace_back(child, false);
        continue;
      }
      // Prove vote-controlled rescaling before pivot abstraction obscures
      // the structural maximum order. Reuse the existing exact vote theorem.
      if (raw.op == "select") {
        if (Id arm = vote_rules.vote_rescale_arm(old); arm != invalid) {
          memo.emplace(old, memo.at(arm));
          ++arena.stats["online_softmax_vote_rescale_aliases"];
          continue;
        }
        if (Id arm = agreeing_select_arm(old); arm != invalid) {
          memo.emplace(old, memo.at(arm));
          continue;
        }
        if (Id arm = equal_under_vote_arm(old); arm != invalid) {
          memo.emplace(old, memo.at(arm));
          continue;
        }
      }
      bool is_maximum = raw.op == "max";
      bool is_fold = raw.op == "fold" && raw.tag == "Max";
      std::vector<Id> args;
      for (Id child : raw.args)
        args.push_back(is_maximum || is_fold ? memo.at(child).rewritten : finish(child));
      MaximumEntry entry;
      entry.rewritten = checker.reapply(old, args);
      if (raw.op == "clamp") entry.rewritten = bounded_weight_clamp(entry.rewritten);
      entry.neutral = arena.neginf(entry.rewritten);
      entry.reducible = is_maximum || is_fold;
      if (is_maximum) {
        bool first = true, invalid_part = false;
        for (Id child : raw.args) {
          const auto &part = memo.at(child);
          if (part.neutral) continue;
          if (part.candidates.empty()) { invalid_part = true; break; }
          if (first) { entry.candidates = part.candidates; first = false; }
          else entry.candidates = join_maximum(entry.candidates, part.candidates);
        }
        if (invalid_part) entry.candidates.clear();
      } else if (is_fold && raw.args.size() == 2 && raw.data.size() == 2) {
        Id variable = raw.data[0].numerator().convert_to<Id>();
        Z count = raw.data[1].numerator();
        const auto &initial = memo.at(raw.args[0]);
        if (count == 0) entry = initial;
        else if (count > 0) {
          MaximumCandidates bound;
          for (const auto &[key, piece] : memo.at(raw.args[1]).candidates)
            if (std::none_of(key.parameters.begin(), key.parameters.end(),
                             [&](Id parameter) { return arena.depends(parameter, variable); }))
              bound.emplace(key, bind(piece, variable, count));
          entry.candidates = initial.neutral ? std::move(bound)
              : join_maximum(initial.candidates, bound);
        }
      } else if (auto call = semantic_call(entry.rewritten);
                 call && checker.specs[call->sid].maximum &&
                 checker.specs[call->sid].facts.finite && arena.nodes[entry.rewritten].facts.finite &&
                 checker.specs[call->sid].count > 0 &&
                 std::find(maximum_specs.begin(), maximum_specs.end(), call->sid) != maximum_specs.end()) {
        entry.reducible = true;
        entry.candidates.emplace(MaximumKey{call->sid, call->parameters}, whole_domain(call->sid));
      } else if ((arena.nodes[entry.rewritten].op == "call" || (score_mode && arena.nodes[entry.rewritten].op == "read") ||
                  (score_mode && summed_score && arena.nodes[entry.rewritten].op == "add")) &&
                 arena.nodes[entry.rewritten].facts.finite) {
        for (Id sid : maximum_specs) {
          // The derived score spec is matched at its reference Call's parameters (a key such as 512 s + k is
          // then decomposed with s fixed); the key keeps them, so leaves of other rows never join.
          const bool derived = sid == score_spec;
          for (const auto &match : derived ? checker.match_term(sid, entry.rewritten, score_parameters)
                                           : checker.match_term(sid, entry.rewritten)) {
            if (match.coef != arena.one || (derived && match.params != score_parameters)) continue;
            MaximumKey key{sid, match.params};
            // Alternative captures are not multiple contributions.  Ambiguity
            // for the same key is declined instead of concatenating it.
            auto found = entry.candidates.find(key);
            if (found != entry.candidates.end()) {
              entry.candidates.clear();
              break;
            }
            entry.candidates.emplace(std::move(key), leaf(match.index));
          }
          if (entry.candidates.size() > budget.maximum_candidates) { sentryward::work_bounds::Hit(); return {}; }
        }
      }
      memo.emplace(old, std::move(entry));
    }
    if (exhausted) return {};
    return finish(root);
  }

  struct SumEntry {
    bool zero = false;
    Id coefficient = invalid;
    // Rational weights do not change the symbolic common scale. Keep them
    // attached to persistent contribution domains until exact coverage closes.
    std::map<Q, Id> pieces;
  };
  using MaybeSum = std::optional<SumEntry>;
  MaybeSum scaled(const MaybeSum &part, Id factor) {
    if (!part || !arena.nodes[factor].facts.finite) return {};
    if (part->zero || factor == arena.zero) return SumEntry{true, arena.zero, {}};
    Id coefficient = checker.canonical_coefficient(arena.mul({part->coefficient, factor}));
    Q scalar(1);
    if (auto value = arena.value(coefficient)) { scalar = *value; coefficient = arena.one; }
    else if (arena.nodes[coefficient].op == "mul") {
      scalar = arena.nodes[coefficient].data[0];
      coefficient = arena.mul(arena.nodes[coefficient].args);
    }
    SumEntry result{false, coefficient, {}};
    for (const auto &[weight, piece] : part->pieces) result.pieces.emplace(weight * scalar, piece);
    return result;
  }
  MaybeSum contribution(Id coefficient, Id piece) {
    return scaled(SumEntry{false, arena.one, {{Q(1), piece}}}, coefficient);
  }
  MaybeSum joined(const MaybeSum &left, const MaybeSum &right) {
    if (!left || !right) return {};
    if (left->zero) return right;
    if (right->zero) return left;
    if (!checker.equal_coefficients(left->coefficient, right->coefficient)) return {};
    SumEntry result = *left;
    for (const auto &[weight, piece] : right->pieces) {
      auto [it, added] = result.pieces.emplace(weight, piece);
      if (!added) it->second = concat(it->second, piece);
    }
    if (result.pieces.size() > budget.maximum_candidates) { sentryward::work_bounds::Hit(); return {}; }
    return result;
  }

  // Rule (pivot exchange). For finite reals R, P and I and either base,
  //   exp(R + P) = exp(P - I) * exp(R + I).
  // A kernel weight exp(c*s - c*m) carries its running pivot m (a Max node)
  // in the exponent; a reference weight written with max subtraction,
  // exp(s(k) - M), carries the reference's own pivot M as exponent summands
  // that do not depend on the reduced index. The exchange takes the kernel's
  // pivot summands P (Max nodes, products with a Max factor, constants) out of a term and puts the reference's
  // index-invariant summands I, instantiated at this reduction's parameters,
  // in, so that the remaining term can match the reference body; exp(P - I)
  // joins the contribution's coefficient. Nothing is assumed about P or I
  // (neither need be a maximum, nor equal to the other): the identity holds
  // for all finite values, and the coefficient then meets the usual
  // checks of this pattern (independent of every bound index, one common
  // scale for mass and moment, finite and positive, cancelling in the
  // quotient or against the logarithmic output pivot). A masked term
  // select(p, X, 0) exchanges inside X (select(p, f*X', 0) = f*select(p, X', 0)
  // for finite f). O(exponent summands) per target node; the reference
  // invariant is built once per (spec, parameters), O(pattern nodes).
  struct Invariant { Id value; bool base2; Id reduced_sid = invalid; };
  std::map<std::pair<Id, std::vector<Id>>, std::optional<Invariant>> reference_invariants;
  static bool maximum_node(const Node &n) {
    return n.op == "max" || n.op == "masked_max" || n.op == "online_softmax_maximum" ||
           (n.op == "fold" && n.tag == "Max");
  }
  // A Max node, or a product with a Max factor (a pivot scaled by a stored
  // scale, b * max(s)). Which summands count as pivots only steers matching.
  bool pivot_term(Id term) const {
    const auto &n = arena.nodes[term];
    if (maximum_node(n)) return true;
    return n.op == "mul" && n.args.size() <= 8 &&
           std::any_of(n.args.begin(), n.args.end(), [&](Id f) { return maximum_node(arena.nodes[f]); });
  }
  // Whether a pattern subtree refers to slot `axis`. Unknown operators count
  // as referring to it (the summand then stays in the term: still exact).
  bool pattern_uses_slot(Id root, size_t axis) {
    static const std::unordered_set<std::string> plain{
        "const", "read", "readbits", "packedbits", "add", "add_raw", "mul", "max", "select",
        "compare", "exp", "exp2", "recip", "idiv", "imod", "signed", "word_or", "word_shr",
        "word_shl", "extractbits", "infinity", "call"};
    std::vector<Id> todo{root};
    std::unordered_set<Id> seen{root};
    while (!todo.empty()) {
      if (!tick() || seen.size() > 4096) return true;
      const auto &n = checker.patterns.nodes[todo.back()]; todo.pop_back();
      auto refers = [&](size_t j) {
        return j < n.data.size() && n.data[j] >= 0 && n.data[j].denominator() == 1 &&
               n.data[j].numerator().convert_to<size_t>() == axis;
      };
      if (n.op == "slot" || n.op == "affine_slot" || n.op == "derived_coordinate") {
        if (refers(0)) return true;
      } else if (n.op == "affine_param") {
        if (refers(0) || refers(1)) return true;
      } else if (n.op == "coordinate_sum") {
        if (refers(1)) return true;
      } else if (!plain.contains(n.op)) return true;
      for (Id child : n.args) if (seen.insert(child).second) todo.push_back(child);
    }
    return false;
  }
  // The reference body's exponential and its index-invariant summands at
  // the given parameters: I = sum of c_j * t_j over the exponent's summands
  // t_j that do not use the reduced slot (zero when there are none). When
  // the exponent also has summands that use the slot, reduced_sid is the
  // spec of the same body with the invariant summands dropped (same slots,
  // axis, count and domains; no Facts: they are scoped to proved Calls).
  std::vector<Id> exponential_path(Id sid) {
    const auto &patterns = checker.patterns;
    std::vector<Id> path{checker.specs[sid].pattern};
    for (int depth = 0; depth < 4; ++depth) {
      const auto &n = patterns.nodes[path.back()];
      if (n.op == "exp" || n.op == "exp2") return n.args.size() == 1 ? path : std::vector<Id>{};
      Id next = invalid;
      if (n.op == "mul") {
        // The one exponential factor, else the one (masked) Select factor.
        Id exponential_factor = invalid, select_factor = invalid;
        size_t exponentials = 0, selects = 0;
        for (Id child : n.args) {
          const auto &op = patterns.nodes[child].op;
          if (op == "exp" || op == "exp2") { ++exponentials; exponential_factor = child; }
          else if (op == "select") { ++selects; select_factor = child; }
        }
        if (exponentials == 1) next = exponential_factor;
        else if (exponentials == 0 && selects == 1) next = select_factor;
      } else if (n.op == "select" && n.args.size() == 3) {
        auto zero = [&](Id x) { const auto &z = patterns.nodes[x]; return z.op == "const" && z.data[0] == 0; };
        if (zero(n.args[2])) next = n.args[1];
        else if (zero(n.args[1])) next = n.args[2];
      }
      if (next == invalid) return {};
      path.push_back(next);
    }
    const auto &last = patterns.nodes[path.back()];
    return (last.op == "exp" || last.op == "exp2") && last.args.size() == 1 ? path : std::vector<Id>{};
  }
  std::optional<Invariant> reference_invariant(const Call &expected) {
    auto key = std::pair(expected.sid, expected.parameters);
    if (auto found = reference_invariants.find(key); found != reference_invariants.end()) return found->second;
    auto &entry = reference_invariants[key];
    const Spec spec = checker.specs[expected.sid];  // copy: intern_spec below may append
    auto &patterns = checker.patterns;
    const auto path = exponential_path(expected.sid);
    if (path.empty()) return entry;
    const Node exponential = patterns.nodes[path.back()];
    const bool base2 = exponential.op == "exp2";
    const Node sum = patterns.nodes[exponential.args[0]];
    std::vector<std::pair<Id, Q>> summands;
    if (sum.op == "add" && sum.args.size() == sum.data.size())
      for (size_t j = 0; j < sum.args.size(); ++j) summands.emplace_back(sum.args[j], sum.data[j]);
    std::vector<Id> capture(spec.slots, invalid);
    if (expected.parameters.size() + 1 != spec.slots) return entry;
    for (size_t k = 0, j = 0; k < spec.slots; ++k) if (k != spec.axis) capture[k] = expected.parameters[j++];
    std::vector<Id> invariant;
    std::vector<std::pair<Id, Q>> varying;
    for (const auto &[summand, coefficient] : summands) {
      if (!tick()) return entry;
      if (pattern_uses_slot(summand, spec.axis)) { varying.emplace_back(summand, coefficient); continue; }
      Id value = checker.instantiate_body(summand, capture, invalid, /*build_max=*/true);
      if (value == invalid || !arena.nodes[value].facts.finite) return entry;
      invariant.push_back(arena.mul({arena.constant(coefficient), value}));
    }
    const bool split = !invariant.empty() && !varying.empty();
    Id value = arena.add(std::move(invariant));
    if (!arena.nodes[value].facts.finite) return entry;
    Invariant result{value, base2};
    if (split) {
      std::vector<Id> terms;
      for (const auto &[summand, coefficient] : varying)
        terms.push_back(patterns.mul({patterns.constant(coefficient), summand}));
      Id rebuilt = patterns.intern(exponential.op, {patterns.add(std::move(terms))}, exponential.data, exponential.tag);
      for (size_t i = path.size() - 1; i-- > 0;) {
        const Node parent = patterns.nodes[path[i]];
        auto args = parent.args;
        std::replace(args.begin(), args.end(), path[i + 1], rebuilt);
        rebuilt = patterns.intern(parent.op, std::move(args), parent.data, parent.tag);
      }
      result.reduced_sid = checker.intern_spec(rebuilt, spec.slots, spec.axis, spec.count, Facts{}, false, spec.domains);
      ++arena.stats["online_softmax_reference_pivot_splits"];
    }
    entry = result;
    return entry;
  }
  // Rule (score maxima of an exponential reference body). A reference Sum whose body is
  // an exponential (possibly masked or times a value, exponential_path) of c * T(k) + I with exactly one
  // exponent summand T that uses the reduced slot k (c a nonzero constant, I the index-invariant rest) has the
  // score template T: a Call or a read pattern over the Sum's own slots. The derived maximum spec is
  // max_k T(k) over the Sum's slots, axis, count and domains. It is proof vocabulary only (never activated,
  // no Call of it is built): canonical_maximum assigns the opaque maximum of T over [first, first + count)
  // only to a kernel Max whose leaves are proved matches T(key) that cover exactly that interval once, so two
  // spellings of one maximum (different Max trees, Fold binders or lane exchanges over the same keys) become
  // the same node: max over a union is the max of the maxima, for any grouping and order. The symbol is
  // finite because each matched leaf is (its Facts) and the leaves cover the interval exactly. Nothing about
  // the values is assumed, and a pivot only needs to be finite (as the certificate requires). O(pattern nodes).
  // Rule (score maxima of a summed score). An exponent c * T_1(k) + ... + c * T_n(k) + I
  // whose n >= 2 summands that use the reduced slot k all carry the same nonzero coefficient c, each T_j a Call
  // (finite, not a maximum) or a read pattern over the Sum's own slots, has the score template
  // T = T_1 + ... + T_n: the exponent is c * T(k) + I, so T is the score exactly as in the one-summand case
  // above (e.g. a score that is the sum of two dot products, two Calls). The derived
  // maximum spec is max_k T(k); canonical_maximum assigns it only to a kernel Max whose leaves are proved
  // matches of T(key) (sums of the same Calls) covering the interval, as above. Exact for the same reason:
  // max over a union is the max of the maxima, whatever the grouping, the order or the binder variables of the
  // kernel's Max trees and Folds. Only in the score-maxima retry (score_maximum_spec), which runs after the base
  // attempt declined; it does not alter one-summand templates. O(pattern nodes).
  // sum_op: the exponent's own sum operator ("add", or "add_raw" when the pattern's operands carry no finiteness
  // Facts); the template is that operator over the varying summands with coefficient 1 each.
  Id summed_score_template(Id sid, const std::vector<std::pair<Id, Q>> &varying, const std::string &sum_op) {
    auto &patterns = checker.patterns;
    const size_t axis = checker.specs[sid].axis;
    if (varying.size() < 2 || varying.size() > 8 || varying[0].second == 0) return invalid;
    std::vector<Id> terms;
    for (const auto &[term, coefficient] : varying) {
      if (coefficient != varying[0].second) return invalid;
      const Node leaf = patterns.nodes[term];
      if (leaf.op != "call" && leaf.op != "read") return invalid;
      if (leaf.op == "call") {
        if (leaf.data.size() != 1 || leaf.data[0].denominator() != 1 || leaf.data[0] < 0 ||
            leaf.data[0] >= Q(checker.specs.size())) return invalid;
        const Spec &inner = checker.specs[leaf.data[0].numerator().convert_to<Id>()];
        if (inner.maximum || !inner.facts.finite) return invalid;
      }
      if (!pattern_uses_slot(term, axis)) return invalid;
      terms.push_back(term);
    }
    // The same operator over the subsequence of the exponent's own (canonically ordered) operands, built
    // directly: Arena::add would re-sort or fold it, and gives add_raw for pattern operands without Facts.
    Facts facts;
    facts.finite = std::all_of(terms.begin(), terms.end(), [&](Id t) { return patterns.nodes[t].facts.finite; });
    const size_t n = terms.size();
    const Id summed = patterns.intern(sum_op, std::move(terms), std::vector<Q>(n, Q(1)), "", facts);
    ++arena.stats["online_softmax_summed_score_templates"];
    return summed;
  }
  Id score_template(Id sid) {
    const auto &patterns = checker.patterns;
    const auto path = exponential_path(sid);
    if (path.empty()) return invalid;
    const size_t axis = checker.specs[sid].axis;
    const Id exponent = patterns.nodes[path.back()].args[0];
    std::vector<Id> varying;
    std::vector<std::pair<Id, Q>> weighted;
    const std::string sum_op = patterns.nodes[exponent].op;
    if (const auto &sum = patterns.nodes[exponent]; sum.op == "add" && sum.args.size() == sum.data.size()) {
      for (size_t j = 0; j < sum.args.size(); ++j)
        if (pattern_uses_slot(sum.args[j], axis)) { varying.push_back(sum.args[j]); weighted.emplace_back(sum.args[j], sum.data[j]); }
    } else if (sum.op == "add_raw" && sum.args.size() == sum.data.size()) {
      // A raw sum (operands without finiteness Facts): only the summed template reads it; a one-summand
      // exponent of this form has the whole sum as its one varying term.
      for (size_t j = 0; j < sum.args.size(); ++j)
        if (pattern_uses_slot(sum.args[j], axis)) weighted.emplace_back(sum.args[j], sum.data[j]);
      if (weighted.size() >= 2) return summed_score_template(sid, weighted, sum_op);
      varying.push_back(exponent);
    } else varying.push_back(exponent);
    if (varying.size() >= 2) return summed_score_template(sid, weighted, sum_op);
    if (varying.size() != 1) return invalid;
    Id term = varying[0];
    if (const auto &scaled = patterns.nodes[term];
        scaled.op == "mul" && scaled.args.size() == 1 && scaled.data.size() == 1 && scaled.data[0] != 0)
      term = scaled.args[0];
    const auto &leaf = patterns.nodes[term];
    if (leaf.op != "call" && leaf.op != "read") return invalid;
    if (leaf.op == "call") {
      if (leaf.data.size() != 1 || leaf.data[0].denominator() != 1 || leaf.data[0] < 0 ||
          leaf.data[0] >= Q(checker.specs.size())) return invalid;
      const Spec &inner = checker.specs[leaf.data[0].numerator().convert_to<Id>()];
      if (inner.maximum || !inner.facts.finite) return invalid;
    }
    if (!pattern_uses_slot(term, axis)) return invalid;
    return term;
  }
  // The derived maximum spec of the first source (the mass Sum first) with a score template, with that Call's
  // parameters; nothing when it is an active maximum spec already. One spec only: a second spec of the same
  // scores (the moment's, with other slots) would give every leaf two candidate keys.
  std::optional<std::pair<Id, std::vector<Id>>> score_maximum_spec(const std::vector<std::pair<Id, std::vector<Id>>> &sources) {
    for (const auto &[sid, parameters] : sources) {
      const Id term = score_template(sid);
      if (term == invalid) continue;
      const Spec spec = checker.specs[sid];  // copy: intern_spec may append
      const Id derived = checker.intern_spec(term, spec.slots, spec.axis, spec.count, Facts{true, false, false},
                                             true, spec.domains);
      if (checker.active_specs.contains(derived)) return {};
      return std::pair(derived, parameters);
    }
    return {};
  }
  struct Exchange { Id term, factor; };
  std::optional<Exchange> pivot_exchange(Id root, const Call &expected) {
    const Node node = arena.nodes[root];  // copy: the constructors below grow the Arena
    if (node.op == "select" && node.args.size() == 3 && (node.args[1] == arena.zero || node.args[2] == arena.zero)) {
      const bool first = node.args[2] == arena.zero;
      auto inner = pivot_exchange(node.args[first ? 1 : 2], expected);
      if (!inner) return {};
      Id term = first ? arena.select(node.args[0], inner->term, arena.zero) : arena.select(node.args[0], arena.zero, inner->term);
      return Exchange{term, inner->factor};
    }
    Id exponential = invalid;
    std::vector<Id> others;
    if (node.op == "exp" || node.op == "exp2") exponential = root;
    else if (node.op == "mul" && node.data.size() == 1) {
      others.push_back(arena.constant(node.data[0]));
      for (Id child : node.args) {
        const auto &op = arena.nodes[child].op;
        if (op == "exp" || op == "exp2") {
          if (exponential != invalid) return {};
          exponential = child;
        } else others.push_back(child);
      }
    }
    if (exponential == invalid || arena.nodes[exponential].args.size() != 1) return {};
    const bool base2 = arena.nodes[exponential].op == "exp2";
    const Id exponent = arena.nodes[exponential].args[0];
    if (!arena.nodes[exponent].facts.finite) return {};
    // Summands of the exponent; a scaled sum b * (s - m) (the Arena factors a
    // common scale out of the sum) is distributed to b*s - b*m.
    std::vector<std::pair<Id, Q>> summands;
    if (const Node product = arena.nodes[exponent]; product.op == "mul" && product.data.size() == 1) {
      Id sum = invalid;
      std::vector<Id> scale{arena.constant(product.data[0])};
      for (Id factor : product.args) {
        if (arena.nodes[factor].op == "add" && sum == invalid) sum = factor;
        else scale.push_back(factor);
      }
      if (sum != invalid) {
        Id common = arena.mul(std::move(scale));
        for (const auto &[term, coefficient] : arena.terms(sum)) summands.emplace_back(arena.mul({common, term}), coefficient);
      }
    }
    if (summands.empty()) summands = arena.terms(exponent);
    std::vector<Id> rest, pivots;
    for (const auto &[term, coefficient] : summands) {
      if (!tick()) return {};
      // Constant summands move as pivots do (2^(x + log2 448 - m) keeps l in units of 448).
      if (term == arena.one || arena.value(term) || pivot_term(term)) {
        if (!arena.nodes[term].facts.finite) return {};
        pivots.push_back(arena.mul({arena.constant(coefficient), term}));
      } else rest.push_back(arena.mul({arena.constant(coefficient), term}));
    }
    Id invariant = arena.zero;
    if (auto found = reference_invariant(expected); found && found->base2 == base2) invariant = found->value;
    if (pivots.empty() && invariant == arena.zero) return {};
    rest.push_back(invariant);
    pivots.push_back(arena.neg(invariant));
    Id factor = arena.exponential(arena.add(std::move(pivots)), base2);
    if (!arena.nodes[factor].facts.finite || !arena.nodes[factor].facts.pos) return {};
    others.push_back(arena.exponential(arena.add(std::move(rest)), base2));
    ++arena.stats["online_softmax_pivot_exchanges"];
    return Exchange{arena.mul(std::move(others)), factor};
  }
  // The unique (index, coefficient) of a term against the expected body.
  std::optional<std::pair<Id, Id>> unique_match(Id term, const Call &expected, bool &ambiguous) {
    std::optional<std::pair<Id, Id>> unique;
    for (const auto &match : checker.match_term(expected.sid, term, expected.parameters)) {
      if (match.params != expected.parameters || !arena.nodes[match.coef].facts.finite) continue;
      auto candidate = std::pair(match.index, match.coef);
      if (unique && *unique != candidate) { ambiguous = true; return {}; }
      unique = candidate;
    }
    return unique;
  }

  // Whether x is exactly -inf in the extended reals for all values of its operands: the literal -inf; a
  // product k * f_1 * ... * f_n (k > 0) with exactly one factor exactly -inf and every other factor finite
  // and positive; or a sum sum_i c_i x_i whose terms are finite except at least one exactly -inf term, each
  // with a positive coefficient (so no +inf and no NaN arises). Only the literal -inf of the IEEE encoding
  // (0fFF800000) starts it: a finite sentinel (-FLT_MAX, -1e6) is finite and is never read as -inf.
  // O(nodes of the shell), at most 64, depth 8.
  bool exactly_neginf(Id x, unsigned depth = 0) {
    if (depth > 8 || !tick()) return false;
    const auto &n = arena.nodes[x];
    if (arena.neginf(x)) return true;
    if (n.facts.finite || n.args.empty() || n.args.size() > 64) return false;
    if (n.op == "mul" && n.data.size() == 1 && n.data[0] > 0) {
      const auto args = n.args;
      size_t extended = 0;
      for (Id f : args) {
        const auto &facts = arena.nodes[f].facts;
        if (facts.finite && facts.pos) continue;
        if (facts.finite || ++extended > 1 || !exactly_neginf(f, depth + 1)) return false;
      }
      return extended == 1;
    }
    if ((n.op == "add" || n.op == "add_raw") && n.data.size() == n.args.size()) {
      const auto args = n.args; const auto data = n.data;
      size_t extended = 0;
      for (size_t i = 0; i < args.size(); ++i) {
        if (arena.nodes[args[i]].facts.finite) continue;
        if (data[i] <= 0 || !exactly_neginf(args[i], depth + 1)) return false;
        ++extended;
      }
      return extended > 0;
    }
    return false;
  }
  // Rule (-inf-masked keys). A kernel that masks a key by the score -inf (a
  // constant -inf, as `selp(cond, s, -inf)` or a key past the end set to -inf) computes its weight as
  // ex2(c * -inf - c * m) or exp(-inf - m). By the PTX ISA ex2.approx of -Inf is +0, and IEEE exp of -inf
  // is +0; the exponent is -inf exactly when every other summand is finite (the running maximum m is
  // finite, i.e. some key of the row is not masked) and the infinity enters with a positive coefficient
  // (exactly_neginf). Such a weight is the contribution 0 to the mass and, times a finite value, to the
  // moment. Base first (monotone): the base pass runs first; only where it gives no contributions or
  // none at all and it met an exponential of a non-finite exponent, a second pass reads those weights as 0
  // (reduction_pass with neginf_mode). The rest of the certificate is the same: the contributions must still
  // cover the reference reduction completely with one common finite positive scale, so a kernel that masks a
  // key the reference keeps is not proved, and a row whose keys are all masked has no contribution (its
  // maximum is -inf, so no exponent is exactly -inf: -inf - (-inf) is not) and declines. Cost: at most one
  // more pass over the same DAG per declining reduction that met such an exponential.
  MaybeSum reduction(Id root, const Call &expected) {
    neginf_seen = false;
    MaybeSum base = reduction_pass(root, expected);
    if ((base && !base->zero) || exhausted || !neginf_seen) return base;
    ++arena.stats["online_softmax_neginf_key_passes"];
    neginf_mode = true;
    MaybeSum masked;
    try {
      masked = reduction_pass(root, expected);
    } catch (...) {
      neginf_mode = false;
      throw;
    }
    neginf_mode = false;
    if (!masked || masked->zero) { ++arena.stats["online_softmax_neginf_key_declines"]; return base; }
    ++arena.stats["online_softmax_neginf_key_reductions"];
    return masked;
  }

  // The forest stores the multiset until final closure.  Each DAG node is
  // visited once per reference component; binding and concatenation are O(1).
  MaybeSum reduction_pass(Id root, const Call &expected) {
    std::unordered_map<Id, MaybeSum> memo;
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      if (!tick()) return {};
      auto [old, ready] = todo.back(); todo.pop_back();
      if (memo.contains(old)) continue;
      const auto &node = arena.nodes[old];
      if (!ready) {
        todo.emplace_back(old, true);
        for (Id child : node.args)
          if (!memo.contains(child)) todo.emplace_back(child, false);
        continue;
      }
      MaybeSum result;
      if (old == arena.zero) result = SumEntry{true, arena.zero, {}};
      else if (auto call = semantic_call(old);
               call && call->sid == expected.sid && call->parameters == expected.parameters)
        result = contribution(arena.one, whole_domain(expected.sid));
      else if (node.facts.finite) {
        std::optional<std::pair<Id, Id>> unique;
        bool ambiguous = false;
        const auto &pattern = checker.patterns.nodes[checker.specs[expected.sid].pattern];
        const bool exponential_shape = checker.exponential_mode &&
            (node.op == "mul" || node.op == "select" || node.op == "exp" || node.op == "exp2");
        if (pattern.op == node.op || exponential_shape)
          unique = unique_match(old, expected, ambiguous);
        // Pivot exchange (above): only where the term itself has no match.
        std::optional<Exchange> exchanged;
        if (!unique && !ambiguous && exponential_shape)
          if ((exchanged = pivot_exchange(old, expected))) {
            bool exchanged_ambiguous = false;
            if (auto match = unique_match(exchanged->term, expected, exchanged_ambiguous);
                match && !exchanged_ambiguous) {
              unique = std::pair(match->first, arena.mul({match->second, exchanged->factor}));
              ++arena.stats["online_softmax_pivot_exchange_matches"];
            }
          }
        if (unique && !ambiguous)
          result = contribution(unique->second, leaf(unique->first));
        else if (!ambiguous && (node.op == "add" || node.op == "add_raw")) {
          result = SumEntry{true, arena.zero, {}};
          for (size_t i = 0; i < node.args.size() && result; ++i)
            result = joined(result, scaled(memo.at(node.args[i]), arena.constant(node.data[i])));
        } else if (!ambiguous && node.op == "mul") {
          size_t participating = 0, selected = 0;
          for (size_t i = 0; i < node.args.size(); ++i)
            if (memo.at(node.args[i])) { ++participating; selected = i; }
          if (participating == 1) {
            std::vector<Id> factors{arena.constant(node.data[0])};
            for (size_t i = 0; i < node.args.size(); ++i)
              if (i != selected) factors.push_back(node.args[i]);
            result = scaled(memo.at(node.args[selected]), arena.mul(std::move(factors)));
          }
        } else if (!ambiguous && node.op == "select" && node.args.size() == 3) {
          // A conditional rescale changes the common coefficient, not the
          // contribution domain. Require the exact same persistent pieces
          // and rational weights in both arms; cardinality alone is unsafe.
          const Id predicate = node.args[0];
          const auto when_true = memo.at(node.args[1]);
          const auto when_false = memo.at(node.args[2]);
          if (when_true && when_false) {
            if (when_true->zero && when_false->zero)
              result = SumEntry{true, arena.zero, {}};
            else if (!when_true->zero && !when_false->zero &&
                     when_true->pieces == when_false->pieces) {
              result = *when_true;
              // The rules of canonicalize_pivots on the rescale's own coefficient select: a vote that
              // skips the rescale when no maximum changed leaves select(v, exp2(-c m), exp2(-c M)) with
              // v = 0 forcing M = m (equal_under_vote_arm), so the coefficient is its first arm.
              Id coefficient = arena.select(predicate, when_true->coefficient, when_false->coefficient);
              if (Id arm = equal_under_vote_arm(coefficient); arm != invalid) coefficient = arm;
              else if (Id same = agreeing_select_arm(coefficient); same != invalid) coefficient = same;
              result->coefficient = checker.canonical_coefficient(coefficient);
            }
          }
        } else if (!ambiguous && node.op == "fold" && node.tag == "Sum" &&
                   node.args.size() == 2 && node.data.size() == 2) {
          Id variable = node.data[0].numerator().convert_to<Id>();
          Z count = node.data[1].numerator();
          if (count == 0) result = memo.at(node.args[0]);
          else if (count > 0) {
            MaybeSum body = memo.at(node.args[1]);
            if (body && !body->zero) {
              if (arena.depends(body->coefficient, variable) ||
                  std::any_of(expected.parameters.begin(), expected.parameters.end(),
                              [&](Id parameter) { return arena.depends(parameter, variable); })) body.reset();
              else for (auto &[weight, piece] : body->pieces) piece = bind(piece, variable, count);
            }
            result = joined(memo.at(node.args[0]), body);
          }
        }
      }
      // Rule (-inf-masked keys, above): only where the base reading of this node gave nothing.
      if (!result && (node.op == "exp" || node.op == "exp2") && node.args.size() == 1 &&
          !arena.nodes[node.args[0]].facts.finite) {
        if (!neginf_mode) neginf_seen = true;
        else if (exactly_neginf(node.args[0])) {
          result = SumEntry{true, arena.zero, {}};
          ++arena.stats["online_softmax_neginf_key_weights"];
        }
      }
      memo.emplace(old, std::move(result));
    }
    return exhausted ? MaybeSum{} : memo.at(root);
  }

  Id guarded_mass(Id root) {
    const auto &node = arena.nodes[root];
    if (node.op != "select" || node.args.size() != 3) return root;
    const auto arms = node.args;
    if (arena.nodes[arms[0]].op != "compare") return root;
    // The tested mass is the selected value, not necessarily an operand of
    // the canonical predicate (x+1 != 0 can normalize to x != -1).
    if (arms[2] == arena.one && arms[0] == arena.compare("ne", arms[1], arena.zero)) return arms[1];
    if (arms[1] == arena.one && arms[0] == arena.compare("eq", arms[2], arena.zero)) return arms[2];
    return root;
  }
  // The uniform weight with which the contributions cover [0, count), the
  // free coordinates fixed by `assignment` (bounded_boxes).
  std::optional<Q> uniform_cover(const SumEntry &sum, const Z &count, const std::map<Id, Q> *assignment) {
    Z denominator = 1;
    for (const auto &[weight, piece] : sum.pieces)
      denominator = denominator / boost::multiprecision::gcd(denominator, weight.denominator()) * weight.denominator();
    std::vector<Box> combined;
    Z mass = 0;
    for (const auto &[weight, piece] : sum.pieces) {
      auto boxes = bounded_boxes(piece, assignment);
      if (!boxes) return {};
      Z multiplier = weight.numerator() * (denominator / weight.denominator());
      for (auto &box : *boxes) {
        box.mult *= multiplier;
        Z size = box.mult; for (const auto &[stride, n] : box.axes) size *= n;
        mass += size; combined.push_back(std::move(box));
      }
    }
    // Exact generating-polynomial identity proves every coordinate has the
    // same total weight. Total cardinality alone would not reject gaps.
    Q uniform(mass, denominator * count);
    if (uniform == 0) return {};
    Z extra = uniform.denominator() / boost::multiprecision::gcd(denominator, uniform.denominator());
    for (auto &box : combined) box.mult *= extra;
    denominator *= extra;
    Z multiplicity = uniform.numerator() * (denominator / uniform.denominator());
    if (!cover_boxes(combined, count, arena, multiplicity)) return {};
    return uniform;
  }
  bool complete(SumEntry &sum, Id sid) {
    if (sum.zero || sum.pieces.empty() || exhausted) return false;
    const Z count = checker.specs[sid].count;
    if (count <= 0) return false;
    auto uniform = uniform_cover(sum, count, nullptr);
    // Rule (coverage by cases on a free coordinate), as for maximum domains
    // (case_split_cover): contributions whose indices depend on a free output
    // coordinate v (a lane's own keys, 2v + 8k + c) cover the reduction
    // domain with the same uniform weight for every value of v in its finite
    // domain. Each contribution is a proved identity in v, so for every v the
    // sum is that weight times the reference reduction. At most 64 cases.
    if (!uniform && !exhausted) {
      std::vector<Id> free;
      for (const auto &[weight, piece] : sum.pieces) {
        auto part = free_coordinates(piece);
        if (!part) return false;
        for (Id v : *part) if (std::find(free.begin(), free.end(), v) == free.end()) free.push_back(v);
      }
      auto cases = coordinate_cases(free, {});
      if (!cases) return false;
      for (const auto &assignment : *cases) {
        auto part = uniform_cover(sum, count, &assignment);
        if (!part || (uniform && *uniform != *part)) return false;
        uniform = part;
      }
      if (uniform) ++arena.stats["online_softmax_coverage_case_proofs"];
    }
    if (!uniform) return false;
    sum.coefficient = arena.mul({sum.coefficient, arena.constant(*uniform)});
    ++arena.stats["weighted_reduction_coverage_proofs"];
    return true;
  }

  // base2: the pivot is in base-2 units (output = log(mass) + ln 2 * pivot for the ideal_lse tail
  // against a natural-log reference, log2(mass) + pivot against a base-2 reference).
  struct LogProjection { Id mass, pivot; bool base2; };
  std::optional<LogProjection> logarithmic_projection(Id root, bool base2_reference) {
    const auto &node = arena.nodes[root];
    if (!base2_reference && node.op == "ideal_lse" && node.tag == "ptx_lg2_f32" &&
        node.args.size() == 2 && node.data.empty())
      return LogProjection{node.args[0], node.args[1], true};
    // A small additive projection keeps the ordinary natural-log identity
    // available without any compiler constant interpretation. Under the case hypothesis D > 0 the kernel's
    // log of its mass c * D is not finite by its Facts (D is only nonnegative), so its sum is a raw Add with
    // the same operands and coefficients; it is read the same way (the checks below are the same).
    if ((node.op != "add" && !(node.op == "add_raw" && positive_by_case != invalid)) || node.args.size() > 8 ||
        node.args.size() != node.data.size()) return {};
    Id mass = invalid;
    std::vector<Id> pivot_terms;
    // Copy before constructing any arena nodes.
    auto args = node.args; auto coefficients = node.data;
    for (size_t i = 0; i < args.size(); ++i) {
      if (!tick()) return {};
      const auto &term = arena.nodes[args[i]];
      if (term.op == (base2_reference ? "log2" : "log")) {
        if (mass != invalid || coefficients[i] != 1 || term.args.size() != 1) return {};
        mass = term.args[0];
      } else pivot_terms.push_back(arena.mul({arena.constant(coefficients[i]), args[i]}));
    }
    if (mass == invalid) return {};
    return LogProjection{mass, arena.add(std::move(pivot_terms)), base2_reference};
  }
  // Rule (base-2 log-sum-exp). A reference log2(D) is log(D) / ln 2, so against a kernel
  // log2(S) + P, where S = c * D is proved below (complete coverage, c finite and positive), the
  // output is log2(D) + log2(c) + P: equal exactly when c * 2^P = 1, the same cancellation check as
  // the natural form with base-2 pivot. Exact over the reals for D > 0 (the mass witness below).
  std::optional<OnlineSoftmaxProof> prove_logarithmic(Id reference, Id kernel) {
    const auto &left = arena.nodes[reference];
    if ((left.op != "log" && left.op != "log2") || left.args.size() != 1) return {};
    const bool base2_reference = left.op == "log2";
    auto denominator = semantic_call(left.args[0]);
    if (!denominator || !checker.active_specs.contains(denominator->sid)) return {};
    const auto &ds = checker.specs[denominator->sid];
    if (!score_mode) score_sources = {{denominator->sid, denominator->parameters}};
    // A masked exponential is only nonnegative pointwise. Strict positivity
    // belongs to this actual complete reduction, proved by its scoped witness,
    // not to every term or every instantiation of the reference Spec.
    const auto &mass_facts = arena.nodes[left.args[0]].facts;
    if (ds.maximum || ds.count <= 0 || !ds.facts.finite || !ds.facts.nn || !mass_facts.finite) return {};
    // Copied before the projection below grows the Arena.
    const Id mass_call = left.args[0];
    const bool mass_positive = mass_facts.pos, mass_nonnegative = mass_facts.nn;
    if (!mass_positive && mass_call != positive_by_case) {
      if (positive_by_case != invalid || !mass_nonnegative) return {};
      return prove_by_denominator_cases(reference, kernel, mass_call);
    }
    auto right = logarithmic_projection(kernel, base2_reference);
    if (!right) return {};
    ++arena.stats["online_softmax_pattern_attempts"];
    ++arena.stats["online_softmax_lse_attempts"];
    if (base2_reference) ++arena.stats["online_softmax_base2_lse_attempts"];
    auto decline = [&](const char *reason) -> std::optional<OnlineSoftmaxProof> {
      last_failure = exhausted ? "budget_exhausted" : reason;
      ++arena.stats["online_softmax_pattern_declined"];
      ++arena.stats["online_softmax_decline_" + last_failure];
      return {};
    };
    auto rewritten = canonicalize_pivots(kernel);
    if (!rewritten) return decline("pivot_domains");
    right = logarithmic_projection(*rewritten, base2_reference);
    if (!right) return decline("lse_projection");
    if (!arena.nodes[right->pivot].facts.finite) return decline("lse_pivot_not_finite");
    auto mass = reduction(guarded_mass(right->mass), *denominator);
    if (!mass || mass->zero) return decline("mass_contributions");
    if (!complete(*mass, denominator->sid)) return decline("mass_coverage");
    if (!arena.nodes[mass->coefficient].facts.finite || !arena.nodes[mass->coefficient].facts.pos)
      return decline("scale_not_positive_finite");
    // Complete nonempty coverage of a strictly positive reference mass and a
    // finite positive coefficient proves mass > 0, including the supported
    // mass==0 guard. The exp2 form uses the scoped ideal_lse tail's exact
    // semantic ln(mass)+ln(2)*pivot, not a rational approximation to ln(2).
    Id inverse_scale = right->base2 ? arena.exp2(right->pivot) : arena.exp(right->pivot);
    if (checker.exponential_mode ? !checker.scalar.equal(arena.mul({mass->coefficient,inverse_scale}),arena.one) : arena.mul({mass->coefficient, inverse_scale}) != arena.one)
      return decline("lse_scale_not_cancelled");
    ++arena.stats["online_softmax_pattern_proofs"];
    ++arena.stats["online_softmax_lse_proofs"];
    if (base2_reference) ++arena.stats["online_softmax_base2_lse_proofs"];
    OnlineSoftmaxProof proof{reference, invalid, denominator->sid,
                             mass->coefficient, {}, denominator->parameters,
                             visits, made_pieces};
    proof.logarithmic = true; proof.base2_pivot = right->base2; proof.pivot = right->pivot;
    return proof;
  }

  // Rule (zero-denominator case split, zero_denominator_split.hpp). The reference
  // mass D (the Call of the quotient N / D or of the logarithm log D) is finite and nonnegative but not proved
  // positive, so the reference is 0/0 (log 0) where D = 0. Case D > 0: the kernel with its maxima that are
  // finite there replaced by finite views (ZeroDenominatorCases::finite_maxima), normalized, is proved by this
  // pattern with D > 0 as the case hypothesis (positive_by_case). Case D = 0 (every mask condition of D false):
  // both sides take the same non-finite IEEE value (ZeroDenominatorCases::special_values): NaN for the
  // quotient, -inf for the logarithm. Both cases must hold; otherwise the family stays unproved. Complete
  // reduction equalities recorded under the hypothesis are dropped (they are not reused by later families).
  std::optional<OnlineSoftmaxProof> prove_by_denominator_cases(Id reference, Id kernel, Id mass) {
    ++arena.stats["zero_denominator_case_split_attempts"];
    auto decline = [&](const std::string &reason, const std::string &detail = "") -> std::optional<OnlineSoftmaxProof> {
      last_failure = "zero_denominator_case_split: " + reason + (detail.empty() ? "" : " (" + detail + ")");
      ++arena.stats["zero_denominator_case_split_declines"];
      ++arena.stats["zero_denominator_case_split_decline_" + reason];
      return {};
    };
    ZeroDenominatorCases cases(checker);
    // D's instances read input elements by node identity: only reads that exist already (the kernel's own reads
    // of those elements); no reads are created for the case split, so other routes see the same Arena.
    if (!cases.masks(mass)) return decline(cases.last_failure, cases.first_other_leaf);
    const Id rewritten = cases.finite_maxima(kernel);
    if (rewritten == invalid) return decline(cases.exhausted_work() ? "work_bound" : "finite_maxima");
    arena.stats["zero_denominator_finite_maxima"] += cases.covered_maxima;
    arena.stats["zero_denominator_maxima_not_finite_where_the_denominator_is_positive"] += cases.uncovered_maxima;
    if (cases.uncovered_maxima && cases.nonfinite_maximum_remains(rewritten))
      return decline(cases.exhausted_work() ? "work_bound" : "kernel_maximum_not_finite_where_the_denominator_is_positive",
                     "finite maxima " + std::to_string(cases.covered_maxima) + ", other maxima " +
                         std::to_string(cases.uncovered_maxima) + "; other leaf " + cases.first_other_leaf);
    const auto equalities = checker.complete_reduction_equalities.size();
    std::optional<OnlineSoftmaxProof> proof;
    positive_by_case = mass;
    try {
      proof = prove_attempt(reference, rewritten == kernel ? kernel : checker.normalize(rewritten));
    } catch (...) {
      positive_by_case = invalid;
      checker.complete_reduction_equalities.resize(equalities);
      throw;
    }
    positive_by_case = invalid;
    checker.complete_reduction_equalities.resize(equalities);
    if (!proof)
      return decline(cases.uncovered_maxima ? "kernel_maximum_not_finite_where_the_denominator_is_positive"
                                            : "positive_denominator_case_not_proved",
                     (last_failure.empty() ? std::string("no_proof") : last_failure) + "; finite maxima " +
                         std::to_string(cases.covered_maxima) + ", other maxima " + std::to_string(cases.uncovered_maxima) +
                         "; mask " + cases.first_mask + "; other condition " + cases.first_other_condition +
                         "; other leaf " + cases.first_other_leaf);
    if (!cases.special_values(reference, kernel))
      return decline(cases.last_failure, std::string("reference ") + ZeroDenominatorCases::name(cases.reference_class) +
                                             ", kernel " + ZeroDenominatorCases::name(cases.kernel_class) +
                                             (cases.first_unknown.empty() ? "" : "; first unknown " + cases.first_unknown));
    ++arena.stats["zero_denominator_case_split_proofs"];
    if (cases.reference_class == ZeroDenominatorCases::NaN) ++arena.stats["zero_denominator_both_nan_cases"];
    else ++arena.stats["zero_denominator_same_infinity_cases"];
    return proof;
  }

public:
  std::string last_failure;
  explicit OnlineSoftmaxPattern(Checker &owner, OnlineSoftmaxBudget limits = {})
      : checker(owner), arena(owner.arena), budget(limits) {
    // Route bounds (work_bounds): nodes, pieces, specs and candidates at the comparison round's scale.
    budget.nodes = sentryward::work_bounds::RouteBound(budget.nodes);
    budget.pieces = sentryward::work_bounds::RouteBound(budget.pieces);
    budget.maximum_specs = sentryward::work_bounds::RouteBound(budget.maximum_specs);
    budget.maximum_candidates = sentryward::work_bounds::RouteBound(budget.maximum_candidates);
  }

  // Call after normalize(reference, true) and normalize(optimized), while the
  // corresponding reference specs remain active.  This never normalizes a new
  // reference, changes active specs, or installs assumptions.  Failed attempts
  // leave both caller roots unchanged.
  // Base first (monotone): the base attempt runs first; only where it declines without exhausting its
  // route bound and the reference Sums supply a score template that is not an active maximum spec, the same
  // attempt runs once more with the derived maximum specs (score_template). A proof of either attempt is final.
  // Cost: at most one more attempt per declining family whose reference has such a Sum.
  // Rule (lane cover of a warp ballot, lane_cover_forces): where both attempts above
  // declined, the base attempt did not exhaust its route bound, and an attempt met a ballot's zero test that
  // forces() could not read, the base attempt runs once more with lane_cover_mode on. A proof is final.
  // Rule (additive mass term): a reference denominator E + D, D a sum reduction Call and E one further term
  // that is finite and positive (an attention sink exp(s_h)), as (D, E); nullopt otherwise.
  std::optional<std::pair<Call, Id>> additive_mass(Id denominator) const {
    const auto &n = arena.nodes[denominator];
    if (n.op != "add" || n.args.size() != 2 || n.data.size() != 2 || n.data[0] != 1 || n.data[1] != 1) return {};
    for (unsigned j = 0; j < 2; ++j) {
      auto call = semantic_call(n.args[j]);
      const Id extra = n.args[1 - j];
      const auto &f = arena.nodes[extra].facts;
      if (!call || semantic_call(extra) || !f.finite || !f.pos) continue;
      return std::pair(*call, extra);
    }
    return {};
  }
  // The kernel mass M = t + rest whose one term t reads the inputs of E (the only term of M that does), as
  // (rest, t / E); nullopt when no term or several terms do. t / E is exact: E is finite and positive.
  std::optional<std::pair<Id, Id>> split_additive_term(Id mass, Id extra) {
    const auto &n = arena.nodes[mass];
    if (n.op != "add" || n.args.size() < 2 || n.args.size() != n.data.size() || n.args.size() > 64) return {};
    std::unordered_set<Id> leaves;
    {
      std::vector<Id> todo{extra};
      std::unordered_set<Id> seen{extra};
      while (!todo.empty()) {
        if (!tick() || seen.size() > 256) return {};
        const Id id = todo.back(); todo.pop_back();
        const auto &x = arena.nodes[id];
        if (x.op == "read" || x.op == "readbits" || x.op == "packedbits") { leaves.insert(id); continue; }
        for (Id y : x.args) if (seen.insert(y).second) todo.push_back(y);
      }
    }
    if (leaves.empty()) return {};
    const auto reads_extra = [&](Id root) -> std::optional<bool> {
      std::vector<Id> todo{root};
      std::unordered_set<Id> seen{root};
      while (!todo.empty()) {
        if (!tick() || seen.size() > 4096) return {};
        const Id id = todo.back(); todo.pop_back();
        if (leaves.contains(id)) return true;
        if (arena.nodes[id].op == "fold") continue;  // a Fold body reads per key, not the sink's own input
        for (Id y : arena.nodes[id].args) if (seen.insert(y).second) todo.push_back(y);
      }
      return false;
    };
    const auto args = n.args; const auto data = n.data;
    size_t found = args.size();
    for (size_t j = 0; j < args.size(); ++j) {
      const auto r = reads_extra(args[j]);
      if (!r) return {};
      if (!*r) continue;
      if (found != args.size()) return {};
      found = j;
    }
    if (found == args.size()) return {};
    std::vector<Id> rest;
    for (size_t j = 0; j < args.size(); ++j)
      if (j != found) rest.push_back(arena.mul({arena.constant(data[j]), args[j]}));
    const Id ratio = arena.mul({arena.constant(data[found]), args[found], arena.recip(extra)});
    return std::pair(arena.add(std::move(rest)), ratio);
  }

  std::optional<OnlineSoftmaxProof> prove(Id reference, Id kernel) {
    auto proof = prove_unsplit(reference, kernel);
    if (proof || exhausted) return proof;
    // Rule (additive mass term): only after every attempt above declined, and only for a reference quotient
    // whose denominator is E + D (the base attempts decline it at once: their denominator must be a Call).
    const auto left = quotient(reference);
    if (!left || !additive_mass(left->denominator)) return proof;
    const std::string failure = last_failure;
    ++arena.stats["online_softmax_additive_mass_attempts"];
    sink_mode = true;
    try {
      proof = prove_unsplit(reference, kernel);
    } catch (...) {
      sink_mode = false;
      throw;
    }
    sink_mode = false;
    if (proof) { ++arena.stats["online_softmax_additive_mass_proofs"]; return proof; }
    ++arena.stats["online_softmax_additive_mass_declines"];
    last_failure = failure + (failure.empty() ? "" : "; ") + "additive mass term: " +
                   (last_failure.empty() ? std::string("no_attempt") : last_failure);
    return proof;
  }

  std::optional<OnlineSoftmaxProof> prove_unsplit(Id reference, Id kernel) {
    score_sources.clear();
    lane_cover_seen = false;
    auto proof = prove_attempt(reference, kernel);
    if (proof || exhausted) return proof;
    const std::string base_failure = last_failure;
    std::string failure = base_failure;
    std::optional<std::pair<Id, std::vector<Id>>> derived;
    // One attempt with the derived maximum spec (score) and/or lane cover; a proof is final.
    const auto attempt = [&](bool score, bool lane) {
      score_mode = score; lane_cover_mode = lane;
      if (score) {
        score_spec = derived->first; score_parameters = derived->second;
        summed_score = checker.patterns.nodes[checker.specs[score_spec].pattern].op == "add";
      }
      const auto reset = [&] { score_mode = false; lane_cover_mode = false; summed_score = false; score_spec = invalid; score_parameters.clear(); };
      try {
        proof = prove_attempt(reference, kernel);
      } catch (...) {
        reset();
        throw;
      }
      reset();
    };
    if (!score_sources.empty() && checker.exponential_mode) {
      const auto sources = score_sources;
      if ((derived = score_maximum_spec(sources))) {
        ++arena.stats["online_softmax_score_maximum_attempts"];
        attempt(true, false);
        if (proof) { ++arena.stats["online_softmax_score_maximum_proofs"]; return proof; }
        ++arena.stats["online_softmax_score_maximum_declines"];
        failure = base_failure + "; score maxima: " + (last_failure.empty() ? std::string("no_attempt") : last_failure);
      }
    }
    last_failure = failure;
    if (!lane_cover_seen) return proof;
    // The lane-cover retry: with the base maximum specs, then (where a derived spec exists) with it as well.
    for (const bool score : {false, true}) {
      if (score && !derived) break;
      ++arena.stats["online_softmax_lane_cover_attempts"];
      attempt(score, true);
      if (proof) { ++arena.stats["online_softmax_lane_cover_attempt_proofs"]; return proof; }
      ++arena.stats["online_softmax_lane_cover_attempt_declines"];
      failure += std::string("; lane cover") + (score ? " with score maxima: " : ": ") +
                 (last_failure.empty() ? std::string("no_attempt") : last_failure);
    }
    last_failure = failure;
    return proof;
  }

private:
  std::optional<OnlineSoftmaxProof> prove_attempt(Id reference, Id kernel) {
    visits = made_pieces = 0; exhausted = false; last_failure.clear();
    certified_maxima.clear();
    if (arena.nodes[reference].op == "log" || arena.nodes[reference].op == "log2") return prove_logarithmic(reference, kernel);
    auto left = quotient(reference), right = quotient(kernel);
    if (!left || !right) return {};
    auto numerator = semantic_call(left->numerator), denominator = semantic_call(left->denominator);
    // The additive mass term E of the reference denominator E + D (sink_mode only), else invalid.
    Id extra = invalid;
    if (sink_mode) {
      const auto split = additive_mass(left->denominator);
      if (denominator || !split) return {};
      denominator = split->first;
      extra = split->second;
    }
    if (!numerator || !denominator || !checker.active_specs.contains(numerator->sid) ||
        !checker.active_specs.contains(denominator->sid)) return {};
    const auto &ns = checker.specs[numerator->sid], &ds = checker.specs[denominator->sid];
    if (!score_mode) score_sources = {{denominator->sid, denominator->parameters}, {numerator->sid, numerator->parameters}};
    const auto &mass_facts = arena.nodes[left->denominator].facts;
    if (ns.maximum || ds.maximum || ns.count <= 0 || ns.count != ds.count ||
        !ns.facts.finite || !arena.nodes[left->numerator].facts.finite || !ds.facts.finite || !ds.facts.nn ||
        !mass_facts.finite) return {};
    if (!mass_facts.pos && left->denominator != positive_by_case) {
      if (positive_by_case != invalid || !mass_facts.nn) return {};
      const Id mass_call = left->denominator;
      return prove_by_denominator_cases(reference, kernel, mass_call);
    }
    ++arena.stats["online_softmax_pattern_attempts"];
    auto decline = [&](const char *reason) -> std::optional<OnlineSoftmaxProof> {
      last_failure = exhausted ? "budget_exhausted" : reason;
      ++arena.stats["online_softmax_pattern_declined"];
      ++arena.stats["online_softmax_decline_" + last_failure];
      return {};
    };
    auto rewritten = canonicalize_pivots(kernel);
    if (!rewritten) return decline("pivot_domains");
    right = quotient(*rewritten);
    if (!right) return decline("output_projection");
    // Rule (reference pivot split): a reference written with max subtraction
    // has N = exp(I) * N' and D = exp(I) * D', where I is the same instantiated
    // index-invariant exponent part of both bodies (finite) and N', D' are the
    // sums of the bodies without it (reference_invariant). Pulling a factor
    // that does not depend on the summation index out of a finite sum is exact,
    // and N/D = N'/D'. From D > 0 finite and N finite (checked above on the
    // actual Calls) D' > 0 and N' are finite: scoped facts of these Calls only.
    Id expected_output = reference;
    // Not under the case hypothesis D > 0: the split installs positivity of the reduced Call as a scoped
    // fact of the Checker, which outlives this attempt.
    if (checker.exponential_mode && positive_by_case == invalid && extra == invalid) {
      auto ni = reference_invariant(*numerator), di = reference_invariant(*denominator);
      if (ni && di && ni->reduced_sid != invalid && di->reduced_sid != invalid &&
          ni->value == di->value && ni->base2 == di->base2) {
        checker.scoped_call_facts.emplace(std::pair(di->reduced_sid, denominator->parameters), Facts{true, true, true});
        checker.scoped_call_facts.emplace(std::pair(ni->reduced_sid, numerator->parameters), Facts{true, false, false});
        numerator = Call{ni->reduced_sid, numerator->parameters};
        denominator = Call{di->reduced_sid, denominator->parameters};
        expected_output = arena.mul({checker.call(numerator->sid, numerator->parameters),
                                 arena.recip(checker.call(denominator->sid, denominator->parameters))});
        ++arena.stats["online_softmax_reference_pivot_split_proofs_attempted"];
      }
    }
    // Additive mass term: the kernel mass is t + rest, t the one term that reads E's inputs; rest is the
    // contributions of D, and t / E must be the same coefficient (below), so the kernel mass is c (D + E).
    Id kernel_mass = guarded_mass(right->denominator), extra_ratio = invalid;
    if (extra != invalid) {
      const auto parts = split_additive_term(kernel_mass, extra);
      if (!parts) return decline("additive_term");
      kernel_mass = parts->first;
      extra_ratio = parts->second;
    }
    auto mass = reduction(kernel_mass, *denominator);
    if (!mass || mass->zero) return decline("mass_contributions");
    auto moment = reduction(right->numerator, *numerator);
    if (!moment || moment->zero) return decline("moment_contributions");
    if (!complete(*mass, denominator->sid)) return decline("mass_coverage");
    if (!complete(*moment, numerator->sid)) return decline("moment_coverage");
    if (!checker.equal_coefficients(mass->coefficient,moment->coefficient)) return decline("different_scales");
    if (!arena.nodes[mass->coefficient].facts.finite || !arena.nodes[mass->coefficient].facts.pos)
      return decline("scale_not_positive_finite");
    if (extra != invalid && !checker.equal_coefficients(mass->coefficient, extra_ratio))
      return decline("additive_term_scale");
    // Positivity of this complete, nonempty exponential mass proves the guard
    // (if present) selects the mass.  The same finite nonzero factor cancels.
    // Under the case hypothesis D > 0 (D not positive by its facts), the reference is the quotient of the
    // two Calls themselves (no pivot split above): with mass = c * D and moment = c * N for one finite
    // positive c, the kernel's quotient is c N / (c D) = N / D, the reference, wherever D > 0.
    if (positive_by_case != invalid) {
      // quotient() read the reference as mul[1](N, recip(D)) exactly: one Call factor and the reciprocal.
      const auto &shape = arena.nodes[reference];
      if (expected_output != reference || left->denominator != positive_by_case || shape.data.size() != 1 ||
          shape.data[0] != 1 || shape.args.size() != 2 || semantic_call(left->numerator)->sid != numerator->sid)
        return decline("case_reference_not_a_quotient_of_calls");
    } else if (extra != invalid) {
      // The kernel's quotient is c N / (c D + t) with t = c E: c N / (c (D + E)), D + E the reference's own
      // denominator node. Compared with the reference exactly as the plain case below.
      if (!checker.exponential_mode || !checker.scalar.equal(expected_output, arena.divide(
              arena.mul({moment->coefficient, checker.call(numerator->sid, numerator->parameters)}),
              arena.mul({mass->coefficient, left->denominator}))))
        return decline("ep_output_projection");
    } else if(checker.exponential_mode && !checker.scalar.equal(expected_output,arena.divide(
       arena.mul({moment->coefficient,checker.call(numerator->sid,numerator->parameters)}),
       arena.mul({mass->coefficient,checker.call(denominator->sid,denominator->parameters)}))))return decline("ep_output_projection");
    ++arena.stats["online_softmax_pattern_proofs"];
    return OnlineSoftmaxProof{reference, numerator->sid, denominator->sid,
                             mass->coefficient, numerator->parameters, denominator->parameters,
                             visits, made_pieces};
  }
};
} // namespace rg
