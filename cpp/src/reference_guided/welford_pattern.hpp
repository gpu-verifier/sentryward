#pragma once
#include "checker.hpp"
#include "importer.hpp"
#include "variance_definedness.hpp"
#include <algorithm>

namespace rg {
// A fixed ideal-real Welford certificate. This does not make a kernel-name or
// output-count assumption. The reference supplies the input recipe/domain;
// raw weighted means supply a checked merge tree; its local M2 corrections
// must exactly account for the optimized expression before a proof is issued.
struct WelfordPatternPass {
  Importer &reference_side, &kernel_side;
  Arena &arena;
  J receipt = J::object();
  using Env = Importer::Env;
  static constexpr size_t max_work = 500000, max_candidates = 64;
  static constexpr unsigned max_depth = 128;
  struct Miss {};
  struct Axis { Id var; Z count; };
  struct Reduction {
    Edge body;
    Env env;
    std::vector<Axis> axes;
    Z count = 1;
    explicit Reduction(Edge e, Env v) : body(std::move(e)), env(std::move(v)) {}
  };
  struct Recipe {
    std::string tag;
    std::vector<Id> fixed;
    // A positive entry means this canonical read coordinate is reduced.
    std::vector<Z> extents;
    Z count = 1;
    bool operator==(const Recipe &o) const {
      return tag == o.tag && fixed == o.fixed && extents == o.extents && count == o.count;
    }
  };
  enum Projection { Mean, Variance, Std, InvStd };
  // scale: the reference's factor on M2 = sum (x - mean)^2 (1/count for the biased variance, 1/(count - c)
  // for a correction c, or any other positive constant the reference multiplies by); unused for Mean.
  struct Spec { Recipe recipe; Projection projection = Mean; Id epsilon = invalid; Q scale = 0; };
  struct State {
    Z count;
    Id mean, first = invalid, second = invalid, index = invalid;
    // One valid local contribution to M2; children retain theirs persistently.
    Id correction = invalid;
    // A two-pass leaf: the sample indices of a block whose mean is the flat mean of
    // exactly these samples; its M2 is sum_i (x_i - mean)^2 (moment() finds those squares).
    std::vector<Z> block;
  };
  struct Scale {
    Edge core;
    Q coefficient;
    Scale(Edge e, Q q) : core(std::move(e)), coefficient(std::move(q)) {}
  };
  using Quadratic = std::map<std::vector<Id>, Q>;
  Env outenv;
  std::optional<Spec> spec;
  std::deque<State> states;
  std::map<std::tuple<Id, std::string, Z>, Id> state_cache;
  std::map<std::pair<Id, std::string>, Scale> scale_cache;
  std::map<Id, std::pair<Id, Q>> primitive_cache;
  std::unordered_map<Id, std::optional<std::vector<Z>>> sample_cache;
  Id m2_target = invalid;
  size_t work = 0, local_merges = 0, local_updates = 0, next_domain = 0;

  ExponentialPolynomial *scalar_engine = nullptr;
  WelfordPatternPass(Importer &reference, Importer &kernel, ExponentialPolynomial *ep=nullptr) : reference_side(reference), kernel_side(kernel), arena(reference.arena), scalar_engine(ep) {}
  static Edge raw(Id n) { return Edge(J{{"node", n}}); }
  void tick() {
    arena.check();
    if (sentryward::work_bounds::Over(++work, max_work)) { ++arena.stats["welford_work_bound_misses"]; throw Miss{}; }
  }
  static bool arithmetic(const RawNode &n, const char *name, size_t arity) {
    return n.kind == "Operation" && n.name == name && floating(n.type) &&
           (n.attributes.empty() || n.attributes == "ideal_arithmetic") && n.operands.size() == arity;
  }
  Id scalar(Importer &im, const Edge &e, const Env &env) {
    tick();
    return im.edge(im.import(e.node, env), e);
  }
  Id scalar(const Edge &e) { return scalar(kernel_side, e, outenv); }
  Reduction reduction(Edge e, const Env &base) {
    Reduction r(e, base);
    std::set<Id> levels;
    while (reference_side.raw_nodes.at(r.body.node).kind == "Fold") {
      tick();
      const auto &n = reference_side.raw_nodes.at(r.body.node);
      if (!r.body.conversion.empty() || !floating(n.type) || n.reducer != "Sum" || n.count == 0 ||
          n.operands.size() != 2 || !levels.insert(n.level).second || r.axes.size() == 4 ||
          scalar(reference_side, n.operands[0], r.env) != arena.zero) throw Miss{};
      Id v = n.count == 1 ? arena.zero :
          arena.var("welford:domain:" + std::to_string(next_domain++) + ":" + std::to_string(n.level),
                0, Q(n.count) - Q(1));
      r.env[n.level] = v;
      r.axes.push_back({v, Z(n.count)});
      r.count *= n.count;
      r.body = n.operands[1];
    }
    if (r.axes.empty()) throw Miss{};
    return r;
  }
  Recipe recipe(const Reduction &r, const Edge &sample) {
    Id value = scalar(reference_side, sample, r.env);
    const auto &read = arena.nodes[value];
    if (read.op != "read" || !read.facts.finite || read.tag.find("real:byte-address:") != std::string::npos)
      throw Miss{};
    Recipe p;
    p.tag = read.tag;
    p.count = r.count;
    p.fixed = read.args;
    p.extents.assign(read.args.size(), Z(0));
    for (const auto &axis : r.axes) {
      // Count-one axes may already have become literal zero. They add no
      // coverage choices and cannot establish an otherwise missing binder.
      if (axis.count == 1) continue;
      size_t slot = read.args.size();
      for (size_t j = 0; j < read.args.size(); ++j) {
        if (read.args[j] == axis.var) {
          if (slot != read.args.size()) throw Miss{};
          slot = j;
        } else if (arena.depends(read.args[j], axis.var)) throw Miss{};
      }
      if (slot == read.args.size() || p.extents[slot] != 0) throw Miss{};
      p.extents[slot] = axis.count;
      p.fixed[slot] = invalid;
    }
    Z size = 1;
    for (const Z &n : p.extents) if (n != 0) size *= n;
    if (size != p.count) throw Miss{};
    return p;
  }
  // Rule (scaled reference sums): Divide(Fold, d) is (1/d) * Fold and Multiply(Fold, c) is c * Fold over
  // the reals, for the constants d != 0 and c the reference itself holds (exact rationals of its
  // constants; a rounded 1/n is not 1/n). Returns the Fold and its positive scale.
  std::pair<Reduction, Q> scaled_sum(const Edge &e, const Env &base) {
    const auto &n = reference_side.raw_nodes.at(e.node);
    if (!e.conversion.empty()) throw Miss{};
    if (arithmetic(n, "Divide", 2)) {
      auto denominator = arena.value(scalar(reference_side, n.operands[1], base));
      if (!denominator || *denominator <= 0) throw Miss{};
      return {reduction(n.operands[0], base), Q(1) / *denominator};
    }
    if (arithmetic(n, "Multiply", 2)) {
      // Only the operand opposite a Fold is evaluated (as the constant factor); the Fold itself is
      // entered by reduction() with its own binder, never imported in an environment lacking it.
      for (unsigned j = 0; j < 2; ++j) {
        if (reference_side.raw_nodes.at(n.operands[1 - j].node).kind != "Fold" || reference_side.raw_nodes.at(n.operands[j].node).kind != "Constant")
          continue;
        auto factor = arena.value(scalar(reference_side, n.operands[j], base));
        if (!factor || *factor <= 0) continue;
        return {reduction(n.operands[1 - j], base), *factor};
      }
    }
    throw Miss{};
  }
  // A mean: the scaled sum whose scale is exactly 1/count.
  std::pair<Reduction, Q> divided_sum(const Edge &e, const Env &base) {
    auto [r, scale] = scaled_sum(e, base);
    if (scale != Q(1, r.count)) throw Miss{};
    return {std::move(r), Q(r.count)};
  }
  Recipe reference_mean(const Edge &e, const Env &base) {
    auto [r, n] = divided_sum(e, base);
    return recipe(r, r.body);
  }
  // M2 = sum (x - mean)^2 times the reference's positive scale (the variance with any correction).
  Spec reference_variance(const Edge &e, const Env &base) {
    auto [r, scale] = scaled_sum(e, base);
    const auto &square = reference_side.raw_nodes.at(r.body.node);
    if (!r.body.conversion.empty() || !arithmetic(square, "Multiply", 2) ||
        square.operands[0].node != square.operands[1].node ||
        square.operands[0].conversion != square.operands[1].conversion) throw Miss{};
    const auto &delta = reference_side.raw_nodes.at(square.operands[0].node);
    if (!square.operands[0].conversion.empty() || !arithmetic(delta, "Subtract", 2)) throw Miss{};
    Recipe p = recipe(r, delta.operands[0]);
    Recipe mean = reference_mean(delta.operands[1], base);
    if (!(p == mean)) throw Miss{};
    return {std::move(p), Variance, arena.zero, scale};
  }
  Spec reference(const J &family) {
    Edge e(family.at("body"));
    // prove() separately requires the complete output conversion to preserve
    // this imported numeric value; bit reinterpretation is not assumed equal.
    e.conversion.clear();
    return projection_spec(e);
  }
  // The statistic a reference edge computes: a mean, a scaled variance, or sqrt / rsqrt of a scaled
  // variance plus a proved positive epsilon. Miss otherwise.
  Spec projection_spec(const Edge &e) {
    const auto &n = reference_side.raw_nodes.at(e.node);
    if (arithmetic(n, "Divide", 2) || arithmetic(n, "Multiply", 2)) {
      try { return {reference_mean(e, outenv), Mean, arena.zero}; }
      catch (const Miss &) { return reference_variance(e, outenv); }
    }
    Projection projection;
    if (arithmetic(n, "Rsqrt", 1) || arithmetic(n, "ReciprocalSqrt", 1)) projection = InvStd;
    else if (arithmetic(n, "Sqrt", 1)) projection = Std;
    else throw Miss{};
    const Edge &argument = n.operands[0];
    const auto &sum = reference_side.raw_nodes.at(argument.node);
    if (!argument.conversion.empty() || !arithmetic(sum, "Add", 2)) throw Miss{};
    for (unsigned j = 0; j < 2; ++j) {
      try {
        Spec s = reference_variance(sum.operands[j], outenv);
        s.epsilon = scalar(reference_side, sum.operands[1 - j], outenv);
        // This first fixed fragment deliberately excludes InvStd's zero/zero
        // special case. Positivity is a proved premise, not an added one.
        if (!arena.nodes[s.epsilon].facts.finite || !arena.nodes[s.epsilon].facts.pos) throw Miss{};
        s.projection = projection;
        return s;
      } catch (const Miss &) {}
    }
    throw Miss{};
  }
  std::optional<Id> sample_index(Id value) {
    const auto &p = spec->recipe;
    const auto &n = arena.nodes[value];
    if (n.op != "read" || n.tag != p.tag || !n.facts.finite || n.args.size() != p.fixed.size()) return {};
    Z index = 0;
    for (size_t j = 0; j < n.args.size(); ++j) {
      if (p.extents[j] == 0) {
        if (n.args[j] != p.fixed[j]) return {};
      } else {
        auto coordinate = arena.value(n.args[j]);
        if (!coordinate || coordinate->denominator() != 1 || *coordinate < 0 ||
            *coordinate >= Q(p.extents[j])) return {};
        index = index * p.extents[j] + coordinate->numerator();
      }
    }
    return arena.constant(Q(index));
  }
  Scale split_scale(const Edge &e) {
    tick();
    auto key = std::pair(e.node, e.conversion);
    if (auto it = scale_cache.find(key); it != scale_cache.end()) return it->second;
    const auto &n = kernel_side.raw_nodes.at(e.node);
    Scale result(e, Q(1));
    // Peel exactly one coefficient boundary. Peeling recursively through a
    // child's mean would cancel n_child * (1/n_child) and lose its state
    // boundary, recreating the scalar-DAG problem this pass is solving.
    if (arithmetic(n, "Multiply", 2)) {
      for (unsigned j = 0; j < 2; ++j) {
        auto c = arena.value(scalar(n.operands[j]));
        if (!c) continue;
        result = Scale(n.operands[1 - j], *c);
        break;
      }
    } else if (arithmetic(n, "Divide", 2)) {
      auto c = arena.value(scalar(n.operands[1]));
      if (c && *c != 0) {
        result = Scale(n.operands[0], Q(1) / *c);
      }
    } else if (scalar(e) == arena.zero) {
      result.coefficient = Q(0);
    }
    // Conversion/saturation/bit transport cannot be silently crossed. Where the peeled form is not the
    // node's own value (a store's bit reinterpretation, a rounding conversion on the edge), nothing is
    // peeled: the node is its own core with coefficient 1, which is its value by definition. Callers
    // only ever take candidate shapes from a Scale and re-check every equation on the values, so the
    // unpeeled form is a decline of that shape, not of the whole certificate (a
    // throw here would end every certificate whose output is stored through a Bitcast).
    if (scalar(e) != arena.mul({arena.constant(result.coefficient), scalar(result.core)})) {
      ++arena.stats["welford_unpeeled_scales"];
      result = Scale(e, Q(1));
    }
    scale_cache.emplace(std::move(key), result);
    return result;
  }
  Id append(State s) {
    if (sentryward::work_bounds::AtLeast(states.size(), max_work)) throw Miss{};
    states.push_back(std::move(s));
    return Id(states.size() - 1);
  }
  std::optional<std::array<Scale, 2>> weighted_add(const Edge &e) {
    const auto &n = kernel_side.raw_nodes.at(e.node);
    if (arithmetic(n, "Add", 2))
      return std::array<Scale, 2>{split_scale(n.operands[0]), split_scale(n.operands[1])};
    // Preserve the exported FMA and rounding metadata. Only the checker's
    // established ideal-real interpretation may expose this local sum view.
    if (!kernel_side.ideal || n.kind != "Operation" || n.name != "Fma" ||
        !floating(n.type) || n.operands.size() != 3) return {};
    for (unsigned j = 0; j < 2; ++j) {
      auto coefficient = arena.value(scalar(n.operands[j]));
      if (!coefficient) continue;
      Id expected = arena.add({arena.mul({arena.constant(*coefficient), scalar(n.operands[1-j])}), scalar(n.operands[2])});
      if (scalar(e) != expected) return {};
      ++arena.stats["welford_ideal_fma_boundaries"];
      return std::array<Scale, 2>{Scale(n.operands[1-j], *coefficient), split_scale(n.operands[2])};
    }
    return {};
  }
  Id state(const Edge &e, const Z &count, unsigned depth = 0) {
    tick();
    if (sentryward::work_bounds::DeeperThan(depth, max_depth) || count < 0 || count > spec->recipe.count) return invalid;
    auto key = std::tuple(e.node, e.conversion, count);
    if (auto it = state_cache.find(key); it != state_cache.end()) return it->second;
    Id result = invalid, value = scalar(e);
    if (!arena.nodes[value].facts.finite) return invalid;
    if (count == 0 && value == arena.zero) result = append({0, arena.zero});
    else if (count == 1) {
      if (auto index = sample_index(value)) result = append({1, value, invalid, invalid, *index});
    }
    // Rule (decided select): Select(c, t, f) whose condition the importer proves constant
    // is the chosen arm (the importer itself imports only that arm, e.g. a combine's `if (a.nf == 0)
    // return b;` guard on a constant count), so the select holds exactly the arm's state. The arm's value
    // is checked equal to the select's; O(1) beyond the arm's own state.
    if (result == invalid) {
      const auto &n = kernel_side.raw_nodes.at(e.node);
      if (e.conversion.empty() && n.kind == "Operation" && n.name == "Select" && n.attributes.empty() &&
          n.operands.size() == 3) {
        const Id condition = scalar(n.operands[0]);
        if (condition == arena.one || condition == arena.zero) {
          const Edge &arm = n.operands[condition == arena.one ? 1 : 2];
          if (scalar(arm) == value) {
            result = state(arm, count, depth + 1);
            if (result != invalid) ++arena.stats["welford_decided_select_states"];
          }
          state_cache.emplace(std::move(key), result);
          return result;
        }
      }
    }
    if (result == invalid && count > 0) {
      Scale outer = split_scale(e);
      if (auto sum = weighted_add(outer.core); sum && outer.core.conversion.empty()) {
        const Scale &x = (*sum)[0], &y = (*sum)[1];
        Q nx = outer.coefficient * x.coefficient * Q(count);
        Q ny = outer.coefficient * y.coefficient * Q(count);
        if (nx.denominator() == 1 && ny.denominator() == 1 &&
            nx >= 0 && ny >= 0 && nx + ny == Q(count)) {
          // An exactly zero weighted, finite operand contributes no samples;
          // the operand itself need not be an empty-state mean (FMA padding
          // often computes 0 * (unused_mean - mean)).
          Id l = nx == 0 ? append({0, arena.zero}) : state(x.core, nx.numerator(), depth + 1);
          Id r = ny == 0 ? append({0, arena.zero}) : state(y.core, ny.numerator(), depth + 1);
          if (l != invalid && r != invalid) {
            const State &ls = states[l], &rs = states[r];
            Id expected = arena.mul({arena.constant(Q(1, count)),
                arena.add({arena.mul({arena.constant(Q(ls.count)), ls.mean}), arena.mul({arena.constant(Q(rs.count)), rs.mean})})});
            if (expected == value) {
              Id delta = arena.sub(ls.mean, rs.mean);
              Id correction = arena.mul({arena.constant(Q(ls.count * rs.count, count)), delta, delta});
              result = append({count, value, l, r, invalid, correction});
              ++local_merges;
            }
          }
        }
      }
      // Covers both one-sample updates and parallel weighted updates:
      // mu' = muA + (muB-muA) * nB/(nA+nB).
      // The existing M2 comparison checks the complete correction afterward.
      auto update = weighted_add(e);
      if (result == invalid && update && e.conversion.empty()) {
        for (unsigned j = 0; j < 2 && result == invalid; ++j) {
          const Scale &base = (*update)[j], &step = (*update)[1-j];
          Q right_count = step.coefficient * Q(count);
          if (base.coefficient != 1 || right_count.denominator() != 1 ||
              right_count <= 0 || right_count > Q(count)) continue;
          Z nr = right_count.numerator(), nl = count - nr;
          Id previous = state(base.core, nl, depth + 1);
          if (previous == invalid) continue;
          const auto &difference = kernel_side.raw_nodes.at(step.core.node);
          if (!step.core.conversion.empty() ||
              !(arithmetic(difference, "Subtract", 2) || arithmetic(difference, "Add", 2))) continue;
          for (unsigned k = 0; k < 2 && result == invalid; ++k) {
            Id x = scalar(difference.operands[k]);
            Id other = state(difference.operands[k], nr, depth + 1);
            if (other == invalid) continue;
            Id delta = arena.sub(x, states[previous].mean);
            if (scalar(step.core) != delta || value != arena.add({states[previous].mean,
                arena.mul({arena.constant(Q(nr, count)), delta})})) continue;
            Id correction = arena.mul({arena.constant(Q(nl * nr, count)), delta, delta});
            result = append({count, value, previous, other, invalid, correction});
            ++local_updates;
          }
        }
      }
    }
    // Rule (two-pass leaf): a state that is no merge or update of smaller states but
    // whose value is the flat mean of exactly `count` samples (mean_samples) is a block: M2 of a set is
    // sum_i (x_i - mean)^2 by definition, which moment() finds as the kernel's own squares. Tried
    // only after the merge and update rules, so a certified tree keeps its local corrections.
    if (result == invalid && count > 1) {
      const auto &samples = mean_samples(value);
      if (samples && Z(samples->size()) == count) {
        State block{count, value};
        block.block = *samples;
        result = append(std::move(block));
        ++arena.stats["welford_block_leaves"];
      }
    }
    state_cache.emplace(std::move(key), result);
    return result;
  }
  // Rule (sample set of a loop-compressed sum): a Sum Fold chain is seed + sum over its
  // links of sum_{u < count} body(u) (the Fold's definition). A link whose body is a read of the recipe at
  // coordinates affine in the link's binder (fixed coordinates equal to the recipe's) is one sample per
  // binder value, at index sum_j (c_j + s_j u) in the recipe's mixed radix. Appends the indices; false
  // otherwise or past `limit`. O(coordinates + count) per link.
  bool link_samples(Id body, Id binder, const Z &count, std::vector<Z> &out, const Z &limit) {
    tick();
    const auto &p = spec->recipe;
    const auto &n = arena.nodes[body];
    if (n.op != "read" || n.tag != p.tag || !n.facts.finite || n.args.size() != p.fixed.size()) return false;
    if (Z(out.size()) + count > limit) return false;
    std::vector<std::pair<Q, Q>> affine(n.args.size());
    for (size_t j = 0; j < n.args.size(); ++j) {
      if (p.extents[j] == 0) {
        if (n.args[j] != p.fixed[j]) return false;
        continue;
      }
      for (auto [term, coefficient] : arena.terms(n.args[j])) {
        if (term == arena.one) affine[j].first += coefficient;
        else if (term == binder) affine[j].second += coefficient;
        else return false;
      }
    }
    for (Z u = 0; u < count; ++u) {
      Z index = 0;
      for (size_t j = 0; j < n.args.size(); ++j) {
        if (p.extents[j] == 0) continue;
        const Q coordinate = affine[j].first + affine[j].second * Q(u);
        if (coordinate.denominator() != 1 || coordinate < 0 || coordinate >= Q(p.extents[j])) return false;
        index = index * p.extents[j] + coordinate.numerator();
      }
      out.push_back(index);
    }
    return true;
  }
  // One term of a flat mean: a sample (a read of the recipe) or a Sum Fold chain of link samples.
  bool term_samples(Id t, std::vector<Z> &out, const Z &limit) {
    if (auto index = sample_index(t)) {
      out.push_back(arena.value(*index)->numerator());
      return Z(out.size()) <= limit;
    }
    if (arena.nodes[t].op != "fold") return false;
    const auto links = VarianceDefinedness(arena).links(t);
    if (!links) return false;
    for (const auto &l : *links) {
      if (l.binder == invalid) { if (!term_samples(l.body, out, limit)) return false; }
      else if (!link_samples(l.body, l.binder, l.count, out, limit)) return false;
    }
    return true;
  }
  // The samples of a mean as the kernel's value shows it: a read is one sample; a value whose terms
  // (Arena::terms: a flat sum, or c times one factor such as (1/k) * Fold) carry one common coefficient
  // 1/k and hold k samples in all (reads, or Sum Fold chains of reads) is a mean of those k samples.
  // Nothing otherwise (distinctness is coverage()'s check). Only a candidate: state() certifies the
  // merge tree, coverage() the sample set. O(terms + links + samples), cached per value.
  const std::optional<std::vector<Z>> &mean_samples(Id value) {
    if (auto it = sample_cache.find(value); it != sample_cache.end()) return it->second;
    tick();
    std::optional<std::vector<Z>> result;
    const auto &n = arena.nodes[value];
    std::vector<Z> samples;
    if (n.op == "read") {
      if (term_samples(value, samples, Z(1))) result = std::move(samples);
    } else if (n.op == "add" || n.op == "mul") {
      const auto terms = arena.terms(value);
      bool ok = !terms.empty() && terms.front().second > 0;
      for (size_t i = 0; i < terms.size() && ok; ++i)
        ok = terms[i].second == terms.front().second && term_samples(terms[i].first, samples, spec->recipe.count);
      if (ok && !samples.empty() && terms.front().second == Q(1, Z(samples.size()))) result = std::move(samples);
    }
    return sample_cache.emplace(value, std::move(result)).first->second;
  }
  std::optional<Z> mean_count(Id value) {
    const auto &samples = mean_samples(value);
    if (!samples) return {};
    return Z(samples->size());
  }
  // An upper estimate of mean_samples' count without building indices: 1 per read term, the link
  // counts of a Fold chain term; 0 when a term is neither. O(terms + links).
  Z sample_bound(Id value) {
    const auto &n = arena.nodes[value];
    if (n.op == "read") return 1;
    if (n.op != "add" && n.op != "mul") return 0;
    Z total = 0;
    for (const auto &term : arena.terms(value)) {
      const Id t = term.first;
      const auto &tn = arena.nodes[t];
      if (tn.op == "read") { total += 1; continue; }
      if (tn.op != "fold") return 0;
      const auto links = VarianceDefinedness(arena).links(t);
      if (!links) return 0;
      for (const auto &l : *links) total += l.count;
    }
    return total;
  }
  // Rule (virtual root merge): a kernel that outputs only M2 (a variance) never forms the mean of the
  // whole sample set, so no node is the merge tree's root state. Its last merge still holds the
  // difference of the two child means, delta = mean_A - mean_B. When state() certifies mean_A over n_A
  // samples and mean_B over n_B, n_A + n_B = count, the root is their merge: mean (n_A mean_A + n_B
  // mean_B) / count and the Chan correction (n_A n_B / count) delta^2, exactly as a merge state that
  // the kernel computed (the mean itself is never compared with a kernel value; coverage() and moment()
  // then check the whole tree and the entire M2 expression as for any other root).
  // The two operands of a raw difference x - y: Subtract(x, y), or Add(x, Negate(y)) / Add(Negate(y), x)
  // (the PTX frontend's spelling of sub.f32).
  std::optional<std::array<Edge, 2>> difference_operands(const Edge &e) {
    const auto &n = kernel_side.raw_nodes.at(e.node);
    if (!e.conversion.empty()) return {};
    if (arithmetic(n, "Subtract", 2)) return std::array<Edge, 2>{n.operands[0], n.operands[1]};
    if (!arithmetic(n, "Add", 2)) return {};
    for (unsigned j = 0; j < 2; ++j) {
      const auto &m = kernel_side.raw_nodes.at(n.operands[j].node);
      if (n.operands[j].conversion.empty() && m.kind == "Operation" && m.name == "Negate" && floating(m.type) &&
          m.operands.size() == 1)
        return std::array<Edge, 2>{n.operands[1 - j], m.operands[0]};
    }
    return {};
  }
  Id virtual_root(const Edge &difference) {
    const auto operands = difference_operands(difference);
    if (!operands) return invalid;
    std::array<Id, 2> children{invalid, invalid};
    std::array<Z, 2> counts;
    for (unsigned j = 0; j < 2; ++j) {
      auto k = mean_count(scalar((*operands)[j]));
      if (!k) return invalid;
      counts[j] = *k;
    }
    const Z &count = spec->recipe.count;
    if (counts[0] + counts[1] != count) return invalid;
    for (unsigned j = 0; j < 2; ++j) {
      children[j] = state((*operands)[j], counts[j]);
      if (children[j] == invalid) return invalid;
    }
    const State &ls = states[children[0]], &rs = states[children[1]];
    Id mean = arena.mul({arena.constant(Q(1, count)),
        arena.add({arena.mul({arena.constant(Q(ls.count)), ls.mean}), arena.mul({arena.constant(Q(rs.count)), rs.mean})})});
    Id delta = arena.sub(ls.mean, rs.mean);
    Id correction = arena.mul({arena.constant(Q(ls.count * rs.count, count)), delta, delta});
    ++arena.stats["welford_virtual_roots"];
    return append({count, mean, children[0], children[1], invalid, correction});
  }
  bool coverage(Id root) {
    std::vector<Id> todo{root};
    std::vector<Box> boxes;
    while (!todo.empty()) {
      tick();
      const auto &s = states[todo.back()]; todo.pop_back();
      if (s.count == 0) continue;
      if (!s.block.empty()) {
        for (const Z &i : s.block) boxes.push_back({i, 1, {}});
        continue;
      }
      if (s.index != invalid) {
        auto coordinate = arena.value(s.index);
        if (!coordinate || coordinate->denominator() != 1) return false;
        boxes.push_back({coordinate->numerator(), 1, {}});
      } else {
        if (s.first == invalid || s.second == invalid) return false;
        todo.push_back(s.first); todo.push_back(s.second);
      }
    }
    ++arena.stats["welford_coverage_checks"];
    return cover_boxes(boxes, spec->recipe.count, arena);
  }
  // Canonicalize only the scale of a linear factor, including its sign. No
  // square is distributed over input variables. Thus (muA-muB)^2 and the
  // reverse orientation have the same exact key without a quadratic expansion.
  std::pair<Id, Q> primitive(Id value) {
    if (auto it = primitive_cache.find(value); it != primitive_cache.end()) return it->second;
    tick();
    if (!arena.nodes[value].facts.finite) throw Miss{};
    auto terms = arena.terms(value);
    if (terms.empty()) return {arena.one, Q(0)};
    Q scale = terms.front().second;
    if (scale == 0) throw Miss{};
    std::vector<Id> normalized;
    normalized.reserve(terms.size());
    for (auto [term, coefficient] : terms) {
      tick();
      normalized.push_back(arena.mul({arena.constant(coefficient / scale), term}));
    }
    auto result = std::pair(arena.add(normalized), scale);
    primitive_cache.emplace(value, result);
    return result;
  }
  void accumulate(Quadratic &out, Id value, Q weight = Q(1)) {
    if (weight == 0 || value == arena.zero) return;
    if (!arena.nodes[value].facts.finite) throw Miss{};
    for (auto [term, coefficient] : arena.terms(value)) {
      tick();
      Q factor = weight * coefficient;
      std::vector<Id> key;
      const auto &n = arena.nodes[term];
      std::vector<Id> factors;
      if (n.op == "mul") { factor *= n.data[0]; factors = n.args; }
      else if (auto constant = arena.value(term)) factor *= *constant;
      else factors.push_back(term);
      if (factors.size() > 2) throw Miss{};
      for (Id f : factors) {
        auto [basis, scalar] = primitive(f);
        factor *= scalar;
        if (basis != arena.one) key.push_back(basis);
      }
      std::sort(key.begin(), key.end());
      out[key] += factor;
      if (out[key] == 0) out.erase(key);
    }
  }
  // The M2 of a block state: scale * (x_i - mean)^2 for every sample x_i of the block, each found once as
  // a square term b * b of the target with b = x_i - mean exactly (the terms of b are those of mean
  // negated plus the read x_i with coefficient 1); false when a sample has no such square or two.
  // O(target terms x terms of mean) per block.
  bool block_moment(const State &s, Quadratic &out) {
    std::unordered_map<Id, Q> mean_terms;
    for (auto [t, c] : arena.terms(s.mean)) mean_terms[t] += c;
    std::vector<Z> sorted = s.block;
    std::sort(sorted.begin(), sorted.end());
    std::vector<char> seen(sorted.size(), 0);
    size_t found = 0;
    if (m2_target == invalid) return false;
    for (auto [t, c] : arena.terms(m2_target)) {
      tick();
      const auto &tn = arena.nodes[t];
      if (tn.op != "mul" || tn.args.size() != 2 || tn.args[0] != tn.args[1]) continue;
      const Id b = tn.args[0];
      const auto &bn = arena.nodes[b];
      if (bn.op != "add" || bn.args.size() != bn.data.size() || bn.args.size() + 1 < mean_terms.size() ||
          bn.args.size() > mean_terms.size() + 1) continue;
      Id x = invalid;
      size_t matched = 0;
      bool ok = true;
      for (size_t k = 0; k < bn.args.size() && ok; ++k) {
        Q residual = bn.data[k];
        if (auto it = mean_terms.find(bn.args[k]); it != mean_terms.end()) { residual += it->second; ++matched; }
        if (residual == 0) continue;
        if (x != invalid || residual != 1) ok = false;
        else x = bn.args[k];
      }
      // Every term of the mean must appear in b (one whose coefficient cancels is the read x itself).
      if (!ok || x == invalid) continue;
      if (matched != mean_terms.size()) continue;
      auto index = sample_index(x);
      if (!index) continue;
      const Z i = arena.value(*index)->numerator();
      auto at = std::lower_bound(sorted.begin(), sorted.end(), i);
      if (at == sorted.end() || *at != i) continue;
      const size_t k = size_t(at - sorted.begin());
      if (seen[k]) return false;
      seen[k] = 1;
      ++found;
      accumulate(out, arena.mul({b, b}), spec->scale);
    }
    if (found == sorted.size()) ++arena.stats["welford_block_moments"];
    return found == sorted.size();
  }
  std::optional<Quadratic> moment(Id root) {
    Quadratic result;
    std::vector<Id> todo{root};
    while (!todo.empty()) {
      tick();
      const auto &s = states[todo.back()]; todo.pop_back();
      if (s.count == 0 || s.index != invalid) continue;
      if (!s.block.empty()) {
        if (!block_moment(s, result)) return {};
        continue;
      }
      if (s.correction == invalid || s.first == invalid || s.second == invalid) throw Miss{};
      accumulate(result, s.correction, spec->scale);
      todo.push_back(s.first); todo.push_back(s.second);
    }
    if (spec->projection == Std || spec->projection == InvStd) accumulate(result, spec->epsilon);
    return result;
  }
  // The kernel side of a certificate: candidate roots in rf's raw DAG, the merge tree, its coverage and
  // the whole M2 expression `target` (rr itself for a Mean). Shared by prove() and boundaries().
  bool certify(const J &kernel_family, Id target, Id kernel_value) {
    std::vector<Edge> candidates, differences;
    if (spec->projection == Mean) candidates.emplace_back(kernel_family.at("body"));
    else {
      // Other explicitly mapped output roots can contain the complete mean
      // even when the variance consumer only uses its child means. They are
      // witnesses, not assumptions: state(), coverage() and moment() verify
      // their exact sample recipe and the entire actual variance expression.
      for (const auto &family : kernel_side.meta.at("output_families")) {
        tick();
        if (family.at("shape") != kernel_family.at("shape")) continue;
        if (kernel_side.family_environment(family) != outenv) continue;
        Edge root(family.at("body"));
        Id root_state = invalid;
        try { root_state = state(root, spec->recipe.count); }
        catch (const Unsupported &) { ++arena.stats["welford_candidate_import_refusals"]; }
        if (root_state == invalid) continue;
        if (candidates.size() == sentryward::work_bounds::RouteBound(max_candidates)) { sentryward::work_bounds::Hit(); ++arena.stats["welford_candidate_bound_misses"]; throw Miss{}; }
        candidates.push_back(root);
      }
      // Visit stored raw DAG nodes once, preserving boundaries that Arena
      // has flattened. Only reciprocal-count weighted means are candidates.
      std::vector<Id> todo{input_id(kernel_family.at("body").at("node"))};
      std::unordered_set<Id> seen;
      auto push = [&](const Edge &root) {
        if (candidates.size() == sentryward::work_bounds::RouteBound(max_candidates)) { sentryward::work_bounds::Hit(); ++arena.stats["welford_candidate_bound_misses"]; throw Miss{}; }
        candidates.push_back(root);
      };
      while (!todo.empty()) {
        tick(); Id i = todo.back(); todo.pop_back();
        if (!seen.insert(i).second) continue;
        const auto &n = kernel_side.raw_nodes.at(i);
        // A Fold's body is evaluated under the Fold's own binder, which the family environment does not
        // bind: it holds no whole-set state of this family, so the walk enters only the initial value.
        if (n.kind == "Fold") {
          if (!n.operands.empty()) todo.push_back(n.operands[0].node);
          continue;
        }
        for (const auto &e : n.operands) todo.push_back(e.node);
        // Every node below is only a candidate witness (state() and the final comparison check it); a
        // node the importer refuses in this environment is no candidate, never the end of the walk.
        try {
          // Every difference of two means whose counts add up to the sample count (cheap: the
          // flat arity of each operand; each try is charged to the pass's work bound).
          if (const auto operands = difference_operands(raw(i))) {
            const Id x = scalar((*operands)[0]), y = scalar((*operands)[1]);
            // The sample bounds first; the coefficients and indices only where they add up to the count.
            if (sample_bound(x) + sample_bound(y) == spec->recipe.count) {
              auto cx = mean_count(x), cy = mean_count(y);
              if (cx && cy && *cx + *cy == spec->recipe.count) differences.push_back(raw(i));
            }
          }
          if (n.kind == "Operation" && n.name == "Fma" && floating(n.type) && n.operands.size() == 3) {
            if (state(raw(i), spec->recipe.count) != invalid) push(raw(i));
            continue;
          }
          if (arithmetic(n, "Add", 2)) {
            bool update = false;
            for (const auto &edge : n.operands) {
              Scale step = split_scale(edge);
              const auto &delta = kernel_side.raw_nodes.at(step.core.node);
              update |= step.coefficient == Q(1, spec->recipe.count) &&
                        (arithmetic(delta, "Subtract", 2) || arithmetic(delta, "Add", 2));
            }
            if (update) { push(raw(i)); continue; }
            // A weighted mean of two child means, (n_A / n) mean_A + (n_B / n) mean_B (the combine
            // form nA * meanA + nB * meanB with nA = count_A / count precomputed): a candidate only
            // when its value is the flat mean of exactly count samples (mean_count, O(arity)), so the
            // lower levels of the same tree are not candidates. state() certifies it.
            Scale x = split_scale(n.operands[0]), y = split_scale(n.operands[1]);
            if (x.coefficient > 0 && y.coefficient > 0 && x.coefficient + y.coefficient == Q(1)) {
              const Id v = scalar(raw(i));
              const auto &m = arena.nodes[v];
              if (m.op == "add" && Z(m.args.size()) == spec->recipe.count) {
                if (auto k = mean_count(v); k && *k == spec->recipe.count) { push(raw(i)); ++arena.stats["welford_weighted_mean_candidates"]; }
              }
            }
            continue;
          }
          if (!arithmetic(n, "Multiply", 2) && !arithmetic(n, "Divide", 2)) continue;
          Scale scaled = split_scale(raw(i));
          if (scaled.coefficient != Q(1, spec->recipe.count)) continue;
          // (n_A mean_A + n_B mean_B) / n as an Add or (on the ideal view) an Fma, as state() reads it.
          if (!scaled.core.conversion.empty()) continue;
          auto parts = weighted_add(scaled.core);
          if (!parts || (*parts)[0].coefficient + (*parts)[1].coefficient != Q(spec->recipe.count)) continue;
          push(raw(i));
        } catch (const Unsupported &) {
          ++arena.stats["welford_candidate_import_refusals"];
        }
      }
    }
    Quadratic actual;
    m2_target = spec->projection != Mean ? target : invalid;
    if (spec->projection != Mean) accumulate(actual, target);
    // Candidate roots: certified whole-set means first, then virtual root merges.
    const size_t mean_candidates = candidates.size();
    candidates.insert(candidates.end(), differences.begin(), differences.end());
    for (size_t c = 0; c < candidates.size(); ++c) {
      const Edge &candidate = candidates[c];
      ++arena.stats["welford_state_candidates"];
      Id certified = invalid;
      try { certified = c < mean_candidates ? state(candidate, spec->recipe.count) : virtual_root(candidate); }
      catch (const Unsupported &) { ++arena.stats["welford_candidate_import_refusals"]; }
      if (certified == invalid || !coverage(certified)) continue;
      auto expression=[&](const Quadratic &poly){std::vector<Id> terms;
        for(const auto &[factors,c]:poly){auto fs=factors;fs.push_back(arena.constant(c));terms.push_back(arena.mul(fs));}return arena.add(terms);};
      std::optional<Quadratic> expected_moment;
      if (spec->projection != Mean) {
        expected_moment = moment(certified);
        if (!expected_moment) continue;
      }
      if(scalar_engine){
        Id expected=spec->projection==Mean?states[certified].mean:expression(*expected_moment);
        Id observed=spec->projection==Mean?kernel_value:expression(actual);
        if(!scalar_engine->equal(expected,observed))continue;
      } else if (spec->projection == Mean ? states[certified].mean != kernel_value : *expected_moment != actual) continue;
      J domain = J::array();
      for (size_t j = 0; j < spec->recipe.extents.size(); ++j) {
        if (spec->recipe.extents[j] != 0)
          domain.push_back({{"coordinate", j}, {"count", spec->recipe.extents[j].str()}});
        else domain.push_back({{"coordinate", j}, {"fixed", arena.render(spec->recipe.fixed[j], 3)}});
      }
      receipt = {{"method", "welford_fixed_state_certificate"},
                 {"count", spec->recipe.count.str()}, {"sample_recipe", spec->recipe.tag},
                 {"m2_scale", spec->projection == Mean ? std::string("-") : str(spec->scale)},
                 {"domain", domain},
                 {"projection", spec->projection == Mean ? "mean" : spec->projection == Variance ? "variance" :
                                spec->projection == Std ? "std" : "inverse_std"},
                 {"coverage", "exact_multiplicity_one"}, {"local_merge_rules", local_merges},
                 {"local_update_rules", local_updates}, {"work", work}};
      ++arena.stats["welford_proven_families"];
      arena.stats["welford_verified_merge_rules"] += local_merges;
      arena.stats["welford_verified_update_rules"] += local_updates;
      return true;
    }
    return false;
  }
  // Rule (Welford boundary congruence): an output that only uses a variance projection inside a larger
  // expression (a layernorm's gamma * (x - mean) * rstd + beta) holds the kernel's rsqrt / sqrt node T
  // of its own M2 tree. When certify() proves T's argument equal to eps + scale * M2 of a reference
  // projection P = rsqrt / sqrt(scale * sum (x - mean)^2 + eps) of the same family environment (the
  // complete argument: the merge tree, its exact coverage and the entire expression), then T = P over
  // the reals (same unary operator of equal arguments; P's argument is positive exactly where T's is),
  // so T may be replaced by P before the rest of the output is compared. Returns the proved pairs
  // T -> P of rr; `cache` keeps them (and the failed pairs) across families, keyed by both nodes.
  struct BoundaryCache { std::map<std::pair<Id, Id>, bool> pairs; };
  std::unordered_map<Id, Id> boundaries(const J &reference_family, const J &kernel_family, Id kernel_value, BoundaryCache &cache) {
    std::unordered_map<Id, Id> result;
    receipt = J::object();
    try {
      if (&reference_side.arena != &kernel_side.arena || !reference_side.ideal || !kernel_side.ideal || reference_family.at("shape") != kernel_family.at("shape")) return result;
      work = next_domain = 0;
      outenv = reference_side.family_environment(reference_family);
      // Reference projections anywhere in the reference family (at most four).
      struct Sub { Spec spec; Id value; bool sqrt; };
      std::vector<Sub> subs;
      {
        std::vector<Id> todo{input_id(reference_family.at("body").at("node"))};
        std::unordered_set<Id> seen;
        while (!todo.empty() && subs.size() < 4) {
          tick(); Id i = todo.back(); todo.pop_back();
          if (!seen.insert(i).second) continue;
          const auto &n = reference_side.raw_nodes.at(i);
          if (n.kind == "Fold") continue;
          for (const auto &e : n.operands) todo.push_back(e.node);
          const bool inverse = arithmetic(n, "Rsqrt", 1) || arithmetic(n, "ReciprocalSqrt", 1);
          if (!inverse && !arithmetic(n, "Sqrt", 1)) continue;
          try {
            Spec sp = projection_spec(raw(i));
            if (sp.recipe.count <= 0) continue;
            if (sp.recipe.count > Z(sentryward::work_bounds::RouteBound(max_work))) { sentryward::work_bounds::Hit(); continue; }
            subs.push_back({std::move(sp), scalar(reference_side, raw(i), outenv), !inverse});
          } catch (const Miss &) {
          } catch (const Unsupported &) { ++arena.stats["welford_boundary_unbound_projections"]; }
        }
      }
      if (subs.empty()) return result;
      // Kernel boundaries in rr's Arena DAG; a boundary's own argument is not entered.
      std::vector<Id> kernel;
      {
        std::vector<Id> todo{kernel_value};
        std::unordered_set<Id> seen;
        while (!todo.empty() && kernel.size() < 8) {
          tick(); Id i = todo.back(); todo.pop_back();
          if (!seen.insert(i).second) continue;
          const auto &n = arena.nodes[i];
          if ((n.op == "reciprocalsqrt" || n.op == "sqrt") && n.args.size() == 1) { kernel.push_back(i); continue; }
          if (n.op == "read" || n.op == "fold" || n.op == "call") continue;
          for (Id c : n.args) todo.push_back(c);
        }
      }
      outenv = kernel_side.family_environment(kernel_family);
      for (Id t : kernel) {
        const bool is_sqrt = arena.nodes[t].op == "sqrt";
        for (const auto &sub : subs) {
          if (sub.sqrt != is_sqrt || sub.value == t) continue;
          const auto key = std::pair(t, sub.value);
          if (auto it = cache.pairs.find(key); it != cache.pairs.end()) {
            if (it->second) { result.emplace(t, sub.value); break; }
            continue;
          }
          spec = sub.spec;
          states.clear(); state_cache.clear(); scale_cache.clear(); primitive_cache.clear(); sample_cache.clear();
          local_merges = local_updates = 0;
          bool proved = false;
          try { proved = certify(kernel_family, arena.nodes[t].args[0], kernel_value); } catch (const Miss &) {}
          cache.pairs.emplace(key, proved);
          if (proved) {
            ++arena.stats["welford_boundary_proofs"];
            receipt["boundaries"] = receipt.value("boundaries", 0) + 1;
            result.emplace(t, sub.value);
            break;
          }
          ++arena.stats["welford_boundary_declines"];
        }
      }
    } catch (const Miss &) {
      ++arena.stats["welford_boundary_misses"];
    } catch (const Unsupported &) {
      // An optional search: a reference node outside this family's index environment (a broadcast
      // operand) or any other import refusal only ends the search; nothing proved is kept.
      ++arena.stats["welford_boundary_unsupported"];
      return {};
    }
    return result;
  }
  // rr with each proved boundary replaced (constructors rebuild every ancestor; Folds are rebuilt by
  // Checker::reapply around their unchanged binders). O(nodes of rr that reach a boundary).
  static Id substitute(Checker &checker, Id root, const std::unordered_map<Id, Id> &replacements) {
    Arena &a = checker.arena;
    using Step = Checker::RebuildStep;
    return checker.rebuild_bottom_up(root, [&] { a.check(); return true; }, [&](Id id) {
      if (auto it = replacements.find(id); it != replacements.end()) return Step::to(it->second);
      const auto &n = a.nodes[id];
      if (n.args.empty() || n.op == "read") return Step::to(id);
      return Step{};
    });
  }
  bool prove(const J &reference_family, const J &kernel_family, Id reference_value, Id kernel_value) {
    receipt = J::object();
    // Cheap reference gate: this fragment starts at a numeric mean/variance
    // division or a sqrt projection, and always contains a Sum Fold.
    const auto &root = reference_side.raw_nodes.at(input_id(reference_family.at("body").at("node")));
    if (root.kind != "Operation" || (root.name != "Divide" && root.name != "Multiply" && root.name != "Rsqrt" &&
        root.name != "ReciprocalSqrt" && root.name != "Sqrt")) return false;
    ++arena.stats["welford_reference_candidates"];
    work = local_merges = local_updates = next_domain = 0;
    spec.reset(); states.clear(); state_cache.clear(); scale_cache.clear(); primitive_cache.clear(); sample_cache.clear();
    outenv = reference_side.family_environment(reference_family);
    try {
      if (&reference_side.arena != &kernel_side.arena || !reference_side.ideal || !kernel_side.ideal || reference_family.at("shape") != kernel_family.at("shape")) throw Miss{};
      try { spec = reference(reference_family); }
      catch (const Miss &) { ++arena.stats["welford_reference_spec_misses"]; throw; }
      if (spec->recipe.count <= 0) throw Miss{};
      if (spec->recipe.count > Z(sentryward::work_bounds::RouteBound(max_work))) { sentryward::work_bounds::Hit(); throw Miss{}; }
      if (reference_side.family(reference_family) != reference_value || kernel_side.family(kernel_family, reference_side.family_type(reference_family)) != kernel_value) throw Miss{};
      if (scalar(reference_side, raw(input_id(reference_family.at("body").at("node"))), outenv) != reference_value) throw Miss{};
      outenv = kernel_side.family_environment(kernel_family);
      Id target = kernel_value;
      if (spec->projection == Std || spec->projection == InvStd) {
        const auto &n = arena.nodes[kernel_value];
        const char *expected = spec->projection == Std ? "sqrt" : "reciprocalsqrt";
        if (n.op == expected && n.args.size() == 1) target = n.args[0];
        else if (spec->projection == InvStd && n.op == "recip" && n.args.size() == 1 &&
                 arena.nodes[n.args[0]].op == "sqrt" && arena.nodes[n.args[0]].args.size() == 1)
          // The local M2 certificate below proves nonnegativity even when
          // scalar Facts did not see that delta*(x-new_mean) is a square.
          target = arena.nodes[n.args[0]].args[0];
        else { ++arena.stats["welford_target_misses"]; throw Miss{}; }
      }
      bool certified = false;
      try { certified = certify(kernel_family, target, kernel_value); }
      catch (const Miss &) { ++arena.stats["welford_certificate_work_misses"]; throw; }
      if (certified) return true;
      ++arena.stats["welford_certificate_misses"];
    } catch (const Miss &) {
      ++arena.stats["welford_fragment_misses"];
    } catch (const Unsupported &) {
      // The pass is optional: an import refusal inside its search is a decline of this route only.
      ++arena.stats["welford_fragment_unsupported"];
    }
    return false;
  }
};
} // namespace rg
