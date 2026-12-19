// Inline expansion of direct calls to .func definitions. Included by parser.cpp only.
//
// The analysis has no call frames: a `call` raises "call lacks explicit no-sync/no-memory summary" in the lane
// executor and `unsupported_call` in the value IR. InlineCalls rewrites the text of every .entry so that each direct
// call of a .func with a body, in the call-sequence form compilers emit,
//
//   { .param .b32 param0; .param .b32 retval0; st.param.b32 [param0], %r1;
//     call.uni (retval0), f, (param0); ld.param.b32 %r2, [retval0]; }
//
// becomes the callee's body: every call-sequence .param becomes a fresh register (.reg, hoisted to the entry's top),
// st.param / ld.param of it a mov, the callee's `ld.param [f_param_i]` a mov (or a bit-field extract for a narrower
// load at offset 0) from the i-th argument, `st.param [f_retval]` a mov to the return register, `ret` a branch to a
// fresh label after the inlined block. The callee's registers and .local objects are renamed per call site (prefix
// `_iK_`) and their declarations hoisted; its labels keep their names inside a new `{ }` scope (PTX label scoping, which
// the parser already resolves innermost first). Nested calls are expanded recursively.
//
// Exactness: a call of a non-recursive function is its body executed with the formals bound to the arguments; the
// call-sequence .param variables are per-call temporaries, so registers are an exact model (each st.param / ld.param
// has the variable's full width at offset 0, checked). Every .local object of the callee gets its own storage per call
// site: its contents are undefined at each call's entry, so no value flows between calls through it. Refused (the call
// stays a call and is unsupported): recursion (any cycle in the call graph), indirect calls (a register or a
// prototype), a predicated call, extern callees (no body, e.g. __assertfail or vprintf), aggregate or array
// parameters, a formal or call-sequence variable used other than by a whole-width ld/st at offset 0 (or a narrower
// ld at offset 0 of a formal), .shared/.global/.const declarations inside the callee (per-CTA storage that per-call
// renaming would duplicate), width mismatches between a moved register and its variable, an expanded text over
// kMaxInlinedBytes, or an expanded text that does not parse.
//
// Source lines: every instruction keeps the line of its original text (the callee's own line for inlined
// instructions, the call's line for the synthesized moves), so diagnostics and line-keyed inputs see original lines.
// Modules without such calls are returned unchanged (the same Module object, no reparse).
//
// Cost: one pass over each function's instructions and directives to index them (O(body)); the expansion is linear in
// the size of the expanded text; nothing is done for a module without calls to bodies.
#pragma once

namespace inliner {

constexpr std::size_t kMaxInlinedBytes = std::size_t{256} << 20;

struct Refuse {};

// Comment- and string-free copy (same rules as Parser::Mask), positions unchanged.
inline std::string MaskText(const std::string &text) {
  std::string masked = text;
  for (std::size_t at = 0; at < masked.size();) {
    if (masked[at] == '"') {
      auto i = at + 1;
      for (; i < masked.size(); ++i) {
        if (masked[i] == '\\') { ++i; continue; }
        if (masked[i] == '"') break;
      }
      at = i + 1;
      continue;
    }
    const bool line = masked.compare(at, 2, "//") == 0, block = masked.compare(at, 2, "/*") == 0;
    if (!line && !block) { ++at; continue; }
    auto end = masked.find(line ? "\n" : "*/", at + 2);
    if (end == std::string::npos) end = masked.size();
    else if (block) end += 2;
    for (; at < end && at < masked.size(); ++at)
      if (masked[at] != '\n') masked[at] = ' ';
  }
  return masked;
}

inline std::string_view TrimSv(std::string_view s) {
  while (!s.empty() && Space(s.front())) s.remove_prefix(1);
  while (!s.empty() && Space(s.back())) s.remove_suffix(1);
  return s;
}

// Width in bits of a PTX scalar type name without the dot ("b32", "f16", "pred"); 0 when not a scalar type.
inline std::uint32_t TypeWidth(std::string_view t) {
  if (t == "pred") return 1;
  if (t.size() < 2) return 0;
  std::size_t at = t.starts_with("bf") ? 2 : 1;
  const char k = t[0];
  if (at == 1 && k != 'b' && k != 'u' && k != 's' && k != 'f') return 0;
  std::uint32_t width = 0;
  for (; at < t.size(); ++at) {
    if (!std::isdigit(static_cast<unsigned char>(t[at]))) return 0;
    width = width * 10 + static_cast<std::uint32_t>(t[at] - '0');
  }
  return (width == 8 || width == 16 || width == 32 || width == 64) ? width : 0;
}

// The register declarations of one function: exact names and parameterized prefixes (%r<91>), with widths.
struct Registers {
  std::unordered_map<std::string, std::uint32_t> exact;
  std::unordered_map<std::string, std::pair<std::uint32_t, std::uint64_t>> ranges; // prefix -> (width, count)
  // Width of a declared register name (without '%'); 0 when not declared.
  std::uint32_t Width(const std::string &name) const {
    if (auto it = exact.find(name); it != exact.end()) return it->second;
    auto digits = name.size();
    while (digits > 0 && std::isdigit(static_cast<unsigned char>(name[digits - 1]))) --digits;
    if (digits == name.size() || digits == 0) return 0;
    if (name.size() - digits > 1 && name[digits] == '0') return 0;
    auto it = ranges.find(name.substr(0, digits));
    if (it == ranges.end() || name.size() - digits > 18) return 0;
    const auto index = std::stoull(name.substr(digits));
    return index < it->second.second ? it->second.first : 0;
  }
  // Rename-target test: a declared register, or a declared prefix (in the declaration text itself).
  bool Declared(const std::string &name) const { return Width(name) != 0 || ranges.contains(name); }
};

inline void AddRegisters(Registers &regs, std::string_view arguments) {
  // arguments: ".b32 %r<91>" or ".pred %p1, %p2" (possibly with ".v2" etc.: refused by the caller's use only)
  auto s = TrimSv(arguments);
  if (s.empty() || s.front() != '.') return;
  std::size_t at = 1;
  while (at < s.size() && Ident(s[at])) ++at;
  const auto width = TypeWidth(s.substr(1, at - 1));
  for (auto rest = s.substr(at); !rest.empty();) {
    const auto comma = rest.find(',');
    auto item = TrimSv(rest.substr(0, comma));
    rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    if (item.empty() || item.front() != '%') continue;
    item.remove_prefix(1);
    std::size_t end = 0;
    while (end < item.size() && Ident(item[end])) ++end;
    const std::string name(item.substr(0, end));
    if (name.empty()) continue;
    auto tail = TrimSv(item.substr(end));
    if (!tail.empty() && tail.front() == '<') {
      const auto close = tail.find('>');
      std::uint64_t count = 0;
      for (std::size_t k = 1; k < close && k < tail.size(); ++k)
        if (std::isdigit(static_cast<unsigned char>(tail[k]))) count = count * 10 + static_cast<std::uint64_t>(tail[k] - '0');
      regs.ranges[name] = {width ? width : 1, count};
    } else regs.exact[name] = width ? width : 1;
  }
}

// A call-sequence or formal .param variable: one scalar of `width` bits.
struct ParamVar {
  std::string type; // "b32", "f32", ...
  std::uint32_t width{};
};
inline std::optional<std::pair<std::string, ParamVar>> ScalarParam(std::string_view arguments) {
  // ".b32 param0" / ".align 4 .b32 param0"; arrays and vector types refused
  std::optional<ParamVar> var;
  std::string name;
  for (auto rest = TrimSv(arguments); !rest.empty();) {
    std::size_t end = 0;
    while (end < rest.size() && !Space(rest[end])) ++end;
    const auto token = rest.substr(0, end);
    rest = TrimSv(rest.substr(end));
    if (token == ".align") {
      std::size_t skip = 0;
      while (skip < rest.size() && !Space(rest[skip])) ++skip;
      rest = TrimSv(rest.substr(skip));
      continue;
    }
    if (token.starts_with(".")) {
      const auto width = TypeWidth(token.substr(1));
      if (!width || width == 1 || var) return {};
      var = ParamVar{std::string(token.substr(1)), width};
      continue;
    }
    if (!name.empty()) return {};
    name = std::string(token);
  }
  if (!var || name.empty() || !Head(name.front())) return {};
  for (char c : name) if (!Ident(c)) return {};
  return std::pair{name, *var};
}

// The address operand "[name]" or "[name+0]" -> name; empty otherwise.
inline std::string WholeAddress(std::string_view operand) {
  auto s = TrimSv(operand);
  if (s.size() < 3 || s.front() != '[' || s.back() != ']') return {};
  s = TrimSv(s.substr(1, s.size() - 2));
  if (const auto plus = s.find('+'); plus != std::string_view::npos) {
    if (TrimSv(s.substr(plus + 1)) != "0") return {};
    s = TrimSv(s.substr(0, plus));
  }
  if (s.empty() || !Head(s.front())) return {};
  for (char c : s) if (!Ident(c)) return {};
  return std::string(s);
}

// Type modifier of an ld/st (the last modifier with a scalar width); vector or other shapes refused by the caller.
inline std::pair<std::string, std::uint32_t> AccessType(const Instruction &i) {
  for (auto it = i.modifiers.rbegin(); it != i.modifiers.rend(); ++it)
    if (const auto w = TypeWidth(*it); w > 1) return {*it, w};
  return {{}, 0};
}
inline bool HasModifier(const Instruction &i, std::string_view m) {
  return std::find(i.modifiers.begin(), i.modifiers.end(), m) != i.modifiers.end();
}
// ld.param / st.param with nothing but the state space, a sub-qualifier and one scalar type.
inline bool PlainParamAccess(const Instruction &i) {
  if (!HasModifier(i, "param") || i.predicate) return false;
  std::size_t types = 0;
  for (const auto &m : i.modifiers) {
    if (m == "param" || m == "param::func" || m == "param::entry") continue;
    if (TypeWidth(m) > 1) { ++types; continue; }
    return false;
  }
  return types == 1 && i.operands.size() == 2;
}

class Inliner {
public:
  explicit Inliner(const Module &m) : m_(m), masked_(MaskText(m.text)) {
    starts_.push_back(0);
    for (std::size_t i = 0; i < m.text.size(); ++i)
      if (m.text[i] == '\n') starts_.push_back(i + 1);
    for (std::size_t k = 0; k < m.functions.size(); ++k)
      if (m.functions[k].has_body) by_name_.emplace(m.functions[k].name, k);
  }

  // The expanded text and, per output line (0-based), the original line (1-based); nullopt when nothing is inlined.
  std::optional<std::pair<std::string, std::vector<std::uint32_t>>> Run() {
    if (!AnyInlinableCall()) return {};
    if (Cyclic()) return {};
    out_.clear();
    lines_.clear();
    std::size_t at = 0;
    bool changed = false;
    for (const auto &f : m_.functions) {
      if (f.kind != "entry" || !f.has_body) continue;
      Frame frame;
      frame.f = &f;
      hoisted_.clear();
      bool expanded = false;
      Out saved = Swap({});
      try {
        expanded = Rewrite(frame);
      } catch (const Refuse &) {
        expanded = false;
      }
      Out mine = Swap(std::move(saved));
      if (!expanded) continue;
      changed = true;
      Copy(at, f.body.begin);
      Synth("\n" + hoisted_, Line(f.body.begin));
      Append(mine.text, mine.lines);
      at = f.body.end;
      if (out_.size() > kMaxInlinedBytes) return {};
    }
    if (!changed) return {};
    Copy(at, m_.text.size());
    if (out_.size() > kMaxInlinedBytes) return {};
    return std::pair{std::move(out_), std::move(lines_)};
  }

private:
  struct Out {
    std::string text;
    std::vector<std::uint32_t> lines;
  };
  // The renaming context of one function body being emitted.
  struct Frame {
    const Function *f = nullptr;
    std::string prefix;                                    // "" for the entry, "_iK_" for an inlined copy
    Registers regs;                                        // the function's declared registers (callee only)
    std::unordered_set<std::string> locals;                // callee .local object names
    std::unordered_map<std::string, std::string> formals;  // formal name -> argument operand (renamed, caller's)
    std::unordered_map<std::string, ParamVar> formal_vars; // formal name -> declared variable
    std::unordered_map<std::string, std::string> returns;  // return formal name -> return register (caller's)
    std::unordered_map<std::string, ParamVar> return_vars;
    std::string return_label;
    std::unordered_set<std::string> stack;                 // names of the functions being expanded (cycle guard)
  };

  const Module &m_;
  std::string masked_;
  std::vector<std::size_t> starts_;
  std::unordered_map<std::string, std::size_t> by_name_;
  std::string out_;
  std::vector<std::uint32_t> lines_;
  std::uint64_t next_{0};
  std::string hoisted_;

  Out Swap(Out o) {
    Out old{std::move(out_), std::move(lines_)};
    out_ = std::move(o.text);
    lines_ = std::move(o.lines);
    return old;
  }
  std::uint32_t Line(std::size_t at) const {
    return static_cast<std::uint32_t>(std::upper_bound(starts_.begin(), starts_.end(), at) - starts_.begin());
  }
  bool AtLineStart() const { return out_.empty() || out_.back() == '\n'; }
  void Put(char c, std::uint32_t origin) {
    if (AtLineStart()) lines_.push_back(origin);
    out_.push_back(c);
  }
  void Copy(std::size_t a, std::size_t b) {
    auto line = Line(a);
    for (auto k = a; k < b; ++k) {
      Put(m_.text[k], line);
      if (m_.text[k] == '\n') ++line;
    }
  }
  void Synth(const std::string &s, std::uint32_t origin) {
    for (char c : s) Put(c, origin);
  }
  // Appends text emitted into another buffer with its per-line origins; a first line that continues the current
  // output line keeps the current line's origin.
  void Append(const std::string &text, const std::vector<std::uint32_t> &lines) {
    std::size_t line = AtLineStart() ? 0 : 1;
    for (char c : text) {
      if (AtLineStart()) {
        lines_.push_back(line < lines.size() ? lines[line] : (lines.empty() ? 1 : lines.back()));
        ++line;
      }
      out_.push_back(c);
    }
  }
  std::string_view View(Range r) const { return std::string_view(m_.text).substr(r.begin, r.end - r.begin); }
  std::string_view MaskedView(Range r) const { return std::string_view(masked_).substr(r.begin, r.end - r.begin); }

  std::optional<std::size_t> Callee(const Instruction &i) const {
    if (i.control != "call" || i.operands.empty()) return {};
    std::size_t k = 0;
    if (MaskedView(i.operands[0]).starts_with("(")) k = 1;
    if (k >= i.operands.size()) return {};
    const auto name = std::string(TrimSv(MaskedView(i.operands[k])));
    const auto it = by_name_.find(name);
    if (it == by_name_.end() || m_.functions[it->second].kind != "func") return {};
    return it->second;
  }
  bool AnyInlinableCall() const {
    for (const auto &f : m_.functions)
      if (f.kind == "entry" && f.has_body)
        for (const auto &i : f.instructions)
          if (Callee(i)) return true;
    return false;
  }
  // Any cycle among the functions reachable from an entry through direct calls of bodies.
  bool Cyclic() const {
    std::vector<std::uint8_t> state(m_.functions.size(), 0);
    std::function<bool(std::size_t)> visit = [&](std::size_t k) {
      if (state[k] == 1) return true;
      if (state[k] == 2) return false;
      state[k] = 1;
      for (const auto &i : m_.functions[k].instructions)
        if (auto c = Callee(i); c && visit(*c)) return true;
      state[k] = 2;
      return false;
    };
    for (std::size_t k = 0; k < m_.functions.size(); ++k)
      if (m_.functions[k].kind == "entry" && m_.functions[k].has_body && visit(k)) return true;
    return false;
  }

  // Copy of masked text [a, b) with the frame's register / .local renaming; a token naming a formal or a return
  // variable outside an edit refuses the expansion.
  std::string Renamed(const Frame &frame, std::size_t a, std::size_t b) const {
    std::string s;
    s.reserve(b - a + 16);
    for (auto k = a; k < b;) {
      const char c = masked_[k];
      if (c == '%' && k + 1 < b && Head(masked_[k + 1])) {
        auto e = k + 1;
        while (e < b && Ident(masked_[e])) ++e;
        const std::string name = masked_.substr(k + 1, e - k - 1);
        s += '%';
        if (!frame.prefix.empty() && frame.regs.Declared(name)) s += frame.prefix;
        s += name;
        k = e;
        continue;
      }
      if (Head(c) && (k == 0 || !(Ident(masked_[k - 1]) || masked_[k - 1] == '%' || masked_[k - 1] == '.'))) {
        auto e = k + 1;
        while (e < b && Ident(masked_[e])) ++e;
        const std::string name = masked_.substr(k, e - k);
        if (frame.formals.contains(name) || frame.returns.contains(name)) throw Refuse{};
        if (frame.locals.contains(name)) s += frame.prefix;
        s += name;
        k = e;
        continue;
      }
      s += c;
      ++k;
    }
    return s;
  }
  std::string RenamedRange(const Frame &frame, Range r) const { return Renamed(frame, r.begin, r.end); }

  // Width of a register operand text ("%r1") in the frame (entry: from its declarations too).
  static std::uint32_t RegisterWidth(const Registers &regs, std::string_view operand) {
    auto s = TrimSv(operand);
    if (s.size() < 2 || s.front() != '%') return 0;
    return regs.Width(std::string(s.substr(1)));
  }
  static bool Immediate(std::string_view operand) {
    auto s = TrimSv(operand);
    if (s.empty()) return false;
    std::size_t at = s.front() == '-' ? 1 : 0;
    return at < s.size() && std::isdigit(static_cast<unsigned char>(s[at]));
  }

  Registers DeclaredRegisters(const Function &f) const {
    Registers regs;
    for (const auto &d : f.directives)
      if (d.name == ".reg") AddRegisters(regs, MaskedView(d.arguments));
    return regs;
  }

  // Rewrites the body of frame.f into out_; returns whether any call was expanded (always true for a callee frame,
  // which is only built for an expansion). Throws Refuse when the body cannot be expanded exactly.
  bool Rewrite(Frame &frame) {
    const auto &f = *frame.f;
    const bool callee = !frame.prefix.empty();
    const Registers own = callee ? frame.regs : DeclaredRegisters(f);
    // Edits: begin -> (end, replacement text, origin line).
    struct Edit { std::size_t end; std::string text; std::uint32_t origin; bool nested = false; Out body; };
    std::map<std::size_t, Edit> edits;
    const auto add = [&](Range r, std::string text) {
      edits[r.begin] = Edit{r.end, std::move(text), Line(r.begin), false, {}};
    };
    if (callee) {
      for (const auto &d : f.directives) {
        if (d.name == ".shared" || d.name == ".global" || d.name == ".const") throw Refuse{};
        // Declarations of the callee's own top-level scope move to the entry's top (renamed); those of
        // nested scopes (e.g. an inline-asm block's `{ .reg .pred p; ... }`) stay in place, renamed.
        if ((d.name == ".reg" || d.name == ".local") && d.scope.empty()) {
          hoisted_ += "\t" + RenamedRange(frame, d.source) + (MaskedView(d.source).ends_with(";") ? "" : ";") + "\n";
          add(d.source, "");
        }
      }
    }
    bool any = callee;
    // Call sites.
    for (const auto &c : f.instructions) {
      const auto target = Callee(c);
      if (!target) continue;
      const auto &g = m_.functions[*target];
      if (frame.stack.contains(g.name)) throw Refuse{};
      auto site = CallSite(frame, own, c, g);
      if (!site) {
        if (!callee) continue; // the entry keeps this call (unsupported)
        throw Refuse{};
      }
      for (auto &[r, text] : site->edits) add(r, std::move(text));
      // The callee body.
      Frame inner;
      inner.f = &g;
      inner.prefix = "_i" + std::to_string(site->id) + "_";
      inner.regs = DeclaredRegisters(g);
      for (const auto &d : g.directives)
        if (d.name == ".local") {
          auto words = TrimSv(MaskedView(d.arguments));
          // the declared name: the last identifier before an optional [..]
          auto bracket = words.find('[');
          auto head = TrimSv(words.substr(0, bracket));
          auto space = head.find_last_of(" \t");
          inner.locals.insert(std::string(space == std::string_view::npos ? head : head.substr(space + 1)));
        }
      inner.formals = std::move(site->formals);
      inner.formal_vars = std::move(site->formal_vars);
      inner.returns = std::move(site->returns);
      inner.return_vars = std::move(site->return_vars);
      inner.return_label = "$__inl_ret_" + std::to_string(site->id);
      inner.stack = frame.stack;
      inner.stack.insert(f.name);
      inner.stack.insert(g.name);
      Out saved = Swap({});
      Synth("\n{\n", Line(c.source.begin));
      Rewrite(inner);
      Synth("\n}\n" + inner.return_label + ":\n", Line(c.source.begin));
      Out body = Swap(std::move(saved));
      auto &e = edits[c.source.begin];
      e = Edit{c.source.end, {}, Line(c.source.begin), true, std::move(body)};
      any = true;
    }
    if (!any) return false;
    if (callee) {
      for (const auto &i : f.instructions) {
        if (edits.contains(i.source.begin)) continue;
        if (i.control == "return") {
          std::string pred;
          if (i.predicate) pred = std::string("@") + (i.predicate_negated ? "!" : "") +
                                  RenamedText(frame, *i.predicate) + " ";
          add(i.source, pred + "bra " + frame.return_label + ";");
          continue;
        }
        if (i.opcode == "ld" && HasModifier(i, "param")) {
          const auto name = WholeAddress(MaskedView(i.operands.size() == 2 ? i.operands[1] : Range{}));
          if (!name.empty() && frame.formals.contains(name)) {
            add(i.source, FormalLoad(frame, i, name));
            continue;
          }
        }
        if (i.opcode == "st" && HasModifier(i, "param")) {
          const auto name = WholeAddress(MaskedView(i.operands.size() == 2 ? i.operands[0] : Range{}));
          if (!name.empty() && frame.returns.contains(name)) {
            if (!PlainParamAccess(i)) throw Refuse{};
            const auto [type, width] = AccessType(i);
            const auto &var = frame.return_vars.at(name);
            const auto src = TrimSv(MaskedView(i.operands[1]));
            if (width != var.width || (!Immediate(src) && RegisterWidth(own, src) != width)) throw Refuse{};
            add(i.source, "mov.b" + std::to_string(width) + " " + frame.returns.at(name) + ", " +
                              RenamedRange(frame, i.operands[1]) + ";");
            continue;
          }
        }
      }
    }
    // Emit [body.begin, body.end) with the edits; text between edits is renamed (callee) or copied (entry).
    std::size_t at = f.body.begin;
    const auto emit_plain = [&](std::size_t a, std::size_t b) {
      if (a >= b) return;
      if (callee) Synth(Renamed(frame, a, b), Line(a));
      else Copy(a, b);
    };
    // Renamed text keeps newlines, so line origins of a renamed run are recomputed per line.
    for (auto &[begin, e] : edits) {
      if (begin < at) throw Refuse{}; // overlapping edits (not expected)
      if (callee) EmitRenamedLines(frame, at, begin);
      else emit_plain(at, begin);
      if (e.nested) Append(e.body.text, e.body.lines);
      else Synth(e.text, e.origin);
      at = e.end;
    }
    if (callee) EmitRenamedLines(frame, at, f.body.end);
    else emit_plain(at, f.body.end);
    return true;
  }
  void EmitRenamedLines(const Frame &frame, std::size_t a, std::size_t b) {
    while (a < b) {
      auto nl = masked_.find('\n', a);
      const auto stop = (nl == std::string::npos || nl >= b) ? b : nl + 1;
      Synth(Renamed(frame, a, stop), Line(a));
      a = stop;
    }
  }
  std::string RenamedText(const Frame &frame, const std::string &token) const {
    if (token.size() > 1 && token.front() == '%' && !frame.prefix.empty() && frame.regs.Declared(token.substr(1)))
      return "%" + frame.prefix + token.substr(1);
    return token;
  }

  // ld.param of a formal: a whole-width load is a mov from the argument; a narrower load at offset 0 is a bit-field
  // extract of the low bits (sign- or zero-extended as the load's type says) and a conversion to the destination.
  std::string FormalLoad(const Frame &frame, const Instruction &i, const std::string &name) {
    if (!PlainParamAccess(i)) throw Refuse{};
    const auto [type, width] = AccessType(i);
    const auto &var = frame.formal_vars.at(name);
    const auto &arg = frame.formals.at(name);
    const auto dst = RenamedRange(frame, i.operands[0]);
    const auto dw = RegisterWidth(frame.regs, MaskedView(i.operands[0]));
    if (!dw || dw == 1) throw Refuse{};
    if (width == var.width) {
      if (dw != width) throw Refuse{};
      return "mov.b" + std::to_string(width) + " " + dst + ", " + arg + ";";
    }
    if (width > var.width || arg.empty() || arg.front() != '%' || var.width < 16) throw Refuse{};
    const bool sign = type.front() == 's';
    const auto pw = std::to_string(var.width);
    const auto tmp = "%_x" + std::to_string(next_++);
    std::string s = "bfe." + std::string(sign ? "s" : "u") + pw + " " + tmp + ", " + arg + ", 0, " +
                    std::to_string(width) + "; ";
    if (dw == var.width) s += "mov.b" + pw + " " + dst + ", " + tmp + ";";
    else if (dw < var.width) s += "cvt.u" + std::to_string(dw) + ".u" + pw + " " + dst + ", " + tmp + ";";
    else s += "cvt." + std::string(sign ? "s" : "u") + std::to_string(dw) + "." + (sign ? "s" : "u") + pw + " " +
              dst + ", " + tmp + ";";
    hoisted_ += "\t.reg .b" + pw + " " + tmp + ";\n";
    return s;
  }

  struct Site {
    std::uint64_t id{};
    std::vector<std::pair<Range, std::string>> edits;
    std::unordered_map<std::string, std::string> formals, returns;
    std::unordered_map<std::string, ParamVar> formal_vars, return_vars;
  };
  // The call-sequence rewrite of one call c (in frame) of g; nullopt when the site is not in the exact form.
  std::optional<Site> CallSite(const Frame &frame, const Registers &own, const Instruction &c, const Function &g) {
    if (c.predicate || c.scope.empty()) return {};
    for (const auto &p : g.parameters) if (p.storage != ".param" || p.array || !p.name) return {};
    for (const auto &p : g.returns) if (p.storage != ".param" || p.array || !p.name) return {};
    // Operands: [(rets),] name [, (args)]
    std::size_t k = 0;
    std::vector<std::string> rets, args;
    const auto list = [&](Range r, std::vector<std::string> &into) {
      auto s = TrimSv(MaskedView(r));
      if (s.size() < 2 || s.front() != '(' || s.back() != ')') return false;
      s = s.substr(1, s.size() - 2);
      while (!TrimSv(s).empty()) {
        const auto comma = s.find(',');
        into.emplace_back(TrimSv(s.substr(0, comma)));
        if (into.back().empty()) return false;
        if (comma == std::string_view::npos) break;
        s = s.substr(comma + 1);
      }
      return true;
    };
    if (MaskedView(c.operands[0]).starts_with("(")) {
      if (!list(c.operands[0], rets)) return {};
      k = 1;
    }
    ++k; // callee name
    if (k < c.operands.size()) {
      if (!list(c.operands[k], args)) return {};
      ++k;
    }
    if (k != c.operands.size()) return {};
    if (rets.size() != g.returns.size() || args.size() != g.parameters.size()) return {};
    Site site;
    site.id = next_++;
    // Call-sequence variables declared in the call's scope.
    std::map<std::string, ParamVar> vars; // ordered: the hoisted declarations are emitted in name order
    std::map<std::string, std::string> regs;
    for (const auto &d : frame.f->directives) {
      if (d.name != ".param" || d.scope != c.scope) continue;
      auto parsed = ScalarParam(MaskedView(d.arguments));
      if (!parsed) return {};
      const auto reg = "%_c" + std::to_string(site.id) + "_" + parsed->first;
      vars[parsed->first] = parsed->second;
      regs[parsed->first] = reg;
      site.edits.push_back({d.source, ""});
    }
    std::string decls;
    for (const auto &[name, var] : vars) decls += "\t.reg ." + var.type + " " + regs.at(name) + ";\n";
    // st.param / ld.param of the variables in the call's scope.
    std::unordered_set<std::string> stored, loaded;
    for (const auto &i : frame.f->instructions) {
      if (i.scope != c.scope || &i == &c) continue;
      const bool st = i.opcode == "st" && HasModifier(i, "param"), ld = i.opcode == "ld" && HasModifier(i, "param");
      if (!st && !ld) {
        // any other use of a variable name in this scope refuses
        for (const auto &r : i.operands) {
          const auto text = MaskedView(r);
          for (const auto &[name, var] : vars)
            if (ContainsWord(text, name)) return {};
        }
        continue;
      }
      const auto name = WholeAddress(MaskedView(i.operands.size() == 2 ? i.operands[st ? 0 : 1] : Range{}));
      if (name.empty() || !vars.contains(name)) continue; // e.g. ld.param of a kernel parameter
      if (!PlainParamAccess(i)) return {};
      const auto [type, width] = AccessType(i);
      const auto &var = vars.at(name);
      if (width != var.width) return {};
      const auto other = TrimSv(MaskedView(i.operands[st ? 1 : 0]));
      if (!(st && Immediate(other)) && RegisterWidth(own, other) != width) return {};
      const auto renamed = RenamedRange(frame, i.operands[st ? 1 : 0]);
      site.edits.push_back({i.source, st ? "mov.b" + std::to_string(width) + " " + regs.at(name) + ", " + renamed + ";"
                                         : "mov.b" + std::to_string(width) + " " + renamed + ", " + regs.at(name) + ";"});
      (st ? stored : loaded).insert(name);
    }
    // Bind formals and returns.
    for (std::size_t n = 0; n < args.size(); ++n) {
      const auto &formal = g.parameters[n];
      auto fv = ScalarParam(MaskedView(formal.source).substr(std::string_view(".param").size()));
      if (!fv || fv->first != *formal.name) return {};
      std::string operand;
      if (vars.contains(args[n])) {
        if (vars.at(args[n]).width != fv->second.width || !stored.contains(args[n])) return {};
        operand = regs.at(args[n]);
      } else return {}; // arguments other than call-sequence variables are not taken
      site.formals[*formal.name] = operand;
      site.formal_vars[*formal.name] = fv->second;
    }
    for (std::size_t n = 0; n < rets.size(); ++n) {
      const auto &formal = g.returns[n];
      auto fv = ScalarParam(MaskedView(formal.source).substr(std::string_view(".param").size()));
      if (!fv || fv->first != *formal.name || !vars.contains(rets[n]) ||
          vars.at(rets[n]).width != fv->second.width)
        return {};
      site.returns[*formal.name] = regs.at(rets[n]);
      site.return_vars[*formal.name] = fv->second;
    }
    hoisted_ += decls;
    return site;
  }
  static bool ContainsWord(std::string_view text, const std::string &word) {
    for (auto at = text.find(word); at != std::string_view::npos; at = text.find(word, at + 1)) {
      const bool left = at == 0 || !(Ident(text[at - 1]) || text[at - 1] == '%');
      const bool right = at + word.size() >= text.size() || !Ident(text[at + word.size()]);
      if (left && right) return true;
    }
    return false;
  }

};

} // namespace inliner
