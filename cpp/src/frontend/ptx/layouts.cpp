#include "layouts.h"

#include "operands.h"
#include "sentryward/support/text.h"
#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <regex>
#include <set>
#include <sstream>
#include <tuple>

namespace sentryward::frontend::ptx {
namespace {
[[noreturn]] void Fail(std::string message) {
  throw LayoutError(std::move(message));
}
bool Has(const Instruction &instruction, std::string_view modifier) {
  return std::find(instruction.modifiers.begin(), instruction.modifiers.end(),
                   modifier) != instruction.modifiers.end();
}
struct LdstShape {
  std::string_view shape;
  std::uint32_t repeat{};
};
LdstShape Shape(const Instruction &instruction) {
  LdstShape result;
  unsigned shapes = 0, repeats = 0;
  for (const auto &modifier : instruction.modifiers) {
    if (modifier == "16x64b" || modifier == "16x128b" ||
        modifier == "16x256b" || modifier == "16x32bx2" ||
        modifier == "32x32b") {
      result.shape = modifier;
      ++shapes;
    }
    if (modifier == "x1" || modifier == "x2" || modifier == "x4" ||
        modifier == "x8" || modifier == "x16" || modifier == "x32" ||
        modifier == "x64" || modifier == "x128") {
      result.repeat =
          static_cast<std::uint32_t>(std::stoul(modifier.substr(1)));
      ++repeats;
    }
  }
  if (shapes != 1 || repeats != 1)
    Fail("tcgen05 ld/st requires exactly one shape and repeat factor");
  return result;
}
void Rectangle(std::vector<ByteInterval> &result, std::uint32_t lane,
               std::uint32_t column, std::uint32_t lanes, std::uint32_t columns,
               std::uint32_t limit) {
  if (!lanes || !columns || lane >= 128 || lanes > 128 - lane)
    Fail("TMEM rectangle exceeds its lane domain");
  if (!limit || limit > 512 || column > limit || columns > limit - column)
    Fail("TMEM rectangle exceeds its allocation columns");
  result.reserve(result.size() + lanes);
  for (auto row = lane; row < lane + lanes; ++row)
    result.push_back(
        {EncodeCellByteOffset(row, column), std::uint64_t{columns} * 4});
}
MmaDescriptor StandardMma(const Instruction &instruction, std::uint64_t idesc,
                          std::optional<std::uint32_t> part, bool output = false) {
  if (instruction.opcode != "tcgen05" || !Has(instruction, "mma"))
    Fail("instruction is not tcgen05.mma");
  if (Has(instruction, "cta_group::2") && (!part || *part > 1))
    Fail("cta_group::2 MMA requires local group part 0 or 1");
  const bool ws = Has(instruction, "ws");
  if (ws && Has(instruction, "cta_group::2"))
    Fail(".ws MMA supports only cta_group::1");
  std::string_view kind;
  unsigned kinds = 0;
  for (const auto &modifier : instruction.modifiers) {
    if (modifier == "block_scale" || (modifier == "sp" && (!output || ws)) ||
        modifier == "ashift" || modifier.starts_with("collector::"))
      Fail("MMA variant requires a different exact layout");
    if (modifier.starts_with("kind::")) {
      kind = std::string_view(modifier).substr(6);
      ++kinds;
    }
  }
  if (kinds != 1)
    Fail("tcgen05.mma requires exactly one kind qualifier");
  auto descriptor = DecodeMmaDescriptor(kind, idesc);
  if (descriptor.sparse && (!output || ws))
    Fail("sparse MMA requires additional metadata layout");
  if (ws && !WsMmaShape(descriptor.m, descriptor.n))
    Fail(".ws MMA shape is outside the PTX shape list");
  return descriptor;
}
std::uint64_t Integer(const nlohmann::json &value, std::string_view name,
                      std::uint64_t minimum = 0) {
  if (!value.is_number_integer() ||
      (value.is_number_integer() && !value.is_number_unsigned() &&
       value.get<std::int64_t>() < 0))
    Fail(std::string(name) + " must be a nonnegative integer");
  const auto number = value.get<std::uint64_t>();
  if (number < minimum)
    Fail(std::string(name) + " is below its minimum");
  return number;
}
std::vector<std::uint64_t> Vector(const nlohmann::json &descriptor,
                                  std::string_view key, std::uint64_t minimum = 1) {
  auto found = descriptor.find(std::string(key));
  if (found == descriptor.end() || !found->is_array())
    Fail(std::string(key) + " must be an explicit integer vector");
  std::vector<std::uint64_t> values;
  values.reserve(found->size());
  for (const auto &value : *found)
    values.push_back(Integer(value, key, minimum));
  return values;
}
void AppendSegment(std::vector<TmaTransferSegment> &segments,
                   TmaTransferSegment segment) {
  if (!segments.empty()) {
    auto &previous = segments.back();
    const bool global_continues =
        (!previous.global_offset && !segment.global_offset) ||
        (previous.global_offset && segment.global_offset &&
         *previous.global_offset <=
             std::numeric_limits<std::uint64_t>::max() - previous.bytes &&
         *previous.global_offset + previous.bytes == *segment.global_offset);
    // Gather rows never merge: each abstract row carries its own coordinate.
    if (previous.abstract_global == segment.abstract_global &&
        previous.gather_row == segment.gather_row &&
        previous.target_rank == segment.target_rank &&
        previous.logical_offset + previous.bytes == segment.logical_offset &&
        previous.shared_offset + previous.bytes == segment.shared_offset &&
        global_continues) {
      previous.bytes += segment.bytes;
      return;
    }
  }
  segments.push_back(std::move(segment));
}
std::string ScopedKey(std::span<const std::uint32_t> scope,
                      std::string_view name) {
  std::string key;
  for (const auto part : scope) {
    key += std::to_string(part);
    key += '.';
  }
  key += ':';
  key += name;
  return key;
}
std::string Trim(std::string_view value) { return std::string(TrimChars(value, " \t\n\r")); }
// The swizzle bits of a tensor map's swizzle mode (kSwizzle128BAtom32 for 128B_atom32B), or
// nullopt for an unsupported mode.
std::optional<unsigned> SwizzleBits(std::string_view swizzle) {
  if (swizzle == "none") return 0;
  if (swizzle == "32B") return 1;
  if (swizzle == "64B") return 2;
  if (swizzle == "128B") return 3;
  if (swizzle == "128B_atom32B") return kSwizzle128BAtom32;
  return std::nullopt;
}
} // namespace

std::pair<std::uint32_t, std::uint32_t>
DecodeTmemAddress(std::uint64_t address) {
  if (address > 0xffffffffULL || (address & ~std::uint64_t{0x007f01ff})) {
    std::ostringstream text;
    text << "TMEM address has non-address bits set (0x" << std::hex << address << ")";
    Fail(text.str());
  }
  return {static_cast<std::uint32_t>((address >> 16) & 0x7f),
          static_cast<std::uint32_t>(address & 0x1ff)};
}
std::uint64_t EncodeCellByteOffset(std::uint32_t lane, std::uint32_t column) {
  if (lane >= 128 || column >= 512)
    Fail("TMEM cell outside its lane/column domain");
  return 4ULL * (lane * 512 + column);
}
std::uint64_t SwizzleByteAddress(std::uint64_t address, unsigned bits) {
  if (bits == kSwizzle128BAtom32)
    return address ^ (((address >> 7) & 3) << 5);
  if (bits > 3)
    Fail("unsupported shared swizzle bit count");
  return address ^ (((address >> 7) & ((1U << bits) - 1)) << 4);
}
std::vector<ByteInterval> MergeIntervals(std::vector<ByteInterval> intervals) {
  std::sort(intervals.begin(), intervals.end(),
            [](const auto &a, const auto &b) {
              return std::tie(a.offset, a.size) < std::tie(b.offset, b.size);
            });
  std::size_t output = 0;
  for (const auto interval : intervals) {
    if (!interval.size ||
        interval.offset >
            std::numeric_limits<std::uint64_t>::max() - interval.size)
      Fail("invalid byte interval");
    if (output && interval.offset <= intervals[output - 1].offset +
                                         intervals[output - 1].size) {
      auto &previous = intervals[output - 1];
      previous.size = std::max(previous.offset + previous.size,
                               interval.offset + interval.size) -
                      previous.offset;
    } else {
      intervals[output++] = interval;
    }
  }
  intervals.resize(output);
  return intervals;
}
ExactTmemFootprint DecodeLdstFootprint(const Instruction &instruction,
                                       std::uint64_t taddr,
                                       std::string resource,
                                       std::optional<std::uint64_t> split,
                                       std::optional<std::uint32_t> columns,
                                       std::optional<std::uint32_t> warp) {
  if (instruction.opcode != "tcgen05" || instruction.modifiers.empty() ||
      (instruction.modifiers[0] != "ld" && instruction.modifiers[0] != "st"))
    Fail("instruction is not tcgen05 ld/st");
  if (resource.empty())
    Fail("TMEM resource identity cannot be empty");
  const auto shape = Shape(instruction);
  const auto [lane, column] = DecodeTmemAddress(taddr);
  std::array<std::array<std::uint32_t, 4>, 2> rectangles{};
  unsigned count = 1;
  if (shape.shape == "32x32b")
    rectangles[0] = {lane, column, 32, shape.repeat};
  else if (shape.shape == "16x64b")
    rectangles[0] = {lane, column, 16, 2 * shape.repeat};
  else if (shape.shape == "16x128b")
    rectangles[0] = {lane, column, 16, 4 * shape.repeat};
  else if (shape.shape == "16x256b")
    rectangles[0] = {lane, column, 16, 8 * shape.repeat};
  else {
    if (!split || *split > std::numeric_limits<std::uint32_t>::max() - taddr)
      Fail("16x32bx2 requires a valid nonnegative half-split offset");
    const auto [second_lane, second_column] = DecodeTmemAddress(taddr + *split);
    rectangles[0] = {lane, column, 16, shape.repeat};
    rectangles[1] = {second_lane, second_column, 16, shape.repeat};
    count = 2;
  }
  std::vector<ByteInterval> intervals;
  for (unsigned index = 0; index < count; ++index) {
    auto rectangle = rectangles[index];
    if (warp) {
      if (*warp >= 4)
        Fail("warp index within warpgroup is outside [0,4)");
      const auto local = rectangle[0] % 32;
      if (local + rectangle[2] > 32)
        Fail("TMEM ld/st crosses the issuing warp chunk");
      rectangle[0] = 32 * *warp + local;
    }
    Rectangle(intervals, rectangle[0], rectangle[1], rectangle[2], rectangle[3],
              columns.value_or(512));
  }
  ExactTmemFootprint result{std::move(resource), {}, {}};
  (instruction.modifiers[0] == "ld" ? result.reads : result.writes) =
      MergeIntervals(std::move(intervals));
  return result;
}
std::vector<ByteInterval>
DecodeLdstLaneRegisters(const Instruction &instruction, std::uint64_t taddr,
                        std::uint32_t lane_id, std::uint32_t warp,
                        std::optional<std::uint32_t> columns,
                        std::optional<std::uint64_t> split) {
  if (instruction.opcode != "tcgen05" || instruction.modifiers.empty() ||
      (instruction.modifiers[0] != "ld" && instruction.modifiers[0] != "st"))
    Fail("instruction is not tcgen05 ld/st");
  if (lane_id >= 32 || warp >= 4)
    Fail("thread lane or warp index is outside its domain");
  for (const auto &modifier : instruction.modifiers)
    if (modifier == "red")
      Fail("packed/reduced TMEM registers need a separate map");
  const bool packed = std::find(instruction.modifiers.begin(), instruction.modifiers.end(), "pack::16b") != instruction.modifiers.end() ||
      std::find(instruction.modifiers.begin(), instruction.modifiers.end(), "unpack::16b") != instruction.modifiers.end();
  const auto shape = Shape(instruction);
  if (shape.shape == "16x32bx2") {
    // PTX matrix fragment: lanes 0..15 use taddr; lanes 16..31 use
    // taddr + immHalfSplitoff. Register r advances one column (two
    // columns for pack/unpack). The offset is an encoded address offset,
    // not necessarily just a column offset.
    if (!split || taddr > UINT32_MAX || *split > UINT32_MAX - taddr)
      Fail("16x32bx2 requires a valid nonnegative half-split offset");
    const auto first = DecodeTmemAddress(taddr);
    const auto second = DecodeTmemAddress(taddr + *split);
    const unsigned halves = packed ? 2U : 1U;
    const auto limit = columns.value_or(512);
    const auto width = halves * shape.repeat;
    for (const auto base : {first, second})
      if (base.first % 32 + 16 > 32 || !limit || limit > 512 ||
          base.second > limit || width > limit - base.second)
        Fail("TMEM split lane-register footprint exceeds allocation or warp chunk");
    const auto base = lane_id < 16 ? first : second;
    const auto row = 32 * warp + base.first % 32 + lane_id % 16;
    std::vector<ByteInterval> result;
    result.reserve(halves * shape.repeat);
    for (unsigned reg = 0; reg < shape.repeat; ++reg)
      for (unsigned half = 0; half < halves; ++half)
        result.push_back({EncodeCellByteOffset(row, base.second + halves * reg + half),
                          packed ? 2U : 4U});
    return result;
  }
  const unsigned per_repeat = shape.shape == "32x32b"    ? 1
                              : shape.shape == "16x128b" ? 2
                              : shape.shape == "16x256b" ? 4
                                                         : 0;
  if (!per_repeat || per_repeat * shape.repeat > 128)
    throw LayoutError("TMEM register vector layout is unsupported", "tmem_register_layout_unsupported",
      {{"shape",shape.shape},{"repeat",shape.repeat},{"register_count",per_repeat?nlohmann::json(per_repeat*shape.repeat):nlohmann::json(nullptr)}});
  // Validate dimensions without allocating a collective footprint per lane.
  const auto [base_lane, base_column] = DecodeTmemAddress(taddr);
  const auto rows = shape.shape == "32x32b" ? 32U : 16U;
  const auto width = (packed ? 2U : 1U) * shape.repeat * (shape.shape == "32x32b"    ? 1U
                                     : shape.shape == "16x128b" ? 4U
                                                                : 8U);
  const auto limit = columns.value_or(512);
  if (base_lane % 32 + rows > 32 || !limit || limit > 512 ||
      base_column > limit || width > limit - base_column)
    Fail("TMEM lane-register footprint exceeds allocation or warp chunk");
  std::vector<ByteInterval> result;
  result.reserve(per_repeat * shape.repeat);
  for (unsigned reg = 0; reg < per_repeat * shape.repeat; ++reg) {
    unsigned row, col;
    if (shape.shape == "32x32b") {
      row = lane_id;
      col = reg;
    } else if (shape.shape == "16x128b") {
      row = lane_id / 4 + 8 * (reg % 2);
      col = lane_id % 4 + 4 * (reg / 2);
    } else {
      row = lane_id / 4 + 8 * ((reg % 4) / 2);
      col = 2 * (lane_id % 4) + reg % 2 + 8 * (reg / 4);
    }
    for (unsigned half = 0; half < (packed ? 2U : 1U); ++half)
      result.push_back({EncodeCellByteOffset(32 * warp + base_lane % 32 + row,
                       base_column + (packed ? 2 * col + half : col)),
                       packed ? 2U : 4U});
  }
  return result;
}
std::optional<MmaDataPath> DecodeMmaDataPath(std::uint32_t m, std::uint32_t cta_group, bool ws,
                                             bool sparse) {
  if (cta_group == 1 && ws && (m == 32 || m == 64 || m == 128))
    return MmaDataPath{m, kTmemLanes / m}; // layouts G (1x4), E (2x2) and D (4x1)
  if (cta_group == 1 && m == 128)
    return MmaDataPath{m}; // layout D
  if (cta_group == 1 && m == 64)
    return MmaDataPath{m, 1, true}; // layout F
  if (cta_group == 2 && !ws && m == 128)
    return sparse ? MmaDataPath{m / 2, 1, true} // layout C
                  : MmaDataPath{m / 2, 2};      // layout B (2x2)
  if (cta_group == 2 && !ws && m == 256)
    return MmaDataPath{m / 2}; // layout A
  return std::nullopt;
}
std::vector<ByteInterval> DecodeScaleFootprint(std::uint64_t taddr,
    unsigned selector, unsigned rows, unsigned vector_bytes, bool operand_b,
    std::optional<std::uint32_t> columns) {
  // PTX ISA 9.7.18.10.7.3 (Figures 257-259, scale_vec::1X/2X/4X): TMEM column X + j, lane l of every
  // 32-lane partition holds the scale factor(s) of B row (column of B) 32 j + l, duplicated to all
  // four partitions; so N rows take ceil(N / 32) columns, the last one only lanes 0..(N mod 32) - 1
  // of each partition when N is not a multiple of 32. N is any block-scaled MMA N (PTX ISA Table 48:
  // multiples of 8 up to 256; cta_group::2 multiples of 16). Scale A keeps 128/256 rows. The K = 96
  // forms (block16/block32, Figures 260-275, other layouts) never reach here:
  // DecodeBlockScaledDescriptor refuses their K-dimension bits. O(128 * ceil(rows / 32)).
  const bool b_rows = operand_b && rows % 8 == 0 && rows >= 8 && rows <= 256;
  if (taddr > UINT32_MAX || selector >= 4 || (vector_bytes != 1 && vector_bytes != 2 && vector_bytes != 4) ||
      selector % vector_bytes || (rows != 128 && rows != 256 && !b_rows))
    Fail("invalid scale footprint operands (operand " + std::string(operand_b ? "B" : "A") + ", rows " +
         std::to_string(rows) + ", selector " + std::to_string(selector) + ", vector bytes " +
         std::to_string(vector_bytes) + ")");
  const auto [lane, column] = DecodeTmemAddress(taddr & 0x3fffffff);
  if (lane) Fail("replicated scale base must select lane zero");
  const unsigned width = (rows + 31) / 32;
  std::vector<ByteInterval> result, bounds;
  Rectangle(bounds, 0, column, 128, width, columns.value_or(512));
  // Lane-major, then column (the order semantic_program.cpp maps to logical rows): the cells that hold a scale.
  for (unsigned row = 0; row < 128; ++row)
    for (unsigned c = 0; c < width; ++c)
      if (32 * c + row % 32 < rows)
        result.push_back({EncodeCellByteOffset(row, column + c) + selector, vector_bytes});
  return result;
}
std::vector<ByteInterval> DecodeSparseMetadataFootprint(std::uint64_t idesc,
    std::uint64_t taddr, unsigned group, std::string_view kind,
    std::optional<std::uint32_t> columns) {
  // PTX ISA 9.7.18.10.9.4 (sparsity selector), M = 128 / 256: .kind::f16 (Figure 288) and .kind::tf32
  // (Figure 290) have the same layout, two 32-bit columns of which the selector (0 or 1) picks one;
  // .kind::f8f6f4 and .kind::i8 share Figure 292, both columns, and their selector "must be 0".
  if (kind != "f16" && kind != "tf32" && kind != "f8f6f4" && kind != "i8")
    Fail("unsupported sparse metadata kind");
  const bool one_column = kind == "f16" || kind == "tf32";
  const auto desc = DecodeMmaDescriptor(kind, idesc);
  if (!desc.sparse || (group != 1 && group != 2) || desc.m != 128 * group ||
      (idesc & 3) > (one_column ? 1U : 0U)) Fail("unsupported sparse metadata layout");
  const auto [lane, column] = DecodeTmemAddress(taddr);
  std::vector<ByteInterval> result;
  Rectangle(result, lane, column + (idesc & 3), 128, one_column ? 1 : 2, columns.value_or(512));
  return result;
}
namespace {
// Shared-memory descriptor layout field (bits 61-63) -> swizzle code of SwizzleByteAddress.
// 0 none, 1 128B with 32B atomicity, 2 128B, 4 64B, 6 32B (PTX ISA tcgen05 shared memory descriptor).
unsigned DescriptorSwizzle(unsigned layout) {
  return layout == 0 ? 0 : layout == 1 ? kSwizzle128BAtom32 : layout == 2 ? 3 : layout == 4 ? 2 : 1;
}
// 16-byte units along one swizzle line (MN extent of the MN-major atom) and K lines per MN-major atom.
// PTX ISA Table 67: MN-major atoms (128-bit elements) 8x8 (128B), 4x8 (64B), 2x8 (32B), 1x8 (none),
// 8x4 for 128B swizzling with 32B atomicity (Figure 225: K line k of the atom is the 128-byte line k).
unsigned SwizzleLineUnits(unsigned swizzle) {
  return swizzle == kSwizzle128BAtom32 ? 8 : 1U << swizzle;
}
unsigned SwizzleAtomLines(unsigned swizzle) {
  return swizzle == kSwizzle128BAtom32 ? 4 : 8;
}
}  // namespace
SharedMemoryDescriptor DecodeSharedMemoryDescriptor(std::uint64_t value) {
  if (value & ((3ULL << 14) | (3ULL << 30) | (1ULL << 48) | (0xffULL << 53)))
    Fail("shared descriptor has reserved bits set");
  if (((value >> 46) & 3) != 1)
    Fail("shared descriptor is not Blackwell version 1");
  const auto layout = static_cast<unsigned>(value >> 61);
  if (layout != 0 && layout != 1 && layout != 2 && layout != 4 && layout != 6)
    Fail("invalid shared descriptor layout");
  return {static_cast<unsigned>(value & 0x3fff) << 4,
          static_cast<unsigned>((value >> 16) & 0x3fff) << 4,
          static_cast<unsigned>((value >> 32) & 0x3fff) << 4,
          static_cast<unsigned>((value >> 49) & 7),
          layout,
          bool(value & (1ULL << 52))};
}
std::vector<ByteInterval>
DecodeSharedMatrixFootprint(std::uint64_t value, std::uint32_t mn,
                            std::uint32_t k, std::uint32_t element_bits,
                            std::string_view major) {
  const auto d = DecodeSharedMemoryDescriptor(value);
  if (element_bits != 8 && element_bits != 16 && element_bits != 32)
    Fail("packed shared MMA input is not decoded");
  if ((major != "mn" && major != "k") || !mn || !k)
    Fail("invalid shared matrix dimensions or major mode");
  if (d.leading_absolute)
    Fail("shared MMA descriptor requires unsupported canonical layout");
  const unsigned bits = DescriptorSwizzle(d.layout);
  // 128B swizzling with 32B atomicity: MN-major only (Table 67 has no K-major atom), and of the
  // element sizes only 32-bit operands may use it (Table 65).
  if (bits == kSwizzle128BAtom32 && (major != "mn" || element_bits != 32))
    Fail("128B swizzle with 32B atomicity requires an MN-major 32-bit operand");
  const unsigned atom = SwizzleLineUnits(bits), lines = SwizzleAtomLines(bits);
  if (d.base_offset)
    Fail("nonzero swizzle base offset requires a relative-origin mapping");
  const auto normalized = 128 / element_bits;
  if (mn % normalized || k % normalized)
    Fail("matrix does not tile normalized 128-bit elements");
  const auto leading = d.leading_byte_offset / 16,
             stride = d.stride_byte_offset / 16;
  // Physical descriptors have an 18-bit address domain, so a fixed-size bitset
  // avoids tree nodes and repeated sort/deduplicate work per matrix element.
  std::array<std::uint64_t, (1 << 14) / 64> seen{};
  std::vector<ByteInterval> intervals;
  auto add = [&](std::uint64_t chunk) {
    const auto raw = d.start_address + 16 * chunk;
    if (raw > (1U << 18) - 16)
      Fail("shared MMA footprint exceeds 18-bit address domain");
    const auto address = SwizzleByteAddress(raw, bits);
    const auto index = address / 16;
    const auto mask = std::uint64_t{1} << (index % 64);
    // Python's chunk set coalesces repeated logical chunks. XOR swizzling is
    // bijective, hence the same physical chunk can safely be deduplicated here.
    if (!(seen[index / 64] & mask)) {
      seen[index / 64] |= mask;
      intervals.push_back({address, 16});
    }
  };
  if (major == "mn") {
    const auto chunks = mn / normalized;
    if (chunks % atom || k % lines)
      Fail("MN-major matrix does not tile swizzle atom");
    for (unsigned outer = 0; outer < chunks / atom; ++outer)
      for (unsigned inner = 0; inner < atom; ++inner)
        for (unsigned ko = 0; ko < k / lines; ++ko)
          for (unsigned ki = 0; ki < lines; ++ki)
            add(!bits ? std::uint64_t{outer} * stride + ki +
                            std::uint64_t{ko} * leading
                      : inner + std::uint64_t{outer} * leading + ki * atom +
                            std::uint64_t{ko} * stride);
  } else {
    if (mn % 8)
      Fail("K-major matrix MN dimension does not tile groups of eight");
    for (unsigned outer = 0; outer < mn / 8; ++outer)
      for (unsigned inner = 0; inner < 8; ++inner)
        for (unsigned chunk = 0; chunk < k / normalized; ++chunk)
          add(!bits ? inner + std::uint64_t{outer} * stride +
                          std::uint64_t{chunk} * leading
                    : inner * atom + std::uint64_t{outer} * stride + chunk);
  }
  return MergeIntervals(std::move(intervals));
}
std::vector<ByteInterval>
DecodeSharedMatrixElements(std::uint64_t descriptor, std::uint32_t mn,
                           std::uint32_t k, std::uint32_t element_bits,
                           std::string_view major) {
  if (std::uint64_t{mn} * k > (1u << 22))
    Fail("shared matrix element enumeration exceeds resource limit");
  // The footprint decoder supplies the canonical-layout validity checks.
  (void)DecodeSharedMatrixFootprint(descriptor, mn, k, element_bits, major);
  const auto d = DecodeSharedMemoryDescriptor(descriptor);
  const unsigned swizzle = DescriptorSwizzle(d.layout);
  const unsigned atom = SwizzleLineUnits(swizzle), lines = SwizzleAtomLines(swizzle),
                 normalized = 128 / element_bits;
  const auto leading = d.leading_byte_offset / 16, stride = d.stride_byte_offset / 16;
  const auto bytes = element_bits / 8;
  std::vector<ByteInterval> result;
  result.reserve(std::uint64_t{mn} * k);
  // PTX canonical SMEM layouts: logical coordinates remain (MN,K).
  // https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-shared-memory-layout
  for (unsigned row = 0; row < mn; ++row)
    for (unsigned column = 0; column < k; ++column) {
      std::uint64_t chunk;
      unsigned element;
      if (major == "mn") {
        const unsigned outer = row / (normalized * atom), inner = row / normalized % atom;
        const unsigned ko = column / lines, ki = column % lines;
        chunk = !swizzle ? std::uint64_t{outer} * stride + ki + std::uint64_t{ko} * leading
                         : inner + std::uint64_t{outer} * leading + ki * atom + std::uint64_t{ko} * stride;
        element = row % normalized;
      } else {
        const unsigned outer = row / 8, inner = row % 8, part = column / normalized;
        chunk = !swizzle ? inner + std::uint64_t{outer} * stride + std::uint64_t{part} * leading
                         : inner * atom + std::uint64_t{outer} * stride + part;
        element = column % normalized;
      }
      result.push_back({SwizzleByteAddress(d.start_address + 16 * chunk, swizzle) + bytes * element, bytes});
    }
  return result;
}

void ForEachSharedMatrixMapping(std::uint64_t descriptor, std::uint32_t mn,
    std::uint32_t k, std::uint32_t element_bits, std::string_view major,
    const std::function<void(const MatrixByteMapping&)>& consume) {
  // Reuse canonical validity and physical-bound checks. This visits 16-byte
  // physical chunks, not individual numerical elements.
  (void)DecodeSharedMatrixFootprint(descriptor,mn,k,element_bits,major);
  const auto d=DecodeSharedMemoryDescriptor(descriptor);
  const unsigned swizzle=DescriptorSwizzle(d.layout);
  const unsigned atom=SwizzleLineUnits(swizzle), lines=SwizzleAtomLines(swizzle),
      normalized=128/element_bits, bytes=element_bits/8;
  const auto leading=d.leading_byte_offset/16,stride=d.stride_byte_offset/16;
  if(major=="mn") {
    for(unsigned row=0;row<mn;row+=normalized)
      for(unsigned column=0;column<k;++column) {
        const unsigned outer=row/(normalized*atom),inner=row/normalized%atom;
        const unsigned ko=column/lines,ki=column%lines;
        const auto chunk=!swizzle?std::uint64_t{outer}*stride+ki+std::uint64_t{ko}*leading:
            inner+std::uint64_t{outer}*leading+ki*atom+std::uint64_t{ko}*stride;
        consume({SwizzleByteAddress(d.start_address+16*chunk,swizzle),
            (std::uint64_t{row}*k+column)*bytes,bytes,normalized,std::uint64_t{k}*bytes});
      }
  } else {
    for(unsigned row=0;row<mn;++row)
      for(unsigned column=0;column<k;column+=normalized) {
        const unsigned outer=row/8,inner=row%8,part=column/normalized;
        const auto chunk=!swizzle?inner+std::uint64_t{outer}*stride+std::uint64_t{part}*leading:
            inner*atom+std::uint64_t{outer}*stride+part;
        consume({SwizzleByteAddress(d.start_address+16*chunk,swizzle),
            (std::uint64_t{row}*k+column)*bytes,bytes,normalized,bytes});
      }
  }
}

std::optional<CopyShape> DecodeCopyShape(const std::vector<std::string> &modifiers) {
  // PTX ISA tcgen05.cp: ".shape = { .128x256b, .4x256b, .128x128b, .64x128b**, .32x128b*** }",
  // ".multicast = { .warpx2::02_13** , .warpx2::01_23**, .warpx4*** }";
  // ".64x128b requires .warpx2::02_13 or .warpx2::01_23", ".32x128b requires .warpx4".
  struct ShapeEntry { std::string_view text; std::uint32_t rows, row_bits; };
  struct MulticastEntry { std::string_view text; CopyShape::Multicast kind; std::uint32_t rows; };
  static constexpr std::array<ShapeEntry, 5> shapes{{{"128x256b", 128, 256}, {"4x256b", 4, 256},
      {"128x128b", 128, 128}, {"64x128b", 64, 128}, {"32x128b", 32, 128}}};
  static constexpr std::array<MulticastEntry, 3> multicasts{{
      {"warpx2::02_13", CopyShape::Multicast::kWarpx2_02_13, 64},
      {"warpx2::01_23", CopyShape::Multicast::kWarpx2_01_23, 64},
      {"warpx4", CopyShape::Multicast::kWarpx4, 32}}};
  const ShapeEntry *shape = nullptr;
  const MulticastEntry *multicast = nullptr;
  unsigned shape_count = 0, multicast_count = 0, warp_qualifiers = 0;
  for (const auto &modifier : modifiers) {
    for (const auto &entry : shapes)
      if (modifier == entry.text) {
        shape = &entry;
        ++shape_count;
      }
    for (const auto &entry : multicasts)
      if (modifier == entry.text) {
        multicast = &entry;
        ++multicast_count;
      }
    warp_qualifiers += modifier.starts_with("warpx");
  }
  const bool requires_multicast = shape && std::any_of(multicasts.begin(), multicasts.end(),
      [&](const auto &entry) { return entry.rows == shape->rows; });
  if (shape_count != 1 || multicast_count > 1 || warp_qualifiers != multicast_count ||
      (multicast ? multicast->rows != shape->rows : requires_multicast))
    return std::nullopt;
  CopyShape result{shape->rows, shape->row_bits, multicast ? multicast->kind : CopyShape::Multicast::kNone,
                   std::string(shape->text)};
  if (multicast) result.name += "." + std::string(multicast->text);
  return result;
}
std::uint32_t CopyShape::SourceRow(std::uint32_t lane) const {
  // PTX ISA tcgen05.cp: with .warpx4 "the data being copied is multicasted into all 4 warps";
  // with .warpx2 it "is multicasted into warp pairs and each warp in the warp pair receive half
  // of the data" (02_13: "warps 0 and 2 form a pair; warps 1 and 3 form a pair"; 01_23: "warps 0
  // and 1 form a pair; warps 2 and 3 form a pair"). Rows 0-31 go to the pair holding warp 0 and
  // rows 32-63 to the other pair (CUTLASS Copy_Traits of SM100_UTCCP_2x64dp128bitlw0213/0123).
  constexpr std::uint32_t warp_lanes = 32;
  switch (multicast) {
  case Multicast::kNone: return lane;
  case Multicast::kWarpx4: return lane % warp_lanes;
  case Multicast::kWarpx2_02_13: return lane % (2 * warp_lanes);
  case Multicast::kWarpx2_01_23: return lane / (2 * warp_lanes) * warp_lanes + lane % warp_lanes;
  }
  Fail("unknown tcgen05.cp multicast");
}
std::vector<std::pair<ByteInterval, ByteInterval>>
DecodeCopyFragments(std::uint64_t value, std::uint64_t taddr,
                    const CopyShape &shape,
                    std::optional<std::uint32_t> columns) {
  if (!shape.LaneMapped())
    Fail("copy fragment mapping is unavailable for this shape");
  const unsigned width = shape.row_bits / 8;
  const auto d = DecodeSharedMemoryDescriptor(value);
  // The matrix base offset (bits 49-51) is the origin of the swizzle pattern's repeat: it changes
  // which address bits a swizzle XORs. Without swizzling (layout 0) the mapping below is the
  // identity on the canonical offsets and does not read it, so a nonzero field (Triton computes it
  // from the start address, (address >> 7) & 7, for every layout) leaves the footprint unchanged.
  // With a swizzle it is still refused by DecodeSharedMatrixFootprint. O(1).
  const auto checked = d.layout == 0 ? value & ~(std::uint64_t{7} << 49) : value;
  (void)DecodeSharedMatrixFootprint(checked, shape.rows, width, 8, "k");
  const auto [lane, column] = DecodeTmemAddress(taddr);
  std::vector<ByteInterval> bounds;
  Rectangle(bounds, lane, column, kTmemLanes, width / 4, columns.value_or(512));
  const unsigned bits = DescriptorSwizzle(d.layout);
  std::vector<std::pair<ByteInterval, ByteInterval>> result;
  for (unsigned row = 0; row < kTmemLanes; ++row)
    for (unsigned chunk = 0; chunk < width / 16; ++chunk) {
      const auto src_row = shape.SourceRow(row);
      auto offset = std::uint64_t{src_row / 8} * d.stride_byte_offset;
      offset += !bits ? (src_row % 8) * 16 + chunk * d.leading_byte_offset
                      : (src_row % 8) * (1U << bits) * 16 + chunk * 16;
      result.push_back({{SwizzleByteAddress(d.start_address + offset, bits), 16},
                        {EncodeCellByteOffset(lane + row, column + 4 * chunk), 16}});
    }
  return result;
}
ExactTmemFootprint DecodeMmaDFootprint(
    const Instruction &instruction, std::uint64_t taddr, std::uint64_t idesc,
    bool input_d, std::span<const std::uint32_t> masks, std::string resource,
    std::optional<std::uint32_t> columns, std::optional<std::uint32_t> part) {
  const auto d = StandardMma(instruction, idesc, part, true);
  const bool group2 = Has(instruction, "cta_group::2");
  if (resource.empty())
    Fail("TMEM resource identity cannot be empty");
  if (masks.size() != (group2 ? 8U : 4U) ||
      std::any_of(masks.begin(), masks.end(),
                  [](auto mask) { return mask != 0; }))
    Fail("MMA output lane masks need the exact supported all-zero shape");
  const auto [base_lane, base_column] = DecodeTmemAddress(taddr);
  const bool ws = Has(instruction, "ws");
  if (ws) {
    if (base_lane != 0)
      Fail(".ws MMA requires lane alignment zero");
  } else if (group2) {
    // Sparse M=128 is layout C (lane alignment 0 or 16); dense M=128 and M=256 use all lanes.
    if ((d.m != 128 && d.m != 256) ||
        (base_lane != 0 && !(d.sparse && d.m == 128 && base_lane == 16)))
      Fail("group2 MMA requires M=128/256 and lane alignment zero");
    if (d.n % 2)
      Fail("group2 N must split equally");
  } else if (d.m == 128) {
    if (base_lane)
      Fail("M=128 MMA requires lane alignment zero");
  } else if (d.m == 64) {
    if (base_lane != 0 && base_lane != 16)
      Fail("M=64 MMA requires lane alignment zero or sixteen");
  } else
    Fail("unsupported MMA D layout");
  // Every lane group holds N/slices columns of its rows at the same base column.
  const auto path = DecodeMmaDataPath(d.m, group2 ? 2 : 1, ws, d.sparse);
  if (!path || d.n % path->slices)
    Fail("unsupported MMA D layout");
  const auto width = d.n / path->slices;
  std::array<bool, kTmemLanes> holds{};
  for (std::uint32_t slice = 0; slice < path->slices; ++slice)
    for (std::uint32_t row = 0; row < path->rows; ++row)
      holds.at(base_lane + path->Lane(row, slice)) = true;
  const auto limit = columns.value_or(512);
  if (!limit || limit > 512 || base_column > limit ||
      width > limit - base_column)
    Fail("MMA D exceeds allocation columns");
  std::vector<ByteInterval> intervals;
  intervals.reserve(std::size_t{path->rows} * path->slices *
                    (d.d_element_bits == 32 ? 1 : width));
  for (unsigned lane = 0; lane < kTmemLanes; ++lane) {
    if (!holds[lane])
      continue;
    if (d.d_element_bits == 32)
      intervals.push_back(
          {EncodeCellByteOffset(lane, base_column), std::uint64_t{width} * 4});
    else
      for (unsigned col = base_column; col < base_column + width; ++col)
        intervals.push_back(
            {EncodeCellByteOffset(lane, col), d.d_element_bits / 8});
  }
  intervals = MergeIntervals(std::move(intervals));
  ExactTmemFootprint result{std::move(resource), {}, std::move(intervals)};
  if (input_d)
    result.reads = result.writes;
  return result;
}
ExactTmemFootprint DecodeMmaATmemFootprint(
    const Instruction &instruction, std::uint64_t taddr, std::uint64_t idesc,
    std::string resource, std::optional<std::uint32_t> columns,
    std::optional<std::uint32_t> part, bool allow_layout_f) {
  const auto d = StandardMma(instruction, idesc, part);
  const bool group2 = Has(instruction, "cta_group::2");
  const auto [lane, column] = DecodeTmemAddress(taddr);
  // .ws lane groups each read A rows from their own lanes: all 128 lanes.
  const bool ws = Has(instruction, "ws");
  const bool layout_f = !ws && !group2 && d.m == 64 && allow_layout_f;
  if (resource.empty())
    Fail("TMEM resource identity cannot be empty");
  if ((!layout_f && ((d.m != 128 && !(group2 && d.m == 256) && !ws) || lane)) ||
      (layout_f && lane != 0 && lane != 16))
    Fail("unsupported MMA A layout or alignment");
  if (d.a_element_bits != 8 && d.a_element_bits != 16 && d.a_element_bits != 32)
    Fail("packed TMEM A input is not decoded");
  const auto row_bits = d.k * d.a_element_bits;
  if (row_bits % 32)
    Fail("MMA A row occupies a fractional TMEM cell");
  ExactTmemFootprint result{std::move(resource), {}, {}};
  if (layout_f)
    for (unsigned partition = 0; partition < 4; ++partition)
      Rectangle(result.reads, lane + 32 * partition, column, 16, row_bits / 32,
                columns.value_or(512));
  else
    Rectangle(result.reads, lane, column, 128, row_bits / 32,
              columns.value_or(512));
  return result;
}
namespace {
// The destination CTAs of a TMA payload (multicast or one) and, for a load, its completions (one per
// destination, cta_group::2 completions at the pair's barrier CTA). Shared by the tiled and the im2col
// decoders. O(cluster size).
std::vector<std::uint32_t> TmaRouting(const TmaTransferOptions &o, std::uint64_t size,
                                      TmaTransferMapping &result) {
  if (!o.cluster_size || o.cluster_size > 16 ||
      o.destination_rank >= o.cluster_size)
    Fail("TMA destination is outside <=16 CTA cluster");
  if (o.cta_group != 1 && o.cta_group != 2)
    Fail("TMA group must be one or two");
  if (o.cta_group == 2 && (o.destination_rank ^ 1) >= o.cluster_size)
    Fail("group2 TMA destination peer is absent");
  if (o.store && (o.cta_group != 1 || o.completion_rank || o.multicast_mask))
    Fail("TMA stores cannot use barrier/group2/multicast routing");
  std::vector<std::uint32_t> destinations;
  if (o.multicast_mask) {
    if (!*o.multicast_mask || *o.multicast_mask >= (1U << o.cluster_size))
      Fail("TMA multicast mask is empty or includes absent CTA");
    for (unsigned destination = 0; destination < o.cluster_size; ++destination)
      if (*o.multicast_mask & (1U << destination))
        destinations.push_back(destination);
  } else
    destinations.push_back(o.destination_rank);
  if (o.completion_rank) {
    const auto completion = *o.completion_rank;
    if (completion >= o.cluster_size ||
        (o.cta_group == 1 && completion != o.destination_rank) ||
        (o.cta_group == 2 && completion / 2 != o.destination_rank / 2))
      Fail("TMA completion barrier is outside permitted destination/peer CTA");
    result.completions.reserve(destinations.size());
    for (const auto destination : destinations) {
      const auto target = o.cta_group == 1
                              ? destination
                              : (destination & ~1U) | (completion & 1);
      if (target >= o.cluster_size)
        Fail("TMA multicast completion peer is absent");
      result.completions.push_back({target, size});
    }
  }
  return destinations;
}
}  // namespace
TmaTransferMapping DecodeTmaIm2colTransfer(const nlohmann::json &descriptor,
                                           std::span<const std::int64_t> origins,
                                           const TmaTransferOptions &o);
TmaTransferMapping DecodeTmaTransfer(const nlohmann::json &descriptor,
                                     std::span<const std::int64_t> origins,
                                     const TmaTransferOptions &o) {
  if (o.im2col != TmaIm2colMode::kNone ||
      (descriptor.is_object() && descriptor.value("load_mode", std::string{"tile"}) == "im2col"))
    return DecodeTmaIm2colTransfer(descriptor, origins, o);
  if (!descriptor.is_object() ||
      descriptor.value("interleave", std::string{}) != "none" ||
      descriptor.value("load_mode", std::string{"tile"}) != "tile")
    Fail("TMA requires explicit non-interleaved tiled descriptor");
  const auto swizzle = descriptor.value("swizzle", std::string{});
  // 128B_atom32B: the 128-byte swizzle mode with 32-byte atomicity (CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B;
  // PTX ISA "Swizzling Modes": 32-byte unit u of 128-byte line r lands at u ^ (r % 4)).
  const bool atom32 = swizzle == "128B_atom32B";
  const auto swizzle_bits = SwizzleBits(swizzle);
  if (!swizzle_bits || descriptor.value("swizzle_atomicity", 16) != 16)
    Fail("unsupported TMA swizzle or atomicity (swizzle " + swizzle + ", atomicity " +
         descriptor.value("swizzle_atomicity", nlohmann::json(16)).dump() + ")");
  const unsigned bits = *swizzle_bits;
  auto optional_vector=[&](const char *key, unsigned minimum) {
    std::vector<std::optional<std::uint64_t>> result;
    if (!descriptor.contains(key) || !descriptor[key].is_array()) Fail(std::string("missing TMA ")+key);
    for (const auto &v : descriptor[key])
      result.push_back(v.is_null()?std::nullopt:std::optional<std::uint64_t>(Integer(v,key,minimum)));
    return result;
  };
  const auto shape = Vector(descriptor, "box_shape"), steps = Vector(descriptor, "element_strides");
  const auto bounds=optional_vector("global_shape",1), strides=optional_vector("coordinate_strides_bytes",0);
  const auto rank = shape.size();
  if (!rank || rank > 5 || bounds.size() != rank || strides.size() != rank ||
      steps.size() != rank || origins.size() != rank)
    throw LayoutError("TMA rank and coordinate vectors disagree", "tma_coordinate_rank_mismatch",
      {{"rank",rank},{"supported_rank_min",1},{"supported_rank_max",5},
       {"box_shape",shape},{"global_shape",descriptor.at("global_shape")},
       {"coordinate_strides_bytes",descriptor.at("coordinate_strides_bytes")},
       {"element_strides",steps},{"coordinates",std::vector<std::int64_t>(origins.begin(),origins.end())},
       {"vector_lengths",{{"box_shape",rank},{"global_shape",bounds.size()},
         {"coordinate_strides_bytes",strides.size()},{"element_strides",steps.size()},{"coordinates",origins.size()}}}});
  if (!o.symbolic_coordinates.empty() && o.symbolic_coordinates.size() != rank)
    Fail("symbolic TMA coordinate rank mismatch");
  const auto symbolic = [&](std::size_t dim) {
    return !o.symbolic_coordinates.empty() && o.symbolic_coordinates[dim];
  };
  std::vector<std::int64_t> coordinates(origins.begin(), origins.end());
  const bool packed = descriptor.contains("packed_element_bits") &&
                      !descriptor["packed_element_bits"].is_null();
  const auto packed_alignment = descriptor.value("packed_shared_alignment", 8U);
  // tile::gather4 (PTX ISA 8.6+): four rows of a 2D map, each box_shape[0]
  // elements from the column origin, land as the dense {box_shape[0], 4} box.
  // tile::scatter4 (a store with gather_rows) writes the dense box's four rows to them (PTX ISA
  // 5.5.3.4: the same four one-row bounding boxes; out-of-bounds elements of a store are not written).
  const bool gather = o.gather_rows.has_value();
  if (gather && (rank != 2 || shape[1] != 1 || origins[1] != 0 ||
                 packed || o.multicast_mask))
    Fail("TMA gather4/scatter4 requires an unpacked rank-2 map with a one-row box and no multicast");
  if (gather)
    for (const auto row : *o.gather_rows)
      if (row < std::numeric_limits<std::int32_t>::min() ||
          row > std::numeric_limits<std::int32_t>::max())
        Fail("TMA coordinates must fit signed 32 bits");
  if (packed) {
    if (symbolic(0))
      throw LayoutError("Packed TMA requires proven inner-coordinate alignment", "tma_packed_coordinate_alignment_not_proven");
    if (descriptor["packed_element_bits"] != 4 || o.store ||
        descriptor.value("element_bytes", 0) != 1 ||
        (packed_alignment != 8 && packed_alignment != 16) ||
        shape[0] % 8 || !bounds[0] || *bounds[0] % 8 || coordinates[0] % 16)
      Fail("packed TMA requires a supported whole-group U4 load layout");
    if (packed_alignment == 16 && (shape[0] != 64 || *bounds[0] % 64))
      Fail("U4 ALIGN16B requires a 128-element inner tile");
    coordinates[0] /= 2;
  }
  if (o.store && std::any_of(origins.begin(), origins.end(),
                           [](auto coordinate) { return coordinate < 0; }))
    Fail("TMA store origins must be nonnegative");
  if (descriptor.contains("rank") &&
      Integer(descriptor["rank"], "rank") != rank)
    Fail("TMA explicit rank disagrees with shape");
  if (std::any_of(steps.begin(), steps.end(),
                  [](auto step) { return step != 1; }))
    throw LayoutError("Nonunit TMA element strides are unsupported", "tma_element_stride_unsupported",
      {{"element_strides",steps},{"supported_element_stride",1}});
  for (const auto origin : origins)
    if (origin < std::numeric_limits<std::int32_t>::min() ||
        origin > std::numeric_limits<std::int32_t>::max())
      Fail("TMA coordinates must fit signed 32 bits");
  if (!descriptor.contains("element_bytes"))
    Fail("missing TMA element_bytes");
  const auto element = Integer(descriptor["element_bytes"], "element_bytes", 1);
  if ((element != 1 && element != 2 && element != 4 && element != 8 &&
       element != 16) ||
      strides[0] != element)
    Fail("TMA dimension zero must have contiguous byte elements");
  // The enumerated destination box; a gather has four rows of the one-row map box.
  auto box = shape;
  if (gather) box[1] = 4;
  std::uint64_t count = 1;
  for (const auto extent : box) {
    if (!o.max_elements || extent > o.max_elements / count)
      Fail("TMA enumeration exceeds explicit bound");
    count *= extent;
  }
  if (count > std::numeric_limits<std::uint64_t>::max() / element)
    Fail("TMA tile byte count overflows u64");
  const auto size = count * element;
  // A map's own payload is one box: one gather row.
  const auto box_bytes = gather ? size / 4 : size;
  if ((o.transfer_bytes && *o.transfer_bytes != size) ||
      (descriptor.contains("transfer_bytes") &&
       !descriptor["transfer_bytes"].is_null() &&
       Integer(descriptor["transfer_bytes"], "transfer_bytes") != box_bytes))
    Fail("TMA transfer count disagrees with logical tile");
  const auto padding = packed ? packed_alignment / 8 : 1U;
  // Shared row pitch. Box row j (the outer box dimensions flattened) byte b is at
  // shared_base + j * pitch + b before the swizzle XOR on absolute address bits.
  // The pitch is the row's own bytes, except that a swizzled row shorter than the
  // swizzle span occupies a whole span. Confirmed on B200 for 16- to 112-byte
  // rows under all three swizzle modes, 1/2/4/8-byte elements, ranks 1 to 3,
  // 128-byte-aligned bases setting each XOR source bit, loads, stores and cluster
  // multicast. The rest
  // of such a row is outside the transfer (loads leave it unwritten), and the
  // completion count stays the box bytes. Packed and gather4 boxes keep the
  // equal-span rule (not probed); the driver rejects rows wider than the span
  // or not a multiple of 16 bytes.
  // The 32-byte-atomicity mode spans 128 bytes and takes full rows only (its short-row pitch is unconfirmed).
  const std::uint64_t row_bytes = shape[0] * element * padding, span = atom32 ? 128U : 16U << bits;
  const bool short_rows = bits && !atom32 && row_bytes < span && row_bytes % 16 == 0 && !packed && !gather;
  const std::uint64_t pitch = short_rows ? span : row_bytes, rows = count / shape[0];
  if (size > (1ULL << 32) / padding || rows > (1ULL << 32) / pitch)
    Fail("TMA padded tile exceeds shared address space");
  const auto shared_size = rows * pitch;
  if (o.shared_base % 128 || o.shared_base > (1ULL << 32) - shared_size)
    Fail("TMA shared base must be aligned and tile fit u32");
  if (bits && pitch != span)
    Fail("TMA swizzled inner dimension must equal swizzle span");
  const bool abstract_address=descriptor.value("symbolic_global",false) ||
      (descriptor.contains("base_byte_offset") && descriptor["base_byte_offset"].is_null()) ||
      std::any_of(strides.begin(),strides.end(),[](const auto &v){return !v;});
  const auto global_base =
      descriptor.contains("base_byte_offset") && !descriptor["base_byte_offset"].is_null()
          ? Integer(descriptor["base_byte_offset"], "base_byte_offset")
          : 0;
  const bool large_class = descriptor.value("alloc_class", std::string{}) == "large";
  TmaTransferMapping result{{}, size, {}, o.store};
  const auto destinations = TmaRouting(o, size, result);
  // Compute address correspondence once per payload, then replicate typed runs
  // for multicast targets. This avoids recomputing coordinates for each peer.
  std::vector<TmaTransferSegment> payload;
  payload.reserve(
      static_cast<std::size_t>(std::min<std::uint64_t>(count, 4096)));
  std::array<std::uint64_t, 5> delta{};
  std::uint64_t box_row = 0;  // linear / box[0]
  for (std::uint64_t linear = 0; linear < count; ++linear) {
    bool oob = false;
    bool unknown_bounds=false;
    std::array<std::uint64_t, 5> coordinate{};
    for (std::size_t dim = 0; dim < rank; ++dim) {
      // A gather row's tensor row is its own coordinate (no box offset).
      const bool row = gather && dim == 1;
      if (row ? o.symbolic_rows[delta[1]] : symbolic(dim)) { unknown_bounds = true; continue; }
      const auto origin_value = row ? (*o.gather_rows)[delta[1]] : coordinates[dim];
      const auto step = row ? std::uint64_t{0} : delta[dim];
      // Compute signed origin + unsigned delta without overflow. An
      // unrepresentable coordinate is out of bounds for every representable
      // global shape.
      if (origin_value < 0) {
        const auto magnitude = static_cast<std::uint64_t>(-origin_value);
        if (step < magnitude) {
          oob = true;
          continue;
        }
        coordinate[dim] = step - magnitude;
      } else {
        const auto origin = static_cast<std::uint64_t>(origin_value);
        if (step > std::numeric_limits<std::uint64_t>::max() - origin) {
          oob = true;
          continue;
        }
        coordinate[dim] = step + origin;
      }
      if (!bounds[dim]) unknown_bounds=true;
      else if (coordinate[dim] >= *bounds[dim])
        oob = true;
    }
    if (oob && !o.store && descriptor.value("oob_fill", std::string{}) != "zero")
      Fail("out-of-bounds TMA tile requires explicit zero-fill load");
    // PTX ISA 9.5 (5.5.3.3): an out-of-boundary access through a map of the large allocation class
    // needs [global_addr, global_addr + CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_ALLOC_MIN_SIZE) to be
    // accessible (else undefined behavior); that device attribute is not part of the input.
    if ((oob || unknown_bounds) && large_class)
      throw LayoutError("out-of-boundary TMA access through a large allocation class tensor map is not modeled",
                        "tma_large_allocation_class_oob");
    std::optional<std::uint64_t> global;
    if (!oob && !abstract_address && !unknown_bounds) {
      // A tile ending exactly at 2^64 is valid. Subtract element-1 from
      // UINT64_MAX to express that exclusive-end bound without overflow.
      std::uint64_t offset = global_base;
      const auto maximum_offset =
          std::numeric_limits<std::uint64_t>::max() - (element - 1);
      if (offset > maximum_offset)
        Fail("TMA global byte interval exceeds u64");
      for (std::size_t dim = 0; dim < rank; ++dim) {
        if (*strides[dim] != 0 &&
            coordinate[dim] > (maximum_offset - offset) / *strides[dim])
          Fail("TMA global byte interval exceeds u64");
        offset += coordinate[dim] * *strides[dim];
      }
      global = offset;
    }
    const auto logical = linear * element;
    // Unpacked: box_row * pitch + delta[0] * element, which is logical unless the
    // rows are short swizzled rows. O(1) per element; box_row is kept incrementally.
    const auto physical = packed ? logical / 8 * packed_alignment + logical % 8
                                 : box_row * pitch + delta[0] * element;
    AppendSegment(payload,
                  {global, SwizzleByteAddress(o.shared_base + physical, bits),
                   element, logical, destinations.front(), !oob && (abstract_address || unknown_bounds),
                   static_cast<std::uint32_t>(gather ? delta[1] : 0U)});
    for (std::size_t dim = 0; dim < rank; ++dim) {
      if (++delta[dim] != box[dim])
        break;
      delta[dim] = 0;
      if (!dim) ++box_row;
    }
  }
  result.segments.reserve(payload.size() * destinations.size());
  for (const auto destination : destinations)
    for (auto segment : payload) {
      segment.target_rank = destination;
      result.segments.push_back(std::move(segment));
    }
  return result;
}
// im2col tensor maps (cuTensorMapEncodeIm2col) for cp.async.bulk.tensor .im2col loads and .im2col_no_offs
// stores. PTX ISA 5.5.4 ("im2col mode", Figures 13-15): an N(D)(H)WC tensor; the bounding box lies in the
// DHW space, from the lower corner to the upper corner: along spatial dimension k (tensor dimension k + 1,
// W first) the filter base runs over lower_k .. size_k - 1 + upper_k. The tensor coordinates give the
// channel start (C), the filter base (DHW, which "must be within the bounding box") and the image (N).
// Pixels-per-Column pixels are taken from the filter base onwards through the bounding box, W fastest, then
// H, D, then the next image (Figure 13: the traversal wraps from the box's last row to the first row of the
// next image). Pixel p is read at its base plus the im2col offsets (.im2col only, {w, h, d}) and carries
// Channels-per-Pixel channels from the channel start. A pixel or channel outside the tensor is out of
// bounds: zero-filled for a load, not written for a store. In shared memory the pixels are rows of
// Channels-per-Pixel elements (the tiled box {channels, pixels}) under the map's swizzle.
// Refused (unsupported, never a verdict): traversal strides other than 1, a filter base outside the
// bounding box, symbolic coordinates or offsets, an unknown global base, out-of-bounds loads without zero
// fill, swizzled rows narrower than the swizzle span (unconfirmed for im2col), packed and interleaved maps,
// gather rows. O(pixels x channels) per transfer, as a tiled box of the same bytes.
TmaTransferMapping DecodeTmaIm2colTransfer(const nlohmann::json &descriptor,
                                           std::span<const std::int64_t> origins,
                                           const TmaTransferOptions &o) {
  if (!descriptor.is_object() || descriptor.value("load_mode", std::string{"tile"}) != "im2col")
    Fail("im2col TMA requires an explicit im2col tensor map (load_mode im2col)");
  if (o.im2col == TmaIm2colMode::kNone)
    Fail("im2col tensor map used by a tiled TMA mode");
  if ((o.im2col == TmaIm2colMode::kOffsets) == o.store)
    Fail("im2col TMA supports .im2col loads and .im2col_no_offs stores");
  if (descriptor.value("interleave", std::string{}) != "none" || o.gather_rows ||
      (descriptor.contains("packed_element_bits") && !descriptor["packed_element_bits"].is_null()))
    Fail("im2col TMA requires an unpacked non-interleaved map");
  const auto swizzle = descriptor.value("swizzle", std::string{});
  const bool atom32 = swizzle == "128B_atom32B";
  const auto swizzle_bits = SwizzleBits(swizzle);
  if (!swizzle_bits || descriptor.value("swizzle_atomicity", 16) != 16)
    Fail("unsupported im2col TMA swizzle (" + swizzle + ")");
  const unsigned bits = *swizzle_bits;
  auto known_vector = [&](const char *key, std::uint64_t minimum) {
    if (!descriptor.contains(key) || !descriptor[key].is_array())
      Fail(std::string("missing im2col TMA ") + key);
    std::vector<std::uint64_t> result;
    for (const auto &v : descriptor[key]) {
      if (v.is_null()) Fail(std::string("im2col TMA ") + key + " must be known");
      result.push_back(Integer(v, key, minimum));
    }
    return result;
  };
  auto signed_vector = [&](const char *key) {
    if (!descriptor.contains(key) || !descriptor[key].is_array())
      Fail(std::string("missing im2col TMA ") + key);
    std::vector<std::int64_t> result;
    for (const auto &v : descriptor[key]) {
      if (!v.is_number_integer()) Fail(std::string("im2col TMA ") + key + " must be integers");
      result.push_back(v.get<std::int64_t>());
    }
    return result;
  };
  const auto shape = known_vector("global_shape", 1), strides = known_vector("coordinate_strides_bytes", 0),
             steps = known_vector("element_strides", 1);
  const auto rank = shape.size(), spatial = rank >= 2 ? rank - 2 : 0;
  if (rank < 3 || rank > 5 || strides.size() != rank || steps.size() != rank || origins.size() != rank)
    Fail("im2col TMA needs a rank-3 to rank-5 map and matching coordinates");
  if (descriptor.contains("rank") && Integer(descriptor["rank"], "rank") != rank)
    Fail("TMA explicit rank disagrees with shape");
  const auto lower = signed_vector("pixel_box_lower_corner"), upper = signed_vector("pixel_box_upper_corner");
  if (lower.size() != spatial || upper.size() != spatial)
    Fail("im2col bounding-box corners need one value per spatial dimension");
  if (!descriptor.contains("channels_per_pixel") || !descriptor.contains("pixels_per_column"))
    Fail("missing im2col channels_per_pixel or pixels_per_column");
  const auto channels = Integer(descriptor["channels_per_pixel"], "channels_per_pixel", 1),
             pixels = Integer(descriptor["pixels_per_column"], "pixels_per_column", 1);
  if (channels > 256 || pixels > 1024)
    Fail("im2col channels_per_pixel or pixels_per_column out of range");
  // Traversal strides (element strides of the spatial dimensions) other than 1 are not decoded.
  if (std::any_of(steps.begin() + 1, steps.end(), [](auto step) { return step != 1; }))
    throw LayoutError("Nonunit im2col traversal strides are unsupported", "tma_element_stride_unsupported",
                      {{"element_strides", steps}, {"supported_element_stride", 1}});
  if (std::any_of(o.symbolic_coordinates.begin(), o.symbolic_coordinates.end(), [](bool v) { return v; }))
    throw LayoutError("im2col TMA coordinates must be known", "tma_im2col_symbolic_coordinate");
  const auto &offsets = o.im2col_offsets;
  if (o.im2col == TmaIm2colMode::kOffsets ? offsets.size() != spatial : !offsets.empty())
    Fail("im2col offsets disagree with the map's spatial dimensions");
  for (const auto offset : offsets)
    if (offset < 0 || offset > 65535)
      Fail("im2col offsets are 16-bit unsigned values");
  for (const auto origin : origins)
    if (origin < std::numeric_limits<std::int32_t>::min() || origin > std::numeric_limits<std::int32_t>::max())
      Fail("TMA coordinates must fit signed 32 bits");
  if (!descriptor.contains("element_bytes"))
    Fail("missing TMA element_bytes");
  const auto element = Integer(descriptor["element_bytes"], "element_bytes", 1);
  if ((element != 1 && element != 2 && element != 4 && element != 8 && element != 16) || strides[0] != element)
    Fail("TMA dimension zero must have contiguous byte elements");
  if (descriptor.value("symbolic_global", false) ||
      (descriptor.contains("base_byte_offset") && descriptor["base_byte_offset"].is_null()))
    Fail("im2col TMA needs a known global base");
  const std::uint64_t global_base = descriptor.contains("base_byte_offset")
      ? Integer(descriptor["base_byte_offset"], "base_byte_offset") : 0;
  // The per-image grid of filter bases: extent_k positions from lower_k along spatial dimension k.
  std::vector<std::int64_t> extent(spatial);
  std::int64_t per_image = 1, start = 0, place = 1;
  for (std::size_t k = 0; k < spatial; ++k) {
    const auto size = static_cast<std::int64_t>(shape[k + 1]);
    extent[k] = size + upper[k] - lower[k];
    if (extent[k] <= 0 || extent[k] > (std::int64_t{1} << 31))
      Fail("im2col bounding box is empty");
    const auto base = origins[k + 1];
    if (base < lower[k] || base >= lower[k] + extent[k])
      throw LayoutError("im2col filter base is outside the bounding box (PTX ISA: it must be within)",
                        "tma_im2col_base_outside_bounding_box",
                        {{"dimension", k + 1}, {"base", base}, {"lower", lower[k]}, {"end", lower[k] + extent[k]}});
    start += (base - lower[k]) * place;
    place *= extent[k];
    per_image *= extent[k];
  }
  if (!o.max_elements || pixels > o.max_elements / channels)
    Fail("TMA enumeration exceeds explicit bound");
  const auto row_bytes = channels * element, size = pixels * row_bytes;
  const std::uint64_t span = atom32 ? 128U : 16U << bits;
  if (bits && row_bytes != span)
    Fail("im2col swizzled rows must equal the swizzle span");
  if ((o.transfer_bytes && *o.transfer_bytes != size) ||
      (descriptor.contains("transfer_bytes") && !descriptor["transfer_bytes"].is_null() &&
       Integer(descriptor["transfer_bytes"], "transfer_bytes") != size))
    Fail("TMA transfer count disagrees with the im2col column");
  if (o.shared_base % 128 || size > (1ULL << 32) || o.shared_base > (1ULL << 32) - size)
    Fail("TMA shared base must be aligned and tile fit u32");
  if (o.store && std::any_of(origins.begin(), origins.end(), [](auto c) { return c < 0; }))
    Fail("TMA store origins must be nonnegative");
  TmaTransferMapping result{{}, size, {}, o.store};
  const auto destinations = TmaRouting(o, size, result);
  const bool zero_fill = descriptor.value("oob_fill", std::string{}) == "zero";
  const auto images = static_cast<std::int64_t>(shape[rank - 1]),
             channel_count = static_cast<std::int64_t>(shape[0]);
  std::vector<TmaTransferSegment> payload;
  payload.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(pixels, 4096)));
  for (std::uint64_t p = 0; p < pixels; ++p) {
    const auto linear = start + static_cast<std::int64_t>(p);
    const auto image = origins[rank - 1] + linear / per_image;
    auto rest = linear % per_image;
    bool pixel_oob = image < 0 || image >= images;
    std::uint64_t pixel_offset = 0;
    for (std::size_t k = 0; k < spatial; ++k) {
      const auto position = lower[k] + rest % extent[k] + (offsets.empty() ? 0 : offsets[k]);
      rest /= extent[k];
      if (position < 0 || position >= static_cast<std::int64_t>(shape[k + 1])) pixel_oob = true;
      else pixel_offset += static_cast<std::uint64_t>(position) * strides[k + 1];
    }
    if (!pixel_oob) pixel_offset += static_cast<std::uint64_t>(image) * strides[rank - 1];
    for (std::uint64_t j = 0; j < channels; ++j) {
      const auto channel = origins[0] + static_cast<std::int64_t>(j);
      const bool oob = pixel_oob || channel < 0 || channel >= channel_count;
      if (oob && !o.store && !zero_fill)
        Fail("out-of-bounds TMA tile requires explicit zero-fill load");
      std::optional<std::uint64_t> global;
      if (!oob) {
        const auto offset = global_base + pixel_offset + static_cast<std::uint64_t>(channel) * element;
        if (offset < global_base) Fail("TMA global byte interval exceeds u64");
        global = offset;
      }
      const auto logical = (p * channels + j) * element;
      AppendSegment(payload, {global, SwizzleByteAddress(o.shared_base + logical, bits), element, logical,
                              destinations.front(), false, 0});
    }
  }
  result.segments.reserve(payload.size() * destinations.size());
  for (const auto destination : destinations)
    for (auto segment : payload) {
      segment.target_rank = destination;
      result.segments.push_back(std::move(segment));
    }
  return result;
}
std::vector<ByteInterval>
MatrixLaneFootprint(unsigned count, bool transpose, unsigned lane,
                    std::span<const std::uint64_t> rows) {
  if ((count != 1 && count != 2 && count != 4) || lane >= 32 ||
      rows.size() != 8 * count)
    Fail("invalid m8n8.b16 matrix register/lane/row dimensions");
  for (const auto row : rows)
    if (row % 16 || row > (1ULL << 32) - 16)
      Fail("matrix row address requires aligned in-range shared u32");
  std::vector<ByteInterval> result;
  result.reserve(count * (transpose ? 2 : 1));
  for (unsigned matrix = 0; matrix < count; ++matrix) {
    if (transpose)
      for (unsigned half = 0; half < 2; ++half)
        result.push_back(
            {rows[8 * matrix + 2 * (lane % 4) + half] + 2 * (lane / 4), 2});
    else
      result.push_back({rows[8 * matrix + lane / 4] + 4 * (lane % 4), 4});
  }
  return result;
}
MatrixShape DecodeMatrixShape(const Module &module,
                              const Instruction &instruction, bool store) {
  if (instruction.opcode != (store ? "stmatrix" : "ldmatrix") ||
      instruction.operands.size() != 2)
    Fail("matrix operation requires one vector and one shared address");
  unsigned count = 0, counts = 0, spaces = 0;
  std::set<std::string> seen;
  for (const auto &modifier : instruction.modifiers) {
    if (!seen.insert(modifier).second)
      Fail("duplicate matrix opcode modifier");
    if (modifier == "x1" || modifier == "x2" || modifier == "x4") {
      count = static_cast<unsigned>(modifier[1] - '0');
      ++counts;
    } else if (modifier == "shared" || modifier == "shared::cta")
      ++spaces;
    else if (modifier != "sync" && modifier != "aligned" &&
             modifier != "m8n8" && modifier != "b16" && modifier != "trans")
      Fail("unsupported matrix opcode modifier");
  }
  if (counts != 1 || spaces != 1 || !Has(instruction, "sync") ||
      !Has(instruction, "aligned") || !Has(instruction, "m8n8") ||
      !Has(instruction, "b16"))
    Fail("only aligned explicit-shared m8n8.b16 matrix memory is decoded");
  const auto vector = Trim(module.view(instruction.operands[store ? 1 : 0]));
  const auto address = Trim(module.view(instruction.operands[store ? 0 : 1]));
  if (vector.size() < 2 || vector.front() != '{' || vector.back() != '}' ||
      address.size() < 2 || address.front() != '[' || address.back() != ']')
    Fail("matrix operand syntax disagrees with direction");
  unsigned slots = 0;
  auto text = std::string_view(vector).substr(1, vector.size() - 2);
  while (true) {
    const auto comma = text.find(',');
    const auto name = Trim(text.substr(0, comma));
    const auto registers = Registers(name);
    if (registers.size() != 1 || registers[0] != name)
      Fail("matrix register vector contains non-register operand");
    ++slots;
    if (comma == text.npos)
      break;
    text.remove_prefix(comma + 1);
  }
  if (slots != count)
    Fail("m8n8.b16 requires one 32-bit register per matrix");
  return {count, Has(instruction, "trans"), address};
}
RegisterTable::RegisterTable(const Module &module, const Function &function) {
  static const std::regex declaration(
      R"(^\s*\.reg\s+\.(pred|(?:[busf]|bf)[0-9]+)\s+([^;]+);?\s*$)");
  static const std::regex names(
      R"((%?[A-Za-z_$][A-Za-z0-9_$]*)(?:<([0-9]+)>)?)");
  for (const auto &directive : function.directives) {
    const auto text = std::string(module.view(directive.source));
    std::smatch match;
    if (!std::regex_match(text, match, declaration))
      continue;
    const auto type = match[1].str(), list = match[2].str();
    const auto digit = type.find_first_of("0123456789");
    const auto width =
        type == "pred"
            ? 1U
            : static_cast<unsigned>(std::stoul(type.substr(digit))) / 8;
    for (std::sregex_iterator it(list.begin(), list.end(), names), end;
         it != end; ++it) {
      const auto name = (*it)[1].str();
      const bool array = (*it)[2].matched;
      const auto extent = array ? std::stoull((*it)[2].str()) : 1;
      if (extent > 1'000'000)
        Fail("register declaration expansion exceeds supported bound");
      for (std::uint64_t index = 0; index < extent; ++index) {
        const auto reg = name + (array ? std::to_string(index) : std::string{});
        const auto key = ScopedKey(directive.scope, reg);
        std::string identity = reg;
        if (!directive.scope.empty()) {
          identity += "@scope:";
          for (std::size_t i = 0; i < directive.scope.size(); ++i) {
            if (i)
              identity += '.';
            identity += std::to_string(directive.scope[i]);
          }
        }
        if (!declarations_.emplace(key, identity).second)
          Fail("duplicate register declaration in one lexical scope");
        widths_[identity] = width;
      }
    }
  }
}
std::string RegisterTable::Resolve(std::span<const std::uint32_t> scope,
                                   std::string_view name) const {
  if (name.find("@scope:") != name.npos && widths_.contains(std::string(name)))
    return std::string(name);
  for (std::size_t length = scope.size() + 1; length > 0; --length) {
    const auto found =
        declarations_.find(ScopedKey(scope.first(length - 1), name));
    if (found != declarations_.end())
      return found->second;
  }
  return std::string(name);
}
std::uint32_t RegisterTable::Width(std::string_view name) const {
  if (const auto found = widths_.find(std::string(name));
      found != widths_.end())
    return found->second;
  const auto base = name.substr(0, name.find('.'));
  if (base == "%tid" || base == "%ntid" || base == "%ctaid" ||
      base == "%nctaid" || base == "%laneid" || base == "%warpid" ||
      base == "%clock" || base == "%smid")
    return 4;
  Fail("unknown declared scalar register width: " + std::string(name));
}
} // namespace sentryward::frontend::ptx
