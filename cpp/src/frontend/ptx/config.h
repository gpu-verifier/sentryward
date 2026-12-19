#pragma once

#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cstdint>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace sentryward::frontend::ptx {
struct Module;
struct Function;
using Integer = boost::multiprecision::cpp_int;
using Coordinates = std::array<std::uint32_t, 3>;
struct WarpContract {
  std::uint32_t warp_id{};
  std::string role, purpose;
  std::optional<std::string> entry_label;
  std::map<std::string, Integer> initial_registers;
};
struct LoopBound {
  std::string header;
  std::uint64_t trip_count{};
  std::optional<std::vector<std::uint32_t>> warp_ids;
  std::optional<std::uint32_t> backedge_line;
};
struct BranchOverride {
  std::uint32_t line{};
  std::vector<bool> outcomes;
  std::optional<std::uint32_t> warp_id, lane_id;
};
struct ParameterRegion {
  std::string name;
  std::uint64_t size_bytes{};
  std::optional<std::vector<std::uint8_t>> data;
  std::map<std::uint64_t, std::pair<std::uint32_t, Integer>> offset_values;
  nlohmann::json source;
  [[nodiscard]] std::optional<Integer>
  ReadInteger(std::int64_t offset, std::uint32_t width, bool is_signed) const;
};
struct PointerParameter {
  std::optional<std::string> parameter;
  std::optional<std::uint32_t> parameter_index;
  std::uint64_t byte_offset{};
  std::uint32_t width_bytes = 8;
  std::string resource;
  std::optional<std::uint64_t> extent_bytes;
};
// A .shared object of the entry: its place in the CTA's shared window (the input's base when it
// gives one, else one chosen at the declared alignment) and its declared alignment.
struct SharedObjectPlacement {
  std::string symbol;
  std::uint64_t base{}, alignment{}, bytes{};
  bool dynamic = false, input_base = false;
};
struct FrontendConfig {
  nlohmann::json raw;
  std::string entry;
  Coordinates block_dim{};
  std::optional<Coordinates> cluster_dim;
  std::uint32_t warp_size = 32;
  std::vector<WarpContract> warps;
  nlohmann::json fixed_input, resources, instruction_contracts, tma_descriptors;
  std::map<std::string, Integer> parameters, special_registers;
  std::map<std::string, ParameterRegion> parameter_regions;
  // Memory resource id -> stated base alignment of its allocation (a power of two; input
  // allocation_alignments). Absent: the base address is unknown.
  std::map<std::string, std::uint64_t> resource_alignment;
  std::vector<PointerParameter> pointer_parameters;
  std::vector<LoopBound> loop_bounds;
  std::vector<BranchOverride> branch_overrides;
  // In shared_order (BindLaunchObjects); every extern declaration names the one dynamic region.
  std::vector<SharedObjectPlacement> shared_objects;
  // Steps of one thread executed by itself; a template group (threads sharing
  // one path, one step for all of them) has kTemplateStepFactor times as many.
  std::uint64_t max_steps_per_lane = 100000;
  static constexpr std::uint64_t kTemplateStepFactor = 100;
  std::optional<std::pair<std::uint32_t, std::uint32_t>> analysis_thread_range;
  bool compress_compute = true;
  bool compress_thread_records = true;
  std::optional<std::uint32_t> elect_lane;
  [[nodiscard]] std::uint64_t Threads() const;
  // The lanes of `warp` that exist in the CTA, as a lane bit mask: every lane of a full warp; a
  // partial last warp (block thread count not a multiple of 32) has only its first
  // Threads() - 32 * warp lanes (CUDA programming guide: a block of T threads has ceil(T / 32)
  // warps, and the last threads of such a block are inactive). Lanes at or past the block size
  // do not exist: no thread is created for them. O(1).
  [[nodiscard]] std::uint32_t ExistingLanes(std::uint32_t warp) const;
  // Whether thread `tid` of the CTA (warp * 32 + lane) exists. O(1).
  [[nodiscard]] bool ThreadExists(std::uint64_t tid) const { return tid < Threads(); }
  [[nodiscard]] const LoopBound *FindLoopBound(std::string_view header,
                                               std::uint32_t warp) const;
  [[nodiscard]] std::optional<bool> BranchOutcome(std::uint32_t line,
                                                  std::uint32_t warp,
                                                  std::uint32_t lane,
                                                  std::uint64_t visit) const;
  [[nodiscard]] const nlohmann::json &
  InstructionContract(std::uint32_t line, std::uint32_t instruction,
                      std::optional<std::uint32_t> warp = {},
                      std::optional<std::uint64_t> occurrence = {}) const;
  // A legal placement under which shared-window `offset` is not `modulus`-aligned (a power of two):
  // the witness details (the object, its declared alignment and the witness addresses), or nullopt
  // when every legal placement aligns it.
  [[nodiscard]] std::optional<nlohmann::json> SharedMisalignment(std::uint64_t offset,
                                                                 std::uint64_t modulus) const;
  // An end of the CTA's shared window that every legal placement of the shared objects stays
  // below: the largest stated base + size, and the sum of sizes plus alignment padding (each
  // object starts at most alignment - 1 bytes after the previous end), and never below the
  // largest per-CTA shared memory (227 KiB). A shared offset at or above it is outside the CTA's
  // own shared memory in every placement. O(shared objects).
  [[nodiscard]] std::uint64_t SharedWindowBound() const;
};
[[nodiscard]] FrontendConfig
ParseConfig(nlohmann::json value, const std::filesystem::path &base_path = {});
[[nodiscard]] FrontendConfig BindLaunchObjects(const Module &, const Function &,
                                               const FrontendConfig &);
[[nodiscard]] std::pair<Coordinates, Coordinates>
LaunchDimensions(const FrontendConfig &config);
[[nodiscard]] FrontendConfig ConfigForCta(const FrontendConfig &config,
                                          Coordinates coordinates);
[[nodiscard]] Integer JsonInteger(const nlohmann::json &value);
} // namespace sentryward::frontend::ptx
