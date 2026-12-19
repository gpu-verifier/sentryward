#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

#include "sentryward/algorithm/base/strong_id.h"
#include "sentryward/algorithm/source_ir/async.h"

namespace sentryward::algorithm {

struct ImmediateLoad final {
  AddressId address;
  std::uint32_t bytes;

  friend bool operator==(const ImmediateLoad&, const ImmediateLoad&) = default;
};

struct ImmediateStore final {
  AddressId address;
  std::uint32_t bytes;

  friend bool operator==(const ImmediateStore&,
                         const ImmediateStore&) = default;
};

struct MBarrierInit final {
  BarrierLifetimeId barrier;
  std::uint32_t expected_arrivals;

  friend bool operator==(const MBarrierInit&, const MBarrierInit&) = default;
};

struct MBarrierArrive final {
  BarrierLifetimeId barrier;
  std::uint32_t arrivals;
  std::optional<StateId> result;

  friend bool operator==(const MBarrierArrive&,
                         const MBarrierArrive&) = default;
};

struct MBarrierExpectTx final {
  BarrierLifetimeId barrier;
  std::uint64_t bytes;

  friend bool operator==(const MBarrierExpectTx&,
                         const MBarrierExpectTx&) = default;
};

struct MBarrierArriveExpectTx final {
  BarrierLifetimeId barrier;
  std::uint32_t arrivals;
  std::uint64_t bytes;
  std::optional<StateId> result;

  friend bool operator==(const MBarrierArriveExpectTx&,
                         const MBarrierArriveExpectTx&) = default;
};

struct MBarrierCompleteTx final {
  BarrierLifetimeId barrier;
  std::uint64_t bytes;

  friend bool operator==(const MBarrierCompleteTx&,
                         const MBarrierCompleteTx&) = default;
};

struct MBarrierAddArrivals final {
  BarrierLifetimeId barrier;
  std::uint32_t arrivals;

  friend bool operator==(const MBarrierAddArrivals&,
                         const MBarrierAddArrivals&) = default;
};

struct MBarrierWaitState final {
  BarrierLifetimeId barrier;
  StateId state;

  friend bool operator==(const MBarrierWaitState&,
                         const MBarrierWaitState&) = default;
};

struct MBarrierWaitParity final {
  BarrierLifetimeId barrier;
  std::uint8_t parity;

  friend bool operator==(const MBarrierWaitParity&,
                         const MBarrierWaitParity&) = default;
};

struct MBarrierTryWaitState final {
  BarrierLifetimeId barrier;
  StateId state;
  std::optional<std::uint32_t> time_hint_ns;

  friend bool operator==(const MBarrierTryWaitState&,
                         const MBarrierTryWaitState&) = default;
};

struct MBarrierTryWaitParity final {
  BarrierLifetimeId barrier;
  std::uint8_t parity;
  std::optional<std::uint32_t> time_hint_ns;

  friend bool operator==(const MBarrierTryWaitParity&,
                         const MBarrierTryWaitParity&) = default;
};

struct NamedBarrierArrive final {
  BarrierLifetimeId barrier;
  std::uint32_t expected_arrivals;
  friend bool operator==(const NamedBarrierArrive&, const NamedBarrierArrive&) = default;
};

struct NamedBarrierSync final {
  BarrierLifetimeId barrier;
  std::uint32_t expected_arrivals;
  friend bool operator==(const NamedBarrierSync&, const NamedBarrierSync&) = default;
};

struct SyncThreads final {
  SyncId sync_id;

  friend bool operator==(const SyncThreads&, const SyncThreads&) = default;
};

struct SyncWarp final {
  SyncId sync_id;
  std::uint32_t lane_mask;
  // Data collectives rendezvous, but do not publish prior memory accesses.
  bool memory_ordering = true;

  friend bool operator==(const SyncWarp&, const SyncWarp&) = default;
};

using SourceOp =
    std::variant<ImmediateLoad, ImmediateStore,
                 MBarrierInit, MBarrierArrive, MBarrierExpectTx,
                 MBarrierArriveExpectTx, MBarrierCompleteTx, MBarrierWaitState,
                 MBarrierWaitParity, MBarrierTryWaitState,
                 MBarrierTryWaitParity, SyncThreads, SyncWarp, AsyncOp, Await,
                 MBarrierAddArrivals, NamedBarrierArrive, NamedBarrierSync>;

// A stable type tag per SourceOp alternative. Hashes, fingerprints and keys use it instead of
// SourceOp::index(), which moves when an alternative is added or removed. Values never change and
// are never reused: 2 and 3 are reserved and name no alternative.
enum class SourceOpTag : std::uint8_t {
  kImmediateLoad = 0,
  kImmediateStore = 1,
  kMBarrierInit = 4,
  kMBarrierArrive = 5,
  kMBarrierExpectTx = 6,
  kMBarrierArriveExpectTx = 7,
  kMBarrierCompleteTx = 8,
  kMBarrierWaitState = 9,
  kMBarrierWaitParity = 10,
  kMBarrierTryWaitState = 11,
  kMBarrierTryWaitParity = 12,
  kSyncThreads = 13,
  kSyncWarp = 14,
  kAsyncOp = 15,
  kAwait = 16,
  kMBarrierAddArrivals = 17,
  kNamedBarrierArrive = 18,
  kNamedBarrierSync = 19,
};

template <typename Op>
[[nodiscard]] constexpr SourceOpTag SourceOpTagOf() {
  if constexpr (std::is_same_v<Op, ImmediateLoad>) return SourceOpTag::kImmediateLoad;
  else if constexpr (std::is_same_v<Op, ImmediateStore>) return SourceOpTag::kImmediateStore;
  else if constexpr (std::is_same_v<Op, MBarrierInit>) return SourceOpTag::kMBarrierInit;
  else if constexpr (std::is_same_v<Op, MBarrierArrive>) return SourceOpTag::kMBarrierArrive;
  else if constexpr (std::is_same_v<Op, MBarrierExpectTx>) return SourceOpTag::kMBarrierExpectTx;
  else if constexpr (std::is_same_v<Op, MBarrierArriveExpectTx>) return SourceOpTag::kMBarrierArriveExpectTx;
  else if constexpr (std::is_same_v<Op, MBarrierCompleteTx>) return SourceOpTag::kMBarrierCompleteTx;
  else if constexpr (std::is_same_v<Op, MBarrierWaitState>) return SourceOpTag::kMBarrierWaitState;
  else if constexpr (std::is_same_v<Op, MBarrierWaitParity>) return SourceOpTag::kMBarrierWaitParity;
  else if constexpr (std::is_same_v<Op, MBarrierTryWaitState>) return SourceOpTag::kMBarrierTryWaitState;
  else if constexpr (std::is_same_v<Op, MBarrierTryWaitParity>) return SourceOpTag::kMBarrierTryWaitParity;
  else if constexpr (std::is_same_v<Op, SyncThreads>) return SourceOpTag::kSyncThreads;
  else if constexpr (std::is_same_v<Op, SyncWarp>) return SourceOpTag::kSyncWarp;
  else if constexpr (std::is_same_v<Op, AsyncOp>) return SourceOpTag::kAsyncOp;
  else if constexpr (std::is_same_v<Op, Await>) return SourceOpTag::kAwait;
  else if constexpr (std::is_same_v<Op, MBarrierAddArrivals>) return SourceOpTag::kMBarrierAddArrivals;
  else if constexpr (std::is_same_v<Op, NamedBarrierArrive>) return SourceOpTag::kNamedBarrierArrive;
  else if constexpr (std::is_same_v<Op, NamedBarrierSync>) return SourceOpTag::kNamedBarrierSync;
  else static_assert(sizeof(Op) == 0, "every SourceOp alternative needs a SourceOpTag");
}

namespace source_op_detail {
template <std::size_t... I>
constexpr std::array<SourceOpTag, sizeof...(I)> Tags(std::index_sequence<I...>) {
  return {SourceOpTagOf<std::variant_alternative_t<I, SourceOp>>()...};
}
}  // namespace source_op_detail

// The tag of each SourceOp alternative, by variant index.
inline constexpr auto kSourceOpTags =
    source_op_detail::Tags(std::make_index_sequence<std::variant_size_v<SourceOp>>{});

[[nodiscard]] inline SourceOpTag TagOf(const SourceOp& operation) { return kSourceOpTags[operation.index()]; }

// The tag values are part of every hash that reads them (SourceRecordCodec::hash, SourceHeader):
// pin them. Tags are distinct, so each identifies its alternative.
static_assert(std::uint8_t(SourceOpTagOf<ImmediateLoad>()) == 0);
static_assert(std::uint8_t(SourceOpTagOf<ImmediateStore>()) == 1);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierInit>()) == 4);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierArrive>()) == 5);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierExpectTx>()) == 6);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierArriveExpectTx>()) == 7);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierCompleteTx>()) == 8);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierWaitState>()) == 9);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierWaitParity>()) == 10);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierTryWaitState>()) == 11);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierTryWaitParity>()) == 12);
static_assert(std::uint8_t(SourceOpTagOf<SyncThreads>()) == 13);
static_assert(std::uint8_t(SourceOpTagOf<SyncWarp>()) == 14);
static_assert(std::uint8_t(SourceOpTagOf<AsyncOp>()) == 15);
static_assert(std::uint8_t(SourceOpTagOf<Await>()) == 16);
static_assert(std::uint8_t(SourceOpTagOf<MBarrierAddArrivals>()) == 17);
static_assert(std::uint8_t(SourceOpTagOf<NamedBarrierArrive>()) == 18);
static_assert(std::uint8_t(SourceOpTagOf<NamedBarrierSync>()) == 19);
static_assert([] {
  for (std::size_t i = 0; i < kSourceOpTags.size(); ++i)
    for (std::size_t j = i + 1; j < kSourceOpTags.size(); ++j)
      if (kSourceOpTags[i] == kSourceOpTags[j]) return false;
  return true;
}());

}  // namespace sentryward::algorithm
