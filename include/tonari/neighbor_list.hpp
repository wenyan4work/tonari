#pragma once

#include <array>
#include <compare>
#include <concepts>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace tonari {
// Precision modes: T = float (FP32 mode) takes FP32 inputs and returns FP32-accurate
// neighbor results; T = double (FP64 mode) takes FP64 inputs and returns FP64-accurate
// neighbor results. Internal arithmetic may be arbitrary (including mixed precision or
// emulation) while preserving exact `<` cutoff membership on the represented inputs.
template <class T>
concept Coordinate = std::same_as<T, float> || std::same_as<T, double>;

class InputError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};
class SearchError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class Algorithm : std::uint8_t { automatic, brute_force, cell_list };
enum class Ordering : std::uint8_t { unspecified, source, lexicographic };
struct SearchBudget {
    std::uint64_t images = 1ULL << 24;
    std::uint64_t nodes = 1ULL << 22;
    std::uint64_t edges = 1ULL << 26;
};
struct SearchOptions {
    double cutoff{};
    Algorithm algorithm = Algorithm::automatic;
    bool tensor_core{};
    bool half_list{}, include_self{}, vectors{}, distances{};
    Ordering ordering = Ordering::unspecified;
    SearchBudget budget{};
};

// Contiguous row-major coordinate and per-structure metadata views, borrowed
// through the synchronous call. Offsets have B+1 entries, cells 9*B, and pbc
// 3*B (each flag is 0 or 1).
template <Coordinate T> struct BatchView {
    std::span<const T> positions;
    std::span<const std::int64_t> offsets;
    std::span<const T> cells;
    std::span<const std::uint8_t> pbc;
};

// Positions are original Cartesian representatives. Wraps and image triples
// use the original lattice basis. Public shift = image + source_wrap - target_wrap.
template <Coordinate T> struct ExplicitImages {
    std::span<const T> sources;
    std::span<const std::int64_t> source_ids, source_wraps;
    std::span<const T> targets;
    std::span<const std::int64_t> target_ids, target_wraps, target_images;
    std::array<T, 9> cell{};
};

struct Edge {
    std::int64_t structure, source, target;
    std::array<std::int32_t, 3> shift;
    auto operator<=>(const Edge&) const = default;
};

// Counts cover one search. Device storage reports peak requested bytes, including
// a separate count for unique source records used in spatial capacity measurements.
// gpu_search_ns reports pure GPU search time (Step 3 only, excluding H2D/D2H).
struct Diagnostics {
    std::uint64_t candidates{}, exact_resolutions{}, brute_force_sources{}, cell_list_sources{},
        tensor_core_sources{}, images{}, target_nodes{}, device_storage_bytes{},
        device_source_bytes{}, gpu_search_ns{};
};

template <Coordinate T> struct NeighborList {
    std::vector<Edge> edges;
    std::vector<std::array<T, 3>> vectors;
    std::vector<T> distances;
    Diagnostics diagnostics;
};

} // namespace tonari
