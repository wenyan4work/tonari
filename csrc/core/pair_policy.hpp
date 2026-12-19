#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define TONARI_HOST_DEVICE __host__ __device__
#define TONARI_FORCE_INLINE __forceinline__
#else
#define TONARI_HOST_DEVICE
#define TONARI_FORCE_INLINE inline
#endif

namespace tonari::detail {

enum class PairMode : std::uint8_t {
    Full = 0,
    FullWithSelf = 1,
    Half = 2,
    HalfWithSelf = 3,
};

inline PairMode pair_mode(bool half_list, bool include_self) {
    return static_cast<PairMode>(
        (half_list ? static_cast<std::uint8_t>(PairMode::Half) : std::uint8_t{0}) |
        (include_self ? static_cast<std::uint8_t>(PairMode::FullWithSelf) : std::uint8_t{0}));
}

template <PairMode Mode>
inline constexpr bool kHalfList = Mode == PairMode::Half || Mode == PairMode::HalfWithSelf;

template <PairMode Mode>
inline constexpr bool kIncludeSelf =
    Mode == PairMode::FullWithSelf || Mode == PairMode::HalfWithSelf;

TONARI_HOST_DEVICE TONARI_FORCE_INLINE bool
is_zero_shift_self_pair(std::int64_t source, std::int64_t target,
                        const std::int64_t (&cell_shift)[3]) {
    return source == target && cell_shift[0] == 0 && cell_shift[1] == 0 && cell_shift[2] == 0;
}

TONARI_HOST_DEVICE TONARI_FORCE_INLINE bool
is_canonical_half_pair(std::int64_t source, std::int64_t target,
                       const std::int64_t (&cell_shift)[3]) {
    if (source != target) {
        return source < target;
    }
    for (const std::int64_t component : cell_shift) {
        if (component != 0) {
            return component < 0;
        }
    }
    return true;
}

template <PairMode Mode>
TONARI_HOST_DEVICE TONARI_FORCE_INLINE bool
keep_pair_identity(std::int64_t source, std::int64_t target, const std::int64_t (&cell_shift)[3]) {
    if (is_zero_shift_self_pair(source, target, cell_shift)) {
        return kIncludeSelf<Mode>;
    }
    if constexpr (kHalfList<Mode>) {
        return is_canonical_half_pair(source, target, cell_shift);
    }
    return true;
}

} // namespace tonari::detail

#undef TONARI_FORCE_INLINE
#undef TONARI_HOST_DEVICE
