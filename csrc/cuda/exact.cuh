#pragma once

#include <cstdint>

namespace tonari::cuda_detail {

// A finite binary64 value is an integer multiple of 2^-1074, with
// magnitude < 2^2098 in those units. A signed int64 shift has magnitude
// at most 2^63. Each component is a sum of two positions and three
// shifted cell entries, with magnitude < (2 + 3*2^63)*2^2098 < 2^2163.
// The sum of three squares is < 3*2^4326 < 2^4328. This gives headroom
// for a signed displacement in 68 limbs and its unsigned norm in 136.
constexpr int component_words = 68;
constexpr int norm_words = 2 * component_words;
struct Component {
    uint32_t words[component_words]{};
};
struct Norm {
    uint32_t words[norm_words]{};
};

__device__ inline void add_word(Component& sum, uint32_t word, int index, bool negative) {
    for (; word != 0 && index < component_words; ++index) {
        const auto old = sum.words[index];
        if (negative) {
            sum.words[index] = old - word;
            word = old < word;
        } else {
            sum.words[index] = old + word;
            word = sum.words[index] < old;
        }
    }
}

__device__ inline void add_dyadic(Component& sum, double value, int64_t factor) {
    const auto bits = static_cast<uint64_t>(__double_as_longlong(value));
    const int exponent = (bits >> 52) & 0x7ff;
    const uint64_t mantissa =
        (bits & ((uint64_t{1} << 52) - 1)) | (exponent == 0 ? 0 : uint64_t{1} << 52);
    if (mantissa == 0 || factor == 0)
        return;
    const int bit = exponent == 0 ? 0 : exponent - 1;
    const bool negative = ((bits >> 63) != 0) != (factor < 0);
    const uint64_t multiplier =
        factor < 0 ? uint64_t{0} - static_cast<uint64_t>(factor) : static_cast<uint64_t>(factor);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const uint64_t product = uint64_t(static_cast<uint32_t>(mantissa >> (32 * i))) *
                                     static_cast<uint32_t>(multiplier >> (32 * j));
            if (product == 0)
                continue;
            const int index = bit / 32 + i + j;
            const int offset = bit % 32;
            const uint64_t shifted = product << offset;
            add_word(sum, static_cast<uint32_t>(shifted), index, negative);
            add_word(sum, static_cast<uint32_t>(shifted >> 32), index + 1, negative);
            if (offset != 0)
                add_word(sum, static_cast<uint32_t>(product >> (64 - offset)), index + 2, negative);
        }
    }
}

__device__ inline Component displacement(const double* source, const double* target,
                                         const double* cell, const int64_t* shift, int axis) {
    Component value;
    add_dyadic(value, target[axis], 1);
    add_dyadic(value, source[axis], -1);
    for (int row = 0; row < 3; ++row)
        add_dyadic(value, cell[3 * row + axis], shift[row]);
    return value;
}

__device__ inline bool magnitude(Component& value) {
    const bool negative = (value.words[component_words - 1] >> 31) != 0;
    if (negative) {
        uint64_t carry = 1;
        for (auto& word : value.words) {
            carry += ~word;
            word = static_cast<uint32_t>(carry);
            carry >>= 32;
        }
    }
    return negative;
}

__device__ inline int upper_word(const Component& value) {
    int end = component_words;
    while (end > 0 && value.words[end - 1] == 0)
        --end;
    return end;
}

__device__ inline void add_square(Norm& result, const Component& absolute) {
    const int end = upper_word(absolute);
    int begin = 0;
    while (begin < end && absolute.words[begin] == 0)
        ++begin;
    for (int i = begin; i < end; ++i) {
        if (absolute.words[i] == 0)
            continue;
        uint64_t carry = 0;
        for (int j = begin; j < end; ++j) {
            // Product plus output limb plus carry fits in uint64.
            const uint64_t word =
                uint64_t(absolute.words[i]) * absolute.words[j] + result.words[i + j] + carry;
            result.words[i + j] = static_cast<uint32_t>(word);
            carry = word >> 32;
        }
        for (int j = i + end; carry != 0 && j < norm_words; ++j) {
            carry += result.words[j];
            result.words[j] = static_cast<uint32_t>(carry);
            carry >>= 32;
        }
    }
}

__device__ inline bool exact_inside(const double* source, const double* target, const double* cell,
                                    const int64_t* shift, double cutoff) {
    Norm squared_distance;
    for (int axis = 0; axis < 3; ++axis) {
        auto value = displacement(source, target, cell, shift, axis);
        magnitude(value);
        add_square(squared_distance, value);
    }
    Component radius;
    add_dyadic(radius, cutoff, 1);
    Norm squared_cutoff;
    add_square(squared_cutoff, radius);
    for (int i = norm_words - 1; i >= 0; --i) {
        if (squared_distance.words[i] != squared_cutoff.words[i])
            return squared_distance.words[i] < squared_cutoff.words[i];
    }
    return false;
}

// Round the exact dyadic to binary64 for geometry output. Reconstructing the
// vector this way preserves bits after cancellation of large representatives.
__device__ inline double as_double(Component value) {
    const bool negative = magnitude(value);
    const int end = upper_word(value);
    if (end == 0)
        return 0;
    const int bits = 32 * end - __clz(value.words[end - 1]);
    const int first = max(0, bits - 53);
    uint64_t mantissa = 0;
    for (int bit = bits - 1; bit >= first; --bit)
        mantissa = (mantissa << 1) | ((value.words[bit / 32] >> (bit % 32)) & 1);
    if (first > 0) {
        const int guard_bit = first - 1;
        const int word = guard_bit / 32;
        const uint32_t mask = uint32_t{1} << (guard_bit % 32);
        bool sticky = (value.words[word] & (mask - 1)) != 0;
        for (int i = 0; i < word; ++i)
            sticky |= value.words[i] != 0;
        if ((value.words[word] & mask) != 0 && (sticky || (mantissa & 1)))
            ++mantissa;
    }
    const double rounded = ldexp(static_cast<double>(mantissa), first - 1074);
    return negative ? -rounded : rounded;
}

__device__ __forceinline__ double fast_or_exact_displacement(const double* source,
                                                             const double* target,
                                                             const double* cell,
                                                             const int64_t (&shift)[3], int axis) {
    double lo = __dsub_rd(target[axis], source[axis]);
    double hi = __dsub_ru(target[axis], source[axis]);
    for (int row = 0; row < 3; ++row) {
        if (shift[row] != 0) {
            const double factor = static_cast<double>(shift[row]);
            lo = __fma_rd(factor, cell[3 * row + axis], lo);
            hi = __fma_ru(factor, cell[3 * row + axis], hi);
        }
    }
    if (isfinite(lo) && isfinite(hi)) {
        if (lo == hi) {
            return lo;
        }
        const double mag = fmax(fabs(lo), fabs(hi));
        if (fabs(hi - lo) <= 0x1p-50 * mag) {
            return 0.5 * lo + 0.5 * hi;
        }
    }
    return as_double(displacement(source, target, cell, shift, axis));
}

enum class Decision : uint8_t { reject, accept, ambiguous };

__device__ inline Decision filter(const double* source, const double* target, const double* cell,
                                  const int64_t* shift, double cutoff) {
    double squared_lo = 0;
    double squared_hi = 0;
    for (int axis = 0; axis < 3; ++axis) {
        double lo = __dsub_rd(target[axis], source[axis]);
        double hi = __dsub_ru(target[axis], source[axis]);
        // Wrap and image bounds keep the shift below 2^52 in magnitude,
        // so conversion is exact. Directed FMA encloses each added product
        // even when it individually overflows or underflows binary64.
        for (int row = 0; row < 3; ++row) {
            const double factor = static_cast<double>(shift[row]);
            lo = __fma_rd(factor, cell[3 * row + axis], lo);
            hi = __fma_ru(factor, cell[3 * row + axis], hi);
        }
        if (!isfinite(lo) || !isfinite(hi))
            return Decision::ambiguous;
        const double high = fmax(fabs(lo), fabs(hi));
        const double low = lo <= 0 && hi >= 0 ? 0 : fmin(fabs(lo), fabs(hi));
        squared_lo = __fma_rd(low, low, squared_lo);
        squared_hi = __fma_ru(high, high, squared_hi);
    }
    if (squared_hi < __dmul_rd(cutoff, cutoff))
        return Decision::accept;
    if (squared_lo > __dmul_ru(cutoff, cutoff))
        return Decision::reject;
    return Decision::ambiguous;
}

} // namespace tonari::cuda_detail
