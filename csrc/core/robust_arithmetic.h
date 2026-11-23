#pragma once

#include "errors.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace neighbor_search::robust {

// FP32 promotion and comparisons must not inherit a caller's flush-to-zero or
// denormals-are-zero setting. Preserve the caller's complete environment and
// use gradual underflow in every thread executing a robust search.
class FloatingEnvironment {
    std::fenv_t previous_;
public:
    FloatingEnvironment() {
        require_search(std::fegetenv(&previous_) == 0,
                       "geometry-certification failed: cannot save floating environment");
        require_search(std::fesetenv(FE_DFL_ENV) == 0,
                       "geometry-certification failed: cannot set floating environment");
    }
    ~FloatingEnvironment() { std::fesetenv(&previous_); }
    FloatingEnvironment(const FloatingEnvironment&) = delete;
    FloatingEnvironment& operator=(const FloatingEnvironment&) = delete;
};

// Every operation encloses the real result, independently of contraction or
// excess precision. Build this translation unit without fast-math. Long double
// is only a filter: an ambiguous predicate is resolved by integer arithmetic.
struct Interval {
    long double lo = 0;
    long double hi = 0;
    Interval() = default;
    Interval(long double value) : lo(value), hi(value) {}
    Interval(long double lower, long double upper) : lo(lower), hi(upper) {}
};

inline long double down(long double value) {
    return std::nextafter(value, -std::numeric_limits<long double>::infinity());
}
inline long double up(long double value) {
    return std::nextafter(value, std::numeric_limits<long double>::infinity());
}
inline Interval operator+(Interval a, Interval b) {
    return {down(a.lo + b.lo), up(a.hi + b.hi)};
}
inline Interval operator-(Interval a, Interval b) {
    return {down(a.lo - b.hi), up(a.hi - b.lo)};
}
inline Interval operator*(Interval a, Interval b) {
    const std::array<long double, 4> products = {
        a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
    return {down(*std::min_element(products.begin(), products.end())),
            up(*std::max_element(products.begin(), products.end()))};
}
inline Interval square(Interval a) {
    const long double high = std::max(std::abs(a.lo), std::abs(a.hi));
    const long double low = a.lo <= 0 && a.hi >= 0
        ? 0 : std::min(std::abs(a.lo), std::abs(a.hi));
    return {std::max(0.0L, down(low * low)), up(high * high)};
}
inline bool finite(Interval a) {
    return std::isfinite(a.lo) && std::isfinite(a.hi);
}
inline long double magnitude(Interval a) {
    return std::max(std::abs(a.lo), std::abs(a.hi));
}

// Small signed arbitrary-length integer, base 2^32. A binary64 value is an
// integer times 2^-1074, so distance predicates need only +, -, and *. There
// is no floating conversion, division, tolerance, or precision retry here.
// At most ~4400 bits are needed even for maximum finite inputs/int64 shifts.
class Integer {
    std::vector<uint32_t> words_;
    bool negative_ = false;

    void normalize() {
        while (!words_.empty() && words_.back() == 0) words_.pop_back();
        if (words_.empty()) negative_ = false;
    }
    static int compare_abs(const Integer& a, const Integer& b) {
        if (a.words_.size() != b.words_.size())
            return a.words_.size() < b.words_.size() ? -1 : 1;
        for (size_t i = a.words_.size(); i-- > 0;)
            if (a.words_[i] != b.words_[i])
                return a.words_[i] < b.words_[i] ? -1 : 1;
        return 0;
    }

public:
    static Integer from_double(double value) {
        require_search(std::isfinite(value), "exact predicate requires finite inputs");
        const uint64_t bits = std::bit_cast<uint64_t>(value);
        const unsigned exponent = (bits >> 52) & 0x7ff;
        const uint64_t mantissa = (bits & ((uint64_t{1} << 52) - 1)) |
            (exponent ? uint64_t{1} << 52 : 0);
        Integer result;
        if (!mantissa) return result;
        const unsigned shift = exponent ? exponent - 1 : 0;
        result.words_.resize(shift / 32 + 3, 0);
        // Splitting before shifting avoids a 64-bit shift overflow.
        for (unsigned bit = 0; bit < 53; ++bit)
            if ((mantissa >> bit) & 1)
                result.words_[(shift + bit) / 32] |=
                    uint32_t{1} << ((shift + bit) % 32);
        result.negative_ = (bits >> 63) != 0;
        result.normalize();
        return result;
    }
    // Convert a coordinate assembled in units of the binary64 quantum.
    // Retain the leading significand and round once, with ties to even.
    long double coordinate_value() const {
        if (words_.empty()) return 0;
        constexpr size_t precision = std::numeric_limits<long double>::digits;
        const size_t bits = 32 * (words_.size() - 1) + std::bit_width(words_.back());
        const size_t discard = bits > precision ? bits - precision : 0;
        const size_t first = discard / 32;
        const unsigned low_bits = discard % 32;
        long double significand = 0;
        for (size_t word = words_.size(); word-- > first + 1;)
            significand = std::ldexp(significand, 32) + words_[word];
        significand = std::ldexp(significand, 32 - low_bits) + (words_[first] >> low_bits);

        if (discard != 0) {
            const size_t guard_word = (discard - 1) / 32;
            const uint32_t guard = uint32_t{1} << ((discard - 1) % 32);
            const bool sticky = (words_[guard_word] & (guard - 1)) != 0 ||
                std::any_of(words_.begin(), words_.begin() + guard_word,
                            [](uint32_t word) { return word != 0; });
            const bool odd = ((words_[first] >> low_bits) & 1) != 0;
            if ((words_[guard_word] & guard) && (sticky || odd)) significand += 1;
        }
        const long double value = std::ldexp(significand, static_cast<int>(discard) - 1074);
        return negative_ ? -value : value;
    }
    Integer operator-() const {
        Integer result = *this;
        if (!result.words_.empty()) result.negative_ = !negative_;
        return result;
    }
    friend Integer operator+(const Integer& a, const Integer& b) {
        if (a.negative_ != b.negative_) {
            if (compare_abs(a, b) < 0) return b + a;
            Integer result = a;
            uint64_t borrow = 0;
            for (size_t i = 0; i < result.words_.size(); ++i) {
                const uint64_t sub = borrow + (i < b.words_.size() ? b.words_[i] : 0);
                const uint64_t word = result.words_[i];
                result.words_[i] = static_cast<uint32_t>(word - sub);
                borrow = word < sub;
            }
            result.normalize();
            return result;
        }
        Integer result;
        result.negative_ = a.negative_;
        result.words_.resize(std::max(a.words_.size(), b.words_.size()) + 1, 0);
        uint64_t carry = 0;
        for (size_t i = 0; i + 1 < result.words_.size(); ++i) {
            const uint64_t sum = carry +
                (i < a.words_.size() ? uint64_t(a.words_[i]) : 0) +
                (i < b.words_.size() ? uint64_t(b.words_[i]) : 0);
            result.words_[i] = static_cast<uint32_t>(sum);
            carry = sum >> 32;
        }
        result.words_.back() = static_cast<uint32_t>(carry);
        result.normalize();
        return result;
    }
    friend Integer operator-(const Integer& a, const Integer& b) { return a + (-b); }
    friend Integer operator*(const Integer& a, const Integer& b) {
        Integer result;
        result.negative_ = a.negative_ != b.negative_;
        result.words_.resize(a.words_.size() + b.words_.size(), 0);
        for (size_t i = 0; i < a.words_.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < b.words_.size(); ++j) {
                const uint64_t product = uint64_t(a.words_[i]) * b.words_[j] +
                    result.words_[i + j] + carry;
                result.words_[i + j] = static_cast<uint32_t>(product);
                carry = product >> 32;
            }
            if (!b.words_.empty()) result.words_[i + b.words_.size()] =
                static_cast<uint32_t>(carry);
        }
        result.normalize();
        return result;
    }
    Integer times_shift(int64_t shift) const {
        Integer factor;
        const uint64_t absolute = shift < 0 ? uint64_t(-(shift + 1)) + 1 : uint64_t(shift);
        factor.words_ = {static_cast<uint32_t>(absolute), static_cast<uint32_t>(absolute >> 32)};
        factor.negative_ = shift < 0;
        factor.normalize();
        return *this * factor;
    }
    friend bool operator<(const Integer& a, const Integer& b) {
        if (a.negative_ != b.negative_) return a.negative_;
        return a.negative_ ? compare_abs(a, b) > 0 : compare_abs(a, b) < 0;
    }
    bool is_zero() const { return words_.empty(); }
};

inline bool exact_inside(
    const double* source, const double* target, const double* cell,
    const std::array<int64_t, 3>& shift, double cutoff) {
    Integer q;
    for (int c = 0; c < 3; ++c) {
        Integer d = Integer::from_double(target[c]) - Integer::from_double(source[c]);
        for (int a = 0; a < 3; ++a)
            d = d + Integer::from_double(cell[3 * a + c]).times_shift(shift[a]);
        q = q + d * d;
    }
    const Integer radius = Integer::from_double(cutoff);
    return q < radius * radius;
}

inline bool inside(
    const double* source, const double* target, const double* cell,
    const std::array<int64_t, 3>& shift, double cutoff, bool* exact = nullptr) {
    // Fast absolute-error enclosure for ordinary exponents. With M=2^e an
    // upper bound on every input coordinate, rounded image product and radius,
    // each component sums five terms and has error < 32*u*M. Squaring and
    // summing three components, the rounded cutoff square and subtraction
    // give total error < 2048*u*M^2 (u=2^-53). The exact power-of-two bound
    // below is 8192*u*M^2. Its spare factor covers rounding in products used
    // to choose M and subnormal intermediate operations. The exponent gate
    // keeps the bound normal and all upper magnitudes finite; individual
    // products may still underflow, with absolute error covered above. Other cases use
    // outward intervals and ultimately exact integers, without scaling inputs.
    double components[3];
    double scale = cutoff;
    bool exact_shift_conversion = true;
    for (int a = 0; a < 3; ++a)
        exact_shift_conversion &= shift[a] >= -(int64_t{1} << 53) &&
            shift[a] <= (int64_t{1} << 53);
    for (int c = 0; c < 3; ++c) {
        double d = target[c] - source[c];
        scale = std::max({scale, std::abs(target[c]), std::abs(source[c])});
        for (int a = 0; a < 3; ++a) {
            const double image = static_cast<double>(shift[a]) * cell[3 * a + c];
            scale = std::max(scale, std::abs(image));
            d += image;
        }
        components[c] = d;
    }
    int exponent = 0;
    std::frexp(scale, &exponent);
    if (exact_shift_conversion && std::isfinite(scale) && exponent >= -400 && exponent <= 400) {
        const double difference = components[0] * components[0] +
            components[1] * components[1] + components[2] * components[2] - cutoff * cutoff;
        const double error = std::ldexp(1.0, 2 * exponent - 40);
        if (difference < -error) return true;
        if (difference > error) return false;
    }
    Interval q;
    for (int c = 0; c < 3; ++c) {
        Interval d = Interval(target[c]) - Interval(source[c]);
        for (int a = 0; a < 3 && finite(d); ++a) {
            if (shift[a] != 0)
                d = d + Interval(down(static_cast<long double>(shift[a])),
                                 up(static_cast<long double>(shift[a]))) * Interval(cell[3 * a + c]);
        }
        // On a platform where long double has the binary64 exponent range,
        // a finite input can still overflow the interval filter. Infinities
        // may then cancel to NaN or mask an interval endpoint in min/max.
        // Resolve these cases using the exact represented inputs.
        if (!finite(d)) {
            if (exact) *exact = true;
            return exact_inside(source, target, cell, shift, cutoff);
        }
        q = q + square(d);
    }
    const Interval difference = q - square(Interval(cutoff));
    if (finite(difference)) {
        if (difference.hi < 0) return true;
        if (difference.lo >= 0) return false;
    }
    if (exact) *exact = true;
    return exact_inside(source, target, cell, shift, cutoff);
}

}  // namespace neighbor_search::robust
