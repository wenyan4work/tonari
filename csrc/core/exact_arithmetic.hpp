#pragma once

#include "errors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace tonari::detail {

// FP32 promotion and comparisons must not inherit a caller's flush-to-zero or
// denormals-are-zero setting. Preserve the caller's complete environment and
// use gradual underflow in every thread executing a search.
class FloatingEnvironment {
    std::fenv_t previous_{};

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
    explicit(false) Interval(long double value) : lo(value), hi(value) {}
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
    const std::array<long double, 4> products = {a.lo * b.lo, a.lo * b.hi, a.hi * b.lo,
                                                 a.hi * b.hi};
    return {down(*std::ranges::min_element(products)), up(*std::ranges::max_element(products))};
}

inline Interval square(Interval a) {
    const long double high = std::max(std::abs(a.lo), std::abs(a.hi));
    const long double low =
        a.lo <= 0 && a.hi >= 0 ? 0.0L : std::min(std::abs(a.lo), std::abs(a.hi));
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
    std::vector<std::uint32_t> words_;
    bool negative_ = false;

    void normalize() {
        while (!words_.empty() && words_.back() == 0) {
            words_.pop_back();
        }
        if (words_.empty()) {
            negative_ = false;
        }
    }

    static int compare_abs(const Integer& a, const Integer& b) {
        if (a.words_.size() != b.words_.size()) {
            return a.words_.size() < b.words_.size() ? -1 : 1;
        }
        for (std::size_t i = a.words_.size(); i-- > 0;) {
            if (a.words_[i] != b.words_[i]) {
                return a.words_[i] < b.words_[i] ? -1 : 1;
            }
        }
        return 0;
    }

public:
    static Integer from_double(double value) {
        require_search(std::isfinite(value), "exact predicate requires finite inputs");
        const auto bits = std::bit_cast<std::uint64_t>(value);
        const auto exponent = static_cast<unsigned>((bits >> 52U) & 0x7ffU);
        const std::uint64_t mantissa =
            (bits & ((std::uint64_t{1} << 52U) - 1U)) | (exponent ? std::uint64_t{1} << 52U : 0U);
        Integer result;
        if (!mantissa) {
            return result;
        }
        const unsigned shift = exponent ? exponent - 1U : 0U;
        result.words_.resize(static_cast<std::size_t>(shift / 32U) + 3U, 0U);
        // Splitting before shifting avoids a 64-bit shift overflow.
        for (unsigned bit = 0; bit < 53U; ++bit) {
            if (((mantissa >> bit) & 1U) != 0U) {
                result.words_[(shift + bit) / 32U] |= std::uint32_t{1} << ((shift + bit) % 32U);
            }
        }
        result.negative_ = (bits >> 63U) != 0U;
        result.normalize();
        return result;
    }

    // Convert a coordinate assembled in units of the binary64 quantum.
    // Retain the leading significand and round once, with ties to even.
    long double coordinate_value() const {
        if (words_.empty()) {
            return 0.0L;
        }
        constexpr std::size_t precision = std::numeric_limits<long double>::digits;
        const std::size_t bits =
            32U * (words_.size() - 1U) + static_cast<std::size_t>(std::bit_width(words_.back()));
        const std::size_t discard = bits > precision ? bits - precision : 0U;
        const std::size_t first = discard / 32U;
        const auto low_bits = static_cast<unsigned>(discard % 32U);
        long double significand = 0.0L;
        for (std::size_t word = words_.size(); word-- > first + 1U;) {
            significand = std::ldexp(significand, 32) + static_cast<long double>(words_[word]);
        }
        significand = std::ldexp(significand, 32 - static_cast<int>(low_bits)) +
                      static_cast<long double>(words_[first] >> low_bits);

        if (discard != 0U) {
            const std::size_t guard_word = (discard - 1U) / 32U;
            const std::uint32_t guard = std::uint32_t{1} << ((discard - 1U) % 32U);
            const auto guard_offset = static_cast<std::ptrdiff_t>(guard_word);
            const bool sticky = (words_[guard_word] & (guard - 1U)) != 0U ||
                                std::any_of(words_.begin(), words_.begin() + guard_offset,
                                            [](std::uint32_t word) { return word != 0U; });
            const bool odd = ((words_[first] >> low_bits) & 1U) != 0U;
            if ((words_[guard_word] & guard) != 0U && (sticky || odd)) {
                significand += 1.0L;
            }
        }
        const long double value = std::ldexp(significand, static_cast<int>(discard) - 1074);
        return negative_ ? -value : value;
    }

    Integer operator-() const {
        Integer result = *this;
        if (!result.words_.empty()) {
            result.negative_ = !negative_;
        }
        return result;
    }

    friend Integer operator+(const Integer& a, const Integer& b) {
        if (a.negative_ != b.negative_) {
            if (compare_abs(a, b) < 0) {
                return b + a;
            }
            Integer result = a;
            std::uint64_t borrow = 0;
            for (std::size_t i = 0; i < result.words_.size(); ++i) {
                const std::uint64_t sub = borrow + (i < b.words_.size() ? b.words_[i] : 0U);
                const std::uint64_t word = result.words_[i];
                result.words_[i] = static_cast<std::uint32_t>(word - sub);
                borrow = word < sub ? 1U : 0U;
            }
            result.normalize();
            return result;
        }
        Integer result;
        result.negative_ = a.negative_;
        result.words_.resize(std::max(a.words_.size(), b.words_.size()) + 1U, 0U);
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i + 1U < result.words_.size(); ++i) {
            const std::uint64_t sum = carry +
                                      (i < a.words_.size() ? std::uint64_t{a.words_[i]} : 0U) +
                                      (i < b.words_.size() ? std::uint64_t{b.words_[i]} : 0U);
            result.words_[i] = static_cast<std::uint32_t>(sum);
            carry = sum >> 32U;
        }
        result.words_.back() = static_cast<std::uint32_t>(carry);
        result.normalize();
        return result;
    }

    friend Integer operator-(const Integer& a, const Integer& b) { return a + (-b); }

    friend Integer operator*(const Integer& a, const Integer& b) {
        Integer result;
        result.negative_ = a.negative_ != b.negative_;
        result.words_.resize(a.words_.size() + b.words_.size(), 0U);
        for (std::size_t i = 0; i < a.words_.size(); ++i) {
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < b.words_.size(); ++j) {
                const std::uint64_t product =
                    std::uint64_t{a.words_[i]} * b.words_[j] + result.words_[i + j] + carry;
                result.words_[i + j] = static_cast<std::uint32_t>(product);
                carry = product >> 32U;
            }
            if (!b.words_.empty()) {
                result.words_[i + b.words_.size()] = static_cast<std::uint32_t>(carry);
            }
        }
        result.normalize();
        return result;
    }

    Integer times_shift(std::int64_t shift) const {
        Integer factor;
        const std::uint64_t absolute = shift < 0 ? static_cast<std::uint64_t>(-(shift + 1)) + 1U
                                                 : static_cast<std::uint64_t>(shift);
        factor.words_ = {static_cast<std::uint32_t>(absolute),
                         static_cast<std::uint32_t>(absolute >> 32U)};
        factor.negative_ = shift < 0;
        factor.normalize();
        return *this * factor;
    }

    friend bool operator<(const Integer& a, const Integer& b) {
        if (a.negative_ != b.negative_) {
            return a.negative_;
        }
        return a.negative_ ? compare_abs(a, b) > 0 : compare_abs(a, b) < 0;
    }

    bool is_zero() const { return words_.empty(); }
};

inline bool exact_inside(const double* source, const double* target, const double* cell,
                         const std::array<std::int64_t, 3>& shift, double cutoff) {
    Integer q;
    for (int c = 0; c < 3; ++c) {
        Integer d = Integer::from_double(target[c]) - Integer::from_double(source[c]);
        for (int a = 0; a < 3; ++a) {
            d = d + Integer::from_double(cell[3 * a + c]).times_shift(shift[a]);
        }
        q = q + d * d;
    }
    const Integer radius = Integer::from_double(cutoff);
    return q < radius * radius;
}

inline bool inside(const double* source, const double* target, const double* cell,
                   const std::array<std::int64_t, 3>& shift, double cutoff, bool* exact = nullptr) {
    // Fast absolute-error enclosure for ordinary exponents. With M=2^e an
    // upper bound on every input coordinate, rounded image product and radius,
    // each component sums five terms and has error < 32*u*M. Squaring and
    // summing three components, the rounded cutoff square and subtraction
    // give total error < 2048*u*M^2 (u=2^-53). The exact power-of-two bound
    // below is 8192*u*M^2. Its spare factor covers rounding in products used
    // to choose M and subnormal intermediate operations.
    double components[3];
    double scale = cutoff;
    bool exact_shift_conversion = true;
    for (const std::int64_t s : shift) {
        exact_shift_conversion &= s >= -(std::int64_t{1} << 53) && s <= (std::int64_t{1} << 53);
    }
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
        const double difference = components[0] * components[0] + components[1] * components[1] +
                                  components[2] * components[2] - cutoff * cutoff;
        const double error = std::ldexp(1.0, 2 * exponent - 40);
        if (difference < -error) {
            return true;
        }
        if (difference > error) {
            return false;
        }
    }
    Interval q;
    for (int c = 0; c < 3; ++c) {
        Interval d = Interval(target[c]) - Interval(source[c]);
        for (int a = 0; a < 3 && finite(d); ++a) {
            if (shift[a] != 0) {
                d = d + Interval(down(static_cast<long double>(shift[a])),
                                 up(static_cast<long double>(shift[a]))) *
                            Interval(cell[3 * a + c]);
            }
        }
        if (!finite(d)) {
            if (exact) {
                *exact = true;
            }
            return exact_inside(source, target, cell, shift, cutoff);
        }
        q = q + square(d);
    }
    const Interval difference = q - square(Interval(cutoff));
    if (finite(difference)) {
        if (difference.hi < 0) {
            return true;
        }
        if (difference.lo >= 0) {
            return false;
        }
    }
    if (exact) {
        *exact = true;
    }
    return exact_inside(source, target, cell, shift, cutoff);
}

} // namespace tonari::detail
