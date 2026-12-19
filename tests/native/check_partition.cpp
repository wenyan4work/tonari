#include "partition.hpp"

#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <string_view>

using namespace tonari;
using namespace tonari::detail;
using Shift = std::array<int64_t, 3>;

template <typename Error, typename Callable> void raises(Callable&& function) {
    bool raised = false;
    try {
        function();
    } catch (const Error&) {
        raised = true;
    }
    assert(raised);
}

void test_masks_and_boundaries() {
    const std::array<double, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int mask = 0; mask < 8; ++mask) {
        std::array<bool, 3> active;
        auto cell = identity;
        for (int a = 0; a < 3; ++a) {
            active[a] = (mask & (1 << a)) != 0;
            if (!active[a])
                for (int c = 0; c < 3; ++c)
                    cell[3 * a + c] = 0;
        }
        Partition partition(cell, active);
        assert(partition.basis() == identity);
        const std::array<double, 3> position{1.25, -0.25, 0.5};
        const ChartPoint point = partition.transform(position);
        for (int a = 0; a < 3; ++a) {
            const int64_t wrap = active[a] ? int64_t(std::floor(position[a])) : 0;
            assert(point.wraps[a] == wrap);
            const long double expected = position[a] - wrap;
            assert(point.coordinates[a].lo <= expected && expected <= point.coordinates[a].hi);
            for (int ranks : {1, 2, 3, 4}) {
                if (active[a]) {
                    assert(partition.owner({0, 0, 0}, a, 0, 1, ranks) == 0);
                    std::array<double, 3> translated{};
                    translated[a] = -32;
                    assert(partition.owner(translated, a, 0, 1, ranks) == 0);
                } else {
                    std::array<double, 3> endpoint{};
                    endpoint[a] = 2;
                    assert(partition.owner(endpoint, a, -2, 4, ranks) == ranks - 1);
                    endpoint[a] = std::nextafter(2.0, 3.0);
                    raises<InputError>([&] { partition.owner(endpoint, a, -2, 4, ranks); });
                }
            }
        }
    }
    Partition periodic(identity, {true, true, true});
    for (double boundary : {0.25, 0.5, 0.75}) {
        const int rank = int(boundary * 4);
        assert(periodic.owner({boundary, 0, 0}, 0, 0, 1, 4) == rank);
        assert(periodic.owner({std::nextafter(boundary, 0.0), 0, 0}, 0, 0, 1, 4) == rank - 1);
        assert(periodic.owner({std::nextafter(boundary, 1.0), 0, 0}, 0, 0, 1, 4) == rank);
    }
    // 1/3 is not exactly representable; compare to its exact rational boundary.
    const double third = 1.0 / 3.0;
    assert(periodic.owner({third, 0, 0}, 0, 0, 1, 3) == 0);
    assert(periodic.owner({std::nextafter(third, 1.0), 0, 0}, 0, 0, 1, 3) == 1);
    assert(periodic.transform({-std::numeric_limits<double>::denorm_min(), 0, 0}).wraps[0] == -1);
    Partition nonperiodic({}, {false, false, false});
    assert(nonperiodic.owner({0, 0, 0}, 0, 0, 0, 4) == 3);
    assert(nonperiodic.halo_images({0, 0, 0}, 0, {0, 0, 0}, {0, 0, 0}, 4, 0, 1, 0).empty());
    assert(nonperiodic.halo_images({0, 0, 0}, 0, {0, 0, 0}, {0, 0, 0}, 4, 3, 1, 1).size() == 1);
}

void test_halos() {
    const std::array<double, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int mask = 0; mask < 8; ++mask) {
        std::array<bool, 3> active;
        for (int a = 0; a < 3; ++a)
            active[a] = mask & (1 << a);
        Partition partition(identity, active);
        for (int ranks : {1, 2, 3, 4}) {
            for (int destination = 0; destination < ranks; ++destination) {
                const auto images = partition.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, ranks,
                                                          destination, 2.5, 1000);
                const std::set<Shift> keys(images.begin(), images.end());
                assert(keys.size() == images.size());
                const double source_x = (destination + 0.5) / ranks;
                for (int x = -4; x <= 4; ++x)
                    for (int y = -4; y <= 4; ++y)
                        for (int z = -4; z <= 4; ++z) {
                            const Shift image{x, y, z};
                            bool valid = true;
                            for (int a = 0; a < 3; ++a)
                                valid &= active[a] || image[a] == 0;
                            if (valid && (x - source_x) * (x - source_x) + y * y + z * z < 6.25)
                                assert(keys.contains(image));
                        }
            }
        }
    }
    Partition wire({1, 0, 0, 0, 0, 0, 0, 0, 0}, {true, false, false});
    const auto far = wire.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, 4, 3, 32.5, 100);
    assert(std::find(far.begin(), far.end(), Shift{32, 0, 0}) != far.end());
    raises<SearchError>([&] {
        wire.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, 4, 3, 32.5, int64_t(far.size()) - 1);
    });
    assert(wire.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, 4, 3, 32.5, int64_t(far.size())) ==
           far);
    // A target excluded on a nonperiodic axis needs no halo-image budget.
    assert(wire.halo_images({0, 1000, 0}, 0, {0, 0, 0}, {1, 1, 1}, 4, 3, 32.5, 0).empty());

    const std::array<double, 9> skew{4, 0, 0, 28, 0.25, 0, 0, 0, 4};
    Partition partition(skew, {true, true, true});
    for (int ranks : {1, 2, 3, 4}) {
        const auto images =
            partition.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, ranks, 0, 0.375, 10000);
        const std::set<Shift> keys(images.begin(), images.end());
        assert(keys.contains({-7, 1, 0}) && keys.contains({7, -1, 0}));
    }
    const ChartPoint translated = partition.transform({4 * 13 + 28 * -5, -5 * 0.25, 0});
    assert((translated.wraps == Shift{13, -5, 0}));
    Partition tiny({1e-100, 0, 0, 0, 1e-100, 0, 0, 0, 1e-100}, {true, true, true});
    assert((tiny.transform({0, 0, 0}).wraps == Shift{}));
    assert(!tiny.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, 4, 0, 2.5e-100, 1000).empty());
    raises<InputError>([&] { Partition invalid({}, {true, false, false}); });
    raises<SearchError>([&] { wire.transform({0x1p50, 0, 0}); });
}

void test_halo_containment_and_representatives() {
    // Every quantity in this fixture is dyadic and small. The direct
    // displacement/square calculation below is therefore exact even in
    // binary64 and is independent of the chart's inverse and halo bounds.
    const std::array<double, 9> cell{4, 0, 0, 28, 0.25, 0, 0, 0, -4};
    const std::array<std::array<double, 3>, 3> positions{
        {{0, 0, 0}, {0.75, 0.125, -0.5}, {80.25, -0.25, 4}}};
    for (int mask = 0; mask < 8; ++mask) {
        std::array<bool, 3> active;
        for (int a = 0; a < 3; ++a)
            active[a] = (mask & (1 << a)) != 0;
        Partition partition(cell, active);
        std::array<ChartPoint, 3> points;
        for (int atom = 0; atom < 3; ++atom)
            points[atom] = partition.transform(positions[atom]);
        Shift lower{}, width{};
        for (int axis = 0; axis < 3; ++axis) {
            if (active[axis]) {
                width[axis] = 1;
                continue;
            }
            long double lo = 0, hi = 0;
            for (const ChartPoint& point : points) {
                lo = std::min(lo, point.coordinates[axis].lo);
                hi = std::max(hi, point.coordinates[axis].hi);
            }
            lower[axis] = int64_t(std::floor(lo));
            width[axis] = int64_t(std::ceil(hi)) - lower[axis];
        }
        for (int split = 0; split < 3; ++split) {
            for (int ranks : {1, 2, 3, 4}) {
                for (int i = 0; i < 3; ++i) {
                    const int destination =
                        partition.owner(positions[i], split, lower[split], width[split], ranks);
                    for (int j = 0; j < 3; ++j) {
                        const auto images = partition.halo_images(positions[j], split, lower, width,
                                                                  ranks, destination, 2.5, 100000);
                        const std::set<Shift> keys(images.begin(), images.end());
                        for (int x = -8; x <= 8; ++x)
                            for (int y = -2; y <= 2; ++y)
                                for (int z = -2; z <= 2; ++z) {
                                    const Shift image{x, y, z};
                                    bool valid = true;
                                    for (int a = 0; a < 3; ++a)
                                        valid &= active[a] || image[a] == 0;
                                    if (!valid)
                                        continue;
                                    long double q = 0;
                                    for (int c = 0; c < 3; ++c) {
                                        long double d = positions[j][c] - positions[i][c];
                                        for (int a = 0; a < 3; ++a)
                                            d += (image[a] + points[i].wraps[a] -
                                                  points[j].wraps[a]) *
                                                 cell[3 * a + c];
                                        q += d * d;
                                    }
                                    if (q < 6.25L)
                                        assert(keys.contains(image));
                                }
                    }
                }
            }
        }
    }
}

void test_environment_and_ranges() {
    Partition partition({1, 0, 0, 0, 1, 0, 0, 0, 1}, {true, true, true});
    const int previous = std::fegetround();
    assert(std::fesetround(FE_DOWNWARD) == 0);
    assert(partition.owner({0.75, 0, 0}, 0, 0, 1, 4) == 3);
    assert(std::fegetround() == FE_DOWNWARD);
    assert(std::fesetround(previous) == 0);
    assert(partition.owner({0.5, 0, 0}, 0, 0, 1, std::numeric_limits<int>::max()) ==
           std::numeric_limits<int>::max() / 2);
    raises<InputError>([&] { partition.owner({0, 0, 0}, 0, 0, 1, 0); });
    raises<InputError>([&] { partition.owner({0, 0, 0}, 3, 0, 1, 1); });
    raises<InputError>([&] { partition.owner({0, 0, 0}, 0, 0, 2, 1); });
    raises<InputError>(
        [&] { partition.halo_images({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, 1, 1, 2.5, 1000); });
    raises<InputError>(
        [&] { partition.transform({std::numeric_limits<double>::infinity(), 0, 0}); });
}

void test_nonuniform_cut_ownership() {
    const std::array<double, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    Partition nonperiodic(identity, {false, false, false});
    const std::vector<double> cuts{0, 0.025, 0.05, 0.075, 0.1};
    std::array<int, 4> counts{};
    for (int i = 0; i < 8; ++i) {
        const double x = (i + 0.5) / 80;
        ++counts[nonperiodic.owner_with_cuts({x, 0, 0}, 0, cuts)];
    }
    assert((counts == std::array<int, 4>{2, 2, 2, 2}));
    for (size_t i = 1; i + 1 < cuts.size(); ++i) {
        const double value = cuts[i];
        assert(nonperiodic.owner_with_cuts({value, 0, 0}, 0, cuts) == int(i));
        assert(nonperiodic.owner_with_cuts({std::nextafter(value, 0.0), 0, 0}, 0, cuts) ==
               int(i) - 1);
        assert(nonperiodic.owner_with_cuts({std::nextafter(value, 1.0), 0, 0}, 0, cuts) == int(i));
    }
    assert(nonperiodic.owner_with_cuts({0.1, 0, 0}, 0, cuts) == 3);
    raises<InputError>(
        [&] { nonperiodic.owner_with_cuts({std::nextafter(0.1, 1.0), 0, 0}, 0, cuts); });
    const std::vector<double> clustered{0, 1e-9, 2e-9, 3e-9, 0.1};
    for (int i = 0; i < 3; ++i)
        assert(nonperiodic.owner_with_cuts({(i + 0.5) * 1e-9, 0, 0}, 0, clustered) == i);
    assert(nonperiodic.owner_with_cuts({0.05, 0, 0}, 0, clustered) == 3);
    const std::vector<double> duplicates{0, 0.02, 0.02, 0.1, 0.1};
    assert(nonperiodic.owner_with_cuts({0.02, 0, 0}, 0, duplicates) == 2);
    assert(nonperiodic.owner_with_cuts({0.1, 0, 0}, 0, duplicates) == 3);
    assert(nonperiodic.owner_with_cuts({0, 0, 0}, 0, {0, 0, 0, 0}) == 2);
    assert(nonperiodic
               .halo_images_with_cuts({0, 0, 0}, 0, {0, 0, 0}, {0.1, 1, 1}, duplicates, 1, 0.1, 0)
               .empty());
    assert(nonperiodic
               .halo_images_with_cuts({0.1, 0, 0}, 0, {0, 0, 0}, {0.1, 1, 1}, duplicates, 3, 0.1, 1)
               .size() == 1);

    const double tiny = std::numeric_limits<double>::denorm_min();
    const std::vector<double> tiny_cuts{0, tiny, 2 * tiny, 3 * tiny, 4 * tiny};
    for (int i = 0; i < 4; ++i)
        assert(nonperiodic.owner_with_cuts({i * tiny, 0, 0}, 0, tiny_cuts) == i);
    assert(nonperiodic.owner_with_cuts({4 * tiny, 0, 0}, 0, tiny_cuts) == 3);
    assert(nonperiodic
               .halo_images_with_cuts({tiny, 0, 0}, 0, {0, 0, 0}, {4 * tiny, 0, 0}, tiny_cuts, 1,
                                      tiny, 1)
               .size() == 1);
    const std::vector<double> huge{-1e308, -1e300, 0, 1e300, 1e308};
    for (int i = 0; i < 4; ++i)
        assert(nonperiodic.owner_with_cuts({huge[i], 0, 0}, 0, huge) == i);
    assert(nonperiodic.owner_with_cuts({huge.back(), 0, 0}, 0, huge) == 3);
    assert(
        nonperiodic
            .halo_images_with_cuts({0, 0, 0}, 0, {-1e308, 0, 0}, {1e308, 0, 0}, huge, 3, 1e308, 1)
            .size() == 1);

    Partition periodic(identity, {true, true, true});
    const std::vector<double> periodic_duplicates{0, 0, 0.5, 1, 1};
    assert(periodic.owner_with_cuts({0, 0, 0}, 0, periodic_duplicates) == 1);
    assert(periodic.owner_with_cuts({0.5, 0, 0}, 0, periodic_duplicates) == 2);
    assert(periodic.owner_with_cuts({1, 0, 0}, 0, periodic_duplicates) == 1);
    // Wrapping -2^-1074 produces an exact coordinate just below one, whose
    // distinction from one is lost even in long double but retained by the
    // integer boundary comparison.
    assert(periodic.owner_with_cuts({-tiny, 0, 0}, 0, {0, 0.5, std::nextafter(1.0, 0.0), 1}) == 2);
    for (int empty : {0, 3})
        assert(periodic
                   .halo_images_with_cuts({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, periodic_duplicates,
                                          empty, 32.5, 0)
                   .empty());
    raises<InputError>([&] { nonperiodic.owner_with_cuts({0, 0, 0}, 0, {}); });
    raises<InputError>([&] { nonperiodic.owner_with_cuts({0, 0, 0}, 0, {0}); });
    raises<InputError>([&] { nonperiodic.owner_with_cuts({0, 0, 0}, 0, {0, 1, 0.5}); });
    raises<InputError>([&] { periodic.owner_with_cuts({0, 0, 0}, 0, {0, 0.5}); });
    raises<InputError>([&] {
        nonperiodic.owner_with_cuts({0, 0, 0}, 0, {0, std::numeric_limits<double>::infinity()});
    });
    raises<InputError>([&] {
        nonperiodic.halo_images_with_cuts({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1}, cuts, 0, 0.1, 1);
    });
}

void test_nonuniform_halo_containment() {
    const std::array<double, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int mask = 0; mask < 8; ++mask) {
        std::array<bool, 3> active;
        std::array<double, 3> lower, upper;
        for (int a = 0; a < 3; ++a) {
            active[a] = (mask & (1 << a)) != 0;
            lower[a] = active[a] ? 0 : -0.125;
            upper[a] = active[a] ? 1 : 0.125;
        }
        Partition partition(identity, active);
        const std::array<double, 3> target{2.75, -1.5, 0.0625};
        const ChartPoint point = partition.transform(target);
        for (int axis = 0; axis < 3; ++axis) {
            const std::vector<double> cuts =
                active[axis] ? std::vector<double>{0, 0.125, 0.5, 0.5, 1}
                             : std::vector<double>{-0.125, 0, 0.03125, 0.03125, 0.125};
            for (int destination = 0; destination < 4; ++destination) {
                const auto images = partition.halo_images_with_cuts(target, axis, lower, upper,
                                                                    cuts, destination, 2.5, 1000);
                if (destination == 2) {
                    assert(images.empty());
                    continue;
                }
                std::array<double, 3> source{};
                source[axis] = (cuts[destination] + cuts[destination + 1]) / 2;
                assert(partition.owner_with_cuts(source, axis, cuts) == destination);
                const std::set<Shift> keys(images.begin(), images.end());
                assert(keys.size() == images.size());
                for (int x = -4; x <= 4; ++x)
                    for (int y = -4; y <= 4; ++y)
                        for (int z = -4; z <= 4; ++z) {
                            const Shift image{x, y, z};
                            bool valid = true;
                            for (int a = 0; a < 3; ++a)
                                valid &= active[a] || image[a] == 0;
                            if (!valid)
                                continue;
                            long double q = 0;
                            for (int c = 0; c < 3; ++c) {
                                const long double d =
                                    target[c] - source[c] + image[c] - point.wraps[c];
                                q += d * d;
                            }
                            if (q < 6.25L)
                                assert(keys.contains(image));
                        }
                if (!images.empty()) {
                    raises<SearchError>([&] {
                        partition.halo_images_with_cuts(target, axis, lower, upper, cuts,
                                                        destination, 2.5,
                                                        int64_t(images.size()) - 1);
                    });
                    assert(partition.halo_images_with_cuts(target, axis, lower, upper, cuts,
                                                           destination, 2.5,
                                                           int64_t(images.size())) == images);
                }
            }
        }
    }
    Partition skew({4, 0, 0, 28, 0.25, 0, 0, 0, 4}, {true, true, true});
    const auto images = skew.halo_images_with_cuts({0, 0, 0}, 0, {0, 0, 0}, {1, 1, 1},
                                                   {0, 0.01, 0.2, 1}, 0, 0.375, 10000);
    const std::set<Shift> keys(images.begin(), images.end());
    assert(keys.contains({-7, 1, 0}) && keys.contains({7, -1, 0}));
    Partition wire({1, 0, 0, 0, 0, 0, 0, 0, 0}, {true, false, false});
    const auto far = wire.halo_images_with_cuts({0, 0, 0}, 0, {0, 0, 0}, {1, 0.1, 0.1},
                                                {0, 0.01, 0.2, 1}, 2, 32.5, 100);
    assert(std::find(far.begin(), far.end(), Shift{32, 0, 0}) != far.end());
}

void test_filter_against_integer_predicate() {
    FloatingEnvironment environment;
    std::mt19937_64 random(197);
    std::uniform_real_distribution<double> unit(-1, 1);
    for (int iteration = 0; iteration < 2000; ++iteration) {
        const int exponent = int(random() % 801) - 400;
        std::array<double, 3> source{}, target{};
        std::array<double, 9> cell{};
        Shift shift{};
        for (double& value : source)
            value = std::ldexp(unit(random), exponent);
        for (double& value : target)
            value = std::ldexp(unit(random), exponent);
        for (double& value : cell)
            value = std::ldexp(unit(random), exponent - 5);
        for (int a = 0; a < 3; ++a)
            shift[a] = int64_t(random() % 65) - 32;
        double cutoff;
        if (iteration % 2) {
            std::array<long double, 3> d;
            for (int c = 0; c < 3; ++c) {
                d[c] = static_cast<long double>(target[c]) - source[c];
                for (int a = 0; a < 3; ++a)
                    d[c] += static_cast<long double>(shift[a]) * cell[3 * a + c];
            }
            cutoff = static_cast<double>(std::hypot(d[0], d[1], d[2]));
            cutoff = std::nextafter(cutoff,
                                    iteration % 3 ? 0.0 : std::numeric_limits<double>::infinity());
        } else
            cutoff = std::ldexp(1.0, exponent + 1);
        assert(inside(source.data(), target.data(), cell.data(), shift, cutoff) ==
               exact_inside(source.data(), target.data(), cell.data(), shift, cutoff));
    }
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    const std::string_view test = argv[1];
    if (test == "masks")
        test_masks_and_boundaries();
    else if (test == "halos")
        test_halos();
    else if (test == "containment")
        test_halo_containment_and_representatives();
    else if (test == "environment")
        test_environment_and_ranges();
    else if (test == "cuts")
        test_nonuniform_cut_ownership();
    else if (test == "nonuniform_halos")
        test_nonuniform_halo_containment();
    else if (test == "predicate")
        test_filter_against_integer_predicate();
    else
        return 2;
}
