#pragma once

#include <tonari/neighbor_list.hpp>

namespace tonari::detail {

inline void require_input(bool condition, const char* message) {
    if (!condition) {
        throw InputError(message);
    }
}

inline void require_search(bool condition, const char* message) {
    if (!condition) {
        throw SearchError(message);
    }
}

} // namespace tonari::detail
