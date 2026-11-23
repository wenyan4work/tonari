#pragma once

#include <tonari/neighbor_list.hpp>


namespace neighbor_search {

using tonari::InputError;
using tonari::SearchError;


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

}  // namespace neighbor_search
