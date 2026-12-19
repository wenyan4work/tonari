#pragma once

#include <cstdint>
#include <functional>

namespace tonari::detail {

void parallel_for(std::int64_t task_count, std::int64_t num_threads,
                  const std::function<void(std::int64_t)>& function);

} // namespace tonari::detail
