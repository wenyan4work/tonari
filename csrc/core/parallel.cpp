#include "parallel.hpp"

#include "errors.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

void tonari::detail::parallel_for(std::int64_t task_count, std::int64_t num_threads,
                                  const std::function<void(std::int64_t)>& function) {
    require_input(num_threads > 0, "num_threads must be a positive integer");
    if (task_count <= 0) {
        return;
    }

    const std::int64_t participants = std::min(task_count, num_threads);
    if (participants == 1) {
        for (std::int64_t task = 0; task < task_count; ++task) {
            function(task);
        }
        return;
    }

    std::atomic<std::uint64_t> next_task = 0;
    std::atomic<bool> cancelled = false;
    std::mutex exception_mutex;
    std::exception_ptr exception;
    const auto run = [&] {
        while (!cancelled.load(std::memory_order_relaxed)) {
            const std::uint64_t task = next_task.fetch_add(1, std::memory_order_relaxed);
            if (std::cmp_greater_equal(task, task_count)) {
                return;
            }
            try {
                function(static_cast<std::int64_t>(task));
            } catch (...) {
                const std::scoped_lock lock(exception_mutex);
                if (!exception) {
                    exception = std::current_exception();
                }
                cancelled.store(true, std::memory_order_relaxed);
            }
        }
    };

    // Own workers within this call. Join all of them before releasing the
    // callback and its captured state, including if thread creation fails.
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<std::size_t>(participants - 1));
        try {
            for (std::int64_t i = 1; i < participants; ++i) {
                workers.emplace_back(run);
            }
        } catch (...) {
            cancelled.store(true, std::memory_order_relaxed);
            throw;
        }
        run();
    }
    if (exception) {
        std::rethrow_exception(exception);
    }
}
