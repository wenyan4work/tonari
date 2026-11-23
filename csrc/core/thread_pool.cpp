#include "thread_pool.h"

#include "errors.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

void neighbor_search::parallel_for(
    int64_t task_count,
    int64_t num_threads,
    const std::function<void(int64_t)>& function) {
    require_input(num_threads > 0, "num_threads must be a positive integer");
    if (task_count <= 0) return;

    const int64_t participants = std::min(task_count, num_threads);
    if (participants == 1) {
        for (int64_t task = 0; task < task_count; ++task) function(task);
        return;
    }

    std::atomic<uint64_t> next_task = 0;
    std::atomic<bool> cancelled = false;
    std::mutex exception_mutex;
    std::exception_ptr exception;
    const auto run = [&] {
        while (!cancelled.load(std::memory_order_relaxed)) {
            const uint64_t task = next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= static_cast<uint64_t>(task_count)) return;
            try {
                function(static_cast<int64_t>(task));
            } catch (...) {
                std::lock_guard lock(exception_mutex);
                if (!exception) exception = std::current_exception();
                cancelled.store(true, std::memory_order_relaxed);
            }
        }
    };

    // Own workers within this call. Join all of them before releasing the
    // callback and its captured state, including if thread creation fails.
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<size_t>(participants - 1));
        try {
            for (int64_t i = 1; i < participants; ++i) workers.emplace_back(run);
        } catch (...) {
            cancelled.store(true, std::memory_order_relaxed);
            throw;
        }
        run();
    }
    if (exception) std::rethrow_exception(exception);
}
