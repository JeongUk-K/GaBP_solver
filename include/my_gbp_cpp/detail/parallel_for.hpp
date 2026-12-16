#pragma once

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <exception>

namespace my_gbp::detail {

template <typename Function>
void parallel_for(std::size_t count, Function&& function) {
    const int threads = static_cast<int>(std::min<std::size_t>(count, omp_get_max_threads()));
    if (threads < 2 || omp_in_parallel()) {
        for (std::size_t i = 0; i < count; ++i) {
            function(i);
        }
        return;
    }

    std::exception_ptr error;
    const auto size = static_cast<std::ptrdiff_t>(count);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::ptrdiff_t i = 0; i < size; ++i) {
        try {
            function(static_cast<std::size_t>(i));
        } catch (...) {
#pragma omp critical(my_gbp_error)
            {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

}  // namespace my_gbp::detail
