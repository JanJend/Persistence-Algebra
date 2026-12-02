// parallel_for runs every index once in the shared pool, also nested, and propagates errors.
#include <grlina/general.hpp>

#include <atomic>
#include <cassert>
#include <stdexcept>

using namespace graded_linalg;

int main() {
    for (int threads : {1, 2, 4, 16}) {
        vec<int> visits(1000, 0);
        parallel_for(visits.size(), threads, [&](std::size_t i) { ++visits[i]; });
        for (int count : visits) assert(count == 1);
    }

    // Nested loops share the pool and finish even when every worker is busy.
    vec<std::atomic<int>> nested(64 * 64);
    parallel_for(64, 8, [&](std::size_t i) {
        parallel_for(64, 8, [&](std::size_t j) { ++nested[i * 64 + j]; });
    });
    for (const auto& count : nested) assert(count == 1);

    // Many short loops in a row, as in AIDA's batches.
    std::atomic<long> sum{0};
    for (int round = 0; round < 2000; ++round)
        parallel_for(4, 4, [&](std::size_t i) { sum += long(i); });
    assert(sum == 2000 * 6);

    bool caught = false;
    try {
        parallel_for(100, 4, [&](std::size_t i) { if (i == 37) throw std::runtime_error("job 37"); });
    } catch (const std::runtime_error& error) {
        caught = std::string(error.what()) == "job 37";
    }
    assert(caught);
    // The pool keeps working after an error.
    std::atomic<int> after{0};
    parallel_for(10, 4, [&](std::size_t) { ++after; });
    assert(after == 10);
    return 0;
}
