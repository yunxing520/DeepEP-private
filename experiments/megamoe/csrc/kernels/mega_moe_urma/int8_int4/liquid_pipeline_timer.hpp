#pragma once
#include <cstdint>
#ifndef LIQUID_TIMER_CPU
#include <c_api/asc_simd.h>
#endif
#ifndef DEEPEP_PIPELINE_CORES
#define DEEPEP_PIPELINE_CORES 1
#endif

namespace liquid256::pipeline {
constexpr uint32_t capacity = 64;
constexpr uint32_t laneWords = 320;
constexpr uint32_t lanes = 84;

template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_;
    uint32_t count_ = 0;
public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane, bool selected = true)
        : data_(selected && lane < lanes && data ? data + lane * laneWords : nullptr) {}
    __aicore__ bool active() const { return data_ != nullptr; }
    __aicore__ int64_t cycle() const {
        return active() ? static_cast<int64_t>(asc_get_system_cycle()) : 0;
    }
    __aicore__ void record(uint32_t event, int64_t start, int64_t end, uint64_t tag) {
        if (!active()) return;
        const uint32_t index = count_++;
        if (index >= capacity) return;
        auto* p = data_ + 4 + index * 4;
        asc_store_dev(p, start);
        asc_store_dev(p + 1, end);
        asc_store_dev(p + 2, static_cast<int64_t>(event));
        asc_store_dev(p + 3, static_cast<int64_t>(tag));
    }
    __aicore__ void flush() {
        if (!active()) return;
        asc_store_dev(data_ + 1, static_cast<int64_t>(count_));
        asc_store_dev(data_, int64_t{1});
    }
};

template <>
class PipelineTimer<false> {
public:
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t, bool = true) {}
    __aicore__ bool active() const { return false; }
    __aicore__ int64_t cycle() const { return 0; }
    __aicore__ void record(uint32_t, int64_t, int64_t, uint64_t) {}
    __aicore__ void flush() {}
};

// Declared before the original pipe/queues: destruction observes the scalar
// tail after their existing cleanup. This envelope is not engine busy time.
struct PipelineScope {
    PipelineTimer<true> timer;
    int64_t start;
    __aicore__ PipelineScope(__gm__ int64_t* data, uint32_t lane, bool all)
        : timer(data, lane, all || lane < DEEPEP_PIPELINE_CORES), start(timer.cycle()) {}
    __aicore__ ~PipelineScope() {
        timer.record(0, start, timer.cycle(), 0);
        timer.flush();
    }
};
}  // namespace liquid256::pipeline
