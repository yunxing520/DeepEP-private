#pragma once

// The normal JIT has neither an extra launch argument nor any clock reads.
// A trace stores the last replay only. One writer per (stage, logical lane).
#ifdef DEEPEP_LIQUID_TRACE
#include <c_api/asc_simd.h>

#define LIQUID_TRACE_PARAM , __gm__ int64_t* trace
#define LIQUID_TRACE_HOST_PARAM , int64_t* trace
#define LIQUID_TRACE_ARG , trace
#define LIQUID_TRACE_SCOPE(stage, lane) liquid256::TraceSpan timer(trace, stage, lane)
#define LIQUID_TRACE_MARK(index) timer.mark(index)

// Opt-in device completion samples. Preserve the ordinary and legacy timer ABIs.
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
#define LIQUID_SAMPLE_PARAM , __gm__ int64_t* sample = nullptr
#define LIQUID_SAMPLE_ARG(address) , address
#else
#define LIQUID_SAMPLE_PARAM
#define LIQUID_SAMPLE_ARG(address)
#endif

namespace liquid256 {
enum class TraceStage {
    Route, InputQuant, Pack, Dispatch, Map, Gather, Gmm1, ActivationQuant, Gmm2, ReturnQuant, Return, Combine
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Keep in sync with int4_urma.py. The AIC task count is bounded by
// ceil((65536 / 256 + 40) * 16 / 28) for the two supported EP16 shapes.
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
// One row per stripe and one K128 half per wave. Drain only in the diagnostic
// build. Keep timestamp stores outside the measured vector function.
template <AscendC::HardEvent event>
__aicore__ inline int64_t SampleCompletion()
{
    AscendC::SetFlag<event>(6);
    AscendC::WaitFlag<event>(6);
    return asc_get_system_cycle();
}

__aicore__ inline void SampleFix(__gm__ int64_t* sample)
{
    const int64_t begin = asc_get_system_cycle();
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
    const int64_t end = asc_get_system_cycle();
    if (sample) {
        asc_store_dev(sample, begin);
        asc_store_dev(sample + 1, end);
    }
}
#endif

struct TraceSpan {
    static constexpr int lanes = 84;
    static constexpr int words = 192;
    __gm__ int64_t* record;
    int64_t start;

    __aicore__ inline TraceSpan(__gm__ int64_t* data, TraceStage stage, int lane)
        : record(data + (static_cast<int>(stage) * lanes + lane) * words), start(asc_get_system_cycle()) {}

    __aicore__ inline void mark(int index) { asc_store_dev(record + index, asc_get_system_cycle()); }

    __aicore__ inline ~TraceSpan()
    {
        const int64_t end = asc_get_system_cycle();
        asc_store_dev(record, start);
        asc_store_dev(record + 1, end);
    }
};
#endif
}  // namespace liquid256
#else
#define LIQUID_SAMPLE_PARAM
#define LIQUID_SAMPLE_ARG(address)
#define LIQUID_TRACE_PARAM
#define LIQUID_TRACE_HOST_PARAM
#define LIQUID_TRACE_ARG
#define LIQUID_TRACE_SCOPE(stage, lane)
#define LIQUID_TRACE_MARK(index)
#endif
