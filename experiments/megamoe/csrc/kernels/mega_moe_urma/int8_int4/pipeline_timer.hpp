#pragma once

// Pipeline timer for the phase-one kernels, modelled on the PipelineTimer of DeepGEMM-Ascend
// (deep_gemm/include/deep_gemm/mega_moe_timer_device.hpp, release/v0.1.0).
//
// Every block stores the 1 GHz system cycle at the points it passes. That is one scalar store
// per point: no extra kernel, event or host wait, so a captured graph replays with the same
// arguments and the time cost stays far below one percent. A null pointer turns every mark into
// a no-op at run time, so the on and off runs use the same binary.
//
// Buffer: int64[launches][rows][points]. The row is the core index: Cube blocks use rows 0..27,
// the first vector block of a core rows 32..59 and the second rows 64..91. Point 0 is the kernel
// start and point 1 the kernel end; points 2 and 3 are free for marks inside a launch.

#include <c_api/asc_simd.h>

namespace mega_timer {
constexpr int rows = 96;
constexpr int points = 4;
constexpr int launches = 16;
constexpr int ints = launches * rows * points;

__aicore__ inline int row() {
#ifdef __DAV_C310_VEC__
    // A vector-only launch with more blocks than cores, and the vector side of a mixed kernel,
    // number the blocks two per core. Halving the block index keeps every mark inside the two
    // vector row ranges.
    const int index = static_cast<int>(AscendC::GetBlockIdx());
    const int core = index > 27 || AscendC::GetBlockNum() > 28 ? index >> 1 : index;
    return 32 * (1 + static_cast<int>(AscendC::GetSubBlockIdx())) + core;
#else
    return static_cast<int>(AscendC::GetBlockIdx());
#endif
}

// Call once at the top of a kernel that is allowed to write marks.
__aicore__ inline void init(__gm__ int64_t* data) {
    if (data != nullptr) {
        asc_init();
    }
}

__aicore__ inline void mark(__gm__ int64_t* data, int slot, int point) {
    if (data != nullptr) {
        const int index = (slot * rows + row()) * points + point;
        asc_store_dev(data + index, static_cast<int64_t>(asc_get_system_cycle()));
    }
}
}  // namespace mega_timer
