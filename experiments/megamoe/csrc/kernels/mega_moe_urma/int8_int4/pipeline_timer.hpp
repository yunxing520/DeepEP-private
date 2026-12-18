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
//
// Fine mode (bit 8 of the slot, DEEPEP_MEGAMOE_TRACE=2) adds `words` int64 per row after the
// point buffer: [0] compute cycles of the unit inside the launch, [1] first compute start,
// [2] last compute end, [3] number of compute sections and [4..15] six task ticks as start and
// end pairs. A kernel keeps its accounting in registers (Meter) and writes it once at the end,
// so a compute section costs two cycle reads and nothing else.

#include <c_api/asc_simd.h>

namespace mega_timer {
constexpr int rows = 96;
constexpr int points = 4;
constexpr int launches = 16;
constexpr int words = 16;
constexpr int ticks = 6;
constexpr int ints = launches * rows * points;
constexpr int total = launches * rows * (points + words);

__aicore__ inline int row() {
#ifdef __DAV_C310_VEC__
    // The two vector sub-blocks of a core are numbered in order: a mixed kernel of 28 blocks reports
    // 2 * block + sub-block as the block index, and a vector-only launch with more blocks than cores
    // puts its blocks on the sub-blocks in the same order. Halving the index gives the core and its
    // low bit the sub-block, so every unit has a row of its own.
    const int index = static_cast<int>(AscendC::GetBlockIdx());
    const int sub = AscendC::GetBlockNum() == 28 ? static_cast<int>(AscendC::GetSubBlockIdx()) : (index & 1);
    return 32 * (1 + sub) + (index >> 1);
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

__aicore__ inline bool fine(int slot) {
    return (slot >> 8) != 0;
}

__aicore__ inline int64_t now() {
    return static_cast<int64_t>(asc_get_system_cycle());
}

__aicore__ inline void mark(__gm__ int64_t* data, int slot, int point) {
    if (data != nullptr) {
        const int index = ((slot & 255) * rows + row()) * points + point;
        asc_store_dev(data + index, static_cast<int64_t>(asc_get_system_cycle()));
    }
}

__aicore__ inline void put(__gm__ int64_t* data, int slot, int word, int64_t value) {
    if (data != nullptr && fine(slot)) {
        asc_store_dev(data + ints + ((slot & 255) * rows + row()) * words + word, value);
    }
}

// Start and end of task number `index` (the last tick keeps the last task).
__aicore__ inline void tick(__gm__ int64_t* data, int slot, int index, int point) {
    if (data != nullptr && fine(slot)) {
        const int i = index < ticks ? index : ticks - 1;
        asc_store_dev(data + ints + ((slot & 255) * rows + row()) * words + 4 + 2 * i + point,
                      static_cast<int64_t>(asc_get_system_cycle()));
    }
}

// Compute accounting of one unit; open() and close() bracket a compute section.
struct Meter {
    int64_t busy = 0;
    int64_t first = 0;
    int64_t last = 0;
    int64_t opened = 0;
    int64_t sections = 0;

    __aicore__ inline void open() { opened = now(); }
    __aicore__ inline void close() {
        const int64_t t = now();
        busy += t - opened;
        if (sections == 0) first = opened;
        last = t;
        ++sections;
    }
};

__aicore__ inline void report(__gm__ int64_t* data, int slot, const Meter& meter) {
    put(data, slot, 0, meter.busy);
    put(data, slot, 1, meter.first);
    put(data, slot, 2, meter.last);
    put(data, slot, 3, meter.sections);
}
}  // namespace mega_timer
