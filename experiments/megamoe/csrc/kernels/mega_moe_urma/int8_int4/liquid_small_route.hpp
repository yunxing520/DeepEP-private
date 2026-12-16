#pragma once

#include <kernel_operator.h>
#include <simt_api/device_functions.h>

namespace liquid_small_route_impl {
using namespace AscendC;

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
constexpr int kBlocks = 56;

template <typename Id>
__simt_callee__ inline int Normalize(Id id, int experts)
{
    // In particular, an out-of-range int64_t must not wrap to a valid int32_t.
    return id >= 0 && id < experts ? static_cast<int>(id) : experts;
}

template <typename Id>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void Route(
    __gm__ const Id* ids, __gm__ int32_t* permutation, __gm__ int32_t* ends, int slots, int experts)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % kWarp;
    for (int task = Simt::GetBlockIdx() * kWarps + tid / kWarp;
         task < slots + experts; task += kBlocks * kWarps) {
        const bool slotTask = task < slots;
        const int target = slotTask ? Normalize(ids[task], experts) : task - slots;
        int partial = 0;
        for (int i = lane; i < slots; i += kWarp) {
            const int dest = Normalize(ids[i], experts);
            // Rank the unique (destination, original slot) pair, or directly
            // count the inclusive expert prefix. These writes need no atomics.
            partial += dest < target || (dest == target && (!slotTask || i < task));
        }
        const int count = Simt::WarpReduceAddSync(partial);
        if (lane == 0) {
            if (slotTask) permutation[count] = task;
            else ends[target] = count;
        }
    }
}

template <typename Id>
__global__ __aicore__ void RouteKernel(
    __gm__ const Id* ids, __gm__ int32_t* permutation, __gm__ int32_t* ends, int slots, int experts)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    Simt::VF_CALL<Route<Id>>(Simt::Dim3{kThreads}, ids, permutation, ends, slots, experts);
#endif
}
}  // namespace liquid_small_route_impl

extern "C" void liquid_small_route(
    void* stream, const void* ids, int32_t* permutation, int32_t* ends, int slots, int experts, int wide)
{
    using namespace liquid_small_route_impl;
    if (wide) {
        RouteKernel<int64_t><<<kBlocks, nullptr, stream>>>(
            static_cast<const int64_t*>(ids), permutation, ends, slots, experts);
    } else {
        RouteKernel<int32_t><<<kBlocks, nullptr, stream>>>(
            static_cast<const int32_t*>(ids), permutation, ends, slots, experts);
    }
}
