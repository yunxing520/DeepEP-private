#pragma once

#include <cstdint>

#ifdef __NPU_DEVICE__
#define LIQUID_K_ORDER_FN __aicore__
#else
#define LIQUID_K_ORDER_FN
#endif

namespace liquid256::gmm {

LIQUID_K_ORDER_FN constexpr uint32_t KStart(uint32_t core, uint32_t groups)
{
    return core % groups;
}

LIQUID_K_ORDER_FN constexpr uint32_t KAt(uint32_t start, uint32_t step, uint32_t groups)
{
    const uint32_t sum = start + step;
    return sum < groups ? sum : sum - groups;
}

} // namespace liquid256::gmm

#undef LIQUID_K_ORDER_FN
