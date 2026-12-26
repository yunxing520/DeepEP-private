#pragma once

#include <cstdint>

namespace MegaMoeImpl::GmmKernel {
// Native FP8 NZ is stored as K/32, N/16, 16, 32. Each K panel contributes only the current N tile.
struct Fp8NzCopyPlan {
    uint64_t sourceOffset;
    uint32_t blocks;
    uint32_t blockBytes;
    uint32_t sourceGapBytes;
};

// 为 FP8 的 NZ 权重规划连续搬运范围。
__aicore__ constexpr inline Fp8NzCopyPlan MakeFp8NzCopyPlan(uint32_t fullN, uint32_t startN, uint32_t startK,
                                                            uint32_t tileK, uint32_t tileN)
{
    return {static_cast<uint64_t>(startK / 32U) * fullN * 32U + static_cast<uint64_t>(startN) * 32U, tileK / 32U,
            tileN * 32U, (fullN - tileN) * 32U};
}

// 确定权重路径所需的缩放修正。
__aicore__ constexpr inline uint64_t WeightFixScale(bool packedFp4)
{
    return packedFp4 ? 64U : 1U;
}
}  // namespace MegaMoeImpl::GmmKernel
