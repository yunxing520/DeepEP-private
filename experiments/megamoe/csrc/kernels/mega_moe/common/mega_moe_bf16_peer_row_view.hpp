// Copyright (c) 2026, Lu Lu
// Modified by xixing, guofanfeng 2026

#pragma once
#include "common/mega_moe_types.hpp"
#include "common/mega_moe_bf16_peer_row_layout.hpp"

namespace MegaMoeBF16Impl::Wave {
struct GmPeerPrefix {
    __gm__ int32_t* data;
    // 读取指定位置的专家计数或行前缀，供跨卡行定位使用。
    __aicore__ inline uint32_t Get(uint32_t index) const
    {
        return static_cast<uint32_t>(AscendC::ReadGmByPassDCache(data + index));
    }
};
struct UbPeerPrefix {
    AscendC::LocalTensor<int32_t> data;
    // 读取指定位置的专家计数或行前缀，供跨卡行定位使用。
    __aicore__ inline uint32_t Get(uint32_t index) const
    {
        return data.GetValue(index);
    }
};
// 查找对端与专家组合对应的行段信息。
__aicore__ inline PeerExpert GetPeerExpert(const MegaMoeImpl::Bf16Params& params, uint32_t expert)
{
    return DescribePeerExpert(GmPeerPrefix{reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.ptrcumsumMM)},
                              params.tilingData->epWorldSize, params.tilingData->expertPerRank, expert,
                              params.tilingData->maxOutputSize, params.peerRowsGroups);
}
}  // namespace MegaMoeBF16Impl::Wave
