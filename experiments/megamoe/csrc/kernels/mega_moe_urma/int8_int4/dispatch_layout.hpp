#pragma once

#if defined(__NPU_DEVICE__)
#define LIQUID_LAYOUT_FN __aicore__
#else
#define LIQUID_LAYOUT_FN
#endif

namespace liquid256::layout {

inline constexpr int kPeers = 16;
inline constexpr int kDispatchChunkRows = 128;
inline constexpr int kScaleBytes = 4;
inline constexpr int kPacketScaleBytes = 32;

LIQUID_LAYOUT_FN constexpr int DispatchRowBytes(int width, bool packet)
{
    return width + (packet ? kPacketScaleBytes : kScaleBytes);
}

LIQUID_LAYOUT_FN constexpr int InboxOffset(int experts)
{
    return 4096 + kPeers * experts * sizeof(int);
}

LIQUID_LAYOUT_FN constexpr int ReturnOffset(int slots, int width, int experts, bool packet)
{
    return InboxOffset(experts) + kPeers * slots * DispatchRowBytes(width, packet);
}

LIQUID_LAYOUT_FN constexpr int WireBytes(int slots, int width, int experts, bool packet)
{
    return ReturnOffset(slots, width, experts, packet) + slots * (width + kScaleBytes);
}

LIQUID_LAYOUT_FN constexpr int PacketOffset(int experts, int slots, int width, int source, int row)
{
    return InboxOffset(experts) + (source * slots + row) * DispatchRowBytes(width, true);
}

}  // namespace liquid256::layout

#undef LIQUID_LAYOUT_FN
