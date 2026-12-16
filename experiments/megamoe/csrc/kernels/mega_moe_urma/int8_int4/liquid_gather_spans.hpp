#pragma once

#ifdef __NPU_DEVICE__
#define LIQUID_GATHER_FN __aicore__
#else
#define LIQUID_GATHER_FN
#endif

namespace liquid256::gather {

constexpr int kStripeRows = 32;
constexpr int kMaxSpanRows = 8;

struct Span {
    int src;
    int rows;
    bool self;
};

// The map is expert-major. Consecutive wire rows may cross an expert
// boundary, but never merge across peers: self uses the original pack.
template <class Map>
LIQUID_GATHER_FN inline Span SpanAt(const Map& map, int row, int stop, int rank, int slots, int selfBegin)
{
    const int first = map.GetValue(row);
    const int peer = first / slots;
    const int inPeer = first - peer * slots;
    int n = stop - row;
    if (n > kMaxSpanRows) n = kMaxSpanRows;
    if (n > slots - inPeer) n = slots - inPeer;
    int count = 1;
    for (; count < n; ++count) {
        if (map.GetValue(row + count) != first + count) break;
    }
    return {peer == rank ? selfBegin + inPeer : first, count, peer == rank};
}

} // namespace liquid256::gather

#undef LIQUID_GATHER_FN
