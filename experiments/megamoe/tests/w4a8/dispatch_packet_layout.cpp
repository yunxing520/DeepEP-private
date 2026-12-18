#include "dispatch_layout.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace liquid256::layout;

int main()
{
    for (auto [width, experts] : {std::pair{3840, 384}, std::pair{4096, 640}}) {
        for (int bs : {1, 10, 448, 480, 512}) {
            int slots = 8 * bs;
            int stride = DispatchRowBytes(width, true);
            int ret = ReturnOffset(slots, width, experts, true);
            assert(stride == width + 32 && stride % 32 == 0);
            assert(InboxOffset(experts) == 4096 + 16 * experts * 4);
            assert(ReturnOffset(slots, width, experts, false) == InboxOffset(experts) + 16 * slots * (width + 4));
            assert(WireBytes(slots, width, experts, true) == ret + slots * (width + 4));
            assert(PacketOffset(experts, slots, width, 15, slots - 1) + stride == ret);
            // Exercise aligned send and receive offsets for the partial last chunk,
            // a packet requiring a third Put, and the maximum-skew peer segment.
            for (int requested : {0, 1, 127, 128, 129, 255, 256, 257, slots}) {
                int count = std::min(slots, requested);
                int first = slots - count;
                std::vector<uint8_t> source(slots * stride, 0xA5);
                std::vector<uint8_t> inbox(slots * stride + 64, 0x5A);
                int base = PacketOffset(experts, slots, width, 15, 0);
                for (int row = first; row < slots; ++row) {
                    int at = row * stride;
                    std::fill_n(source.data() + at, width, static_cast<uint8_t>(row));
                    const float scale = 0.25f + row;
                    std::memcpy(source.data() + at + width, &scale, sizeof(scale));
                    std::fill_n(source.data() + at + width + 4, 28, 0);
                }
                for (int i = 0; i < count; i += kDispatchChunkRows) {
                    const int n = std::min(kDispatchChunkRows, count - i);
                    const int dst = PacketOffset(experts, slots, width, 15, i);
                    assert(dst % 32 == 0);
                    assert(dst + n * stride <= ret);
                    std::memcpy(inbox.data() + dst - base, source.data() + (first + i) * stride, n * stride);
                }
                for (int row = 0; row < count; ++row) {
                    const auto* at = inbox.data() + row * stride;
                    assert(at[0] == static_cast<uint8_t>(first + row) && at[width - 1] == at[0]);
                    float scale = 0;
                    std::memcpy(&scale, at + width, sizeof(scale));
                    assert(scale == 0.25f + first + row);
                    assert(std::all_of(at + width + 4, at + stride, [](uint8_t b) { return b == 0; }));
                }
                assert(std::all_of(inbox.begin() + count * stride, inbox.end(),
                                   [](uint8_t b) { return b == 0x5A; }));
            }
        }
    }
}
