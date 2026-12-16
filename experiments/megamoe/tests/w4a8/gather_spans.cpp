#include "liquid_gather_spans.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

using namespace liquid256::gather;

struct Map {
    const std::vector<int>& rows;
    int GetValue(int row) const { return rows.at(row); }
};

int main()
{
    constexpr int peers = 16, slots = 64, rank = 7, selfBegin = 11, cores = 56;
    // Each expert contributes source-ordered segments. Include zero-length
    // segments, a large segment crossing a stripe, and a partial last stripe.
    std::vector<int> index;
    std::array<int, peers> counts{};
    for (int expert = 0; expert < 7; ++expert) {
        for (int peer = 0; peer < peers; ++peer) {
            const int n = expert == 0 && peer == rank ? 53 : (3 * peer + 5 * expert) % 7;
            for (int i = 0; i < n && counts[peer] < slots; ++i) {
                index.push_back(peer * slots + counts[peer]++);
            }
        }
    }
    // Wire order straddles a peer boundary even though the integers are adjacent.
    const std::vector<int> boundary = {rank * slots - 1, rank * slots, rank * slots + 1};
    assert(SpanAt(Map{boundary}, 0, 3, rank, slots, selfBegin).rows == 1);
    assert(SpanAt(Map{boundary}, 1, 3, rank, slots, selfBegin).rows == 2);

    for (const int used : {0, 1, 31, 32, 33, static_cast<int>(index.size())}) {
        std::vector<int> result(index.size() + kStripeRows, -1);
        for (int core = 0; core < cores; ++core) {
            for (int stripe = core * kStripeRows; stripe < used; stripe += cores * kStripeRows) {
                const int end = std::min(stripe + kStripeRows, used);
                for (int row = stripe; row < end;) {
                    const Span s = SpanAt(Map{index}, row, end, rank, slots, selfBegin);
                    assert(s.rows > 0 && s.rows <= kMaxSpanRows && row + s.rows <= end);
                    for (int i = 0; i < s.rows; ++i) {
                        const int mapped = index[row + i];
                        const bool self = mapped / slots == rank;
                        assert(self == s.self);
                        assert(s.src + i == (self ? selfBegin + mapped % slots : mapped));
                        assert(result[row + i] == -1);
                        result[row + i] = mapped;
                    }
                    row += s.rows;
                }
            }
        }
        assert(std::equal(index.begin(), index.begin() + used, result.begin()));
        assert(std::all_of(result.begin() + used, result.end(), [](int v) { return v == -1; }));
    }
}
