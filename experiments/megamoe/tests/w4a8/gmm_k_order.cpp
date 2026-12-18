#include "liquid_k_order.hpp"

#include <array>
#include <cassert>
#include <cstdint>

using namespace liquid256::gmm;

int main()
{
    for (uint32_t groups : {5u, 6u, 15u, 16u}) {
        const int samples = 256 * groups;
        int32_t reference = 0;
        for (int k = 0; k < samples; ++k) {
            reference += ((k * 33 + 3) % 255 - 127) * ((k * 17 + 2) % 256 - 128);
        }
        for (uint32_t core = 0; core < 64; ++core) {
            const uint32_t start = KStart(core, groups);
            std::array<bool, 16> seen{};
            int32_t value = 0;
            for (uint32_t step = 0; step < groups; ++step) {
                const uint32_t physical = KAt(start, step, groups);
                assert(physical == (core + step) % groups);
                assert(!seen.at(physical));
                seen.at(physical) = true;
                for (int q = 0; q < 256; ++q) {
                    const int k = 256 * physical + q;
                    value += ((k * 33 + 3) % 255 - 127) * ((k * 17 + 2) % 256 - 128);
                }
            }
            assert(value == reference);
        }
    }
}
