#pragma once
#include <cstdint>

namespace liquid256::fragment_profile {
constexpr uint32_t capacity = 2048;
constexpr uint32_t laneWords = 4 + capacity * 4;
constexpr uint32_t lanes = 84;

// Diagnostic scalar observations. No added engine synchronization.
class Timer {
    __gm__ int64_t* data_;
    uint32_t count_ = 0;
public:
    __aicore__ Timer(__gm__ int64_t* data, uint32_t lane)
        : data_(data && lane < lanes ? data + lane * laneWords : nullptr) {}
    __aicore__ int64_t cycle() const
    { return data_ ? static_cast<int64_t>(asc_get_system_cycle()) : 0; }
    __aicore__ void record(uint32_t event, int64_t start, int64_t end, uint64_t tag)
    {
        if (!data_) return;
        const uint32_t index = count_++;
        if (index >= capacity) return;
        auto* p = data_ + 4 + index * 4;
        asc_store_dev(p, start);
        asc_store_dev(p + 1, end);
        asc_store_dev(p + 2, static_cast<int64_t>(event));
        asc_store_dev(p + 3, static_cast<int64_t>(tag));
    }
    __aicore__ void flush()
    {
        if (!data_) return;
        asc_store_dev(data_ + 1, static_cast<int64_t>(count_));
        asc_store_dev(data_, int64_t{1});
    }
};

__aicore__ inline uint64_t Tag(uint32_t phase, uint32_t id, uint32_t expert, uint32_t column)
{ return (uint64_t{phase + 1} << 56) | (uint64_t{id} << 32) | (uint64_t{expert} << 16) | column; }
}  // namespace liquid256::fragment_profile
