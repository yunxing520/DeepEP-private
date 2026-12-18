#include <cstdint>
#include <cassert>
#define __aicore__
#define __gm__
#define LIQUID_TIMER_CPU
static int stores = 0;
static int clocks = 0;
inline int64_t asc_get_system_cycle() { return ++clocks; }
inline void asc_store_dev(int64_t* p, int64_t v) { ++stores; *p = v; }
#include "liquid_pipeline_timer.hpp"

int main() {
    using namespace liquid256::pipeline;
    int64_t data[laneWords + 1];
    for (auto& v : data) v = -1;
    PipelineTimer<false> off(data,0);
    off.record(0,off.cycle(),off.cycle(),0);
    off.flush();
    assert(stores == 0 && clocks == 0);
    PipelineTimer<true> inactive(data,0,false);
    inactive.record(0,inactive.cycle(),inactive.cycle(),0);
    inactive.flush();
    assert(stores == 0 && clocks == 0);
    PipelineTimer<true> on(data,0);
    for (unsigned i=0;i<capacity+1;++i) on.record(0,i,i+1,1);
    on.flush();
    assert(data[0] == 1 && data[1] == capacity+1);
    assert(data[laneWords] == -1);
    assert(stores == capacity*4+2);
}
