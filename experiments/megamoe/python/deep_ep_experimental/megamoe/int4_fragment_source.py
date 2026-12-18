"""Generate an isolated diagnostic entry without changing the normal kernel."""


def instrument(source):
    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f'Fragment trace anchor mismatch: {old[:80]!r}')
        source = source.replace(old, new)

    replace('#pragma once', '#pragma once\n#include "liquid_fragment_timer.hpp"')
    replace('namespace liquid256::fragment {',
            'namespace liquid256::fragment_trace {\nusing fragment_profile::Timer;\nusing fragment_profile::Tag;')
    replace('}  // namespace liquid256::fragment', '}  // namespace liquid256::fragment_trace')
    replace('extern "C" void liquid_fragment(', 'extern "C" void liquid_fragment_trace(')
    replace('liquid256::fragment::LiquidFragment', 'liquid256::fragment_trace::LiquidFragment', 2)
    replace('uint32_t& base, uint32_t& sequence)', 'uint32_t& base, uint32_t& sequence, Timer& timer)')
    replace('__gm__ int32_t* destinations, __gm__ uint32_t* flags, uint32_t capacity)',
            '__gm__ int32_t* destinations, __gm__ uint32_t* flags, uint32_t capacity, Timer& timer)')
    replace('__gm__ uint32_t* flags, uint32_t capacity, uint32_t experts)',
            '__gm__ uint32_t* flags, uint32_t capacity, uint32_t experts, __gm__ int64_t* trace)')
    replace('int capacity, int experts, int h)', 'int capacity, int experts, int h, int64_t* trace)')
    replace('flags, capacity, experts);', 'flags, capacity, experts, trace);', 2)
    replace('flags, capacity, base1, sequence);', 'flags, capacity, base1, sequence, timer);')
    replace('flags, capacity, base2, sequence);', 'flags, capacity, base2, sequence, timer);', 2)
    replace('nullptr, flags, capacity);', 'nullptr, flags, capacity, timer);')
    replace('destinations, flags, capacity);', 'destinations, flags, capacity, timer);', 2)
    replace('    asc_init();', '''    asc_init();
#ifdef __DAV_C310_CUBE__
    const uint32_t lane = get_block_idx() * 3;
#else
    const uint32_t lane = get_block_idx() * 3 + get_subblockid() + 1;
#endif
    Timer timer(trace, lane);
    const auto kernelStart = timer.cycle();''')
    replace('PublishFix(__gm__ uint32_t* pending)',
            'PublishFix(__gm__ uint32_t* pending, Timer& timer, int64_t start, uint64_t tag)')
    replace('AscendC::WriteGmBypassDCache(pending, uint32_t{1});',
            'AscendC::WriteGmBypassDCache(pending, uint32_t{1});\n    timer.record(9, start, timer.cycle(), tag);')
    replace('__gm__ uint32_t* pending = nullptr;',
            '__gm__ uint32_t* pending = nullptr;\n    int64_t pendingStart = 0;\n    uint64_t pendingTag = 0;')
    replace('PublishFix(pending);', 'PublishFix(pending, timer, pendingStart, pendingTag);', 2)
    replace('        const uint32_t col = task % columns;', '''        const uint32_t col = task % columns;
        const auto tag = Tag(phase, f.id, f.expert, col);
        const auto taskStart = timer.cycle();''')
    replace('''        if constexpr (phase == 1) {
            for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker)
                Wait(ActFlag(flags, capacity, f.id, worker));
        }''', '''        if constexpr (phase == 1) {
            const auto waitStart = timer.cycle();
            for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker)
                Wait(ActFlag(flags, capacity, f.id, worker));
            timer.record(8, waitStart, timer.cycle(), tag);
        }''')
    replace('''        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif''', '''        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        const auto computeStart = timer.cycle();
#endif''')
    replace('''        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        asc_copy_l0c2gm''', '''        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        timer.record(1 + phase, computeStart, timer.cycle(), tag);
        pendingStart = timer.cycle();
        pendingTag = tag;
        asc_copy_l0c2gm''')
    replace('''        pending = TileFlag(flags, f.id, phase, col);
#endif''', '''        pending = TileFlag(flags, f.id, phase, col);
#else
        timer.record(3 + phase, taskStart, timer.cycle(), tag);
#endif''')
    replace('''            for (uint32_t col = 0; col < N / 256; ++col) Wait(TileFlag(flags, f.id, phase, col));''',
            '''            const auto tag = Tag(phase, f.id, f.expert, worker);
            const auto waitStart = timer.cycle();
            for (uint32_t col = 0; col < N / 256; ++col) Wait(TileFlag(flags, f.id, phase, col));
            const auto projectStart = timer.cycle();
            timer.record(7, waitStart, projectStart, tag);''')
    replace('''            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(3);
            if constexpr''', '''            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(3);
            timer.record(5 + phase, projectStart, timer.cycle(), tag);
            if constexpr''')
    replace('''#endif
#endif
}
}  // namespace liquid256::fragment_trace''', '''#endif
    timer.record(0, kernelStart, timer.cycle(), 0);
    timer.flush();
#endif
}
}  // namespace liquid256::fragment_trace''')
    return source
