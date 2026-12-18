"""Clone the frozen full-shape adaptive fragment for scalar observations."""


def timing_variant(source):
    def replace(text,old,new,count=1):
        if text.count(old)!=count:
            raise ValueError('GPT scalar timing source anchor changed: '+old.splitlines()[0])
        return text.replace(old,new)

    def function(text,marker):
        if text.count(marker)!=1:raise ValueError('GPT scalar timing requires one '+marker)
        begin=text.index(marker);opening=text.index('{',begin);end=opening+1;depth=1
        while depth:
            depth+=(text[end]=='{')-(text[end]=='}');end+=1
        return text[begin:end]

    for anchor in ('namespace liquid256::fragment {','constexpr uint32_t phase0Cores = 17;',
                   'constexpr uint32_t phase1Cores = 11;','AscendC::SyncAll<false>();',
                   '__gm__ uint32_t* flags)\n'):
        if source.count(anchor)!=1:raise ValueError('GPT scalar timing requires frozen fixed-shape adaptive17/11')
    source=replace(source,'#pragma once','#pragma once\n#include "liquid_fragment_timer.hpp"')
    for name in ('MatmulBatch','SerialMatmulBatch'):
        marker='__aicore__ inline void '+name+'('
        old=function(source,marker);new=old
        new=replace(new,'uint32_t& base, uint32_t& sequence)','uint32_t& base, uint32_t& sequence, Timer& timer)')
        new=replace(new,'    __gm__ uint32_t* pending = nullptr;',
            '    __gm__ uint32_t* pending = nullptr;\n    int64_t pendingStart = 0;\n    uint64_t pendingTag = 0;')
        new=replace(new,'PublishFix(pending);','PublishFix(pending, timer, pendingStart, pendingTag);',2)
        new=replace(new,'        const uint32_t col = task % columns;',
            '        const uint32_t col = task % columns;\n        const auto tag = Tag(phase, f.id, f.expert, col);\n        const auto taskStart = timer.cycle();')
        wait=function(new,'        if constexpr (phase == 1) {')
        observed=wait.replace('{','{\n            const auto waitStart = timer.cycle();',1)
        observed=observed[:-1]+'    timer.record(8, waitStart, timer.cycle(), tag);\n        }'
        new=replace(new,wait,observed)
        new=replace(new,'        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);',
            '        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);\n        const auto computeStart = timer.cycle();')
        new=replace(new,'        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);',
            '        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);\n        timer.record(1 + phase, computeStart, timer.cycle(), tag);\n        pendingStart = timer.cycle();\n        pendingTag = tag;')
        new=replace(new,'        pending = TileFlag(flags, f.id, phase, col);\n#endif',
            '        pending = TileFlag(flags, f.id, phase, col);\n#else\n        timer.record(3 + phase, taskStart, timer.cycle(), tag);\n#endif')
        source=replace(source,old,new)
    source=replace(source,'PublishFix(__gm__ uint32_t* pending)',
        'PublishFix(__gm__ uint32_t* pending, Timer& timer, int64_t start, uint64_t tag)')
    source=replace(source,'    AscendC::WriteGmBypassDCache(pending, uint32_t{1});',
        '    AscendC::WriteGmBypassDCache(pending, uint32_t{1});\n    timer.record(9, start, timer.cycle(), tag);')
    source=replace(source,'__gm__ int32_t* destinations, __gm__ uint32_t* flags, uint32_t capacity)',
        '__gm__ int32_t* destinations, __gm__ uint32_t* flags, uint32_t capacity, Timer& timer)')
    source=replace(source,'            for (uint32_t col = 0; col < N / 256; ++col) Wait(TileFlag(flags, f.id, phase, col));',
        '            const auto tag = Tag(phase, f.id, f.expert, worker);\n            const auto waitStart = timer.cycle();\n            for (uint32_t col = 0; col < N / 256; ++col) Wait(TileFlag(flags, f.id, phase, col));\n            const auto projectStart = timer.cycle();\n            timer.record(7, waitStart, projectStart, tag);')
    source=replace(source,'            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(3);',
        '            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(3);\n            timer.record(5 + phase, projectStart, timer.cycle(), tag);')
    source=replace(source,', base, sequence);',', base, sequence, timer);',2)
    source=replace(source,', base1, sequence);',', base1, sequence, timer);')
    source=replace(source,', base2, sequence);',', base2, sequence, timer);',2)
    source=replace(source,', flags, capacity);',', flags, capacity, timer);',5)
    marker='__global__ __aicore__ void LiquidFragment('
    old=function(source,marker);new=old
    new=replace(new,'__gm__ uint32_t* flags)\n','__gm__ uint32_t* flags, __gm__ int64_t* trace)\n')
    new=replace(new,'    asc_init();', '''    asc_init();
#ifdef __DAV_C310_CUBE__
    const uint32_t lane = get_block_idx() * 3;
#else
    const uint32_t lane = get_block_idx() * 3 + get_subblockid() + 1;
#endif
    Timer timer(trace, lane);
    const auto kernelStart = timer.cycle();''')
    new=replace(new,'#endif\n#endif\n}',
        '#endif\n    timer.record(0, kernelStart, timer.cycle(), 0);\n    timer.flush();\n#endif\n}')
    source=replace(source,old,new)
    source=replace(source,'int capacity, int experts, int h)',
        'int capacity, int experts, int h, int64_t* trace)')
    source=replace(source,'outputScale, destinations, flags);','outputScale, destinations, flags, trace);')
    source=replace(source,'extern "C" void liquid_fragment(','extern "C" void liquid_fragment_timing(')
    source=replace(source,'namespace liquid256::fragment {',
        'namespace liquid256::fragment_timing {\nusing fragment_profile::Timer;\nusing fragment_profile::Tag;')
    source=source.replace('liquid256::fragment::LiquidFragment','liquid256::fragment_timing::LiquidFragment')
    return source.replace('}  // namespace liquid256::fragment','}  // namespace liquid256::fragment_timing')
