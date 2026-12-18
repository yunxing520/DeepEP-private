"""Select frozen plain28 or cached17/11 from this invocation's stable ends."""


def route_variant(plain, source, enabled):
    if type(enabled) is not bool:
        raise ValueError('Route adaptive requires a boolean selector')
    if not enabled:
        return source

    def unique(text, anchor):
        if text.count(anchor) != 1:
            raise ValueError('Route adaptive source anchor changed: '+anchor.splitlines()[0])

    def replace(old, new):
        nonlocal source
        unique(source,old)
        source=source.replace(old,new)

    def function(text, marker):
        unique(text,marker)
        start=text.index(marker);opening=text.index('{',start);end=opening+1;depth=1
        while depth:
            depth+=(text[end]=='{')-(text[end]=='}');end+=1
        return text[start:end]

    for anchor in ('constexpr uint32_t phase0Cores = 17;\n',
                   'constexpr uint32_t phase1Cores = 11;\n',
                   '            if (readyFragment != f.id) {\n',
                   '    Cursor cursor;\n'):
        unique(source,anchor)
    marker='template <uint32_t phase, uint32_t n, uint32_t k, bool streaming = false, bool halfProducer = false>\n'
    serial=function(plain,marker).replace('void MatmulBatch(', 'void SerialMatmulBatch(')
    anchor='#endif\n\n#ifdef __DAV_C310_VEC__\ntemplate <uint32_t H, uint32_t I>\nstruct Projector {'
    replace(anchor,serial+'\n'+anchor)
    replace('    template <uint32_t phase, uint32_t N, uint32_t W>\n',
            '    template <uint32_t phase, uint32_t N, uint32_t W, bool split = true>\n')
    replace('''        constexpr uint32_t phaseCores = phase == 0 ? phase0Cores : phase1Cores;
        const uint32_t worker = phase == 0 ? get_block_idx() : get_block_idx() - phase0Cores;''',
            '''        constexpr uint32_t phaseCores = split ? (phase == 0 ? phase0Cores : phase1Cores) : cores;
        const uint32_t worker = split && phase == 1 ? get_block_idx() - phase0Cores : get_block_idx();''')
    drain='#ifdef __DAV_C310_CUBE__\n    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);'
    unique(source,drain);unique(plain,drain)
    begin=source.index('    Cursor cursor;\n');end=source.index(drain,begin)
    split_schedule=source[begin:end]
    unique(plain,'    Cursor first, second;\n')
    begin_plain=plain.index('    Cursor first, second;\n')
    serial_schedule=plain[begin_plain:plain.index(drain,begin_plain)]
    serial_schedule=serial_schedule.replace('MatmulBatch<','SerialMatmulBatch<')
    serial_schedule=serial_schedule.replace('projection.template Run<0, 2 * I, I>',
                                            'projection.template Run<0, 2 * I, I, false>')
    serial_schedule=serial_schedule.replace('projection.template Run<1, H, H>',
                                            'projection.template Run<1, H, H, false>')
    replace(split_schedule,'    if (UseSplit(ends, experts)) {\n'+split_schedule+
            '    } else {\n'+serial_schedule+'    }\n')
    predicate='''// Ends are stable for the invocation and already satisfy the integer buffer contract.
// Read fresh per worker: no host synchronization, load label or cross-call route cache.
__aicore__ inline bool UseSplit(__gm__ int64_t* ends, uint32_t experts)
{
    uint64_t previous = 0, maximum = 0;
    for (uint32_t expert = 0; expert < experts; ++expert) {
        const int64_t end = AscendC::ReadGmBypassDCache(ends + expert);
        if (end < 0 || static_cast<uint64_t>(end) < previous) return false;
        const uint64_t current = static_cast<uint64_t>(end);
        const uint64_t rows = current - previous;
        if (rows > maximum) maximum = rows;
        previous = current;
    }
    return previous > 0 && 5 * maximum >= 2 * previous;
}

'''
    replace('template <uint32_t H, uint32_t I>\n__global__ __aicore__ void LiquidFragment(',
            predicate+'template <uint32_t H, uint32_t I>\n__global__ __aicore__ void LiquidFragment(')
    return source


def route_shortcut_variant(source, enabled):
    """Check the first slot before the full scan; stable monotonic ends only."""
    if type(enabled) is not bool:
        raise ValueError('Route shortcut requires a boolean selector')
    if not enabled:
        return source
    anchor='''__aicore__ inline bool UseSplit(__gm__ int64_t* ends, uint32_t experts)
{
    uint64_t previous = 0, maximum = 0;'''
    if source.count(anchor) != 1:
        raise ValueError('Route shortcut requires one frozen adaptive predicate')
    shortcut='''__aicore__ inline bool UseSplit(__gm__ int64_t* ends, uint32_t experts)
{
    if (experts > 0) {
        const int64_t total = AscendC::ReadGmBypassDCache(ends + experts - 1);
        const int64_t first = AscendC::ReadGmBypassDCache(ends);
        if (total > 0 && first >= 0 && first <= total &&
            5 * static_cast<uint64_t>(first) >= 2 * static_cast<uint64_t>(total)) return true;
    }
    uint64_t previous = 0, maximum = 0;'''
    return source.replace(anchor,shortcut)


def route_trace_source(source):
    """Clone the actual MIX only for a separate instrumented diagnostic library."""
    marker='template <uint32_t H, uint32_t I>\n__global__ __aicore__ void LiquidFragment('
    if source.count(marker)!=1 or source.count('    if (UseSplit(ends, experts)) {')!=1:
        raise ValueError('Route trace requires one adaptive MIX source')
    start=source.index(marker);opening=source.index('{',start);end=opening+1;depth=1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    kernel=source[start:end].replace('void LiquidFragment(', 'void LiquidFragmentRouteTrace(',1)
    kernel=kernel.replace('uint32_t capacity, uint32_t experts)\n',
                          'uint32_t capacity, uint32_t experts, __gm__ uint32_t* trace)\n',1)
    kernel=kernel.replace('    if (UseSplit(ends, experts)) {','''    const bool routeSplit = UseSplit(ends, experts);
#ifdef __DAV_C310_CUBE__
    const uint32_t worker = get_block_idx();
#else
    const uint32_t worker = 28 + get_block_idx() * 2 + get_subblockid();
#endif
    AscendC::WriteGmBypassDCache(trace + worker, uint32_t(routeSplit ? 1 : 2));
    if (routeSplit) {''',1)
    wrapper=source[source.index('extern "C" void liquid_fragment('):]
    wrapper=wrapper.replace('void liquid_fragment(', 'void liquid_fragment_route_trace(',1)
    wrapper=wrapper.replace('int capacity, int experts, int h)',
                            'int capacity, int experts, int h, uint32_t* trace)',1)
    wrapper=wrapper.replace('::LiquidFragment<', '::LiquidFragmentRouteTrace<')
    wrapper=wrapper.replace('destinations, flags, capacity, experts);',
                            'destinations, flags, capacity, experts, trace);')
    return '#pragma once\nnamespace liquid256::fragment {\n'+kernel+'\n}\n'+wrapper
