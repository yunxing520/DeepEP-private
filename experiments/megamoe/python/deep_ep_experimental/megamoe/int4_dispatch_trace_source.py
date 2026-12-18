"""Isolated streaming diagnostic, preserving production synchronization."""
import importlib.util
from pathlib import Path


def instrument(headers):
    spec = importlib.util.spec_from_file_location('fragment_instrument',Path(__file__).with_name('int4_fragment_source.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compute = module.instrument(headers['liquid_fragment.hpp'])
    compute = compute.replace('fragment_trace','dispatch_compute_trace')
    def replace(text,old,new,count=1):
        if text.count(old) != count:
            raise ValueError(f'Dispatch trace anchor mismatch: {old[:90]!r}')
        return text.replace(old,new)
    compute = replace(compute,'uint32_t tile, uint32_t sequence)',
        'uint32_t tile, uint32_t sequence, uint32_t phase, Timer& timer, uint64_t tag)')
    compute = replace(compute,'    ExpandK256(input, output);',
        '    const auto expandStart = timer.cycle();\n    ExpandK256(input, output);')
    compute = replace(compute,'    asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);',
        '    timer.record(10 + phase, expandStart, timer.cycle(), tag);\n'
        '    asc_sync_intra_wait(PIPE_MTE3, gmm::emptyFlag + slot);')
    compute = replace(compute,'Produce(packed, params, (f.expert * columns + col) * groups + g, sequence);',
        'Produce(packed, params, (f.expert * columns + col) * groups + g, sequence, phase, timer, tag);')
    dispatch = headers['liquid_dispatch_fragment.hpp']
    # This diagnostic is explicitly rejected for the half-producer selector.
    # Remove its unused helpers so generic trace signature anchors stay unique.
    start = dispatch.index('// This cursor is independent of the activation/return cursors.')
    stop = dispatch.index('template <uint32_t H, uint32_t L>\nstruct Sender', start)
    dispatch = dispatch[:start] + dispatch[stop:]
    start = dispatch.index('    HalfWeightProducer weights;')
    stop = dispatch.index('    TBuf<TPosition::VECCALC> gather;', start)
    dispatch = dispatch[:start] + dispatch[stop:]
    dispatch = replace(dispatch, '        if constexpr (halfProducer) weights.Init(projection.pipe);\n', '')
    start = dispatch.index('    __aicore__ inline bool WeightStep(')
    stop = dispatch.index('    __aicore__ inline bool InputReady(', start)
    dispatch = dispatch[:start] + dispatch[stop:]
    dispatch = replace(dispatch, '            if constexpr (halfProducer)\n'
        '                if (producing) producing = work.WeightStep(ends, experts, w1, p1, w2, p2, flags, capacity);\n', '')
    dispatch = replace(dispatch, '        if constexpr (halfProducer) work.weights.Drain(work.projection.pipe);\n', '')
    dispatch = dispatch.replace('dispatch_fragment','dispatch_fragment_trace')
    dispatch = replace(dispatch,'using namespace fragment;',
        'using namespace dispatch_compute_trace;\nusing fragment_profile::Timer;')
    for name in ('reset','metadata','mix'):
        dispatch = replace(dispatch,'liquid_dispatch_'+name+'(', 'liquid_dispatch_'+name+'_trace(')
    dispatch = replace(dispatch,'uint32_t experts, int rank, int slots)',
        'uint32_t experts, int rank, int slots, __gm__ int64_t* trace)')
    dispatch = replace(dispatch,'int rank, int slots, int h)',
        'int rank, int slots, int h, int64_t* trace)')
    dispatch = replace(dispatch,'index, flags, capacity, experts, rank, slots);',
        'index, flags, capacity, experts, rank, slots, trace);',2)
    dispatch = replace(dispatch,'    InitSocState(); asc_init();', '''    InitSocState(); asc_init();
#ifdef __DAV_C310_CUBE__
    const uint32_t lane = get_block_idx() * 3;
#else
    const uint32_t lane = get_block_idx() * 3 + get_subblockid() + 1;
#endif
    Timer timer(trace, lane);
    const auto kernelStart = timer.cycle();''')
    dispatch = replace(dispatch,'__gm__ float* scales, Wire w)',
        '__gm__ float* scales, Wire w, Timer& timer)')
    dispatch = replace(dispatch,'        if (Done()) return;',
        '        if (Done()) return;\n        const auto dispatchStart = timer.cycle();')
    dispatch = replace(dispatch,'        sent += n;',
        '        sent += n;\n        timer.record(12, dispatchStart, timer.cycle(), 0);')
    dispatch = replace(dispatch,'sender.Step(symmetric, packed, packedScale, wire);',
        'sender.Step(symmetric, packed, packedScale, wire, timer);')
    dispatch = replace(dispatch,'__gm__ uint32_t* flags, uint32_t capacity, uint32_t experts)',
        '__gm__ uint32_t* flags, uint32_t capacity, uint32_t experts, Timer& timer)')
    dispatch = replace(dispatch,'        GlobalTensor<int8_t> srcQ, dstQ;',
        '        const auto gatherStart = timer.cycle();\n        GlobalTensor<int8_t> srcQ, dstQ;')
    dispatch = replace(dispatch,'        input.Advance(f);',
        '        timer.record(13, gatherStart, timer.cycle(), fragment_profile::Tag(0, f.id, f.expert, worker));\n'
        '        input.Advance(f);')
    dispatch = replace(dispatch,'x, xs, wire, flags, capacity, experts);',
        'x, xs, wire, flags, capacity, experts, timer);')
    dispatch = replace(dispatch,'__gm__ uint32_t* flags, uint32_t capacity)',
        '__gm__ uint32_t* flags, uint32_t capacity, Timer& timer)')
    dispatch = replace(dispatch,'codes, scale, index, flags, capacity);',
        'codes, scale, index, flags, capacity, timer);')
    dispatch = replace(dispatch,'flags, capacity);','flags, capacity, timer);',2)
    dispatch = replace(dispatch,'flags, capacity, base1, sequence);',
        'flags, capacity, base1, sequence, timer);')
    dispatch = replace(dispatch,'flags, capacity, base2, sequence);',
        'flags, capacity, base2, sequence, timer);',2)
    dispatch = replace(dispatch,'        return;\n    }\n    for (uint32_t bank',
        '        timer.record(0, kernelStart, timer.cycle(), 0);\n        timer.flush();\n'
        '        return;\n    }\n    for (uint32_t bank')
    dispatch = replace(dispatch,'#endif\n#endif\n}\n}  // namespace liquid256::dispatch_fragment_trace',
        '#endif\n    timer.record(0, kernelStart, timer.cycle(), 0);\n    timer.flush();\n'
        '#endif\n}\n}  // namespace liquid256::dispatch_fragment_trace')
    return {'liquid_dispatch_compute_trace.hpp':compute,'liquid_dispatch_trace.hpp':dispatch}
