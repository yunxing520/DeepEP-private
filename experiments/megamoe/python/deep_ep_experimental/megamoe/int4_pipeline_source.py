"""Build checked instrumented variants while keeping OFF headers unchanged."""

import re


def _definition(text, name, host=False):
    prefix = r'extern "C" void ' if host else r'(?:extern "C" )?__global__ __aicore__ void '
    found = list(re.finditer(prefix + re.escape(name) + r'\s*\(', text))
    if len(found) != 1:
        raise ValueError(f'Unknown signature for {name}: {len(found)}')
    start = found[0].start()
    brace = text.index('{', found[0].end())
    depth, end = 1, brace + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return start, brace, end


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unknown anchor: ' + old[:80])
    return text.replace(old,new)


def _entry(text, kernel, host, all_owners=False):
    # Add the pointer to the kernel and to its host stub, then thread it
    # through every launch. No added launch, pipe wait, or barrier.
    for name, is_host in ((kernel,False),(host,True)):
        start,brace,end = _definition(text,name,is_host)
        body = text[start:end]
        head = body[:brace-start]
        pos = head.rfind(')')
        pointer = ', int64_t* trace' if is_host else ', __gm__ int64_t* trace'
        body = head[:pos] + pointer + head[pos:] + body[brace-start:]
        if is_host:
            pattern = r'(\b'+kernel+r'(?:<[^;]*?>)?<<<[^;]*?>>>\s*\()(.+?)(\);)'
            body = re.sub(pattern,lambda m: m[1]+m[2]+', trace'+m[3],body,flags=re.S)
        else:
            anchor = '#ifdef __DAV_C310_VEC__\n'
            inserted = ('    liquid256::pipeline::PipelineScope scope(trace, get_block_idx(), '
                        + ('true' if all_owners else 'false') + ');\n')
            body = _replace(body,anchor,anchor+inserted)
        text = text[:start]+body+text[end:]
    text = re.sub(r'\b'+kernel+r'\b',kernel+'_pipeline',text)
    return re.sub(r'\b'+host+r'\b',host+'_pipeline',text)


def stage_variant(text, stages):
    if type(stages) is not int or stages not in (3, 4):
        raise ValueError('GMM stages must be 3 or 4')
    if stages == 3:
        return text
    return _replace(text, 'constexpr uint32_t stages = 3;', 'constexpr uint32_t stages = 4;')


def decode_variant(text, unroll):
    if type(unroll) is not int or unroll not in (0, 4, 8):
        raise ValueError('Decode unroll must be 0, 4 or 8')
    if not unroll:
        return text
    anchor = '    for (uint16_t i = 0; i < tile / 8; ++i) {'
    if text.count(anchor) != 1:
        raise ValueError('Unknown decode loop anchor')
    start = text.index(anchor)
    end = text.index('    }', start + len(anchor))
    body = text[start + len(anchor):end]
    # VF lowering can ignore pragma unroll. Expand independent iterations
    # explicitly while preserving metadata and byte arithmetic for every row.
    chunks = []
    for j in range(unroll):
        item = body
        for dtype, stride in (('uint16_t', 8), ('uint8_t', 128), ('uint8_t', 256)):
            item = _replace(item, f'CreateAddrReg<{dtype}>(i, {stride})',
                            f'CreateAddrReg<{dtype}>(i, {stride} * {unroll})')
        item = _replace(item, 'meta, params, metadata', f'meta, params + {j} * 8, metadata')
        for plane in range(4):
            item = _replace(item, f'ExpandPlane<{plane}>(input, output,',
                            f'ExpandPlane<{plane}>(input + {j} * 128, output + {j} * 256,')
        chunks.append('        {\n' + item + '        }\n')
    return text[:start] + f'    for (uint16_t i = 0; i < tile / (8 * {unroll}); ++i) {{\n' + ''.join(chunks) + text[end:]


def instrument(name, text, *, detail=False):
    text = '#include "liquid_pipeline_timer.hpp"\n' + text
    if name == 'liquid.hpp':
        return _entry(text,'LiquidProjection','liquid_static_epilogue')
    if name != 'exchange.hpp':
        raise ValueError('Unknown header signature')
    for kernel,host in (('LiquidRoute','liquid_route'),('LiquidSmoothDispatch','liquid_smooth_dispatch'),
                        ('LiquidPackDispatch','liquid_pack_dispatch'),
                        ('LiquidSend','liquid_send'),('LiquidMap','liquid_map'),
                        ('LiquidMove','liquid_move'),('LiquidCombine','liquid_combine')):
        text = _entry(text,kernel,host,kernel=='LiquidSend')
    start,brace,end = _definition(text,'LiquidSend_pipeline')
    body = text[start:end]
    body = _replace(body,'if (!returning) PeerHandshake(base, w.rank, peer, signal);',
        'if (!returning) {\n'
        '        auto t = scope.timer.cycle();\n'
        '        PeerHandshake(base, w.rank, peer, signal);\n'
        '        scope.timer.record(7, t, scope.timer.cycle(), peer);\n'
        '    }')
    body = _replace(body,'    if (!returning) {\n#ifdef DEEPEP_LIQUID_STATIC',
        '    auto payloadStart = scope.timer.cycle();\n'
        '    if (!returning) {\n#ifdef DEEPEP_LIQUID_STATIC')
    body = _replace(body,'    if (!returning || count) MegaMoeUrma::Quiet(peer);',
        '    auto submitted = scope.timer.cycle();\n'
        '    scope.timer.record(5, payloadStart, submitted, (static_cast<uint64_t>(count) << 8) | peer);\n'
        '    if (!returning || count) MegaMoeUrma::Quiet(peer);\n'
        '    auto quiet = scope.timer.cycle();\n'
        '    scope.timer.record(6, submitted, quiet, (static_cast<uint64_t>(count) << 8) | peer);')
    body = _replace(body,'    PeerHandshake(base, w.rank, peer, signal);\n#endif',
        '    PeerHandshake(base, w.rank, peer, signal);\n'
        '    scope.timer.record(8, quiet, scope.timer.cycle(), peer);\n#endif')
    if detail:
        body = _replace(body, 'PeerHandshake(base, w.rank, peer, signal);\n        scope.timer.record(7',
                        'PeerHandshakePipeline(base, w.rank, peer, signal, scope.timer, peer);\n        scope.timer.record(7')
        body = _replace(body, 'PeerHandshake(base, w.rank, peer, signal);\n    scope.timer.record(8',
                        'PeerHandshakePipeline(base, w.rank, peer, signal, scope.timer, (1U << 8) | peer);\n    scope.timer.record(8')
    text = text[:start]+body+text[end:]
    if detail:
        text = _replace(text, 'inline void PeerHandshake(', 'inline void PeerHandshakePipeline(')
        text = _replace(text, 'AscendC::LocalTensor<uint64_t> signal)\n{',
                        'AscendC::LocalTensor<uint64_t> signal,\n'
                        '                                     pipeline::PipelineTimer<true>& timer, uint32_t tag)\n{')
        text = _replace(text, '    MegaMoeUrma::PublishDone(base, rank * stride, peer, sequence, signal, 0);',
                        '    auto start = timer.cycle();\n'
                        '    MegaMoeUrma::PublishDone(base, rank * stride, peer, sequence, signal, 0);\n'
                        '    auto published = timer.cycle();\n'
                        '    timer.record(9, start, published, tag);')
        text = _replace(text, '    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);',
                        '    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);\n'
                        '    timer.record(10, published, timer.cycle(), tag);')
    return text


def scalar_timer_variant(text,scalar_only=False):
    """Explicit envelope-only diagnostics; full trace keeps overflow detection."""
    if type(scalar_only) is not bool:
        raise ValueError('Expected boolean scalar-only trace mode')
    if not scalar_only:
        return text
    anchor='        if (!active()) return;\n        const uint32_t index = count_++;'
    return _replace(text,anchor,
        '        if (!active()) return;\n        if (event != 0) return;\n        const uint32_t index = count_++;')
