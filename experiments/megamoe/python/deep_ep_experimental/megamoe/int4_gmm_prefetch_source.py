"""Isolate next-K GM input issue order from the frozen GMM baseline."""


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unknown GMM prefetch anchor: ' + old[:80])
    return text.replace(old, new)


def prefetch_variant(name, text, enabled=True):
    if name not in ('liquid_gmm.hpp', 'liquid_gmm_pipeline.hpp') or type(enabled) is not bool:
        raise ValueError('GMM prefetch requires a known header and boolean selector')
    if not enabled:
        return text
    if name == 'liquid_gmm.hpp':
        signature = '__aicore__ inline void Produce(__gm__ uint8_t* packed, __gm__ uint8_t* params,\n'
        load = '''    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    copy_gm_to_ubuf_align_v2(input, packed + (2 * weightTile + producer) * packedBytes,
                             0, 1, packedBytes, 0, 0, false, 0, 0, 0);
    copy_gm_to_ubuf_align_v2(input + packedBytes, params + weightTile * metaBytes,
                             0, 1, metaBytes, 0, 0, false, 0, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
'''
        text = _replace(text, load, '')
        helper = '''// A bank becomes reusable only after its previous ExpandK128 retires.
// MTE2_V readiness is consumed by Produce; output/L1 events stay independent.
__aicore__ inline void PrefetchWeight(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                                    uint32_t weightTile, uint32_t sequence)
{
    const uint32_t producer = get_subblockid();
    const uint32_t bank = sequence % 2;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * inputBytes);
''' + load + '''}

'''
        text = _replace(text, signature, helper + signature)
    loop = '            for (uint32_t g = 0; g < groups; ++g, ++sequence) {\n'
    prologue = '''#ifdef __DAV_C310_VEC__
            if (groups) PrefetchWeight(packed, params, (e * columns + col) * groups, sequence);
#endif
'''
    text = _replace(text, loop, prologue + loop)
    call = '                Produce(packed, params, (e * columns + col) * groups + g, sequence);\n'
    text = _replace(text, call, '''                if (g + 1 < groups)
                    PrefetchWeight(packed, params, (e * columns + col) * groups + g + 1, sequence + 1);
''' + call)
    return text
