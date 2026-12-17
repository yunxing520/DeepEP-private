"""Move the next activation MTE2 issue before the existing Cube consumption."""


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unknown activation prefetch anchor: ' + old[:80])
    return text.replace(old,new)


def activation_prefetch_variant(name, text, enabled=True):
    if name not in ('liquid_gmm.hpp','liquid_gmm_pipeline.hpp') or type(enabled) is not bool:
        raise ValueError('Activation prefetch requires a known GMM header and boolean selector')
    if not enabled: return text
    if name == 'liquid_gmm.hpp':
        signature = '__aicore__ inline void Consume(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence, bool first)\n'
        load = '''    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, m, tile, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
'''
        text = _replace(text,load,'')
        helper = '''// MTE1_MTE2 excludes overwriting any A tile still read by L0 loads.
// The original Consume waits on readiness and releases the same L1 slot.
__aicore__ inline void PrefetchActivation(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence)
{
    const uint32_t slot = sequence % stages;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + slot) * tileBytes);
''' + load + '}\n\n'
        text = _replace(text,signature,helper+signature)
    loop = '            for (uint32_t g = 0; g < groups; ++g, ++sequence) {\n'
    text = _replace(text,loop,'''#ifdef __DAV_C310_CUBE__
            if (groups) PrefetchActivation(x + row * k, k, m, sequence);
#endif
''' + loop)
    call = '                Consume(x + row * k + g * tile, k, m, sequence, g == 0);\n'
    return _replace(text,call,'''                if (g + 1 < groups)
                    PrefetchActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);
''' + call)
