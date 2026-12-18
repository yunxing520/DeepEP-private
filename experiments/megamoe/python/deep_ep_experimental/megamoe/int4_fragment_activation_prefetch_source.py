"""Issue the next fragment activation copy while retaining Consume ownership."""


def fragment_activation_prefetch_variant(source, enabled):
    if type(enabled) is not bool:
        raise ValueError('Fragment activation prefetch requires a boolean selector')
    if not enabled:
        return source

    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError('Fragment activation prefetch source anchor changed: '+old.splitlines()[0])
        source = source.replace(old, new)

    for name in ('MatmulBatch', 'SerialMatmulBatch'):
        if source.count('__aicore__ inline void '+name+'(') != 1:
            raise ValueError('Fragment activation prefetch requires both adaptive scheduling branches')
    if 'PrefetchActivation(' in source:
        raise ValueError('Fragment activation prefetch is already generated')
    slot_contract = '    const uint32_t slot = sequence % gmm::stages, mBlocks = (m + 15) / 16;'
    if source.count(slot_contract) != 1:
        raise ValueError('Fragment activation prefetch requires the three-slot Consume contract')
    signature = '__aicore__ inline void Consume(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence, bool first)\n'
    load = '''    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, m, 256, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
'''
    replace(load, '')
    helper = '''// Wait for the original L0-read completion before reusing this A slot.
// Consume retains MTE2 readiness, weight readiness, MMAD and both releases.
__aicore__ inline void PrefetchActivation(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence)
{
    const uint32_t slot = sequence % gmm::stages, mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((gmm::stages + slot) * gmm::tileBytes);
''' + load + '}\n\n'
    replace(signature, helper+signature)
    anchor = '''        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif
        for (uint32_t g = 0; g < groups; ++g, ++sequence) {'''
    replace(anchor, '''        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        if constexpr (!halfProducer) {
            if (groups) PrefetchActivation(x + f.row * k, k, f.rows, sequence);
        }
#endif
        for (uint32_t g = 0; g < groups; ++g, ++sequence) {''', 2)
    call = '''            else
                Consume(x + f.row * k + g * 256, k, f.rows, sequence, g == 0);'''
    replace(call, '''            else {
                if (g + 1 < groups)
                    PrefetchActivation(x + f.row * k + (g + 1) * 256, k, f.rows, sequence + 1);
                Consume(x + f.row * k + g * 256, k, f.rows, sequence, g == 0);
            }''', 2)
    return source
