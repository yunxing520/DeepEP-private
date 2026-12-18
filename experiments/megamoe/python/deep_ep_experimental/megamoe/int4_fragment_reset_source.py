"""Reset only current fragment flags while retaining the allocated flag layout."""


def active_reset_variant(source, enabled):
    if type(enabled) is not bool:
        raise ValueError('Active fragment reset requires a boolean selector')
    if not enabled:
        return source
    old = '''        const uint32_t lines = capacity * (32 + cores);
        for (uint32_t line = get_block_idx(); line < lines; line += cores)
            AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});'''
    anchor = '__aicore__ inline __gm__ uint32_t* TileFlag('
    if source.count(old) != 1 or source.count(anchor) != 1 or 'ResetActiveFlags(' in source:
        raise ValueError('Active fragment reset source anchor changed')
    helper = '''// Each fragment contains at least one row, so count <= current total rows.
// ActFlag keeps its capacity-based origin, including for sparse invocations.
__aicore__ inline void ResetActiveFlags(__gm__ uint32_t* flags, uint32_t capacity,
    __gm__ int64_t* ends, uint32_t experts)
{
    const uint64_t rows = experts == 0 ? 0 :
        static_cast<uint64_t>(AscendC::ReadGmBypassDCache(ends + experts - 1));
    const uint32_t used = rows < capacity ? static_cast<uint32_t>(rows) : capacity;
    if (used == capacity) {
        const uint32_t lines = capacity * (32 + cores);
        for (uint32_t line = get_block_idx(); line < lines; line += cores)
            AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
        return;
    }
    for (uint32_t line = get_block_idx(); line < used * 32; line += cores)
        AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
    for (uint32_t line = get_block_idx(); line < used * cores; line += cores)
        AscendC::WriteGmBypassDCache(flags + (capacity * 32 + line) * flagStride, uint32_t{0});
}

'''
    source = source.replace(old, '        ResetActiveFlags(flags, capacity, ends, experts);')
    return source.replace(anchor, helper+anchor)
