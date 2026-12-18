"""Tighten frozen R24 flag reset using the 256-row Cursor contract."""


def bounded_reset_variant(source, enabled):
    if type(enabled) is not bool:
        raise ValueError('Bounded fragment reset requires a boolean selector')
    if not enabled:
        return source
    cursor = '''struct Cursor {
    uint32_t expert = 0, row = 0, id = 0;
    __aicore__ inline bool Next(__gm__ int64_t* ends, uint32_t experts, Batch& batch)
    {
        batch.count = 0;
        while (expert < experts && batch.count < batchSize) {
            const uint32_t end = AscendC::ReadGmBypassDCache(ends + expert);
            if (row == end) { ++expert; continue; }
            const uint32_t rows = end - row < 256 ? end - row : 256;
            batch.items[batch.count++] = {expert, row, rows, id++};
            row += rows;
        }
        return batch.count != 0;
    }
};'''
    old = '    const uint32_t used = rows < capacity ? static_cast<uint32_t>(rows) : capacity;'
    read = '''    const uint64_t rows = experts == 0 ? 0 :
        static_cast<uint64_t>(AscendC::ReadGmBypassDCache(ends + experts - 1));'''
    for anchor in (cursor, read, old, '__aicore__ inline void ResetActiveFlags('):
        if source.count(anchor) != 1:
            raise ValueError('Bounded fragment reset requires the frozen R24 Cursor/reset contract')
    new = '''    // For m nonempty experts, F <= m + floor((rows - m) / 256).
    // This bound is nondecreasing in m; use m <= min(rows, experts).
    // Invalid negative or >32-bit totals retain the full-capacity reset.
    const uint64_t nonempty = rows < experts ? rows : experts;
    const uint64_t bound = rows > 0xffffffffULL ? capacity :
        nonempty + (rows - nonempty) / 256;
    const uint32_t used = bound < capacity ? static_cast<uint32_t>(bound) : capacity;'''
    return source.replace(old, new)
