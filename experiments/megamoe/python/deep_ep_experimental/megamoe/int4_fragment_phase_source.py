"""Partition the frozen batch4 fragment kernel into independently advancing phases."""


def phase_variant(source, enabled):
    if type(enabled) is not bool:
        raise ValueError('Phase split requires a boolean selector')
    if not enabled:
        return source

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Phase split source anchor changed: '+old.splitlines()[0])
        source = source.replace(old, new)

    replace('\nconstexpr uint32_t cores = 28;\n', '''
constexpr uint32_t cores = 28;
constexpr uint32_t phase0Cores = 19;
constexpr uint32_t phase1Cores = 9;
static_assert(phase0Cores + phase1Cores == cores);
''')
    replace('    const uint32_t first = (get_block_idx() + cores - base % cores) % cores;\n', '''    constexpr uint32_t phaseCores = phase == 0 ? phase0Cores : phase1Cores;
    const uint32_t block = phase == 0 ? get_block_idx() : get_block_idx() - phase0Cores;
    const uint32_t first = (block + phaseCores - base % phaseCores) % phaseCores;
''')
    replace('    for (uint32_t task = first; task < batch.count * columns; task += cores) {\n',
            '    for (uint32_t task = first; task < batch.count * columns; task += phaseCores) {\n')
    replace('''        if constexpr (phase == 1) {
            for (uint32_t worker = 0; worker < cores && worker < f.rows; ++worker)
                Wait(ActFlag(flags, capacity, f.id, worker));
        }''', '''        if constexpr (phase == 1) {
            for (uint32_t worker = 0; worker < phase0Cores && worker < f.rows; ++worker)
                Wait(ActFlag(flags, capacity, f.id, worker));
        }''')
    replace('        const uint32_t worker = get_block_idx();\n', '''        constexpr uint32_t phaseCores = phase == 0 ? phase0Cores : phase1Cores;
        const uint32_t worker = phase == 0 ? get_block_idx() : get_block_idx() - phase0Cores;
''')
    replace('''            for (uint32_t row = first; row < end; row += cores) {
                if (row + cores < end)
                    row_quant::LoadProjection(inputs, gDot, gChannels, row + cores, f.expert, N);''',
            '''            for (uint32_t row = first; row < end; row += phaseCores) {
                if (row + phaseCores < end)
                    row_quant::LoadProjection(inputs, gDot, gChannels, row + phaseCores, f.expert, N);''')
    old = '''    Cursor first, second;
    Batch b1, b2;
    uint32_t batch = 0, base1 = 0, base2 = 0, sequence = 0;
    while (first.Next(ends, experts, b1)) {
#ifdef __DAV_C310_VEC__
        if (projector) projection.template Run<0, 2 * I, I>(b1, d1, s1, xs, act, actScale, nullptr, flags, capacity);
        else
#endif
            MatmulBatch<0, 2 * I, H>(b1, x, w1, p1, d1, flags, capacity, base1, sequence);
        if (batch++) {
            second.Next(ends, experts, b2);
#ifdef __DAV_C310_VEC__
            if (projector) projection.template Run<1, H, H>(b2, d2, s2, actScale, output, outputScale, destinations, flags, capacity);
            else
#endif
                MatmulBatch<1, H, I>(b2, act, w2, p2, d2, flags, capacity, base2, sequence);
        }
    }
    if (batch) {
        second.Next(ends, experts, b2);
#ifdef __DAV_C310_VEC__
        if (projector) projection.template Run<1, H, H>(b2, d2, s2, actScale, output, outputScale, destinations, flags, capacity);
        else
#endif
            MatmulBatch<1, H, I>(b2, act, w2, p2, d2, flags, capacity, base2, sequence);
    }
'''
    replace(old, '''    Cursor cursor;
    Batch active;
    uint32_t base = 0, sequence = 0;
    if (get_block_idx() < phase0Cores) {
        while (cursor.Next(ends, experts, active)) {
#ifdef __DAV_C310_VEC__
            if (projector) projection.template Run<0, 2 * I, I>(active, d1, s1, xs, act, actScale, nullptr, flags, capacity);
            else
#endif
                MatmulBatch<0, 2 * I, H>(active, x, w1, p1, d1, flags, capacity, base, sequence);
        }
    } else {
        while (cursor.Next(ends, experts, active)) {
#ifdef __DAV_C310_VEC__
            if (projector) projection.template Run<1, H, H>(active, d2, s2, actScale, output, outputScale, destinations, flags, capacity);
            else
#endif
                MatmulBatch<1, H, I>(active, act, w2, p2, d2, flags, capacity, base, sequence);
        }
    }
''')
    return source
