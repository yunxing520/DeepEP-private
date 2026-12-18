"""Reuse successful activation readiness only within one AIC MatmulBatch call."""


def ready_variant(source, enabled):
    if type(enabled) is not bool:
        raise ValueError('Activation ready cache requires a boolean selector')
    if not enabled:
        return source

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Activation ready source anchor changed: '+old.splitlines()[0])
        source = source.replace(old, new)

    replace('''#ifdef __DAV_C310_CUBE__
    __gm__ uint32_t* pending = nullptr;
#endif''', '''#ifdef __DAV_C310_CUBE__
    __gm__ uint32_t* pending = nullptr;
    uint32_t readyFragment = UINT32_MAX;
#endif''')
    replace('''        if constexpr (phase == 1) {
            for (uint32_t worker = 0; worker < phase0Cores && worker < f.rows; ++worker)
                Wait(ActFlag(flags, capacity, f.id, worker));
        }''', '''        if constexpr (phase == 1) {
            if (readyFragment != f.id) {
                for (uint32_t worker = 0; worker < phase0Cores && worker < f.rows; ++worker)
                    Wait(ActFlag(flags, capacity, f.id, worker));
                readyFragment = f.id;
            }
        }''')
    return source
