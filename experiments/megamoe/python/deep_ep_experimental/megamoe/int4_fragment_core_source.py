"""Select an isolated physical core balance after phase splitting."""


def core_variant(source, phase0_cores):
    if type(phase0_cores) is not int or phase0_cores not in (17,19):
        raise ValueError('Fragment phase-0 cores must be 17 or 19')
    if phase0_cores == 19:
        return source
    pairs = (('constexpr uint32_t phase0Cores = 19;', 'constexpr uint32_t phase0Cores = 17;'),
             ('constexpr uint32_t phase1Cores = 9;', 'constexpr uint32_t phase1Cores = 11;'))
    for old, _ in pairs:
        if source.count(old) != 1:
            raise ValueError('Fragment core allocation source anchor changed: '+old)
    for old, new in pairs:
        source = source.replace(old,new)
    return source
