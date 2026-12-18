"""Fragment scalar observations. Clock comparisons stay within each rank."""
from collections import Counter
from itertools import groupby

VERSION, CAPACITY, LANES = 1, 2048, 84
LANE_WORDS = 4 + CAPACITY * 4
EVENTS = ('kernel_scalar_envelope', 'gmm1_observed', 'gmm2_observed',
          'weight_gmm1_submit', 'weight_gmm2_submit', 'swiglu_observed',
          'return_quant_observed', 'projector_wait_tiles', 'gmm2_wait_activation',
          'fix_submit_to_observed_complete')
SEMANTICS = 'Scalar observation envelopes; weight submit is not engine busy time; diagnostic only'


def decode_lane(data, rank, lane):
    if len(data) != LANE_WORDS or type(lane) is not int or not 0 <= lane < LANES:
        raise ValueError('Invalid trace lane')
    if all(v == -1 for v in data):
        return []
    if data[0] != VERSION:
        raise ValueError('Incomplete trace flush or invalid version')
    count = data[1]
    if type(count) is not int or count < 0:
        raise ValueError('Invalid trace count')
    if count > CAPACITY:
        raise ValueError('Fragment trace overflow; recollect a smaller workload')
    output = []
    for index in range(count):
        start, end, event, tag = data[4 + index*4:8 + index*4]
        if (any(type(v) is not int or v < 0 for v in (start, end, event, tag))
                or end < start or event >= len(EVENTS)):
            raise ValueError('Invalid trace interval')
        role = lane % 3
        if ((event in (1, 2, 8, 9) and role != 0)
                or (event in (3, 4) and role != 1)
                or (event in (5, 6, 7) and role != 2)):
            raise ValueError('Trace event does not match lane role')
        phase = tag >> 56
        if event and phase not in (1, 2):
            raise ValueError('Invalid fragment phase')
        output.append(dict(rank=rank, lane=lane, event=EVENTS[event], phase=phase,
                           fragment=(tag >> 32) & 0xffffff, expert=(tag >> 16) & 0xffff,
                           column=tag & 0xffff, start_cycle=start, end_cycle=end))
    return output


def _distinct_overlap(left, right):
    endpoints = sorted((t, side, e['fragment'], change)
                       for side, records in enumerate((left, right)) for e in records
                       if e['end_cycle'] > e['start_cycle']
                       for t,change in ((e['start_cycle'], 1), (e['end_cycle'], -1)))
    active, total, previous = [Counter(), Counter()], 0, None
    for time, group in groupby(endpoints, key=lambda item: item[0]):
        a, b = active
        if previous is not None and a and b and (len(a) > 1 or len(b) > 1 or next(iter(a)) != next(iter(b))):
            total += time - previous
        for _, side, fragment, change in group:
            active[side][fragment] += change
            if not active[side][fragment]:
                del active[side][fragment]
        previous = time
    return total


def overlaps(records):
    pairs = (('gmm1_swiglu', 'gmm1_observed', 'swiglu_observed'),
             ('gmm2_swiglu', 'gmm2_observed', 'swiglu_observed'),
             ('gmm1_gmm2', 'gmm1_observed', 'gmm2_observed'),
             ('weight_gmm1_gmm2', 'weight_gmm1_submit', 'gmm2_observed'),
             ('weight_gmm2_gmm1', 'weight_gmm2_submit', 'gmm1_observed'))
    per_rank = {}
    for rank in sorted({e['rank'] for e in records}):
        events = {name: [e for e in records if e['rank'] == rank and e['event'] == name] for name in EVENTS}
        per_rank[str(rank)] = {name+'_cycles': _distinct_overlap(events[a], events[b]) for name,a,b in pairs}
    return dict(per_rank=per_rank, cross_rank_clock_aligned=False, cycle_hz=1_000_000_000,
                semantics=SEMANTICS, distinct_fragments_required=True)


def chrome_trace(records):
    origins = {r: min(e['start_cycle'] for e in records if e['rank'] == r)
               for r in sorted({e['rank'] for e in records})}
    events, seen = [], set()
    for e in records:
        rank, lane = e['rank'], e['lane']
        if (rank, lane) not in seen:
            seen.add((rank, lane))
            name = f'AIC{lane//3}' if lane%3 == 0 else f'AIV{lane//3}.{lane%3-1}'
            events.append(dict(ph='M', pid=rank, tid=lane, name='thread_name', args={'name': name}))
        events.append(dict(ph='X', pid=rank, tid=lane, name=e['event'],
                           ts=(e['start_cycle']-origins[rank])/1000,
                           dur=(e['end_cycle']-e['start_cycle'])/1000, args=e))
    return dict(traceEvents=events, displayTimeUnit='us', rank_origins_cycle=origins,
                cycle_hz=1_000_000_000, cross_rank_clock_aligned=False, semantics=SEMANTICS)


class FragmentTrace:
    """Proxy for a separately compiled fragment kernel, created before capture."""
    @classmethod
    def create(cls, buf):
        import copy
        import torch
        from .int4_native import _compile

        if buf.schedule != 'static' or buf.mma_type != 'int8xint4' or buf._plan is None:
            raise ValueError('Prepare an INT8xINT4 static buffer before fragment tracing')
        if buf._stream_is_capturing():
            raise RuntimeError('Create fragment trace before graph capture')
        result = cls()
        result.data = torch.full((LANES, LANE_WORDS), -1, dtype=torch.int64, device=buf._device)
        result.lib = _compile(True, fused=True, fragment_overlap=True, fragment_trace=True)
        result.kernels = copy.copy(buf._plan.kernels)
        result.kernels.fragment_overlap = True
        class Proxy:
            def __getattr__(self, name):
                return getattr(result.lib, name)
        proxy = Proxy()
        proxy.liquid_fragment = lambda *args: result.lib.liquid_fragment_trace(*args, result.data.data_ptr())
        for name in ('barrier', 'send', 'map', 'move', 'route', 'pack_dispatch', 'smooth_dispatch', 'combine'):
            old, new = getattr(buf._plan.kernels.lib, 'liquid_'+name), getattr(result.lib, 'liquid_'+name)
            new.argtypes, new.restype = old.argtypes, old.restype
        result.kernels.lib = proxy
        return result

    def reset(self):
        self.data.fill_(-1)

    def read(self, rank):
        return [record for lane,data in enumerate(self.data.cpu().tolist())
                for record in decode_lane(data, rank, lane)]
