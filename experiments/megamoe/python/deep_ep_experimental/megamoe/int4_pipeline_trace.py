"""Sparse device pipeline records; cycles are local to each EP rank."""

from math import isfinite
from statistics import median, quantiles

VERSION, CAPACITY, LANES, LANE_WORDS = 1, 64, 84, 320
PHASES = ('route', 'smooth_pack', 'dispatch_send', 'map', 'gather',
          'fc1_gmm', 'fc1_epilogue', 'fc2_gmm', 'fc2_epilogue', 'return_send', 'combine')
EVENTS = ('kernel_scalar_envelope', 'aic_wait_fix_reuse', 'aic_all_k_to_m_fix_complete',
          'aic_fix_submit_to_observed_complete', 'aiv_all_k_produce_submit',
          'peer_payload_submit', 'peer_quiet', 'peer_reuse_handshake', 'peer_final_handshake',
          'peer_publish_done', 'peer_wait_start')


def decode_lane(data, phase, lane):
    if len(data) != LANE_WORDS:
        raise ValueError('Invalid lane size')
    if all(v == -1 for v in data):
        return []
    if data[0] != VERSION:
        raise ValueError('Invalid timer version or incomplete flush')
    count = data[1]
    if type(count) is not int or count < 0:
        raise ValueError('Invalid record count')
    if count > CAPACITY:
        raise ValueError('Timer overflow; trace must be recollected')
    output = []
    for i in range(count):
        start, end, event, tag = data[4 + 4*i:8 + 4*i]
        if (any(type(v) is not int or v < 0 for v in (start, end, event, tag))
                or end < start or event >= len(EVENTS)):
            raise ValueError('Invalid or unwritten timer interval')
        output.append(dict(phase=PHASES[phase], lane=lane, event=EVENTS[event],
                           start_cycle=start, end_cycle=end, tag=tag))
    return output


def chrome_trace(records):
    origins = {r: min(e['start_cycle'] for e in records if e['rank'] == r)
               for r in sorted({e['rank'] for e in records})}
    events = []
    names = set()
    for e in records:
        gmm = e['phase'].endswith('_gmm')
        tid = e['lane'] if gmm else 100 + e['lane']
        if (e['rank'], tid) not in names:
            names.add((e['rank'], tid))
            name = (f"AIC{e['lane']//3}" if e['lane'] % 3 == 0 else
                    f"AIV{e['lane']//3}.{e['lane']%3-1}") if gmm else f"AIV owner {e['lane']}"
            events.append(dict(ph='M', pid=e['rank'], tid=tid, name='thread_name', args={'name': name}))
        events.append(dict(ph='X', pid=e['rank'], tid=tid, name=e['phase'] + ':' + e['event'],
                           ts=(e['start_cycle']-origins[e['rank']])/1000,
                           dur=(e['end_cycle']-e['start_cycle'])/1000, args=e))
    return dict(traceEvents=events, displayTimeUnit='us', cycle_hz=1_000_000_000,
                cross_rank_clock_aligned=False, rank_origins_cycle=origins,
                timing_semantics='Scalar observation envelopes; submit is not engine busy time')


def overhead(per_rank, orders=None):
    if set(per_rank) != set(range(16)):
        raise ValueError('Expected all 16 ranks')
    size = len(per_rank[0])
    if not size or any(len(v) != size for v in per_rank.values()):
        raise ValueError('Missing paired rounds')
    orders = orders or [('off','on','on','off') for _ in range(size)]
    if len(orders) != size or any(tuple(o) not in (('off','on','on','off'), ('on','off','off','on')) for o in orders):
        raise ValueError('Expected paired ABBA/BAAB orders')
    for rows in per_rank.values():
        if any(len(row) != 4 or any(type(v) not in (int,float) or not isfinite(v) or v <= 0 for v in row)
               for row in rows):
            raise ValueError('Invalid full-forward event sample')
    maxima = [[max(per_rank[r][i][j] for r in range(16)) for j in range(4)] for i in range(size)]
    by_arm = {a: [row[j] for row,o in zip(maxima,orders) for j in range(4) if o[j] == a] for a in ('off','on')}
    stats = {a: dict(p50_us=median(v), p95_us=quantiles(v,n=100,method='inclusive')[94],
                     samples=len(v), min_us=min(v), max_us=max(v)) for a,v in by_arm.items()}
    ratios = {p: stats['on'][p+'_us']/stats['off'][p+'_us'] for p in ('p50','p95')}
    directions = {}
    for order in set(map(tuple,orders)):
        arms = {a: [row[j] for row,o in zip(maxima,orders) if tuple(o) == order
                    for j in range(4) if o[j] == a] for a in ('off','on')}
        directions['/'.join(order)] = median(arms['on'])/median(arms['off'])
    return dict(metric='same_stream_complete_forward_event_us_rank_max', arm_stats=stats,
                ratios=ratios, direction_p50_ratios=directions,
                passes_1pct=all(v<=1.01 for v in (*ratios.values(),*directions.values())),
                orders=orders, rank_max_us=maxima, per_rank_us=per_rank)


class PipelineTrace:
    """One prepared static buffer's device records; reset/read outside timed forwards.

    Create before graph capture. Captured graphs retain the trace storage.
    Detailed handshake observations are separately measured diagnostics.
    """

    @classmethod
    def create(cls, sym_buffer, *, cores=28, detail=False,scalar_only=False):
        import torch
        from .api import SymmBuffer
        from .int4_native import _compile
        from .int4_runtime import LARGE_BATCHES

        buf = sym_buffer
        if not isinstance(buf, SymmBuffer) or buf.mma_type != 'int8xint4' or buf.schedule != 'static':
            raise ValueError('Pipeline tracing requires an INT8xINT4 static buffer')
        if type(cores) is not int or not 1 <= cores <= 28 or type(detail) is not bool or type(scalar_only) is not bool:
            raise ValueError('Expected cores in 1..28 and bool detail')
        with buf._lock:
            buf._runtime.ensure_alive()
            if buf._stream_is_capturing():
                raise RuntimeError('Create pipeline trace before graph capture')
            if buf._plan_bs not in LARGE_BATCHES:
                raise ValueError('Prepare a batch in 448..512 before creating pipeline trace')
            projection_mode = getattr(buf._runtime.kernels, 'projection_mode', 'baseline')
            lib = _compile(True, fused=True, trace=True, trace_cores=cores, trace_detail=detail,
                           projection_mode=projection_mode,
                           gmm_prefetch=getattr(buf._runtime.kernels, 'gmm_prefetch', False),
                           combine_mode=getattr(buf._runtime.kernels, 'combine_mode', 'baseline'),
                           gmm_activation_prefetch=getattr(buf._runtime.kernels, 'gmm_activation_prefetch', False),
                           trace_scalar_only=scalar_only)
            with torch.npu.stream(buf._runtime.stream):
                result = cls(torch, lib, buf._device, buf._runtime.kernels)
            result.owner_runtime, result.bs = buf._runtime, buf._plan_bs
            result.cores, result.detail = cores, detail
            result.scalar_only = scalar_only
            return result

    def validate(self, buf):
        if (getattr(self, 'owner_runtime', None) is not buf._runtime or buf.schedule != 'static'
                or self.bs != buf._plan_bs or self.data.device != buf._device):
            raise ValueError('Pipeline trace must match its static buffer, device and prepared batch')

    def __init__(self, torch, lib, device, kernels):
        import copy
        import ctypes

        self.torch, self.lib = torch, lib
        self.data = torch.full((len(PHASES),LANES,LANE_WORDS), -1, dtype=torch.int64, device=device)
        self.kernels = copy.copy(kernels)
        class Proxy:
            def __getattr__(proxy, name):
                return getattr(lib, name)
        proxy = Proxy()
        self.kernels.lib = proxy
        entrypoints = (
            ('route',4,3,lambda a:'route'), ('smooth_dispatch',7,3,lambda a:'smooth_pack'),
            ('pack_dispatch',7,3,lambda a:'smooth_pack'),
            ('send',5,5,lambda a:'return_send' if a[-1] else 'dispatch_send'),
            ('map',6,4,lambda a:'map'), ('move',9,5,lambda a:'gather'),
            ('combine',8,4,lambda a:'combine'),
            ('gmm',6,3,lambda a:'fc1_gmm' if a[-2] in (2560,3072) else 'fc2_gmm'),
            ('static_epilogue',10,3,lambda a:'fc1_epilogue' if a[-2] in (1280,1536) else 'fc2_epilogue'),
        )
        for name, pointers, integers, phase in entrypoints:
            function = getattr(lib, 'liquid_'+name+'_pipeline')
            function.argtypes = [ctypes.c_void_p]*pointers+[ctypes.c_int]*integers+[ctypes.c_void_p]
            function.restype = None
            def dispatch(*args, function=function, phase=phase):
                return function(*args,self.pointer(phase(args)))
            setattr(proxy,'liquid_'+name,dispatch)

    def pointer(self, phase):
        return self.data.data_ptr() + PHASES.index(phase)*LANES*LANE_WORDS*8

    def reset(self):
        self.data.fill_(-1)

    def read(self, rank):
        output = []
        for phase, lanes in enumerate(self.data.cpu().tolist()):
            for lane, data in enumerate(lanes):
                output.extend(dict(rank=rank, **e) for e in decode_lane(data,phase,lane))
        if {e['phase'] for e in output} != set(PHASES):
            raise ValueError('Missing pipeline stage')
        return output
