"""A5 calibration and mutable same-stream graph deadlines for acceptance."""

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

REFERENCE_REVISION = '2b14c074b31b6da808688a21b03128c2db9690c8'


def graph_deadlines(reference,offset,calls,interval_us):
    """Map each graph call's public rank-zero tick to a local deadline."""
    if any(type(value) is not int for value in (reference,offset,calls,interval_us)) or calls<1 or interval_us<1:
        raise ValueError('Graph deadlines require integer ticks, calls and positive interval')
    values=[reference+index*interval_us*1000-offset for index in range(calls)]
    if min(values)<=0:
        raise ValueError('Graph call deadline must be positive')
    return values


def estimate_offset(rows):
    """Return rank-zero minus local cycles and the minimum-RTT error bound."""
    candidates = []
    for t0,t1,t2,t3 in rows:
        if min(t0,t1,t2,t3) <= 0 or t3 < t0 or t2 < t1:
            continue
        rtt = (t3-t0)-(t2-t1)
        if rtt >= 0:
            candidates.append((rtt,(t1-t0)+(t2-t3)))
    if not rows or min(rows[-1]) <= 0 or len(candidates)*4 < len(rows)*3:
        return None
    rtt, twice_offset = min(candidates,key=lambda item:item[0])
    return (twice_offset//2 if twice_offset >= 0 else -(-twice_offset//2)),(rtt+1)//2


def clock_region(capacity,width,experts):
    live = 4096+16*experts*4+17*capacity*8*(width+4)
    allocated = (live+(2<<20)-1)//(2<<20)*(2<<20)
    offset = allocated-8192
    if offset < live:
        raise ValueError('Symmetric allocation has no disjoint calibration region')
    return offset


def compile_clock():
    import deep_ep
    import fcntl

    source = Path(__file__).resolve().parents[3]/'csrc/kernels/mega_moe_urma/int8_int4/acceptance_clock.asc'
    sdk = Path(deep_ep.__file__).resolve().parent
    shmem = sdk/'_kernel_src/shmem'
    compiler = shutil.which('bisheng')
    if compiler is None:
        raise RuntimeError('A5 acceptance clock requires bisheng')
    include = [source.parents[3],shmem/'include',shmem/'src',shmem/'src/device',shmem/'src/device_simt']
    flags = ['--npu-arch=dav-3510','-O2','-ffp-contract=off','-fPIC','-shared','-std=c++17',
             '-DACLSHMEMI_HNS_1825_PI_ON_CHIP=1','-DDEEPEP_MEGAMOE_URMA=1',
             *(f'-I{folder}' for folder in include)]
    inputs = [source,sdk/'_build_info.json',*sorted((source.parent.parent/'common').glob('*.hpp'))]
    version = subprocess.check_output([compiler,'--version'])
    key = hashlib.sha256(b''.join(p.read_bytes() for p in inputs)+version+repr(flags).encode()).hexdigest()
    cache = Path(os.environ['DEEPEP_MEGAMOE_ACCEPTANCE_CACHE']).resolve()
    cache.mkdir(parents=True,exist_ok=True)
    target = cache/f'acceptance-clock-{key}.so'
    with (cache/f'{key}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                result = Path(scratch)/'clock.so'
                subprocess.run([compiler,*flags,str(source),'-o',str(result)],check=True,cwd=scratch)
                result.replace(target)
    library = ctypes.CDLL(str(target))
    signatures = {
        'reset':[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64],
        'sample':[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_int,ctypes.c_int],
        'sleep':[ctypes.c_void_p]*3,
        'finish':[ctypes.c_void_p]*2,
        'icache':[ctypes.c_void_p],
    }
    for name,args in signatures.items():
        function = getattr(library,'acceptance_'+name)
        function.argtypes,function.restype = args,None
    return library


class ClockAlign:
    def __init__(self,buf,control_group,*,lead_us=200_000):
        import torch
        from deep_ep._native import require_native

        if not 1000 <= lead_us <= 10_000_000:
            raise ValueError('Clock lead must be 1000..10000000 us')
        self.buf,self.control,self.lead_us = buf,control_group,lead_us
        self.rank,self.world = buf.group.rank(),buf.group.size()
        self.library = compile_clock()
        self.base = require_native('A5 acceptance clock').megamoe_workspace_address(buf._runtime.native)
        self.offset_address = clock_region(buf.num_max_tokens_per_rank,buf.hidden,buf.num_experts)
        self.samples = torch.zeros((64,4),device=buf._device,dtype=torch.int64)
        self.deadline = torch.zeros(1,device=buf._device,dtype=torch.int64)
        self.zero = torch.zeros_like(self.deadline)
        self.release = torch.empty(2,device=buf._device,dtype=torch.int64)
        self.probe = torch.empty_like(self.release)
        self.completion = torch.empty(1,device=buf._device,dtype=torch.int64)
        self.host_deadline = torch.empty(1,dtype=torch.int64)
        self.offset = None

    def stream(self):
        import torch
        return torch.npu.current_stream(self.buf._device).npu_stream

    def gather(self,value):
        import torch.distributed as dist
        peers = [None]*self.world
        dist.all_gather_object(peers,value,group=self.control)
        return peers

    def calibrate(self):
        import torch
        import torch.distributed as dist

        self.samples.zero_()
        self.library.acceptance_reset(self.stream(),self.base,self.offset_address)
        torch.npu.current_stream(self.buf._device).synchronize()
        dist.barrier(group=self.control)
        self.library.acceptance_sample(self.stream(),self.base,self.offset_address,self.samples.data_ptr(),self.rank,self.world)
        torch.npu.current_stream(self.buf._device).synchronize()
        rows = self.samples.cpu().tolist()
        model = estimate_offset(rows)
        models = self.gather(model)
        if any(m is None for m in models):
            raise RuntimeError('A5 four-timestamp calibration failed: '+repr(models))
        self.offset,self.error_bound = model
        self.calibration = dict(reference_revision=REFERENCE_REVISION,sample_count=64,warmup_count=8,
                                per_rank_models=models,rows=rows,clock_region_offset=self.offset_address,
                                mailbox_stride=128,cycles_per_second=1_000_000_000,
                                library=self.library._name,
                                library_sha256=hashlib.sha256(Path(self.library._name).read_bytes()).hexdigest())
        return self.calibration

    def next_deadline(self):
        import torch

        if self.offset is None:
            raise RuntimeError('Calibrate A5 clocks before selecting deadlines')
        self.library.acceptance_sleep(self.stream(),self.zero.data_ptr(),self.probe.data_ptr())
        torch.npu.current_stream(self.buf._device).synchronize()
        cycles = self.gather(int(self.probe.cpu()[1])+self.offset)
        tick = 1_000_000
        reference = (cycles[0]+self.lead_us*1000+tick-1)//tick*tick
        self.host_deadline[0] = reference-self.offset
        self.deadline.copy_(self.host_deadline)
        return reference

    def prepare_replay(self, cadence='run'):
        """Refresh outside graph capture while retaining the deadline storage."""
        if cadence not in ('run', 'replay'):
            raise ValueError('Clock calibration cadence requires run or replay')
        calibration = self.calibrate() if cadence == 'replay' else None
        return self.next_deadline(), calibration

    def prepare_graph_replay(self,clocks,*,cadence='replay',interval_us=1_500_000):
        """Calibrate once, then update all preallocated graph call deadlines."""
        if not clocks or clocks[0] is not self:
            raise ValueError('The first graph call must own the calibration')
        reference,calibration=self.prepare_replay(cadence)
        values=graph_deadlines(reference,self.offset,len(clocks),interval_us)
        for clock,deadline in zip(clocks,values):
            clock.offset,clock.error_bound=self.offset,self.error_bound
            clock.calibration=self.calibration
            clock.host_deadline[0]=deadline
            clock.deadline.copy_(clock.host_deadline)
        return reference,calibration

    def sleep(self):
        self.library.acceptance_sleep(self.stream(),self.deadline.data_ptr(),self.release.data_ptr())

    def icache(self):
        self.library.acceptance_icache(self.stream())

    def finish(self):
        self.library.acceptance_finish(self.stream(),self.completion.data_ptr())

    def read_iteration(self,reference):
        entered,released = self.release.cpu().tolist()
        completed = int(self.completion.cpu()[0])
        local = dict(rank=self.rank,reference_cycle=reference,offset_cycles=self.offset,
                     entered_cycle=entered,released_cycle=released,completed_cycle=completed,
                     release_to_completion_us=(completed-released)/1000.0)
        peers = self.gather(local)
        if any(p['reference_cycle'] != reference or not p['entered_cycle']+p['offset_cycles'] < reference <= p['released_cycle']+p['offset_cycles']
               or p['completed_cycle'] <= p['released_cycle'] for p in peers):
            raise RuntimeError('A5 graph missed its common deadline or completion: '+repr(peers))
        return peers
