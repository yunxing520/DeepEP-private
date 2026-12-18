"""Actual expansion completion and SHMEM submission observations per rank."""
EVENTS = ('kernel_scalar_envelope','gmm1_observed','gmm2_observed','weight_gmm1_submit',
          'weight_gmm2_submit','swiglu_observed','return_quant_observed','projector_wait_tiles',
          'gmm2_wait_activation','fix_submit_to_observed_complete','decode_gmm1_complete',
          'decode_gmm2_complete','dispatch_put_submit','gather_copy_complete')
SEMANTICS = ('Scalar dispatch WQE submission and SIMD expansion through existing V completion; '
             'excludes the subsequent L1 empty-slot wait. Not network or engine utilization.')


def dispatch_overlaps(records):
    result = {}
    for rank in sorted({record['rank'] for record in records}):
        endpoints = []
        for record in records:
            if record['rank'] != rank: continue
            event = record['event']
            side = 0 if event == 'dispatch_put_submit' else 1 if event in (
                'decode_gmm1_complete','decode_gmm2_complete') else None
            if side is None: continue
            endpoints.extend(((record['start_cycle'],side,1),(record['end_cycle'],side,-1)))
        active = [0,0]
        previous = None
        total = 0
        for time,side,change in sorted(endpoints):
            if previous is not None and active[0] and active[1]: total += time-previous
            active[side] += change
            previous = time
        result[str(rank)] = dict(dispatch_decode_cycles=total,
            dispatch_records=sum(r['rank']==rank and r['event']=='dispatch_put_submit' for r in records),
            decode_records=sum(r['rank']==rank and r['event'] in ('decode_gmm1_complete','decode_gmm2_complete') for r in records))
    return dict(per_rank=result,cycle_hz=1_000_000_000,cross_rank_clock_aligned=False,semantics=SEMANTICS)


def decode_lane(data,rank,lane):
    from .int4_fragment_trace import CAPACITY,LANES,LANE_WORDS
    if len(data)!=LANE_WORDS or not 0<=lane<LANES or data[0]!=1 or not 0<=data[1]<=CAPACITY:
        raise ValueError('Incomplete or overflowing dispatch trace lane')
    records = []
    for index in range(data[1]):
        start,end,event,tag=data[4+index*4:8+index*4]
        role=lane%3
        if min(start,end,event,tag)<0 or end<start or event>=len(EVENTS):
            raise ValueError('Invalid dispatch trace interval')
        if ((event in (1,2,8,9) and role!=0) or
            (event in (3,4,10,11) and role!=1) or
            (event in (5,6,7,12,13) and role!=2)):
            raise ValueError('Dispatch trace event has incorrect lane role')
        phase=tag>>56
        if event not in (0,12) and phase not in (1,2):
            raise ValueError('Invalid dispatch trace fragment phase')
        records.append(dict(rank=rank,lane=lane,event=EVENTS[event],phase=phase,
            fragment=(tag>>32)&0xffffff,expert=(tag>>16)&0xffff,column=tag&0xffff,
            start_cycle=start,end_cycle=end))
    return records


class DispatchTrace:
    @classmethod
    def create(cls,buf):
        import copy
        import torch
        from .int4_native import _compile
        from .int4_fragment_trace import LANES,LANE_WORDS
        if buf.schedule!='static' or buf.mma_type!='int8xint4' or buf._plan is None or buf._stream_is_capturing():
            raise ValueError('Prepare a static integer plan before creating dispatch trace')
        result=cls()
        result.data=torch.full((LANES,LANE_WORDS),-1,dtype=torch.int64,device=buf._device)
        result.lib=_compile(True,fused=True,fragment_overlap=True,dispatch_overlap=True,dispatch_trace=True)
        result.kernels=copy.copy(buf._plan.kernels)
        result.kernels.fragment_overlap=result.kernels.dispatch_overlap=True
        class Proxy:
            def __getattr__(self,name): return getattr(result.lib,name)
        proxy=Proxy()
        proxy.liquid_dispatch_mix=lambda *args: result.lib.liquid_dispatch_mix_trace(*args,result.data.data_ptr())
        for name in ('barrier','send','map','move','route','pack_dispatch','smooth_dispatch','combine'):
            old,new=getattr(buf._plan.kernels.lib,'liquid_'+name),getattr(result.lib,'liquid_'+name)
            new.argtypes,new.restype=old.argtypes,old.restype
        result.kernels.lib=proxy
        return result

    def reset(self): self.data.fill_(-1)

    def read(self,rank):
        return [record for lane,data in enumerate(self.data.cpu().tolist()) for record in decode_lane(data,rank,lane)]
