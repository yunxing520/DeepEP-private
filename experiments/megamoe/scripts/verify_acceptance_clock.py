"""EP16 cache/clock protocol check; no MegaMoE performance acceptance claim."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replays',type=int,default=8)
    args = parser.parse_args()
    import torch
    import torch_npu
    import torch.distributed as dist
    from deep_ep_experimental.megamoe import IntWeightSpec,SymmBuffer
    from deep_ep_experimental.megamoe.int4_acceptance_clock import ClockAlign
    from moe_comm_bench.cache.l2 import L2CacheFlusher

    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    control = dist.new_group(backend='gloo')
    buf = None
    try:
        specs = (IntWeightSpec.liquid256(0,'fc1'),IntWeightSpec.liquid256(0,'fc2'))
        buf = SymmBuffer(dist.group.WORLD,384,512,8,3840,1280,mma_type='int8xint4',
                         quant_spec=specs,schedule='static',control_group=control)
        stream = buf._runtime.stream
        device = torch.device(f'npu:{rank}')
        local_out = args.output/f'rank_{rank:02d}'
        local_out.mkdir(parents=True,exist_ok=False)
        with torch.npu.stream(stream):
            x = torch.zeros((1,3840),device=device,dtype=torch.bfloat16)
            x.add_(1)
            stream.synchronize()
            align = ClockAlign(buf,control)
            calibration = align.calibrate()
            props = torch.npu.get_device_properties(rank)
            l2 = L2CacheFlusher('/data03/rrh/code/rrh-alt-ep32-20261210/moe-comm-bench/kernels/cache_flush/build/libspot_cache_flush.so',
                                device,l2_bytes=props.L2_cache_size,aic_count=props.cube_core_num)
            def reload_input():
                rc = l2._cmo_fn(ctypes.c_void_p(x.data_ptr()),ctypes.c_size_t(x.numel()*x.element_size()),
                                0,ctypes.c_void_p(torch.npu.current_stream(device).npu_stream))
                if rc:
                    raise RuntimeError(f'Activation CMO failed: {rc}')
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                l2()
                reload_input()
                align.icache()
                align.sleep()
                x.add_(1)
                align.finish()
            records = []
            previous = x.cpu()
            for replay in range(args.replays):
                reference = align.next_deadline()
                graph.replay()
                stream.synchronize()
                records.append(dict(replay=replay,ranks=align.read_iteration(reference)))
                observed = x.cpu()
                if not torch.equal(observed,previous+1):
                    raise AssertionError('Captured toy operator did not execute exactly once')
                previous = observed
            del graph
        metadata = dict(rank=rank,torch=torch.__version__,torch_npu=torch_npu.__version__,
                        device=torch.npu.get_device_name(rank),stream=stream.npu_stream,
                        l2=l2.metadata(),l2_addresses=[t.data_ptr() for t in (l2.source,l2.destination,l2.cmo)],
                        activation=dict(address=x.data_ptr(),bytes=x.numel()*x.element_size()),
                        standard_sha256=hashlib.sha256((Path(__file__).parents[1]/'docs/acceptance-standard-snapshot.md').read_bytes()).hexdigest(),
                        preparation=['L2 full read','D2D independent copy','CMO unrelated buffer','CMO activation only','16384 NOPs','A5 deadline','toy add','completion endpoint'],
                        calibration=calibration,records=records,
                        conclusion='Clock/cache protocol smoke only; 未按 MegaMoE 性能范式验收')
        (local_out/'clock-smoke.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
        dist.barrier(group=control)
        if rank == 0:
            print(json.dumps(dict(status='PASS',replays=args.replays,output=str(args.output),
                                  conclusion=metadata['conclusion']),ensure_ascii=False),flush=True)
    finally:
        if buf is not None:
            buf.destroy()
        dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
