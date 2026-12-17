"""EP16 static full-forward OFF/ON ABBA and rank-relative device pipeline."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from contextlib import contextmanager


def write(path, value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


@contextmanager
def bind_routes(buf,routes):
    """Bind stable graph inputs before capture, restoring public inputs on exit."""
    original = buf.topk_idx
    buf.topk_idx = routes
    try:
        yield
    finally:
        buf.topk_idx = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--blocks',type=int,default=32)
    parser.add_argument('--trace-cores',type=int,default=28,choices=range(1,29))
    parser.add_argument('--trace-detail',action='store_true')
    parser.add_argument('--trace-scalar-only',action='store_true',help='Explicit stage envelopes only; no per-tile records')
    parser.add_argument('--decode-unroll',type=int,default=0,choices=(0,4,8),
                        help='Compare an untraced decode candidate against baseline; not trace overhead')
    parser.add_argument('--gmm-stages',type=int,default=3,choices=(3,4))
    parser.add_argument('--epilogue-mode',default='baseline',choices=('baseline','contiguous','cache'))
    parser.add_argument('--gmm-prefetch',action='store_true',help='Compare next-K input prefetch against frozen OFF')
    parser.add_argument('--gmm-activation-prefetch',action='store_true',help='Compare Cube activation lookahead against frozen OFF')
    parser.add_argument('--coalesced-scales',action='store_true',help='Compare one scale PUT per peer against frozen OFF')
    parser.add_argument('--combine-mode',default='baseline',choices=('baseline','simt','simd','simd4'))
    parser.add_argument('--eplb-static-placement',action='store_true',
                        help='Compare static zero-redundancy placement on identical logical routes and weights')
    parser.add_argument('--trace-static-placement',action='store_true',
                        help='Measure public trace overhead on the placed workload; separate from EPLB speedup')
    parser.add_argument('--expert-movement',default='allgather',choices=('allgather','alltoall'),
                        help='Untimed coupled weight movement; alltoall sends each expert only to its owner')
    parser.add_argument('--hot-multiplier-x2',type=int,default=2,choices=(2,4),
                        help='Explicit route-generator workload; 2 is the unchanged balanced baseline')
    parser.add_argument('--case',default='case3',choices=('case3','case4'))
    parser.add_argument('--bs',type=int,default=448,choices=range(448,513))
    parser.add_argument('--collect-blocks',type=int,default=8)
    parser.add_argument('--block-warmup',type=int,default=32,
                        help='Fixed OFF replays before every measured block to absorb host enqueue skew')
    args = parser.parse_args()
    if args.blocks < 8 or not 1 <= args.collect_blocks <= args.blocks:
        parser.error('Require at least 8 measured blocks and 1..blocks collected traces')
    if args.block_warmup < 4:
        parser.error('Require at least four fixed warm replays before each measured block')
    if args.expert_movement != 'allgather' and not (args.eplb_static_placement or args.trace_static_placement):
        parser.error('Targeted expert movement requires static placement')
    candidate_mode = bool(args.decode_unroll or args.gmm_stages != 3 or args.epilogue_mode != 'baseline'
                          or args.gmm_prefetch or args.gmm_activation_prefetch or args.combine_mode != 'baseline'
                          or args.eplb_static_placement or args.coalesced_scales)
    if candidate_mode and (args.trace_detail or args.trace_scalar_only) or sum((bool(args.decode_unroll), args.gmm_stages != 3,
                                                   args.epilogue_mode != 'baseline', args.gmm_prefetch,
                                                   args.gmm_activation_prefetch, args.combine_mode != 'baseline',
                                                   args.eplb_static_placement,args.trace_static_placement,
                                                   args.coalesced_scales)) > 1:
        parser.error('Use one isolated candidate or detailed trace mode')
    if candidate_mode:
        os.environ['DEEPEP_MEGAMOE_PROJECTION_MODE'] = 'baseline'
        os.environ['LIQUID_GMM_PREFETCH'] = '0'
        os.environ['LIQUID_GMM_ACTIVATION_PREFETCH'] = '0'
        os.environ['LIQUID_COMBINE_MODE'] = 'baseline'
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep_experimental import megamoe
    from deep_ep_experimental.megamoe.reference import bf16
    from deep_ep_experimental.megamoe.int4_native import _compile
    from deep_ep_experimental.megamoe.int4_pipeline_trace import chrome_trace, overhead
    from moe_comm_bench import routing
    from bench_int8_int4 import build_weights, digest

    if int(os.environ['WORLD_SIZE']) != 16 or int(os.environ['LOCAL_WORLD_SIZE']) != 16:
        raise ValueError('Require single-host EP16')
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device(f'npu:{rank}')
    dist.init_process_group('hccl')
    control = dist.new_group(backend='gloo')

    def gather(value):
        rows = [None]*16
        dist.all_gather_object(rows,value,group=control)
        return rows

    def check(ok,label):
        if not all(gather(bool(ok))):
            raise AssertionError(label)

    buf = None
    try:
        bs = args.bs
        from deep_ep_experimental.megamoe.int4_runtime import SHAPES
        h,i,local = SHAPES[args.case]
        weight_args = argparse.Namespace(schedule='static')
        weights,identities = build_weights(weight_args,rank,h,i,local,torch,np,megamoe)
        buf = megamoe.SymmBuffer(dist.group.WORLD,16*local,512,8,h,i,mma_type='int8xint4',
                                 quant_spec=weights.spec,schedule='static',control_group=control)
        stream = buf._runtime.stream
        routes = routing.make_ref_balanced_expert_ids(bs,16,16*local,8,20261014,args.hot_multiplier_x2)
        mapped_routes,placed_weights,placement_identity = routes,weights,None
        if args.eplb_static_placement or args.trace_static_placement:
            from deep_ep_experimental.megamoe.int4_expert_placement import (
                balanced_placement,logical_to_physical,relocate_weights)
            loads = torch.bincount(routes.flatten().long(),minlength=16*local).numpy()
            placement_start = time.perf_counter()
            placement = balanced_placement(loads[None,:],16)
            inverse = logical_to_physical(placement)
            mapped_routes = torch.from_numpy(inverse[routes.numpy()]).to(routes.dtype)
            placement_seconds = time.perf_counter()-placement_start
            movement_start = time.perf_counter()
            placed_weights = relocate_weights(weights,placement,control_group=control,transport=args.expert_movement)
            torch.npu.synchronize(device)
            movement_seconds = time.perf_counter()-movement_start
            placement_identity = dict(physical_to_logical=placement.tolist(),logical_to_physical=inverse.tolist(),
                original_rank_tokens=loads.reshape(16,local).sum(axis=1).tolist(),
                placed_rank_tokens=loads[placement].sum(axis=1).tolist(),
                calibration='One static synthetic route window; no dynamic, replica or async policy',
                movement='All expert tensors in w1 and w2 before capture; shared Smooth unchanged',
                placement_wall_seconds=placement_seconds,movement_wall_seconds=movement_seconds,
                setup_timing='Host wall time outside forward events; movement includes first collective setup',
                transport=args.expert_movement,
                receive_buffer_factor=16 if args.expert_movement=='allgather' else 1,
                placed_weight_sha256={name:{field:digest(getattr(projection,field).cpu())
                    for field in ('tiles','scales','zeros','params') if getattr(projection,field) is not None}
                    for name,projection in (('w1',placed_weights.w1),('w2',placed_weights.w2))})
        rng = np.random.default_rng(20261207+rank*1009+bs)
        act = torch.from_numpy(bf16(rng.normal(0,0.2,(bs,h)).astype(np.float32))).bfloat16()
        probs = rng.random((bs,8),dtype=np.float32)
        probs /= np.abs(probs).sum(axis=1,keepdims=True)
        probs = torch.from_numpy(probs)
        counts = torch.bincount(routes.flatten().long(),minlength=16*local)[rank*local:(rank+1)*local]
        placed_counts = torch.bincount(mapped_routes.flatten().long(),minlength=16*local)[rank*local:(rank+1)*local]
        local_out = args.output/f'rank_{rank:02d}'
        local_out.mkdir(parents=True,exist_ok=False)
        with torch.npu.stream(stream):
            buf.prepare(bs)
            baseline = buf._plan.kernels
            if args.eplb_static_placement:
                candidate = baseline
                library,trace = candidate.lib,None
                mapped_idx = buf.topk_idx.clone()
                mapped_idx[:bs].copy_(mapped_routes[rank])
            elif candidate_mode:
                import copy
                candidate = copy.copy(baseline)
                candidate.projection_mode = args.epilogue_mode
                candidate.gmm_prefetch, candidate.combine_mode = args.gmm_prefetch, args.combine_mode
                candidate.gmm_activation_prefetch = args.gmm_activation_prefetch
                library = _compile(True,fused=True,decode_unroll=args.decode_unroll,gmm_stages=args.gmm_stages,
                                   projection_mode=args.epilogue_mode,gmm_prefetch=args.gmm_prefetch,
                                   combine_mode=args.combine_mode,gmm_activation_prefetch=args.gmm_activation_prefetch,
                                   coalesced_scales=args.coalesced_scales)
                candidate.lib = library
                for name in ('route','smooth_dispatch','pack_dispatch','send','map','move','combine',
                             'gmm','static_epilogue','static_quant','quant','decode','reduce'):
                    original = getattr(baseline.lib,'liquid_'+name)
                    function = getattr(library,'liquid_'+name)
                    function.argtypes, function.restype = original.argtypes, original.restype
                trace = None
            else:
                trace = megamoe.PipelineTrace.create(buf,cores=args.trace_cores,detail=args.trace_detail,
                                                     scalar_only=args.trace_scalar_only)
                library = trace.lib
            def read_trace():
                records,error=[],None
                try:
                    records=trace.read(rank)
                except (ValueError,RuntimeError) as failure:
                    error=str(failure)
                errors=gather(error)
                if any(error is not None for error in errors):
                    raise ValueError('Collective trace read failed: '+repr(errors))
                return records
            buf.topk_idx[:bs].copy_(routes[rank])
            buf.topk_weights[:bs].copy_(probs)
            x = act.to(device)
            outputs = {arm: torch.empty_like(x) for arm in ('off','on')}
            stats = {arm:torch.zeros(local,dtype=torch.int32,device=device) for arm in ('off','on')}
            a = torch.full((4096,4096),0.01,dtype=torch.float16,device=device)
            for _ in range(20):
                product = a@a
            del a,product
            megamoe.int8_int4_mega_moe(outputs['off'],weights,buf,x=x,cumulative_local_expert_recv_stats=stats['off'])
            expected = outputs['off'].cpu().clone()
            check(torch.equal(stats['off'].cpu().long(),counts) and torch.isfinite(expected).all() and expected.any(),
                  'Eager output finite/nonzero and expert counts')
            if args.trace_static_placement:
                weights = placed_weights
                buf.topk_idx[:bs].copy_(mapped_routes[rank])
                megamoe.int8_int4_mega_moe(outputs['off'],weights,buf,x=x)
                check(torch.equal(outputs['off'].cpu(),expected),'Placed eager equals original logical output')
            if args.eplb_static_placement:
                with bind_routes(buf,mapped_idx):
                    megamoe.int8_int4_mega_moe(outputs['on'],placed_weights,buf,x=x,
                                             cumulative_local_expert_recv_stats=stats['on'])
                check(torch.equal(outputs['on'].cpu(),expected) and torch.equal(stats['on'].cpu().long(),placed_counts),
                      'Static placement eager output and physical expert counts exact')
            if trace is not None:
                baseline.quantize_into(x,weights.w1.smooth,buf.x[:bs],buf.x_sf[:bs])
                megamoe.int8_int4_mega_moe(outputs['off'],weights,buf)
                prequantized = outputs['off'].cpu().clone()
                trace.reset()
                megamoe.int8_int4_mega_moe(outputs['on'],weights,buf,pipeline_trace=trace)
                check(torch.equal(outputs['on'].cpu(),prequantized),'Prequantized OFF=ON exact')
                read_trace()
            for _ in range(4):
                megamoe.int8_int4_mega_moe(outputs['off'],weights,buf,x=x)
            graphs = {}
            for arm in ('off','on'):
                graph = torch.npu.NPUGraph()
                bound = mapped_idx if args.eplb_static_placement and arm == 'on' else buf.topk_idx
                with bind_routes(buf,bound):
                    if args.eplb_static_placement and arm == 'on':
                        # The plan requires the exact capture arguments warmed.
                        megamoe.int8_int4_mega_moe(outputs[arm],placed_weights,buf,x=x)
                        check(torch.equal(outputs[arm].cpu(),expected),'Placement capture warm-up exact')
                    with torch.npu.graph(graph,stream=stream):
                        if arm == 'off':
                            megamoe.int8_int4_mega_moe(outputs[arm],weights,buf,x=x,
                                cumulative_local_expert_recv_stats=stats[arm] if args.eplb_static_placement else None)
                        elif args.eplb_static_placement:
                            megamoe.int8_int4_mega_moe(outputs[arm],placed_weights,buf,x=x,
                                                     cumulative_local_expert_recv_stats=stats[arm])
                        elif candidate_mode:
                            buf._plan.kernels = candidate
                            try:
                                megamoe.int8_int4_mega_moe(outputs[arm],weights,buf,x=x)
                            finally:
                                buf._plan.kernels = baseline
                        else:
                            megamoe.int8_int4_mega_moe(outputs[arm],weights,buf,x=x,pipeline_trace=trace)
                graphs[arm] = graph
            for _ in range(12):
                for arm in ('off','on','on','off'):
                    graphs[arm].replay()
            stream.synchronize()
            for arm in ('off','on'):
                check(torch.equal(outputs[arm].cpu(),expected),'Warm graph output '+arm)
            samples,orders,collected = [],[],[]
            for block in range(args.blocks):
                order = ('off','on','on','off') if block%2 == 0 else ('on','off','off','on')
                events = [(torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)) for _ in order]
                stream.synchronize()
                dist.barrier(group=control)
                # Queue the entire measured window while fixed warm work is
                # executing. No host barrier/check is inserted in that window.
                for _ in range(args.block_warmup):
                    graphs['off'].replay()
                if trace is not None:
                    trace.reset()
                for output in outputs.values():
                    output.fill_(float('nan'))
                if args.eplb_static_placement:
                    for stat in stats.values():
                        stat.zero_()
                for arm,(start,stop) in zip(order,events):
                    start.record(stream)
                    graphs[arm].replay()
                    stop.record(stream)
                stream.synchronize()
                elapsed = [float(start.elapsed_time(stop))*1000 for start,stop in events]
                samples.append(elapsed)
                orders.append(order)
                for arm in ('off','on'):
                    check(torch.equal(outputs[arm].cpu(),expected),'Measured graph output '+arm)
                    if args.eplb_static_placement:
                        target = counts if arm == 'off' else placed_counts
                        check(torch.equal(stats[arm].cpu().long(),target*order.count(arm)),
                              'Measured physical expert counts '+arm)
                if trace is not None and block >= args.blocks-args.collect_blocks:
                    records = read_trace()
                    last_on = max(j for j,arm in enumerate(order) if arm == 'on')
                    collected.append(dict(block=block,arm_index=last_on,elapsed_us=elapsed[last_on],records=records))
            del graphs,graph
        identity = dict(rank=rank,case=args.case,bs=bs,capacity=512,schedule='static',backend=buf.last_launched_backend,
                        trace_cores=args.trace_cores,weight_sha256=identities,input_sha256=digest(act),
                        trace_detail=args.trace_detail,decode_unroll=args.decode_unroll,gmm_stages=args.gmm_stages,
                        trace_scalar_only=args.trace_scalar_only,
                        gmm_prefetch=args.gmm_prefetch,combine_mode=args.combine_mode,
                        gmm_activation_prefetch=args.gmm_activation_prefetch,
                        coalesced_scales=args.coalesced_scales,
                        eplb_static_placement=args.eplb_static_placement,hot_multiplier_x2=args.hot_multiplier_x2,
                        trace_static_placement=args.trace_static_placement,
                        expert_movement=args.expert_movement,
                        placement=placement_identity,
                        placed_routes_sha256=digest(mapped_routes),
                        epilogue_mode=args.epilogue_mode if candidate_mode else baseline.projection_mode,
                        off_projection_mode=baseline.projection_mode,
                        on_projection_mode=candidate.projection_mode if candidate_mode else trace.kernels.projection_mode,
                        routes_sha256=digest(routes),route_weights_sha256=digest(probs),output_sha256=digest(expected),
                        off_library=buf._runtime.kernels.lib._name,on_library=library._name,
                        off_sha256=hashlib.sha256(Path(buf._runtime.kernels.lib._name).read_bytes()).hexdigest(),
                        on_sha256=hashlib.sha256(Path(library._name).read_bytes()).hexdigest(),
                        torch=torch.__version__,torch_npu=torch_npu.__version__,
                        device=torch.npu.get_device_name(device),topology_sha256=os.getenv('PHASE1_TOPOLOGY_SHA256'),
                        block_warmup=args.block_warmup,
                        verification=('Static relocation: eager, warm graph and every measured block outputs/counts exact'
                            if args.eplb_static_placement else 'migration synthetic Golden separately; dense fixture counts and OFF=ON exact'),
                        timing='Complete forward; placement/movement/reset/read/host collectives outside events')
        write(local_out/'manifest.json',identity)
        write(local_out/'samples.json',dict(rank=rank,orders=orders,samples_us=samples,collected=collected))
        write(local_out/'completed.json',dict(rank=rank,success=True))
        ranks = gather(dict(rank=rank,samples=samples,orders=orders,collected=collected,identity=identity))
        if rank == 0:
            result = overhead({r['rank']:r['samples'] for r in ranks},orders)
            assert all(r['orders']==orders for r in ranks)
            assert len({r['identity']['off_sha256'] for r in ranks}) == 1
            assert len({r['identity']['on_sha256'] for r in ranks}) == 1
            result['manifests'] = [r['identity'] for r in ranks]
            result['trace_cores'] = args.trace_cores
            result['experiment_kind'] = ('static_eplb_performance' if args.eplb_static_placement else
                                         'coalesced_scale_performance' if args.coalesced_scales else
                                         'combine_performance' if args.combine_mode != 'baseline' else
                                         'gmm_activation_prefetch_performance' if args.gmm_activation_prefetch else
                                         'gmm_input_prefetch_performance' if args.gmm_prefetch else
                                         'epilogue_performance' if args.epilogue_mode != 'baseline' else
                                         'gmm_performance') if candidate_mode else (
                                             'static_eplb_trace_overhead' if args.trace_static_placement else 'trace_overhead')
            if candidate_mode:
                result['candidate_faster'] = all(v < 1 for v in (*result['ratios'].values(),
                                                                *result['direction_p50_ratios'].values()))
                del result['passes_1pct']
                write(args.output/'comparison.json',result)
                print(json.dumps(dict(candidate_faster=result['candidate_faster'],stats=result['arm_stats'],
                                      ratios=result['ratios'],output=str(args.output))),flush=True)
                dist.barrier(group=control)
                return
            write(args.output/'overhead.json',result)
            traces = []
            for t in range(args.collect_blocks):
                round_rows = [r['collected'][t] for r in ranks]
                slowest = max(range(16),key=lambda r:round_rows[r]['elapsed_us'])
                records = [e for row in round_rows for e in row['records']]
                block = round_rows[0]['block']
                write(args.output/f'trace_block_{block:03d}.json',chrome_trace(records))
                traces.append(dict(block=block,slowest_rank=slowest,elapsed_us=round_rows[slowest]['elapsed_us'],records=records))
            write(args.output/'pipeline.json',dict(case=args.case,bs=bs,trace_cores=args.trace_cores,rounds=traces,
                                                  cycle_hz=1_000_000_000,cross_rank_clock_aligned=False))
            print(json.dumps(dict(pass_1pct=result['passes_1pct'],stats=result['arm_stats'],ratios=result['ratios'],
                                  output=str(args.output)),allow_nan=False),flush=True)
        dist.barrier(group=control)
    finally:
        if buf is not None:
            buf.destroy()
        dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
    # Collect graph/closure cycles while API warning functions are still live.
    import gc
    gc.collect()
