"""Cold-cache EP16 fragment ABBA with same-stream A5 graph preparation.

The endpoint is release-to-completion, including stream launch gaps. Keep this
separate from the profiler's true operator span and final acceptance status.
"""
import argparse
import contextlib
import copy
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=('case3','case4'),required=True)
    parser.add_argument('--bs',type=int,nargs='+',default=[1,448])
    parser.add_argument('--load',choices=('balanced','p99','both'),default='both')
    parser.add_argument('--arms',choices=('baseline','fragment','abba','baab'),default='abba')
    parser.add_argument('--trace',action='store_true',help='Independent instrumented fragment diagnostic only')
    parser.add_argument('--static-shape',action='store_true',help='Compile both arms for each complete case/BS shape')
    parser.add_argument('--profile',action='store_true',help='Collect an independent NPU task timeline for every arm')
    parser.add_argument('--dispatch-overlap',action='store_true',help='Candidate streams dispatch/gather inside fragment MIX')
    parser.add_argument('--dispatch-gather-rows',type=int,choices=(1,8),default=1,help='Contiguous gather stripe size in streaming dispatch')
    parser.add_argument('--dispatch-half-producer',action='store_true',help='Two AIV K128 producers with cooperative readiness checks')
    parser.add_argument('--dispatch-half-quantum',type=int,choices=(1,4,16),default=1,help='Maximum cooperative weight groups per scheduling turn')
    parser.add_argument('--replays',type=int,default=8)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.replays < 5 or any(not 1 <= bs <= 512 for bs in args.bs):
        parser.error('Need >=5 replays and BS in 1..512')
    if args.trace and args.arms != 'fragment':
        parser.error('Trace is a separate fragment-only diagnostic; use --arms fragment')
    if args.profile and args.trace:
        parser.error('Profiler is a separate diagnostic without fragment timers')
    if args.static_shape and args.trace:
        parser.error('Fragment scalar tracing and full fixed-shape generation are separate variants')
    if args.dispatch_gather_rows != 1 and (not args.dispatch_overlap or args.trace):
        parser.error('Gather rows 8 requires streaming dispatch without scalar tracing')
    if args.dispatch_half_producer and (not args.dispatch_overlap or args.trace):
        parser.error('Half producer requires streaming dispatch without scalar tracing')
    if args.dispatch_half_quantum != 1 and not args.dispatch_half_producer:
        parser.error('Nondefault half quantum requires a half producer')
    import torch
    import torch_npu
    import torch.distributed as dist
    from deep_ep_experimental.megamoe import IntWeightSpec,SymmBuffer,prepare_int8_int4_weights,int8_int4_mega_moe
    from deep_ep_experimental.megamoe.int4_runtime import SHAPES
    from deep_ep_experimental.megamoe.int4_native import _compile
    from deep_ep_experimental.megamoe.int4_acceptance import make_routes,route_profile,summarize
    from deep_ep_experimental.megamoe.int4_acceptance_clock import ClockAlign
    from moe_comm_bench.cache.l2 import L2CacheFlusher
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests/w4a8'))
    from liquid_ep16 import projection,reference,digest

    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device(f'npu:{rank}')
    dist.init_process_group('hccl')
    control = dist.new_group(backend='gloo')
    local_out = args.output/f'rank_{rank:02d}'
    local_out.mkdir(parents=True,exist_ok=False)
    buf = None
    try:
        h,i,local = SHAPES[args.case]
        w1,ref1 = projection(2*i,h,local,rank,100)
        w2,ref2 = projection(h,i,local,rank,200)
        m1 = 0.5+torch.arange(h).remainder(13).float()/16
        m2 = 0.5+torch.arange(i).remainder(17).float()/16
        weights = prepare_int8_int4_weights(w1,w2,
            spec1=IntWeightSpec.liquid256(0,'fc1'),spec2=IntWeightSpec.liquid256(0,'fc2'),
            smooth1=m1.npu(),smooth2=m2.npu())
        del w1,w2
        os.environ['DEEPEP_MEGAMOE_FRAGMENT_OVERLAP'] = '0'
        buf = SymmBuffer(dist.group.WORLD,16*local,512,8,h,i,mma_type='int8xint4',
                         quant_spec=weights.spec,schedule='static',control_group=control)
        stream = buf._runtime.stream
        baseline = buf._runtime.kernels
        candidate = copy.copy(baseline)
        if args.arms != 'baseline':
            candidate.lib = _compile(True,fused=True,fragment_overlap=True,dispatch_overlap=args.dispatch_overlap,
                                     dispatch_gather_rows=args.dispatch_gather_rows,dispatch_half_producer=args.dispatch_half_producer,
                                     dispatch_half_quantum=args.dispatch_half_quantum)
            candidate.fragment_overlap = True
            candidate.dispatch_overlap = args.dispatch_overlap
            candidate.dispatch_gather_rows = args.dispatch_gather_rows
            candidate.dispatch_half_producer = args.dispatch_half_producer
            candidate.dispatch_half_quantum = args.dispatch_half_quantum
            for name in ('route','smooth_dispatch','pack_dispatch','send','map','move','combine',
                         'gmm','static_epilogue','static_quant','quant','decode','reduce'):
                old,new = getattr(baseline.lib,'liquid_'+name),getattr(candidate.lib,'liquid_'+name)
                new.argtypes,new.restype = old.argtypes,old.restype
        dynamic_baseline,dynamic_candidate = baseline,candidate
        arms = {'baseline':[False],'fragment':[True],'abba':[False,True,True,False],
                'baab':[True,False,False,True]}[args.arms]
        props = torch.npu.get_device_properties(rank)
        with torch.npu.stream(stream):
            l2 = L2CacheFlusher('/data03/rrh/code/rrh-alt-ep32-20261210/moe-comm-bench/kernels/cache_flush/build/libspot_cache_flush.so',
                                device,l2_bytes=props.L2_cache_size,aic_count=props.cube_core_num)
            align = ClockAlign(buf,control)
            calibration = align.calibrate()
            write(local_out/'environment.json',dict(rank=rank,torch=torch.__version__,torch_npu=torch_npu.__version__,
                device=torch.npu.get_device_name(rank),stream=stream.npu_stream,l2=l2.metadata(),
                l2_addresses=[t.data_ptr() for t in (l2.source,l2.destination,l2.cmo)],calibration=calibration,
                standard_sha256=hashlib.sha256((Path(__file__).parents[1]/'docs/acceptance-standard-snapshot.md').read_bytes()).hexdigest(),
                baseline_library=baseline.lib._name,candidate_library=candidate.lib._name,
                dispatch_overlap=args.dispatch_overlap,
                dispatch_gather_rows=args.dispatch_gather_rows,
                dispatch_half_producer=args.dispatch_half_producer,
                dispatch_half_quantum=args.dispatch_half_quantum,
                diagnostic_only=args.trace or args.profile,
                superkernel=False,static_kernel='Dedicated full-shape binary per case/BS' if args.static_shape else
                    'Candidate H/I template fixed; complete baseline static-shape audit pending',
                measurement='A5 release to same-stream completion; includes launch gaps',
                acceptance='待验收：真实算子 span 与完整 StaticKernel 证据未完成'))
            for bs in args.bs:
                if args.static_shape:
                    shape = (h,i,local,bs)
                    baseline = dynamic_baseline.with_static_shape(shape)
                    candidate = dynamic_candidate.with_static_shape(shape) if args.arms != 'baseline' else baseline
                    write(local_out/f'{bs}-static-shape.json',dict(shape=shape,baseline_library=baseline.lib._name,
                        candidate_library=candidate.lib._name,shape_guards=True,
                        generated_source_manifests=[str(Path(k.lib._name).with_suffix('.sources')/'manifest.json')
                                                    for k in (baseline,candidate)]))
                for load in (('balanced','p99') if args.load == 'both' else (args.load,)):
                    routes = make_routes(bs,local,load,seed=20261217)
                    ids = torch.tensor(routes[rank],dtype=torch.int32)
                    profile = route_profile(routes,local)
                    rng = torch.Generator().manual_seed(20261217+rank*1009+bs)
                    x = torch.randn((bs,h),generator=rng).bfloat16()
                    probs = torch.randn((bs,8),generator=rng)/8
                    expected = reference(x,ids,probs,m1,m2,ref1,ref2)
                    device_x = x.npu()
                    y = torch.empty_like(device_x)
                    stats = torch.empty(local,dtype=torch.int32,device=device)
                    counts = torch.bincount(torch.tensor(routes).flatten().long(),minlength=16*local)[rank*local:(rank+1)*local]
                    write(local_out/f'{bs}-{load}-inputs.json',dict(bs=bs,load=load,profile=profile,
                        routes=routes[rank],input_sha256=digest(x),probability_sha256=digest(probs),reference_sha256=digest(expected)))
                    for arm,on in enumerate(arms):
                        buf.prepare(bs)
                        buf._plan.kernels = candidate if on else baseline
                        trace = None
                        if args.trace:
                            from deep_ep_experimental.megamoe.int4_fragment_trace import FragmentTrace,chrome_trace,overlaps
                            if args.dispatch_overlap:
                                from deep_ep_experimental.megamoe.int4_dispatch_trace import DispatchTrace
                                trace = DispatchTrace.create(buf)
                            else:
                                trace = FragmentTrace.create(buf)
                            buf._plan.kernels = trace.kernels
                            trace.reset()
                            write(local_out/f'{bs}-{load}-trace-environment.json',dict(
                                library=trace.lib._name,shape=list(trace.data.shape),diagnostic_only=True))
                        buf.topk_idx[:bs].copy_(ids)
                        buf.topk_weights[:bs].copy_(probs)
                        stats.zero_()
                        int8_int4_mega_moe(y,weights,buf,x=device_x,cumulative_local_expert_recv_stats=stats)
                        observed = y.cpu()
                        check = dict(output_sha256=digest(observed),mismatches=int((observed!=expected).sum()),
                                     stats_match=torch.equal(stats.cpu().long(),counts))
                        checks = align.gather(check)
                        write(local_out/f'{bs}-{load}-arm{arm}-accuracy.json',checks)
                        if any(c['mismatches'] or not c['stats_match'] for c in checks):
                            raise AssertionError('Independent EP16 integer reference or receive counts failed')
                        def reload_input():
                            rc = l2._cmo_fn(ctypes.c_void_p(device_x.data_ptr()),ctypes.c_size_t(device_x.numel()*device_x.element_size()),
                                            0,ctypes.c_void_p(torch.npu.current_stream(device).npu_stream))
                            if rc: raise RuntimeError(f'Activation CMO failed: {rc}')
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph,stream=stream):
                            l2()
                            reload_input()
                            align.icache()
                            align.sleep()
                            int8_int4_mega_moe(y,weights,buf,x=device_x)
                            align.finish()
                        stream.synchronize()
                        records = []
                        profiler = contextlib.nullcontext()
                        if args.profile:
                            from torch_npu.profiler import ProfilerActivity,profile as npu_profile,tensorboard_trace_handler,schedule
                            from torch_npu.profiler import _ExperimentalConfig,ProfilerLevel,AiCMetrics
                            profiler = npu_profile(activities=[ProfilerActivity.NPU],
                                schedule=schedule(wait=0,warmup=0,active=args.replays,repeat=1),
                                experimental_config=_ExperimentalConfig(profiler_level=ProfilerLevel.Level0,
                                    aic_metrics=AiCMetrics.AiCoreNone,data_simplification=False),
                                on_trace_ready=tensorboard_trace_handler(str(local_out/f'{bs}-{load}-arm{arm}-profiler'),
                                    worker_name=f'rank{rank:02d}',analyse_flag=True,async_mode=False))
                        with profiler:
                            for replay in range(args.replays):
                                ref = align.next_deadline()
                                graph.replay()
                                stream.synchronize()
                                records.append(dict(replay=replay,ranks=align.read_iteration(ref)))
                                write(local_out/f'{bs}-{load}-arm{arm}-raw.json',records)
                                if trace is not None:
                                    write(local_out/f'{bs}-{load}-arm{arm}-replay{replay}-trace-raw.json',trace.read(rank))
                                if args.profile: profiler.step()
                        span_summary = None
                        if args.profile:
                            from deep_ep_experimental.megamoe.int4_operator_span import operator_spans,read_table
                            tables = list((local_out/f'{bs}-{load}-arm{arm}-profiler').rglob('op_summary_*.csv'))
                            if len(tables) != 1: raise RuntimeError(f'Expected one CANN op summary, got {tables}')
                            spans = operator_spans(read_table(tables[0]),replays=args.replays)
                            write(local_out/f'{bs}-{load}-arm{arm}-operator-spans.json',dict(source=str(tables[0]),samples=spans))
                            all_spans = align.gather([span['operator_span_us'] for span in spans])
                            span_summary = summarize(all_spans)
                        correct = align.gather(torch.equal(y.cpu(),expected))
                        if trace is not None:
                            events = trace.read(rank)
                            write(local_out/f'{bs}-{load}-trace-raw.json',events)
                            write(local_out/f'{bs}-{load}-trace-chrome.json',chrome_trace(events))
                            if args.dispatch_overlap:
                                from deep_ep_experimental.megamoe.int4_dispatch_trace import dispatch_overlaps
                                overlap = dispatch_overlaps(events)
                            else:
                                overlap = overlaps(events)
                            write(local_out/f'{bs}-{load}-trace-overlap.json',overlap)
                            all_overlap = align.gather(overlap)
                            if rank == 0:
                                write(args.output/f'{bs}-{load}-trace-summary.json',all_overlap)
                        samples = [[record['ranks'][peer]['release_to_completion_us'] for record in records] for peer in range(16)]
                        report = dict(bs=bs,load=load,arm=arm,fragment=on,profile=profile,
                            dispatch_overlap=on and args.dispatch_overlap,
                            dispatch_gather_rows=args.dispatch_gather_rows if on else 1,
                            dispatch_half_producer=on and args.dispatch_half_producer,
                            dispatch_half_quantum=args.dispatch_half_quantum if on else 1,
                            diagnostic_only=args.trace or args.profile,static_shape=(h,i,local,bs) if args.static_shape else None,
                            baseline_library=baseline.lib._name,candidate_library=candidate.lib._name,
                            graph_correct=all(correct),summary=summarize(samples),
                            operator_span_summary=span_summary,
                            preparation=['L2 full read','D2D independent copy','CMO unrelated buffer','CMO activation only',
                                         '16384 NOPs','A5 deadline','MegaMoE','completion endpoint'],
                            acceptance='待验收：真实算子span与StaticKernel二进制证据需单独核验')
                        write(local_out/f'{bs}-{load}-arm{arm}-summary.json',report)
                        if not all(correct): raise AssertionError('Graph result failed after repeated replay')
                        if rank == 0: print(json.dumps(report,ensure_ascii=False),flush=True)
                        del graph
                        # Free per-arm graph arguments before the next capture.
                        buf._plan.graph_inputs.clear()
                        buf._graph_plans.clear()
                        gc.collect()
                    del device_x,y,stats
        dist.barrier(group=control)
        if rank == 0: print(json.dumps(dict(status='PASS',output=str(args.output),acceptance='待验收'),ensure_ascii=False),flush=True)
    except BaseException:
        write(local_out/'failure.json',dict(rank=rank,traceback=traceback.format_exc(),acceptance='未按范式验收'))
        raise
    finally:
        if buf is not None: buf.destroy()
        dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
