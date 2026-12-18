"""Frozen GPT scalar observations with independent cold-cache graph preparation.

The endpoint is release-to-completion, including stream launch gaps. Keep this
separate from the profiler's true operator span and final acceptance status.
"""
import argparse
import contextlib
import copy
import ctypes
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def write(path,value):
    payload=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if path.suffix=='.gz':
        with gzip.open(path,'wt',encoding='utf-8') as stream:stream.write(payload)
    else:path.write_text(payload)


def replay_with_clock(align,clocks,graph,stream,cadence,interval_us):
    reference,calibration = align.prepare_graph_replay(clocks,cadence=cadence,interval_us=interval_us)
    graph.replay()
    stream.synchronize()
    calls=[dict(call=index,retained=index>=3,reference_cycle=reference+index*interval_us*1000,
                deadline_address=clock.deadline.data_ptr(),
                ranks=clock.read_iteration(reference+index*interval_us*1000))
           for index,clock in enumerate(clocks)]
    return reference,calls,calibration


def prepare_scalar_timing(buf,shape):
    from deep_ep_experimental.megamoe.int4_gpt_timing import GptFragmentTrace
    trace = GptFragmentTrace.create(buf,shape)
    trace.reset()
    buf._plan.kernels = trace.kernels
    return trace


def configure_baseline(args):
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_OVERLAP'] = '1' if args.baseline_fragment else '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_BATCH'] = '4'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_PHASE_SPLIT'] = '1' if getattr(args,'baseline_phase_split',False) else '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_READY_CACHE'] = '1' if getattr(args,'baseline_ready_cache',False) else '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_PHASE0_CORES'] = str(getattr(args,'baseline_phase0_cores',19))
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_ROUTE_ADAPTIVE'] = '1' if getattr(args,'baseline_route_adaptive',False) else '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_ROUTE_SHORTCUT'] = '1' if getattr(args,'baseline_route_shortcut',False) else '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_ACTIVE_RESET'] = '1' if getattr(args,'baseline_active_reset',False) else '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_BOUNDED_RESET'] = '0'
    os.environ['DEEPEP_MEGAMOE_FRAGMENT_ACTIVATION_PREFETCH'] = '0'
    os.environ['DEEPEP_MEGAMOE_COMBINE_MODE'] = 'baseline'
    os.environ['DEEPEP_MEGAMOE_COMBINE_PREFETCH'] = '2'


def select_candidate(baseline,args,compiler):
    candidate = copy.copy(baseline)
    if args.arms != 'baseline':
        candidate.lib = compiler(True,fused=True,fragment_overlap=args.combine_mode == 'baseline',dispatch_overlap=args.dispatch_overlap,
                                 dispatch_gather_rows=args.dispatch_gather_rows,dispatch_half_producer=args.dispatch_half_producer,
                                 dispatch_half_quantum=args.dispatch_half_quantum,fragment_batch=args.fragment_batch,
                                 fragment_phase_split=getattr(args,'fragment_phase_split',False),
                                 fragment_ready_cache=getattr(args,'fragment_ready_cache',False),
                                 fragment_phase0_cores=getattr(args,'fragment_phase0_cores',19),
                                 fragment_route_adaptive=getattr(args,'fragment_route_adaptive',False),
                                 fragment_route_shortcut=getattr(args,'fragment_route_shortcut',False),
                                 fragment_active_reset=getattr(args,'fragment_active_reset',False),
                                 fragment_bounded_reset=getattr(args,'fragment_bounded_reset',False),
                                 fragment_activation_prefetch=getattr(args,'fragment_activation_prefetch',False),
                                 combine_mode=args.combine_mode,combine_prefetch=args.combine_prefetch)
        candidate.fragment_overlap = args.combine_mode == 'baseline'
        candidate.fragment_batch = args.fragment_batch
        candidate.fragment_phase_split = getattr(args,'fragment_phase_split',False)
        candidate.fragment_ready_cache = getattr(args,'fragment_ready_cache',False)
        candidate.fragment_phase0_cores = getattr(args,'fragment_phase0_cores',19)
        candidate.fragment_route_adaptive = getattr(args,'fragment_route_adaptive',False)
        candidate.fragment_route_shortcut = getattr(args,'fragment_route_shortcut',False)
        candidate.fragment_active_reset = getattr(args,'fragment_active_reset',False)
        candidate.fragment_bounded_reset = getattr(args,'fragment_bounded_reset',False)
        candidate.fragment_activation_prefetch = getattr(args,'fragment_activation_prefetch',False)
        candidate.combine_mode,candidate.combine_prefetch = args.combine_mode,args.combine_prefetch
        candidate.dispatch_overlap = args.dispatch_overlap
        candidate.dispatch_gather_rows = args.dispatch_gather_rows
        candidate.dispatch_half_producer = args.dispatch_half_producer
        candidate.dispatch_half_quantum = args.dispatch_half_quantum
        for name in ('route','smooth_dispatch','pack_dispatch','send','map','move','combine',
                     'gmm','static_epilogue','static_quant','quant','decode','reduce'):
            old,new = getattr(baseline.lib,'liquid_'+name),getattr(candidate.lib,'liquid_'+name)
            new.argtypes,new.restype = old.argtypes,old.restype
    return candidate


def arm_identity(baseline,candidate,on):
    selected = candidate if on else baseline
    return dict(fragment=selected.fragment_overlap,fragment_batch=selected.fragment_batch,
                fragment_phase_split=selected.fragment_phase_split,
                fragment_ready_cache=getattr(selected,'fragment_ready_cache',False),
                baseline_phase_split=baseline.fragment_phase_split,
                baseline_ready_cache=getattr(baseline,'fragment_ready_cache',False),
                fragment_phase0_cores=getattr(selected,'fragment_phase0_cores',19),
                fragment_route_adaptive=getattr(selected,'fragment_route_adaptive',False),
                fragment_route_shortcut=getattr(selected,'fragment_route_shortcut',False),
                fragment_active_reset=getattr(selected,'fragment_active_reset',False),
                fragment_bounded_reset=getattr(selected,'fragment_bounded_reset',False),
                fragment_activation_prefetch=getattr(selected,'fragment_activation_prefetch',False),
                baseline_active_reset=getattr(baseline,'fragment_active_reset',False),
                baseline_bounded_reset=getattr(baseline,'fragment_bounded_reset',False),
                baseline_route_shortcut=getattr(baseline,'fragment_route_shortcut',False),
                phase_cores_options=[[28,28],[17,11]] if getattr(selected,'fragment_route_adaptive',False) else
                    [[selected.fragment_phase0_cores,28-selected.fragment_phase0_cores]] if selected.fragment_phase_split else [[28,28]],
                phase_cores=[selected.fragment_phase0_cores,28-selected.fragment_phase0_cores] if selected.fragment_phase_split else [28,28],
                baseline_phase_cores=[baseline.fragment_phase0_cores,28-baseline.fragment_phase0_cores] if baseline.fragment_phase_split else [28,28],
                baseline_fragment=baseline.fragment_overlap,selected_library=selected.lib._name)


def suite_plan(args):
    loads = ['balanced', 'p90'] if args.load == 'both' else [args.load]
    groups = [dict(case=case, kind='performance', bs=args.bs, loads=loads) for case in args.cases]
    if args.diagnostics == 'case3' and 'case3' in args.cases:
        groups.append(dict(case='case3', kind='scalar', bs=args.bs, loads=loads))
    return dict(groups=groups,
                performance_cases=sum(len(g['bs'])*len(g['loads']) for g in groups if g['kind']=='performance'),
                scalar_scenarios=sum(len(g['bs'])*len(g['loads']) for g in groups if g['kind']=='scalar'),
                replays=args.replays, calls_per_replay=args.calls_per_replay,
                discard_first_calls_per_replay=3, distributed_initializations=1)


def execute_suite(groups, execute, context):
    """Execute every group in the caller's persistent process and context."""
    for group in groups:
        execute(group, context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',choices=('case3','case4'),default=['case3','case4'])
    parser.add_argument('--diagnostics',choices=('none','case3'),default='none',
                        help='Performance always runs; opt in to independent case3 scalar diagnostics')
    parser.add_argument('--dry-run',action='store_true',help='Print the complete scope without loading torch or occupying cards')
    parser.add_argument('--bs',type=int,nargs='+',choices=(1,448),default=[1,448])
    parser.add_argument('--load',choices=('balanced','p90','both'),default='both')
    parser.add_argument('--arms',choices=('baseline','fragment','abba','baab'),default='abba')
    parser.add_argument('--trace',action='store_true',help='Independent instrumented fragment diagnostic only')
    parser.add_argument('--scalar-timing',action='store_true',help='Instrument the current full-shape adaptive GPT kernel in a separate library')
    parser.add_argument('--static-shape',action='store_true',help='Compile both arms for each complete case/BS shape')
    parser.add_argument('--profile',action='store_true',help='Collect an independent NPU task timeline for every arm')
    parser.add_argument('--dispatch-overlap',action='store_true',help='Candidate streams dispatch/gather inside fragment MIX')
    parser.add_argument('--dispatch-gather-rows',type=int,choices=(1,8),default=1,help='Contiguous gather stripe size in streaming dispatch')
    parser.add_argument('--dispatch-half-producer',action='store_true',help='Two AIV K128 producers with cooperative readiness checks')
    parser.add_argument('--dispatch-half-quantum',type=int,choices=(1,4,16),default=1,help='Maximum cooperative weight groups per scheduling turn')
    parser.add_argument('--combine-mode',choices=('baseline','simd4'),default='baseline',help='Candidate final Combine math; SIMD4 keeps serial GMM scheduling')
    parser.add_argument('--combine-prefetch',type=int,choices=(2,4),default=2,help='Candidate Combine input banks')
    parser.add_argument('--fragment-batch',type=int,choices=(2,4),default=4,help='Candidate plain-fragment batch size')
    parser.add_argument('--fragment-phase-split',action='store_true',help='Independent GMM1/GMM2 physical core groups')
    parser.add_argument('--fragment-phase0-cores',type=int,choices=(17,19),default=19,help='GMM1 cores; GMM2 uses the remainder of 28')
    parser.add_argument('--fragment-ready-cache',action='store_true',help='Reuse successful fragment activation readiness on each AIC')
    parser.add_argument('--fragment-route-adaptive',action='store_true',help='Choose plain28 or cached17/11 from stable rank-local slot counts')
    parser.add_argument('--fragment-route-shortcut',action='store_true',help='Check the first stable slot before full adaptive scan')
    parser.add_argument('--fragment-active-reset',action='store_true',help='Reset current flag prefix with original allocated addresses')
    parser.add_argument('--fragment-bounded-reset',action='store_true',help='Use the 256-row fragment bound for flag reset; compare with frozen R24')
    parser.add_argument('--fragment-activation-prefetch',action='store_true',help='Issue the next K256 activation copy before consuming the current fragment group')
    parser.add_argument('--baseline-active-reset',action='store_true',help='Use frozen R24 active-prefix reset as A control')
    parser.add_argument('--baseline-route-adaptive',action='store_true',help='Use frozen R22 full-scan adaptive routing as A control')
    parser.add_argument('--baseline-route-shortcut',action='store_true',help='Use frozen R23 first-slot shortcut as A control')
    parser.add_argument('--baseline-fragment',action='store_true',help='Use batch4 plain-fragment as the same-field A control')
    parser.add_argument('--baseline-phase-split',action='store_true',help='Use original 19/9 fragment with ready cache disabled as A control')
    parser.add_argument('--baseline-ready-cache',action='store_true',help='Use R17 cached 19/9 as A control')
    parser.add_argument('--baseline-phase0-cores',type=int,choices=(17,19),default=19,help='Cached A-control phase0 physical cores')
    parser.add_argument('--replays',type=int,default=1)
    parser.add_argument('--calls-per-replay',type=int,default=8)
    parser.add_argument('--clock-interval-us',type=int,default=1_500_000)
    parser.add_argument('--clock-lead-us',type=int,default=1_500_000,help='Future A5 deadline margin for host preparation; original guard unchanged')
    parser.add_argument('--clock-calibration',choices=('run','replay'),default='replay',help='Refresh A5 calibration outside graph capture before each replay')
    parser.add_argument('--output',type=Path,required=True)
    parser.set_defaults(static_shape=True,profile=True,baseline_fragment=True,
                        baseline_phase_split=True,baseline_ready_cache=True,baseline_phase0_cores=17,
                        baseline_route_adaptive=True,baseline_route_shortcut=True,baseline_active_reset=True,
                        fragment_phase_split=True,fragment_ready_cache=True,fragment_phase0_cores=17,
                        fragment_route_adaptive=True,fragment_route_shortcut=True,fragment_active_reset=True)
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases) or len(set(args.bs)) != len(args.bs):
        parser.error('Duplicate cases or BS values would repeat scenarios')
    if args.replays<1 or args.calls_per_replay<=3:
        parser.error('Each replay must contain more than three calls')
    if not 1000<=args.clock_interval_us<=10_000_000:
        parser.error('Clock call interval must be 1000..10000000 us')
    if args.scalar_timing and not (args.static_shape and args.arms=='fragment' and
            args.fragment_route_adaptive and args.fragment_phase_split and args.fragment_ready_cache and
            args.fragment_phase0_cores==17 and args.fragment_active_reset and not args.dispatch_overlap and
            not args.fragment_activation_prefetch and not args.fragment_bounded_reset and not args.trace and
            args.combine_mode=='baseline'):
        parser.error('GPT scalar timing requires frozen fixed-shape adaptive17/11 active-reset fragment-only diagnostic')
    if args.fragment_activation_prefetch and not (args.fragment_route_adaptive and args.fragment_phase_split and
            args.fragment_ready_cache and args.fragment_phase0_cores == 17 and args.fragment_batch == 4 and
            not args.dispatch_overlap and not args.trace and args.combine_mode == 'baseline'):
        parser.error('Activation prefetch requires isolated adaptive cached17/11 batch4 fragments without tracing')
    if not 1000 <= args.clock_lead_us <= 10_000_000:
        parser.error('Clock lead must be 1000..10000000 us')
    if args.fragment_route_shortcut and not args.fragment_route_adaptive:
        parser.error('Route shortcut requires adaptive fragments')
    if args.baseline_route_shortcut and not args.baseline_route_adaptive:
        parser.error('Baseline route shortcut requires adaptive baseline')
    if args.baseline_active_reset and not args.baseline_fragment:
        parser.error('Active reset control requires baseline fragments')
    if args.fragment_active_reset and (args.dispatch_overlap or args.trace or args.combine_mode != 'baseline'):
        parser.error('Active reset requires plain fragments without dispatch or tracing')
    if args.fragment_bounded_reset:
        if not (args.fragment_active_reset and args.baseline_active_reset):
            parser.error('Bounded reset requires active reset in B and frozen R24 active reset in A')
        control = (args.baseline_phase_split,args.baseline_ready_cache,args.baseline_phase0_cores,
                   args.baseline_route_adaptive,args.baseline_route_shortcut,4)
        candidate = (args.fragment_phase_split,args.fragment_ready_cache,args.fragment_phase0_cores,
                     args.fragment_route_adaptive,args.fragment_route_shortcut,args.fragment_batch)
        if candidate != control:
            parser.error('Bounded reset requires identical A/B fragment options except the reset bound')
    if args.baseline_route_adaptive and not (args.baseline_fragment and args.baseline_phase_split and
            args.baseline_ready_cache and args.baseline_phase0_cores == 17):
        parser.error('Adaptive control requires cached17/11 baseline fragments')
    if args.fragment_route_adaptive and not (args.fragment_phase_split and args.fragment_ready_cache and
            args.fragment_phase0_cores == 17 and args.fragment_batch == 4 and not args.dispatch_overlap and not args.trace):
        parser.error('Route adaptive requires isolated cached17/11 batch4 fragments')
    if args.fragment_ready_cache and not args.fragment_phase_split:
        parser.error('Activation ready cache requires phase split')
    if args.baseline_phase0_cores != 19 and not (args.baseline_fragment and args.baseline_phase_split):
        parser.error('Nondefault baseline cores require phase split baseline')
    if args.baseline_phase_split and not args.baseline_fragment:
        parser.error('Phase-split control requires baseline fragment')
    if args.baseline_ready_cache and not (args.baseline_fragment and args.baseline_phase_split):
        parser.error('Ready-cache control requires baseline fragment and baseline phase split')
    if args.fragment_phase0_cores != 19 and not args.fragment_phase_split:
        parser.error('Nondefault phase-0 cores require phase split')
    if any(not 1 <= bs <= 512 for bs in args.bs):
        parser.error('Need BS in 1..512')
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
    if args.combine_mode != 'baseline' and (args.dispatch_overlap or args.trace):
        parser.error('Combine candidate requires serial scheduling without scalar tracing')
    if args.combine_prefetch == 4 and args.combine_mode != 'simd4':
        parser.error('Four-row prefetch requires SIMD4 Combine')
    if (args.fragment_batch != 4 or args.baseline_fragment) and (args.trace or args.dispatch_overlap or args.combine_mode != 'baseline'):
        parser.error('Batch comparison requires plain fragments without trace, dispatch or Combine variants')
    if args.fragment_phase_split and (args.fragment_batch != 4 or args.trace or args.dispatch_overlap or args.combine_mode != 'baseline'):
        parser.error('Phase split requires plain batch4 fragments')
    plan = suite_plan(args)
    if args.dry_run:
        print(json.dumps(plan))
        return
    import torch
    import torch_npu
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    control = dist.new_group(backend='gloo')
    status = dict(plan=plan,completed_groups=[],rank_processes=[],state='running',
                  session=os.environ.get('MEGAMOE_SUITE_SESSION'),distributed_initializations=1)
    peers = [None] * dist.get_world_size()
    dist.all_gather_object(peers,dict(rank=rank,pid=os.getpid()),group=control)
    status['rank_processes'] = peers
    output_created = False
    try:
        if rank == 0:
            args.output.mkdir(parents=True,exist_ok=False)
            output_created = True
            write(args.output/'suite-status.json',status)
        dist.barrier(group=control)
        def execute(group, context):
            selected = copy.copy(args)
            selected.case = group['case']
            selected.bs = group['bs']
            selected.scalar_timing = group['kind'] == 'scalar'
            selected.arms = 'fragment' if selected.scalar_timing else args.arms
            selected.output = args.output/group['kind']/group['case']
            if rank == 0:
                print('SUITE_GROUP_BEGIN',json.dumps(group),flush=True)
            run_model(selected,rank,context)
            gc.collect()
            torch.npu.empty_cache()
            status['completed_groups'].append(group)
            if rank == 0:
                write(args.output/'suite-status.json',status)
                print('SUITE_GROUP_END',json.dumps(group),flush=True)
        execute_suite(plan['groups'],execute,control)
        status['state'] = 'complete'
    except BaseException:
        status['state'] = 'failed'
        status['traceback'] = traceback.format_exc()
        raise
    finally:
        if rank == 0 and output_created:
            write(args.output/'suite-status.json',status)
        dist.destroy_process_group(control)
        dist.destroy_process_group()


def run_model(args,rank,control):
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

    device = torch.device(f'npu:{rank}')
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
        configure_baseline(args)
        buf = SymmBuffer(dist.group.WORLD,16*local,512,8,h,i,mma_type='int8xint4',
                         quant_spec=weights.spec,schedule='static',control_group=control)
        stream = buf._runtime.stream
        baseline = buf._runtime.kernels
        candidate = select_candidate(baseline,args,_compile)
        dynamic_baseline,dynamic_candidate = baseline,candidate
        arms = {'baseline':[False],'fragment':[True],'abba':[False,True,True,False],
                'baab':[True,False,False,True]}[args.arms]
        props = torch.npu.get_device_properties(rank)
        with torch.npu.stream(stream):
            l2 = L2CacheFlusher('/data03/rrh/code/rrh-alt-ep32-20261210/moe-comm-bench/kernels/cache_flush/build/libspot_cache_flush.so',
                                device,l2_bytes=props.L2_cache_size,aic_count=props.cube_core_num)
            align = ClockAlign(buf,control,lead_us=args.clock_lead_us)
            calibration = align.calibrate()
            write(local_out/'environment.json',dict(rank=rank,torch=torch.__version__,torch_npu=torch_npu.__version__,
                device=torch.npu.get_device_name(rank),stream=stream.npu_stream,l2=l2.metadata(),
                l2_addresses=[t.data_ptr() for t in (l2.source,l2.destination,l2.cmo)],calibration=calibration,
                clock_lead_us=args.clock_lead_us,
                replays=args.replays,calls_per_replay=args.calls_per_replay,discard_first_calls_per_replay=3,
                clock_interval_us=args.clock_interval_us,
                standard_sha256=hashlib.sha256((Path(__file__).parents[1]/'docs/acceptance-standard-snapshot.md').read_bytes()).hexdigest(),
                baseline_library=baseline.lib._name,candidate_library=candidate.lib._name,
                dispatch_overlap=args.dispatch_overlap,
                dispatch_gather_rows=args.dispatch_gather_rows,
                dispatch_half_producer=args.dispatch_half_producer,
                dispatch_half_quantum=args.dispatch_half_quantum,
                combine_mode=args.combine_mode,combine_prefetch=args.combine_prefetch,
                baseline_fragment=args.baseline_fragment,fragment_batch=args.fragment_batch,
                fragment_phase_split=args.fragment_phase_split,
                fragment_ready_cache=args.fragment_ready_cache,
                baseline_phase_split=args.baseline_phase_split,
                baseline_ready_cache=getattr(baseline,'fragment_ready_cache',False),
                fragment_phase0_cores=candidate.fragment_phase0_cores,
                fragment_route_adaptive=getattr(candidate,'fragment_route_adaptive',False),
                fragment_route_shortcut=getattr(candidate,'fragment_route_shortcut',False),
                fragment_active_reset=getattr(candidate,'fragment_active_reset',False),
                fragment_bounded_reset=getattr(candidate,'fragment_bounded_reset',False),
                fragment_activation_prefetch=getattr(candidate,'fragment_activation_prefetch',False),
                baseline_active_reset=getattr(baseline,'fragment_active_reset',False),
                baseline_bounded_reset=getattr(baseline,'fragment_bounded_reset',False),
                baseline_route_shortcut=getattr(baseline,'fragment_route_shortcut',False),
                baseline_route_adaptive=getattr(baseline,'fragment_route_adaptive',False),
                baseline_phase_cores=[baseline.fragment_phase0_cores,28-baseline.fragment_phase0_cores] if baseline.fragment_phase_split else [28,28],
                candidate_phase_cores=[candidate.fragment_phase0_cores,28-candidate.fragment_phase0_cores] if candidate.fragment_phase_split else [28,28],
                clock_calibration=args.clock_calibration,
                diagnostic_only=args.trace or args.profile or args.scalar_timing,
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
                for load in (('balanced','p90') if args.load == 'both' else (args.load,)):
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
                        if args.scalar_timing:
                            from deep_ep_experimental.megamoe.int4_fragment_trace import chrome_trace,overlaps
                            trace = prepare_scalar_timing(buf,(h,i,local,bs))
                            write(local_out/f'{bs}-{load}-trace-environment.json',dict(
                                library=trace.lib._name,normal_library=trace.normal_library,
                                shape=list(trace.data.shape),static_shape=[h,i,local,bs],diagnostic_only=True,
                                semantics='Scalar observation envelopes; weight submit is not engine busy time'))
                        elif args.trace:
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
                        clocks=[align]+[ClockAlign(buf,control,lead_us=args.clock_lead_us)
                                        for _ in range(args.calls_per_replay-1)]
                        trace_snapshots=[torch.empty_like(trace.data) for _ in clocks] if trace is not None else []
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph,stream=stream):
                            for call,clock in enumerate(clocks):
                                if trace is not None:trace.reset()
                                l2()
                                reload_input()
                                clock.icache()
                                clock.sleep()
                                int8_int4_mega_moe(y,weights,buf,x=device_x)
                                clock.finish()
                                if trace is not None:trace_snapshots[call].copy_(trace.data)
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
                                ref,calls,recalibration = replay_with_clock(align,clocks,graph,stream,args.clock_calibration,args.clock_interval_us)
                                calibration_name = None
                                if recalibration is not None:
                                    calibration_name = f'{bs}-{load}-arm{arm}-replay{replay}-clock-calibration.json'
                                    write(local_out/calibration_name,dict(replay=replay,arm=arm,bs=bs,load=load,
                                        rank=rank,reference_cycle=ref,deadline_address=align.deadline.data_ptr(),
                                        calls_per_replay=args.calls_per_replay,clock_interval_us=args.clock_interval_us,
                                        call_deadline_addresses=[clock.deadline.data_ptr() for clock in clocks],
                                        calibration=recalibration))
                                records.append(dict(replay=replay,calls=calls,clock_calibration=args.clock_calibration,
                                    calibration_file=calibration_name,deadline_address=align.deadline.data_ptr()))
                                write(local_out/f'{bs}-{load}-arm{arm}-raw.json',records)
                                if trace is not None:
                                    original=trace.data
                                    for call,data in enumerate(trace_snapshots):
                                        trace.data=data
                                        write(local_out/f'{bs}-{load}-arm{arm}-replay{replay}-call{call}-trace-raw.json.gz',trace.read(rank))
                                    trace.data=original
                                if args.profile: profiler.step()
                        span_summary = None
                        if args.profile:
                            from deep_ep_experimental.megamoe.int4_operator_span import operator_spans,read_table
                            tables = list((local_out/f'{bs}-{load}-arm{arm}-profiler').rglob('op_summary_*.csv'))
                            if len(tables) != 1: raise RuntimeError(f'Expected one CANN op summary, got {tables}')
                            spans = operator_spans(read_table(tables[0]),replays=args.replays,calls_per_replay=args.calls_per_replay)
                            write(local_out/f'{bs}-{load}-arm{arm}-operator-spans.json',dict(source=str(tables[0]),samples=spans))
                            all_spans = align.gather([span['operator_span_us'] for span in spans])
                            span_summary = summarize(all_spans,calls_per_replay=args.calls_per_replay)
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
                        samples = [[call['ranks'][peer]['release_to_completion_us'] for record in records for call in record['calls']]
                                   for peer in range(16)]
                        report = dict(bs=bs,load=load,arm=arm,candidate=on,**arm_identity(baseline,candidate,on),profile=profile,
                            clock_calibration=args.clock_calibration,
                            replays=args.replays,calls_per_replay=args.calls_per_replay,discard_first_calls_per_replay=3,
                            clock_interval_us=args.clock_interval_us,discard_granularity='call within each replay',
                            combine_mode=args.combine_mode if on else 'baseline',
                            combine_prefetch=args.combine_prefetch if on else 2,
                            dispatch_overlap=on and args.dispatch_overlap,
                            dispatch_gather_rows=args.dispatch_gather_rows if on else 1,
                            dispatch_half_producer=on and args.dispatch_half_producer,
                            dispatch_half_quantum=args.dispatch_half_quantum if on else 1,
                            diagnostic_only=args.trace or args.profile or args.scalar_timing,static_shape=(h,i,local,bs) if args.static_shape else None,
                            baseline_library=baseline.lib._name,candidate_library=candidate.lib._name,
                            graph_correct=all(correct),summary=summarize(samples,calls_per_replay=args.calls_per_replay),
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


if __name__ == '__main__':
    main()
