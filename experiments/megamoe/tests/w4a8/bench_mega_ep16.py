"""EP16 DC/Mega acceptance, Liquid W4A8 GroupSize=64. Run bash scripts/run_mega_ep16.sh --full for the 128-point P99 sweep."""

import argparse
import csv
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import zipfile

import torch
import torch.distributed as dist
import torch_npu
from moe_comm_bench.cache.icache import ICacheFlusher
from moe_comm_bench.cache.l2 import L2CacheFlusher, L2InputPrefetcher
from moe_comm_bench.clock_align import ClockAlign
from moe_comm_bench.paths import DEFAULT_CACHE_FLUSH_LIB
from moe_comm_bench.routing import RouteConfig, allocate_weighted_routes, make_ref_balanced_expert_ids
from moe_comm_bench.runner import build_runner, profile_runner

import deep_ep_experimental.megamoe as current
from liquid_ep16 import SHAPES, digest, projection, reference

WORLD = 16
TOPK = 8
CALLS = 23
DISCARD = 3
QUICK_BATCHES = (1, 448)
FULL_BATCHES = (*range(1, 17), *range(32, 513, 32))
TARGETS = {'p90': (1.475, 0.318, 0.794), 'p99': (1.7, 0.514, 0.875)}


def spread(rows, slots):
    count, extra = divmod(rows, slots)
    return [count + (i < extra) for i in range(slots)]


def quotas_for_load(bs, local, load):
    peak_ratio, hot_share, top_share = TARGETS[load]
    total = WORLD * bs * TOPK
    peak = round(peak_ratio * bs * TOPK)
    hottest = round(hot_share * peak)
    quotas = [hottest, *spread(peak - hottest, local - 1)]
    other_ranks = spread(total - peak, WORLD - 1)
    top = round(0.2 * WORLD * local)
    target = round(top_share * total)
    if bs == 1:
        # Each additional pair moves one row into the top fifth. With 640
        # experts the top 128 slots already cover all 128 rows.
        pairs = max(0, target - top - (hottest - 1))
        for rows, count in zip(other_ranks, spread(pairs, WORLD - 1), strict=True):
            quotas.extend([2] * count + spread(rows - 2 * count, local - count))
    else:
        slots = spread(top - 1, WORLD - 1)
        for rows, count, hot in zip(other_ranks, slots, spread(target - hottest, WORLD - 1), strict=True):
            quotas.extend(spread(hot, count) + spread(rows - hot, local - count))
    return quotas


def routes(bs, local, load):
    experts = WORLD * local
    if load == 'balanced':
        ids = make_ref_balanced_expert_ids(bs, WORLD, experts, TOPK, seed=20261014)
    else:
        quotas = quotas_for_load(bs, local, load)
        config = RouteConfig(world_size=WORLD, num_logical_experts=experts, slots_per_rank=local,
                             topk=TOPK, placement=torch.arange(experts).view(WORLD, local).tolist(),
                             expert_weights=quotas, source_token_counts=[bs] * WORLD, seed=20261207 + bs)
        ids = allocate_weighted_routes(config)
        assert torch.bincount(ids.flatten(), minlength=experts).tolist() == quotas
    assert ids.shape == (WORLD, bs, TOPK) and (ids.sort().values.diff() > 0).all()
    counts = torch.bincount(ids.flatten(), minlength=experts).view(WORLD, local)
    rows = counts.sum(1)
    if load == 'balanced':
        assert rows.tolist() == [bs * TOPK] * WORLD
    profile = dict(rows=rows.tolist(), peak_mean=rows.max().item() / (bs * TOPK),
                   hot_share=(counts.amax(1).double() / rows).max().item(),
                   top_fifth_share=counts.flatten().topk(round(experts * 0.2)).values.sum().item() / ids.numel(),
                   route_sha256=digest(ids))
    return ids, profile


def forward_spans(folder, count):
    # Each replay has a unique flush/align prefix. Ignore unaligned warm-ups
    # between graphs when collecting several shapes in one profiler session.
    table, = folder.rglob('kernel_details.csv')
    with table.open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    times = []
    prefix = ('spot_l2_flush_copy_kernel', 'spot_64k_nop_flush', 'spot_clock_sleep_until_ptr_kernel')
    step = 0
    start = None
    for row in rows:
        name = row['Name']
        if name in prefix:
            if step >= len(prefix) or name != prefix[step]:
                raise ValueError(f'Unexpected refresh sequence in {table} at {name}')
            step += 1
        elif 'LiquidRoute' in name and step:
            assert step == len(prefix) and start is None, table
            start = Decimal(row['Start Time(us)'].strip())
        elif 'LiquidCombine' in name and step:
            assert start is not None
            stop = Decimal(row['Start Time(us)'].strip()) + Decimal(row['Duration(us)'])
            times.append(float(stop - start))
            start = None
            step = 0
    if len(times) != count * CALLS or step or min(times) <= 0:
        raise ValueError(f'Incomplete measurements in {table}: {len(times)} calls for {count} scenarios')
    return [times[i:i + CALLS] for i in range(0, len(times), CALLS)]


def measure(api, buf, weights, case, bs, cpu_weights, smooth, align, l2, icache, loads, trace_output=None):
    rank = dist.get_rank()
    h, _, local = SHAPES[case]
    buf.prepare(bs)
    rng = torch.Generator().manual_seed(20261207 + rank + bs)
    x = torch.randn((bs, h), generator=rng).bfloat16()
    probs = torch.randn((bs, TOPK), generator=rng) / TOPK
    device_x = x.npu()
    y = torch.empty_like(device_x)
    buf.topk_weights[:bs].copy_(probs)
    prefetch = L2InputPrefetcher([('x', device_x)])

    def refresh_l2():
        l2()
        prefetch()

    timer = buf.allocate_timer(bs=bs) if trace_output else None
    count = DISCARD + 1 if trace_output else CALLS

    def forward():
        api.int8_int4_mega_moe(y, weights, buf, x=device_x, timer=timer)
        return y

    records = []
    for load in loads:
        ids, profile = routes(bs, local, load)
        buf.topk_idx[:bs].copy_(ids[rank])
        golden = reference(x, ids[rank], probs, *smooth, *cpu_weights)
        if load == 'balanced':
            # Follow DC/Mega's prefetch-before-NOP order, using the benchmark's graph and clock kernels.
            replay, state = build_runner(forward, icache, refresh_l2, True, device_x.device,
                                         iters=count, clock_align=align)
            assert state['out'] is y and buf.last_launched_backend == 'urma_static'
        if trace_output:
            timer.zero_()
        y.fill_(float('nan'))
        # Refresh the offset outside the graph. A full sweep can run for minutes.
        align.calibrate()
        before = len(align.history)
        profile_runner(replay, '', rank, enabled=False, clock_align=align, graph_aligned=True)
        windows = align.history[before:]
        assert len(windows) == count
        mismatches = int((y.cpu() != golden).sum())
        if trace_output:
            errors = [None] * WORLD
            dist.all_gather_object(errors, mismatches)
            if any(errors):
                raise RuntimeError(f'Trace mismatch {bs} {load} {errors}')
            directory = trace_output / f'{case}-{bs}-{load}'
            directory.mkdir(parents=True, exist_ok=True)
            timer.cpu().numpy().tofile(directory / f'rank{rank:02d}.bin')
            continue
        records.append(dict(case=case, bs=bs, load=load, group_k=weights.w1.spec.group_k, route=profile,
                            mismatches=mismatches,
                            clock=windows, prefetch=prefetch.metadata(), backend=buf.last_launched_backend))
        if rank == 0:
            print('REPLAY', case, bs, load, flush=True)
    return records


def collect_results(folder, records, output, library_hash, l2, icache):
    spans = forward_spans(folder, len(records))
    local = [(r['mismatches'], t, r['route']['route_sha256']) for r, t in zip(records, spans, strict=True)]
    reports = [None] * WORLD
    dist.all_gather_object(reports, local)
    for record, peers in zip(records, zip(*reports, strict=True), strict=True):
        key = record['case'], record['bs'], record['load']
        errors = [r[0] for r in peers]
        if any(errors) or any(r[2] != record['route']['route_sha256'] for r in peers):
            raise RuntimeError(f'Output or routing mismatch at {key}, per-rank errors {errors}')
        if dist.get_rank() == 0:
            per_rank = [r[1] for r in peers]
            samples = [max(call) for call in zip(*per_rank, strict=True)][DISCARD:]
            percentiles = statistics.quantiles(samples, n=100, method='inclusive')
            record.update(per_rank_us=per_rank, samples=samples, mismatches=errors,
                          p50=statistics.median(samples), p90=percentiles[89], p95=percentiles[94],
                          p99=percentiles[98], l2=l2.metadata(), icache=icache.metadata(), binary_sha256=library_hash)
            with (output / 'results.jsonl').open('a') as stream:
                print(json.dumps(record), file=stream)
            print('RESULT', *key, record['p50'], record['p95'], flush=True)


def run_case(api, case, align, l2, icache, output, batches, loads, trace):
    rank = dist.get_rank()
    h, i, local = SHAPES[case]
    w1, ref1 = projection(2 * i, h, local, rank, 100)
    w2, ref2 = projection(h, i, local, rank, 200)
    m1 = 0.5 + torch.arange(h).remainder(13).float() / 16
    m2 = 0.5 + torch.arange(i).remainder(17).float() / 16
    weights = api.prepare_int8_int4_weights(
        w1, w2, spec1=api.IntWeightSpec.liquid64(0, 'fc1'), spec2=api.IntWeightSpec.liquid64(0, 'fc2'),
        smooth1=m1.npu(), smooth2=m2.npu(),
    )
    del w1, w2
    buf = api.SymmBuffer(dist.group.WORLD, WORLD * local, 512, TOPK, h, i, mma_type='int8xint4',
                         quant_spec=weights.spec, schedule='static')
    try:
        library_hash = hashlib.sha256(Path(buf._runtime.kernels.lib._name).read_bytes()).hexdigest()
        for start in range(0, len(batches), 8):
            group = batches[start:start + 8]
            folder = output / f'{case}-bs{group[0]}-{group[-1]}' / f'rank{rank:02d}'
            records = []

            def run_group():
                for bs in group:
                    records.extend(measure(api, buf, weights, case, bs, (ref1, ref2), (m1, m2),
                                           align, l2, icache, loads))

            profile_runner(run_group, str(folder), rank, level='Level0')
            collect_results(folder, records, output, library_hash, l2, icache)
        if trace:
            for bs in QUICK_BATCHES:
                measure(api, buf, weights, case, bs, (ref1, ref2), (m1, m2), align, l2, icache, loads,
                        trace_output=output)
    finally:
        buf.destroy()


def versions(baseline):
    if baseline:
        package = baseline.resolve() / 'experiments/megamoe/python/deep_ep_experimental/megamoe/__init__.py'
        spec = importlib.util.spec_from_file_location('baseline_megamoe', package)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        yield 'baseline', module
    yield 'current', current


def export_traces(output):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    from export_liquid_trace import decode, snapshot, write_html

    views = []
    for bs in QUICK_BATCHES:
        for load in ('balanced', 'p90'):
            directory = output / 'current' / f'case3-{bs}-{load}'
            selected = [decode(directory / f'rank{rank:02d}.bin', None, None, rank) for rank in range(WORLD)]
            spans = [windows['Combine'][1] - windows['Route'][0] for windows, _ in selected]
            views.append(snapshot(f'case3 · BS{bs} · {load}', selected, spans.index(max(spans))))
    write_html(output / 'pipeline.html', views)


def latency_table(records, batches, skew):
    results = {(r['case'], r['bs'], r['load']): r for r in records}
    lines = [
        '## 完整前向耗时', '',
        f'共 {len(results)} 个场景。每格为 P50 / P95，单位 µs。{skew.upper()} 表示路由负载。', '',
        f'| BS | case3 均衡 | case3 {skew.upper()} | case4 均衡 | case4 {skew.upper()} |',
        '|---:|---:|---:|---:|---:|',
    ]
    for bs in batches:
        cells = []
        for case in ('case3', 'case4'):
            for load in ('balanced', skew):
                row = results[case, bs, load]
                cells.append(f"{row['p50']:.2f} / {row['p95']:.2f}")
        lines.append(f"| {bs} | " + " | ".join(cells) + " |")
    return lines


def publish(output, builds, trace, batches, loads):
    skew = loads[1]
    peak, hot, top = TARGETS[skew]
    lines = [
        '# GPT6.3 EP16 性能验收', '',
        '每个形状预热 5 次前向，固定输入地址，均衡和非均衡路由复用同一张 ACLGraph。'
        '每次 replay 前重新校准 A5 时钟，每张图执行 23 次调用，逐次刷新 128 MiB L2、回载激活、执行 64 KiB NOP 并对齐。'
        '舍弃前 3 次，对其余 20 次的 16 卡最大 Route 至 Combine 跨度计算分位数。单位为 µs。', '',
        'case3 的 H/I/E 为 3840/1280/384，case4 为 4096/1536/640。输入为 BF16，采用合成 Liquid W4A8 权重，FC1 和 FC2 均为 GroupSize=64，TopK 为 8。'
        '输入种子 20261207 + rank + BS，两层权重种子 100 和 200。逐卡比对末次输出与 CPU 参考值。'
        'StaticKernel 开启，SuperKernel 关闭。'
        f'均衡路由使用参考工程的 ref-balanced，种子 20261014。非均衡路由为合成 {skew.upper()}，种子 20261207 + BS。'
        f'目标峰均比 {peak}，最热专家占比 {hot:.1%}，前 20% 专家占比 {top:.1%}。'
        'BS1 的 case4 只有 128 条路由，前 20% 专家覆盖全部路由。', '',
        f"代码 `{os.getenv('MEGA_HEAD')}`，内核与 Python 工作区差异 SHA-256 `{os.getenv('MEGA_WORKTREE')}`。", '',
        f"范式 SHA-256 `{os.getenv('MEGA_PROTOCOL_SHA')}`，moe-comm-bench `{os.getenv('MEGA_BENCH_REV')}`。", '',
        f'PyTorch `{torch.__version__}`，torch_npu `{torch_npu.__version__}`。', '',
    ]
    detail = ['## 逐场景明细', '', '| 版本 | 用例 | BS | 路由 | P50 | P90 | P95 | P99 | 末轮错误数 |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|']
    routes_seen = {}
    files = []
    summary = [['version', 'case', 'bs', 'load', 'p50_us', 'p90_us', 'p95_us', 'p99_us',
                'peak_mean', 'hot_share', 'top_fifth_share', 'mismatches', 'route_sha256', 'binary_sha256', 'group_k']]
    for name in builds:
        path = output / name / 'results.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        expected = [(c, b, l) for c in ('case3', 'case4') for b in batches for l in loads]
        if [(r['case'], r['bs'], r['load']) for r in records] != expected:
            raise ValueError(f'Incomplete or duplicate results in {path}')
        if any(r['group_k'] != 64 for r in records):
            raise ValueError(f'Expected GroupSize=64 in {path}')
        if name == 'current':
            lines.extend(latency_table(records, batches, skew))
        for key, row in zip(expected, records, strict=True):
            if routes_seen.setdefault(key, row['route']) != row['route']:
                raise ValueError(f'Inconsistent routes for {key}')
            values = ' | '.join(f'{row[k]:.3f}' for k in ('p50', 'p90', 'p95', 'p99'))
            detail.append(f'| {name} | {key[0]} | {key[1]} | {key[2]} | {values} | {sum(row["mismatches"])} |')
            route = row['route']
            summary.append([name, *key, *(f'{row[k]:.6f}' for k in ('p50', 'p90', 'p95', 'p99')),
                            route['peak_mean'], route['hot_share'], route['top_fifth_share'],
                            sum(row['mismatches']), route['route_sha256'], row['binary_sha256'], row['group_k']])
        files.append(path)
    table = output / 'summary.csv'
    with table.open('w', newline='') as stream:
        csv.writer(stream).writerows(summary)
    files.append(table)
    lines.extend(['', '[下载逐点耗时和实际路由比例](summary.csv)'])
    if trace:
        export_traces(output)
        lines.extend(['', '[打开 case3 四个场景的逐核流水图](pipeline.html)'])
        files.append(output / 'pipeline.html')
    lines.extend(['', *detail])
    report = output / 'report.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with zipfile.ZipFile(output / 'results.zip.tmp', 'w', zipfile.ZIP_DEFLATED) as package:
        for path in [report, *files]:
            package.write(path, path.relative_to(output))
    (output / 'results.zip.tmp').replace(output / 'results.zip')
    print('Saved', output / 'results.zip', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path, help='Optional compatible DeepEP checkout in the same EP16 job')
    parser.add_argument('--no-trace', action='store_true', help='Skip per-core instrumentation')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--full', action='store_true', help='128 performance cases, BS 1..16 and 32..512 step 32, balanced/P99')
    selection.add_argument('--bs', type=int, nargs='+', help='Profile selected batch sizes without per-core tracing')
    parser.add_argument('--skew', choices=TARGETS, help='Skewed load for quick or selected batches (default p90)')
    parser.add_argument('--prepare-only', action='store_true', help='Check routes and compile libraries offline')
    args = parser.parse_args()
    if args.full and args.skew:
        parser.error('--full uses balanced/P99 loads')
    if args.bs and (len(set(args.bs)) != len(args.bs) or not all(1 <= bs <= 512 for bs in args.bs)):
        parser.error('--bs requires distinct batch sizes in [1, 512]')
    batches = FULL_BATCHES if args.full else args.bs or QUICK_BATCHES
    loads = ('balanced', 'p99' if args.full else args.skew or 'p90')
    trace_enabled = not (args.no_trace or args.full or args.bs or args.skew == 'p99')
    output = args.output.resolve()
    builds = dict(versions(args.baseline))
    for name, api in builds.items():
        if not hasattr(api.IntWeightSpec, 'liquid64'):
            parser.error(f'{name} requires a checkout supporting LiquidQuant GroupSize=64')
    if args.prepare_only:
        for name, api in builds.items():
            native = importlib.import_module(api.__name__ + '.int4_urma')
            for trace in (False, True) if name == 'current' and trace_enabled else (False,):
                lib = native.UrmaKernels(fused=True, trace=trace, group_k=64).lib
                print(name, trace, hashlib.sha256(Path(lib._name).read_bytes()).hexdigest())
        for case, (_, _, local) in SHAPES.items():
            for bs in batches:
                for load in loads:
                    print(case, bs, load, routes(bs, local, load)[1])
        return
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    try:
        if dist.get_world_size() != WORLD or dist.get_rank() != rank:
            raise RuntimeError('Requires a single 16-device node')
        if rank == 0:
            output.mkdir(parents=True, exist_ok=False)
            print('ENV', torch.__version__, torch_npu.__version__, flush=True)
        device = torch.device('npu', rank)
        lib = str(DEFAULT_CACHE_FLUSH_LIB)
        l2 = L2CacheFlusher(lib, device, l2_bytes=128 << 20, aic_count=28)
        l2.source.random_()
        l2.cmo.random_()
        icache = ICacheFlusher(lib, torch.zeros(32, dtype=torch.uint8, device=device), l2.aic_count, l2.l2_bytes)
        align = ClockAlign(lib, lead_us=200_000)
        align.calibrate()
        endpoint = [None]
        if rank == 0:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                endpoint[0] = f'tcp://127.0.0.1:{sock.getsockname()[1]}'
        dist.broadcast_object_list(endpoint, src=0)
        os.environ['DEEPEP_SHMEM_ENDPOINT'] = endpoint[0]
        for name, api in builds.items():
            for case in ('case3', 'case4'):
                trace = name == 'current' and case == 'case3' and trace_enabled
                run_case(api, case, align, l2, icache, output / name, batches, loads, trace)
        dist.barrier()
        if rank == 0:
            print('EP16 PASS', flush=True)
    finally:
        dist.destroy_process_group()
    if rank == 0:
        publish(output, builds, trace_enabled, batches, loads)


if __name__ == '__main__':
    main()
