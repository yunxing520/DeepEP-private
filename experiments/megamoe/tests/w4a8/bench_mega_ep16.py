"""EP16 DC/Mega acceptance, Liquid W4A8 GroupSize=64. Run bash scripts/run_mega_ep16.sh --full for the 128-point P99 sweep."""

import argparse
import csv
from contextlib import nullcontext
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import statistics
import sys
from tempfile import TemporaryDirectory
import zipfile

import torch
import torch.distributed as dist
import torch_npu
from moe_comm_bench.cache.icache import ICacheFlusher
from moe_comm_bench.cache.l2 import L2CacheFlusher, L2InputPrefetcher
from moe_comm_bench.clock_align import ClockAlign
from moe_comm_bench.paths import DEFAULT_CACHE_FLUSH_LIB
from moe_comm_bench.runner import build_runner, profile_runner

import deep_ep_experimental.megamoe as current
from ep16_reference import G64_PATH, TARGETS, TOPK, WORLD, g64_reference, load_g64, reference, routes
from liquid_ep16 import SHAPES, projection

CALLS = 23
DISCARD = 3
QUICK_BATCHES = (1, 448)
TRACE_BS = 448
FULL_BATCHES = (*range(1, 17), *range(32, 513, 32))
GOLDEN_MODE = 'both' if G64_PATH.is_file() else 'legacy'
INPUT_MODE = 'int8'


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
        elif 'LiquidQuantRow' in name and step:
            # The short BF16 entry quantizes the input before its fused forward.
            assert step == len(prefix) and start is None, table
            start = Decimal(row['Start Time(us)'].strip())
        elif 'LiquidRouteShortPeerFold' in name and step:
            assert step == len(prefix), table
            launch = Decimal(row['Start Time(us)'].strip())
            stop = launch + Decimal(row['Duration(us)'])
            times.append(float(stop - (launch if start is None else start)))
            start = None
            step = 0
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


def check_unordered(actual, inputs):
    """Check that each token matches one legal two-pass FP32 addition order."""
    from ep16_reference import expert_outputs, quant

    x, ids, probs, m1, m2, w1, w2 = inputs
    q, s = quant(expert_outputs(x, ids, m1, m2, w1, w2).float())
    rows = (q.float() * s).bfloat16().float().view(x.size(0), TOPK, 8)
    products = rows * probs[:, :, None]
    # The fixture repeats eight output channels. A token uses one slot mask
    # for all of them. Reject mixed orders within the same token.
    result = actual.view(x.size(0), -1, 8)
    matched = torch.zeros(x.size(0), dtype=torch.bool)
    for selected in range(255, 0, -1):
        if selected.bit_count() < 4:
            continue
        total = torch.zeros_like(products[:, 0])
        for first in (True, False):
            for slot in range(TOPK):
                if bool(selected & (1 << slot)) == first:
                    total += products[:, slot]
        matched |= (result[:, 0] == total.bfloat16()).all(1)
        if matched.all():
            break
    repeated = (result == result[:, :1]).flatten(1).all(1)
    return int((~(matched & repeated)).sum())


def measure(api, buf, weights, case, bs, cpu_weights, smooth, align, l2, icache, loads,
            trace_output=None, paired=False, *, route_fn=None):
    if route_fn is None:
        route_fn = routes
    rank = dist.get_rank()
    h, _, local = SHAPES[case]
    buf.prepare(bs)
    rng = torch.Generator().manual_seed(20261207 + rank + bs)
    x = torch.randn((bs, h), generator=rng).bfloat16()
    probs = torch.randn((bs, TOPK), generator=rng) / TOPK
    device_x = x.npu()
    y = torch.empty_like(device_x)
    buf.topk_weights[:bs].copy_(probs)
    if INPUT_MODE == 'int8':
        # Prepare the caller-owned input once, outside warm-up, capture and replay.
        codes, scales = buf._runtime.kernels.quantize(device_x, weights.w1.smooth)
        buf.x[:bs].copy_(codes)
        buf.x_sf[:bs].copy_(scales)
        prefetch = L2InputPrefetcher([('x', buf.x[:bs]), ('x_sf', buf.x_sf[:bs])])
        activation = None
    else:
        prefetch = L2InputPrefetcher([('x', device_x)])
        activation = device_x

    def refresh_l2():
        l2()
        prefetch()

    timer = buf.allocate_timer(bs=bs) if trace_output else None
    count = DISCARD + 1 if trace_output and not paired else CALLS

    def forward():
        api.int8_int4_mega_moe(y, weights, buf, x=activation, timer=timer)
        return y

    records = []
    for load in loads:
        ids, profile = route_fn(bs, local, load)
        buf.topk_idx[:bs].copy_(ids[rank])
        inputs = (x, ids[rank], probs, *smooth, *cpu_weights)
        packet_bs = getattr(buf._runtime.kernels, 'packet_batch_sizes', (1, 10))
        exact_short = (case == 'case3' and bs in packet_bs and buf._runtime.kernels.fused and
                       hasattr(buf._runtime.kernels.lib, 'liquid_short_input_quant'))
        use_npu = GOLDEN_MODE == 'npu' or (exact_short and GOLDEN_MODE != 'legacy')
        if use_npu:
            from npu_g64_reference import reference_npu
            q, sf = (codes, scales) if INPUT_MODE == 'int8' else (None, None)
            golden_y, _ = reference_npu(device_x, ids[rank], probs, *smooth, local_experts=local, codes=q, scales=sf)
            g64 = golden_y.cpu()
            expected = None
        else:
            expected = reference(*inputs) if GOLDEN_MODE != 'g64' else None
            g64 = g64_reference(load_g64(), *inputs) if GOLDEN_MODE != 'legacy' else None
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
        actual = y.cpu()
        target = g64 if expected is None else expected
        mismatches = int((actual.view(torch.int16) != target.view(torch.int16)).sum())
        check = {}
        if (getattr(buf._runtime.kernels, 'unordered_return', False) and buf._plan.hybrid
                and INPUT_MODE == 'int8' and expected is not None):
            check['ordered_mismatches'] = mismatches
            check['max_error'] = float((actual.float() - target.float()).abs().max())
            if mismatches:
                mismatches = check_unordered(actual, inputs)
        if g64 is not None:
            check.update(golden_device='npu' if use_npu else 'cpu',
                         g64_mismatches=int((actual.view(torch.int16) != g64.view(torch.int16)).sum()),
                         g64_max_abs=float((actual.float() - g64.float()).abs().max()),
                         golden_sha256=load_g64().sha256)
        if trace_output or paired:
            errors = [None] * WORLD
            dist.all_gather_object(errors, mismatches)
            if any(errors):
                raise RuntimeError(f'Trace mismatch {bs} {load} {errors}')
        if trace_output:
            directory = trace_output / f'{case}-{bs}-{load}'
            directory.mkdir(parents=True, exist_ok=True)
            timer.cpu().numpy().tofile(directory / f'rank{rank:02d}.bin')
            if not paired:
                continue
        records.append(dict(case=case, bs=bs, load=load, input_mode=INPUT_MODE, group_k=weights.w1.spec.group_k, route=profile,
                            mismatches=mismatches, golden_mode=GOLDEN_MODE, **check,
                            clock=windows, prefetch=prefetch.metadata(), backend=buf.last_launched_backend))
        if rank == 0:
            print('REPLAY', case, bs, load, flush=True)
    return records


def collect_results(folder, records, output, library_hash, l2, icache):
    spans = forward_spans(folder, len(records))
    local = [(r['mismatches'], t, r['route']['route_sha256'], r.get('g64_mismatches'),
              r.get('g64_max_abs'), r.get('golden_sha256'), r.get('ordered_mismatches', 0), r.get('max_error', 0.0))
             for r, t in zip(records, spans, strict=True)]
    reports = [None] * WORLD
    dist.all_gather_object(reports, local)
    for record, peers in zip(records, zip(*reports, strict=True), strict=True):
        key = record['case'], record['bs'], record['load']
        errors = [r[0] for r in peers]
        if any(errors) or len({(r[2], r[5]) for r in peers}) != 1:
            raise RuntimeError(f'Output or routing mismatch at {key}, per-rank errors {errors}')
        if dist.get_rank() == 0:
            if 'ordered_mismatches' in record:
                record.update(ordered_mismatches=[r[6] for r in peers], max_error=max(r[7] for r in peers))
            if 'g64_mismatches' in record:
                record.update(g64_mismatches=[r[3] for r in peers], g64_max_abs=max(r[4] for r in peers))
            per_rank = [r[1] for r in peers]
            samples = [max(call) for call in zip(*per_rank, strict=True)][DISCARD:]
            percentiles = statistics.quantiles(samples, n=100, method='inclusive')
            record.update(per_rank_us=per_rank, samples=samples, mismatches=errors,
                          p50=statistics.median(samples), p90=percentiles[89], p95=percentiles[94],
                          p99=percentiles[98], l2=l2.metadata(), icache=icache.metadata(), binary_sha256=library_hash)
            with (output / 'results.jsonl').open('a') as stream:
                print(json.dumps(record), file=stream)
            print('RESULT', *key, record['p50'], record['p95'], flush=True)


def trace_check(api, buf, weights, case, references, smooth, align, l2, icache, output, repeats):
    """Compare complete operator spans in the same graph benchmark and allocation."""
    rank = dist.get_rank()
    folder = output / 'profile' / f'rank{rank:02d}'
    arms = 'ABBA' * repeats
    golden_checks = []

    def run():
        for number, arm in enumerate(arms):
            if rank == 0:
                print('TRACE CHECK', number, arm, flush=True)
            timer_output = output if arm == 'B' else None
            record, = measure(api, buf, weights, case, TRACE_BS, references, smooth, align,
                              l2, icache, ('balanced',), trace_output=timer_output, paired=True)
            if 'g64_mismatches' in record:
                counts = [None] * WORLD
                dist.all_gather_object(counts, (record['g64_mismatches'], record['g64_max_abs']))
                golden_checks.append(dict(arm=arm, mismatches=sum(x[0] for x in counts),
                                          max_abs=max(x[1] for x in counts), sha256=record['golden_sha256']))

    profile_runner(run, str(folder), rank, level='Level0')
    per_rank = [None] * WORLD
    dist.all_gather_object(per_rank, forward_spans(folder, len(arms)))
    if rank:
        return
    samples = {'A': [], 'B': []}
    windows = []
    for index, arm in enumerate(arms):
        maxima = list(map(max, zip(*(r[index] for r in per_rank), strict=True)))
        kept = maxima[DISCARD:]
        samples[arm].extend(kept)
        windows.append(dict(arm=arm, samples=kept, p50=statistics.median(kept)))
    metrics = {}
    for arm, values in samples.items():
        metrics[arm] = dict(p50=statistics.median(values),
                            p95=statistics.quantiles(values, n=100, method='inclusive')[94],
                            count=len(values))
    for arm, kernels in [('A', buf._runtime.kernels), ('B', buf._runtime.trace_kernels)]:
        metrics[arm]['sha256'] = hashlib.sha256(Path(kernels.lib._name).read_bytes()).hexdigest()
    errors = {key: 100 * (metrics['B'][key] / metrics['A'][key] - 1) for key in ('p50', 'p95')}
    result = dict(case=case, bs=TRACE_BS, load='balanced', input_mode=INPUT_MODE,
                  golden=GOLDEN_MODE, discarded_per_window=DISCARD, world=WORLD,
                  protocol=os.environ.get('MEGA_PROTOCOL_SHA'), metrics=metrics,
                  windows=windows, change_percent=errors,
                  accepted=all(abs(error) <= 1 for error in errors.values()))
    if golden_checks:
        result['g64_checks'] = golden_checks
        print('G64 CHECKS', golden_checks, flush=True)
    (output / 'trace-check.json').write_text(json.dumps(result, indent=2) + '\n')
    print('TRACE OVERHEAD', metrics, errors, flush=True)


def run_case(api, case, align, l2, icache, output, batches, loads, trace, check=0, *, board=False):
    rank = dist.get_rank()
    route_fn = routes
    if board:
        from case3_board import replay
        route_fn = replay
    h, i, local = SHAPES[case]
    golden = load_g64() if GOLDEN_MODE != 'legacy' else None
    w1, ref1 = projection(2 * i, h, local, rank, 100, golden=golden)
    w2, ref2 = projection(h, i, local, rank, 200, golden=golden)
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
        if check:
            trace_check(api, buf, weights, case, (ref1, ref2), (m1, m2), align, l2, icache, output, check)
            return
        library_hash = hashlib.sha256(Path(buf._runtime.kernels.lib._name).read_bytes()).hexdigest()
        for start in range(0, len(batches), 8):
            group = batches[start:start + 8]
            folder = output / f'{case}-bs{group[0]}-{group[-1]}' / f'rank{rank:02d}'
            records = []

            def run_group():
                for bs in group:
                    records.extend(measure(api, buf, weights, case, bs, (ref1, ref2), (m1, m2),
                                           align, l2, icache, loads, route_fn=route_fn))

            # Keep all per-rank samples, but bound temporary profiler data to one group.
            if board:
                output.mkdir(parents=True, exist_ok=True)
            profile = TemporaryDirectory(dir=output) if board else nullcontext(folder)
            with profile as profile_dir:
                profile_runner(run_group, str(profile_dir), rank, level='Level0')
                collect_results(Path(profile_dir), records, output, library_hash, l2, icache)
        if trace:
            measure(api, buf, weights, case, TRACE_BS, (ref1, ref2), (m1, m2), align, l2, icache,
                    ('balanced',), trace_output=output)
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

    directory = output / 'current' / f'case3-{TRACE_BS}-balanced'
    selected = [decode(directory / f'rank{rank:02d}.bin', None, None, rank) for rank in range(WORLD)]
    spans = [windows['Combine'][1] - windows['Route'][0] for windows, _ in selected]
    title = f'case3 · BS{TRACE_BS} · balanced'
    paired = output / 'current/trace-check.json'
    if paired.exists():
        errors = json.loads(paired.read_text())['change_percent']
        title += f" · P50 {errors['p50']:+.3f}% · P95 {errors['p95']:+.3f}%"
    view = snapshot(title, selected, spans.index(max(spans)))
    write_html(output / 'pipeline.html', [view])


def latency_table(records, batches, skew, cases=('case3', 'case4')):
    results = {(r['case'], r['bs'], r['load']): r for r in records}
    lines = [
        '## 完整前向耗时', '',
        f'共 {len(results)} 个场景。每格为 P50 / P95，单位 µs。{skew.upper()} 表示路由负载。', '',
        '| BS |' + ''.join(f' {case} 均衡 | {case} {skew.upper()} |' for case in cases),
        '|' + '---:|' * (1 + 2 * len(cases)),
    ]
    for bs in batches:
        cells = []
        for case in cases:
            for load in ('balanced', skew):
                row = results[case, bs, load]
                cells.append(f"{row['p50']:.2f} / {row['p95']:.2f}")
        lines.append(f"| {bs} | " + " | ".join(cells) + " |")
    return lines


def publish(output, builds, trace, batches, loads, *, board=False):
    cases = ('case3',) if board else ('case3', 'case4')
    shapes = 'case3 的 H/I/E 为 3840/1280/384' + ('' if board else '，case4 为 4096/1536/640')
    route_note = (
        'BS1 种子 20263208，BS2～10 使用固定短包样本，其余 P99 种子为 20261207 + BS。'
        '77 个 P99 点符合范式十项约束。BS1 最忙卡 Top5 占 12/13，约 92.31%，超出 92% 上限。'
        '图内放行间隔 30 ms。'
    ) if board else (
        'case3 BS2～10 的 P99 使用 fixtures 中的固定路由和种子，其他合成路由种子为 20261207 + BS。'
        'BS1 的 case4 只有 128 条路由，前 20% 专家覆盖全部路由。'
    )
    skew = loads[1]
    peak, hot, top = TARGETS[skew]
    lines = [
        '# GPT6.3 EP16 性能验收', '',
        '每个形状预热 5 次前向，固定输入地址，均衡和非均衡路由复用同一张 ACLGraph。'
        '每次 replay 前重新校准 A5 时钟，每张图执行 23 次调用，逐次刷新 128 MiB L2、回载激活、执行 64 KiB NOP 并对齐。'
        '舍弃前 3 次，对其余 20 次的 16 卡最大 Route 至 Combine 跨度计算分位数。单位为 µs。', '',
        ('输入为 INT8 和逐 token FP32 scale，BF16 平滑量化在图外完成。' if INPUT_MODE == 'int8'
         else '输入为 BF16，计时含平滑量化。'),
        f'{shapes}。采用合成 Liquid W4A8 权重，FC1 和 FC2 均为 GroupSize=64，TopK 为 8。'
        '输入种子 20261207 + rank + BS，两层权重种子 100 和 200。逐卡比对末次输出，参考设备和脚本哈希见 results.jsonl。'
        'StaticKernel 开启，SuperKernel 关闭。'
        f'均衡路由使用参考工程的 ref-balanced，种子 20261014。非均衡路由为合成 {skew.upper()}。'
        f'{route_note}目标峰均比 {peak}，最热专家占比 {hot:.1%}，前 20% 专家占比 {top:.1%}。', '',
        f"代码 `{os.getenv('MEGA_HEAD')}`，内核与 Python 工作区差异 SHA-256 `{os.getenv('MEGA_WORKTREE')}`。", '',
        f"范式 SHA-256 `{os.getenv('MEGA_PROTOCOL_SHA')}`，moe-comm-bench `{os.getenv('MEGA_BENCH_REV')}`。", '',
        f'PyTorch `{torch.__version__}`，torch_npu `{torch_npu.__version__}`。', '',
    ]
    detail = ['## 逐场景明细', '', '| 版本 | 用例 | BS | 路由 | P50 | P90 | P95 | P99 | 校验错误数 | G64 差异元素 | G64 最大绝对差 |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    routes_seen = {}
    files = []
    summary = [['version', 'case', 'bs', 'load', 'p50_us', 'p90_us', 'p95_us', 'p99_us',
                'peak_mean', 'hot_share', 'top_fifth_share', 'mismatches', 'route_sha256', 'binary_sha256', 'group_k',
                'golden_mode', 'g64_mismatches', 'g64_max_abs', 'golden_sha256', 'input_mode']]
    extra_fields = ()
    if board:
        from case3_board import BOUNDS
        extra_fields = [key for key in BOUNDS if key not in summary[0]] + ['seed']
        summary[0].extend([*extra_fields, 'outside', 'samples', 'commit'])
    contracts = set()
    for name in builds:
        path = output / name / 'results.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        expected = [(c, b, l) for c in cases for b in batches for l in loads]
        if [(r['case'], r['bs'], r['load']) for r in records] != expected:
            raise ValueError(f'Incomplete or duplicate results in {path}')
        if any(r['group_k'] != 64 for r in records):
            raise ValueError(f'Expected GroupSize=64 in {path}')
        if name == 'current':
            lines.extend(latency_table(records, batches, skew, cases))
        for key, row in zip(expected, records, strict=True):
            if routes_seen.setdefault(key, row['route']) != row['route']:
                raise ValueError(f'Inconsistent routes for {key}')
            values = ' | '.join(f'{row[k]:.3f}' for k in ('p50', 'p90', 'p95', 'p99'))
            mode = row.get('golden_mode', 'legacy')
            contracts.add((mode, row.get('golden_sha256')))
            g64_errors = row.get('g64_mismatches')
            if mode != 'legacy' and (not isinstance(g64_errors, list) or len(g64_errors) != WORLD):
                raise ValueError(f'Missing per-rank G64 comparisons for {key}')
            differences = sum(g64_errors) if g64_errors is not None else ''
            maximum = row.get('g64_max_abs', '')
            detail.append(f'| {name} | {key[0]} | {key[1]} | {key[2]} | {values} | {sum(row["mismatches"])} | {differences} | {maximum} |')
            route = row['route']
            summary.append([name, *key, *(f'{row[k]:.6f}' for k in ('p50', 'p90', 'p95', 'p99')),
                            route['peak_mean'], route['hot_share'], route['top_fifth_share'],
                            sum(row['mismatches']), route['route_sha256'], row['binary_sha256'], row['group_k'],
                            mode, differences, maximum, row.get('golden_sha256', ''), row['input_mode']])
            if board:
                summary[-1].extend([*(route[k] for k in extra_fields),
                                    ','.join(route['outside']) if row['load'] == 'p99' else '',
                                    len(row['samples']), os.getenv('MEGA_HEAD') if name == 'current' else ''])
        files.append(path)
    if len(contracts) != 1:
        raise ValueError('Mixed Golden contracts in the same report')
    (mode, golden_hash), = contracts
    if mode != 'legacy':
        rule = '按 G64 逐元素验收' if mode in ('g64', 'npu') else 'case3 已修正短批按 NPU G64 逐位验收；大包按对应分支参考验收并另列 G64 差异'
        lines.extend(['', f'{rule}。G64 按卡做 FP32 加权、INT8 量化和升序 FP32 归并。'
                      f'小算子脚本 SHA-256 `{golden_hash}`。'])
    if mode in ('both', 'legacy'):
        lines += ['', '非确定性分支的合并通信路径逐 token 枚举合法的两次 FP32 累加顺序验收。'
                      'G64 差异仍按逐元素统计。']
    table = output / 'summary.csv'
    with table.open('w', newline='') as stream:
        csv.writer(stream).writerows(summary)
    files.append(table)
    lines.extend(['', '[下载逐点耗时和实际路由比例](summary.csv)'])
    if trace:
        export_traces(output)
        lines.extend(['', '[打开 case3 BS=448 均衡逐核流水图](pipeline.html)'])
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
    global GOLDEN_MODE, INPUT_MODE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path, help='Optional compatible DeepEP checkout in the same EP16 job')
    parser.add_argument('--input-mode', choices=('int8', 'bf16'), default='int8',
                        help='Use prequantized INT8 + FP32 row scales or include BF16 quantization')
    parser.add_argument('--no-trace', action='store_true', help='Skip per-core instrumentation')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--case3-board', action='store_true',
                           help='Case3 INT8/G64, balanced + P99, BS 1..16 then 24..512 step 8')
    selection.add_argument('--trace-only', action='store_true', help='Only trace case3 BS=448 balanced')
    selection.add_argument('--full', action='store_true', help='128 performance cases, BS 1..16 and 32..512 step 32, balanced/P99')
    selection.add_argument('--bs', type=int, nargs='+', help='Profile selected batch sizes without per-core tracing')
    parser.add_argument('--skew', choices=TARGETS, help='Skewed load for quick or selected batches (default p90)')
    selection.add_argument('--trace-check', type=int, choices=range(1, 9), metavar='CYCLES',
                           help='Compare tracing off/on using ABBA cycles for case3 BS448 balanced')
    parser.add_argument('--prepare-only', action='store_true', help='Check routes and compile libraries offline')
    parser.add_argument('--golden', choices=('legacy', 'both', 'g64', 'npu'), default=GOLDEN_MODE,
                        help='npu requires bitwise official NPU G64 output. both/g64 also require it on the corrected short path')
    args = parser.parse_args()
    if args.case3_board:
        from case3_board import BATCHES, LOADS, board_routes, replay
        if args.skew or args.input_mode != 'int8' or args.golden != 'both':
            parser.error('--case3-board requires INT8, --golden both and a fixed balanced/P99 load pair')
        board_routes()
    INPUT_MODE = args.input_mode
    GOLDEN_MODE = args.golden
    if GOLDEN_MODE != 'legacy':
        load_g64()
    if args.trace_check:
        args.trace_only = True
    if args.trace_only and (args.no_trace or args.baseline or args.skew):
        parser.error('--trace-only uses only current case3 BS=448 balanced')
    if args.full and args.skew:
        parser.error('--full uses balanced/P99 loads')
    if args.bs and (len(set(args.bs)) != len(args.bs) or not all(1 <= bs <= 512 for bs in args.bs)):
        parser.error('--bs requires distinct batch sizes in [1, 512]')
    batches = FULL_BATCHES if args.full else args.bs or QUICK_BATCHES
    loads = ('balanced', 'p99' if args.full else args.skew or 'p90')
    trace_enabled = not (args.no_trace or args.full or args.bs or args.skew == 'p99')
    cases = ('case3', 'case4')
    if args.case3_board:
        cases = ('case3',)
        batches, loads = BATCHES, LOADS
        trace_enabled = False
    elif args.trace_only:
        cases = ('case3',)
        batches = ()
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
        if trace_enabled:
            print('trace', TRACE_BS, routes(TRACE_BS, SHAPES['case3'][2], 'balanced')[1])
        route_fn = replay if args.case3_board else routes
        for case in cases:
            local = SHAPES[case][2]
            for bs in batches:
                for load in loads:
                    print(case, bs, load, route_fn(bs, local, load)[1])
        return
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    if GOLDEN_MODE != 'legacy':
        torch.npu.matmul.allow_hf32 = False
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
        if args.case3_board:
            align.interval_us = 30_000
        align.calibrate()
        endpoint = [None]
        if rank == 0:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                endpoint[0] = f'tcp://127.0.0.1:{sock.getsockname()[1]}'
        dist.broadcast_object_list(endpoint, src=0)
        os.environ['DEEPEP_SHMEM_ENDPOINT'] = endpoint[0]
        for name, api in builds.items():
            for case in cases:
                trace = name == 'current' and case == 'case3' and trace_enabled
                if args.trace_check:
                    run_case(api, case, align, l2, icache, output / name, batches, loads, trace, args.trace_check)
                elif args.case3_board:
                    run_case(api, case, align, l2, icache, output / name, batches, loads, trace, board=True)
                else:
                    run_case(api, case, align, l2, icache, output / name, batches, loads, trace)
        dist.barrier()
        if rank == 0:
            print('EP16 PASS', GOLDEN_MODE, flush=True)
    finally:
        dist.destroy_process_group()
    if rank == 0:
        if args.trace_only:
            export_traces(output)
            if args.trace_check and not json.loads((output / 'current/trace-check.json').read_text())['accepted']:
                raise SystemExit('Trace overhead exceeds 1% at P50 or P95')
        else:
            if args.case3_board:
                publish(output, builds, trace_enabled, batches, loads, board=True)
            else:
                publish(output, builds, trace_enabled, batches, loads)


if __name__ == '__main__':
    main()
