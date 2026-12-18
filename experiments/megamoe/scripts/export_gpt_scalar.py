"""Verify and export the four optional case3 scalar diagnostic scenarios."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import importlib.util
import json
from pathlib import Path
from statistics import median
import csv

STANDARD_SHA = '442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad'


def read(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def select_call(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['call'] >= 3:
            groups[row['replay'], row['call']].append(row)
    maxima = []
    for samples in groups.values():
        if len(samples) != 16 or {r['rank'] for r in samples} != set(range(16)):
            raise ValueError('Each retained call requires all 16 ranks')
        maxima.append(max(samples, key=lambda r: r['operator_span_us']))
    if not maxima:
        raise ValueError('No retained calls')
    target = median(r['operator_span_us'] for r in maxima)
    return min(maxima, key=lambda r: abs(r['operator_span_us'] - target))


def module(name):
    path = Path(__file__).resolve().parents[1] / 'python/deep_ep_experimental/megamoe' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def verify_scenario(record, bs, load, span, trace):
    folder = record / 'run/scalar/case3'
    binaries = {r['path']: r for r in read(record / 'validation/binaries.json')}
    frames, boundaries, prep, releases, calibrations = [], [], [], [], []
    for rank in range(16):
        local = folder / f'rank_{rank:02d}'
        stem = f'{bs}-{load}-arm0'
        env = read(local / 'environment.json')
        report = read(local / f'{stem}-summary.json')
        diagnostic = read(local / f'{bs}-{load}-trace-environment.json')
        inputs = read(local / f'{bs}-{load}-inputs.json')
        normal_inputs = read(record / f'run/performance/case3/rank_{rank:02d}/{bs}-{load}-inputs.json')
        assert inputs == normal_inputs, 'Diagnostic input differs from performance'
        assert env['standard_sha256'] == STANDARD_SHA and not env['superkernel']
        assert env['replays'] == 1 and env['calls_per_replay'] == 8
        assert env['clock_calibration'] == 'replay' and env['discard_first_calls_per_replay'] == 3
        assert len(set(env['l2_addresses'])) == env['l2']['buffer_num'] == 3
        assert env['l2']['buffer_bytes'] >= env['l2']['l2_cache_bytes']
        assert report['graph_correct'] and report['static_shape'] == [3840, 1280, 24, bs]
        assert report['fragment_active_reset'] and report['fragment_route_adaptive']
        assert diagnostic['diagnostic_only'] and diagnostic['static_shape'] == report['static_shape']
        normal = binaries[diagnostic['normal_library']]
        timed = binaries[diagnostic['library']]
        assert timed['manifest']['diagnostic_only']
        assert timed['manifest']['normal_sha256'] == normal['sha256']
        assert timed['manifest']['shape'] == [3840, 1280, 24, bs]
        accuracy = read(local / f'{stem}-accuracy.json')
        assert len(accuracy) == 16 and all(r['mismatches'] == 0 and r['stats_match'] for r in accuracy)
        samples = span.operator_spans(span.read_table(local / f'{stem}-op_summary.csv'),
                                      replays=1, calls_per_replay=8)
        assert len(samples) == 8
        boundaries.extend(dict(rank=rank, **row) for row in samples)
        tasks = span.read_table(local / f'{stem}-task_time.csv')
        routes = [r for r in tasks if 'LiquidRoute' in r['kernel_name']]
        assert len(routes) == 8 and len({r['stream_id'] for r in routes}) == 1
        stream = routes[0]['stream_id']
        tasks = sorted((r for r in tasks if r['stream_id'] == stream),
                       key=lambda r: Decimal(r['task_start(us)'].strip()))
        for call, index in enumerate(i for i, r in enumerate(tasks) if 'LiquidRoute' in r['kernel_name']):
            before = tasks[index-6:index]
            assert len(before) == 6 and 'spot_l2_read_flush' in before[0]['kernel_name']
            assert [r['kernel_type'] for r in before[1:4]] == ['MEMCPY_ASYNC', 'CMO', 'CMO']
            assert [r['kernel_name'] for r in before[4:]] == ['FlushICache', 'SleepClock']
            assert all(Decimal(before[i]['task_stop(us)'].strip()) <=
                       Decimal(before[i+1]['task_start(us)'].strip()) for i in range(5))
            assert Decimal(before[-1]['task_stop(us)'].strip()) <= Decimal(tasks[index]['task_start(us)'].strip())
            prep.append(dict(rank=rank, call=call, stream=stream, tasks=before))
        calibration = read(local / f'{stem}-replay0-clock-calibration.json')
        assert len(calibration['calibration']['rows']) == 64
        assert len(set(calibration['call_deadline_addresses'])) == 8
        calibrations.append(dict(rank=rank, calibration=calibration))
        for call in range(8):
            events = read(local / f'{stem}-replay0-call{call}-trace-raw.json.gz')
            assert events and all(r['rank'] == rank and 0 <= r['lane'] < 84 and
                                  r['event'] in trace.EVENTS and 0 <= r['start_cycle'] <= r['end_cycle'] for r in events)
            assert max(Counter(r['lane'] for r in events).values()) <= trace.CAPACITY
            assert any(r['event'] == 'kernel_scalar_envelope' for r in events)
            frames.append(dict(rank=rank, replay=0, call=call, retained=call >= 3, events=events))
    raw = read(folder / f'rank_00/{bs}-{load}-arm0-raw.json')
    assert len(raw) == 1 and len(raw[0]['calls']) == 8
    for call, item in enumerate(raw[0]['calls']):
        assert item['call'] == call and item['retained'] == (call >= 3)
        ranks = item['ranks']
        assert len(ranks) == 16 and {r['rank'] for r in ranks} == set(range(16))
        assert all(r['entered_cycle'] + r['offset_cycles'] < r['reference_cycle'] <=
                   r['released_cycle'] + r['offset_cycles'] and r['completed_cycle'] > r['released_cycle'] for r in ranks)
        releases.append(item)
    return dict(frames=frames, boundaries=boundaries, preparation=prep,
                a5=releases, calibrations=calibrations, selected=select_call(boundaries))


def plot_scene(output, bs, load, result, trace):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    palette = dict(gmm1_observed='#2563eb', gmm2_observed='#0891b2', weight_gmm1_submit='#d97706',
                   weight_gmm2_submit='#ea580c', swiglu_observed='#059669', return_quant_observed='#16a34a',
                   projector_wait_tiles='#94a3b8', gmm2_wait_activation='#7c3aed',
                   fix_submit_to_observed_complete='#db2777')
    chosen = result['selected']
    frame = next(r for r in result['frames'] if (r['rank'], r['replay'], r['call']) ==
                 (chosen['rank'], chosen['replay'], chosen['call']))
    events = frame['events']
    origin = min(r['start_cycle'] for r in events if r['event'] == 'kernel_scalar_envelope')
    grouped = defaultdict(list)
    for row in events:
        grouped[row['lane'], row['event']].append(((row['start_cycle']-origin)/1000,
                                                  (row['end_cycle']-row['start_cycle'])/1000))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(14, 18))
    for lane in range(84):
        ax.broken_barh(grouped[lane, 'kernel_scalar_envelope'], (lane-.35, .7), facecolors='#f1f5f9')
        for name, color in palette.items():
            if grouped[lane, name]:
                ax.broken_barh(grouped[lane, name], (lane-.33, .66), facecolors=color)
    labels = [f'AIC{lane//3:02d}' if lane % 3 == 0 else f'AIV{lane//3:02d}.{lane%3-1}' for lane in range(84)]
    ax.set_yticks(range(84), labels, fontsize=7)
    ax.set_ylim(83.8, -.8)
    ax.set_xlabel('Observation time relative to this rank (µs)')
    ax.grid(axis='x', color='#e2e8f0', linewidth=.5)
    ax.set_axisbelow(True)
    ax.set_title(f'GPT scalar timing · case3 · BS{bs} · {load}\nRank {chosen["rank"]} · replay {chosen["replay"]} · call {chosen["call"]}',
                 fontsize=14, loc='left', pad=18)
    fig.legend(handles=[Patch(facecolor=color, label=name.replace('_', ' ')) for name, color in palette.items()],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .018))
    fig.text(.12, .075, 'Scalar observations include instrumentation overhead. Submission is not engine busy time.', color='#475569')
    fig.tight_layout(rect=[0, .105, 1, 1])
    stem = f'gpt-case3-aic-aiv-bs{bs}-{load}'
    for suffix in ('png', 'svg'):
        fig.savefig(output / f'{stem}.{suffix}', dpi=150, bbox_inches='tight')
    plt.close(fig)
    points = [event for frame in result['frames'] if frame['call'] == chosen['call'] for event in frame['events']]
    write(output / f'{stem}-chrome.json', trace.chrome_trace(points))
    return dict(bs=bs, load=load, rank=chosen['rank'], replay=chosen['replay'], call=chosen['call'],
                selected_diagnostic_span_us=chosen['operator_span_us'], events=len(events), plot=stem+'.png',
                chrome_trace=stem+'-chrome.json', cross_rank_clock_aligned=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    span, trace = module('int4_operator_span'), module('int4_fragment_trace')
    failures, selections, audits, summary = [], [], [], []
    fields = ['case', 'bs', 'load', 'rank', 'replay', 'call', 'retained', 'lane', 'event', 'phase',
              'fragment', 'expert', 'column', 'start_cycle', 'end_cycle', 'observation_us']
    with (args.output / 'scalar-points.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for bs in (1, 448):
            for load in ('balanced', 'p90'):
                try:
                    result = verify_scenario(args.record, bs, load, span, trace)
                    events_total = 0
                    for frame in result['frames']:
                        durations = defaultdict(list)
                        for event in frame['events']:
                            duration = (event['end_cycle']-event['start_cycle'])/1000
                            writer.writerow(dict(case='case3', bs=bs, load=load, replay=frame['replay'],
                                                 call=frame['call'], retained=frame['retained'], **event, observation_us=duration))
                            durations[event['event']].append(duration)
                            events_total += 1
                        summary.extend(dict(bs=bs, load=load, rank=frame['rank'], replay=frame['replay'],
                                            call=frame['call'], retained=frame['retained'], event=name, count=len(values),
                                            sum_observation_us=sum(values)) for name, values in durations.items())
                    audits.append(dict(bs=bs, load=load, rank_calls=len(result['frames']), event_points=events_total,
                                       evidence_complete=True, preparation=result['preparation'], a5=result['a5'],
                                       calibrations=result['calibrations']))
                    if not args.no_plots:
                        selections.append(plot_scene(args.output, bs, load, result, trace))
                except (OSError, KeyError, AssertionError, ValueError, TypeError) as error:
                    failures.append(dict(bs=bs, load=load, error=repr(error)))
    with (args.output / 'scalar-observation-summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        fields = ['bs', 'load', 'rank', 'replay', 'call', 'retained', 'event', 'count', 'sum_observation_us']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    complete = len(audits) == 4 and not failures
    write(args.record / 'validation/scalar-audit.json', audits)
    write(args.output / 'scalar-audit.json', audits)
    write(args.output / 'scalar-plot-selections.json', selections)
    outcome = dict(evidence_complete=complete, scenarios=len(audits), expected_scenarios=4,
                   rank_calls=sum(r['rank_calls'] for r in audits), expected_rank_calls=512,
                   event_points=sum(r['event_points'] for r in audits), failures=failures,
                   standard_sha256=STANDARD_SHA, semantics=trace.SEMANTICS,
                   formal_acceptance='正式验收待确认', cross_rank_scalar_clock_aligned=False)
    write(args.output / 'scalar-outcome.json', outcome)
    write(args.record / 'scalar-outcome.json', outcome)
    lines = ['# GPT case3 核内打点', '', f'完成{len(audits)}/4场景，原始rank/call记录{outcome["rank_calls"]}/512。',
             '范围：BS1/448 × 均衡/P90；每次图内8call，舍弃call0/1/2。',
             '每张图按保留call的16rank最大耗时选接近P50的call，再展示该call最长rank的84个AIC/AIV lane。',
             '标量观测含打点开销，权重提交不等于引擎忙碌时间；性能数据由独立无打点版测量。',
             'Chrome trace含所选call全部16rank，可导入Perfetto；每rank原点独立，不声称跨rank时间对齐。', '']
    for item in selections:
        lines += [f'## BS{item["bs"]} {item["load"]}', '', f'![核内打点]({item["plot"]})', '',
                  f'[Chrome/Perfetto trace]({item["chrome_trace"]})', '']
    (args.output / 'README.md').write_text('\n'.join(lines)+'\n')
    print('GPT_SCALAR_EXPORTED', json.dumps(outcome, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
