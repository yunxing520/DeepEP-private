"""Read actual CANN task boundaries without including preparation or endpoints."""
import argparse
import csv
from decimal import Decimal,InvalidOperation
import json
from pathlib import Path


def operator_spans(rows,*,replays,calls_per_replay=None,discard_first_calls=3):
    if type(replays) is not int or replays < 1: raise ValueError('Expected positive replay count')
    if calls_per_replay is not None and (type(calls_per_replay) is not int or calls_per_replay <= discard_first_calls):
        raise ValueError('Expected calls per replay greater than discarded warmup calls')
    tasks = []
    devices = set()
    for row in rows:
        name = row.get('Op Name',row.get('Name',''))
        if not name: raise ValueError('Missing profiler task name')
        try:
            start = Decimal(row.get('Task Start Time(us)',row.get('Start Time(us)','')).strip())
            duration = Decimal(row.get('Task Duration(us)',row.get('Duration(us)','')).strip())
        except (InvalidOperation,AttributeError):
            raise ValueError('Missing or invalid profiler timestamp') from None
        if not start.is_finite() or not duration.is_finite() or duration < 0:
            raise ValueError('Non-finite or negative profiler duration')
        devices.add(row.get('Device_id'))
        tasks.append(dict(name=name,start=start,end=start+duration,raw=dict(row)))
    if len(devices) != 1: raise ValueError('Task table must contain exactly one rank/device')
    tasks.sort(key=lambda task:task['start'])
    routes = [index for index,task in enumerate(tasks) if 'LiquidRoute' in task['name']]
    count = replays * (calls_per_replay or 1)
    if len(routes) != count: raise ValueError(f'Expected {count} route tasks, found {len(routes)}')
    result = []
    previous_end = -1
    for flat,index in enumerate(routes):
        replay,call = divmod(flat,calls_per_replay) if calls_per_replay is not None else (flat,0)
        stop = routes[flat+1] if flat+1 < len(routes) else len(tasks)
        stream = tasks[index]['raw'].get('Stream ID')
        segment = [task for task in tasks[index:stop] if task['raw'].get('Stream ID') == stream]
        combines = [task for task in segment if 'LiquidCombine' in task['name']]
        if len(combines) != 1: raise ValueError(f'Replay {replay} has {len(combines)} combine tasks')
        combine = combines[0]
        first = tasks[index]
        if combine['end'] < first['end']: raise ValueError('Combine completes before the first route')
        measured = [task for task in segment if first['start'] <= task['start'] <= combine['start']]
        if any('Clock' in task['name'] or 'Flush' in task['name'] for task in measured):
            raise ValueError('Preparation or endpoint task lies inside the operator')
        preparation = [task['name'] for task in tasks[previous_end+1:index]
                       if task['raw'].get('Stream ID') == stream and 'FinishClock' not in task['name']]
        previous_end = tasks.index(combine)
        retained = call>=discard_first_calls if calls_per_replay is not None else replay>=3
        result.append(dict(replay=replay,call=call,retained=retained,device=next(iter(devices)),stream=stream,
            operator_span_us=float(combine['end']-first['start']),first_task=first['name'],last_task=combine['name'],
            first_task_start_us=str(first['start']),last_task_end_us=str(combine['end']),
            preparation_tasks=preparation,task_count=len(measured),
            tasks=[task['raw'] for task in measured],measurement='First route task start to last combine task end'))
    return result


def read_table(path):
    with Path(path).open() as handle: return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--replays',type=int,default=8)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = operator_spans(read_table(args.csv),replays=args.replays)
    args.output.write_text(json.dumps(dict(source=str(args.csv),samples=result),indent=2)+'\n')


if __name__ == '__main__': main()
