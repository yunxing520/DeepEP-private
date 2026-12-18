"""Independently recompute the eight performance cases from original CANN tables."""
import argparse
import csv
from decimal import Decimal
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median,quantiles
import tarfile

STANDARD_SHA='442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad'


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if path.suffix=='.gz':
        with gzip.open(path,'wt') as stream:stream.write(text)
    else:path.write_text(text)


def module(name):
    path=Path(__file__).resolve().parents[1]/'python/deep_ep_experimental/megamoe'/(name+'.py')
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--record',required=True,type=Path)
    parser.add_argument('--frozen-manifest',type=Path)
    args=parser.parse_args()
    record=args.record.resolve();record.mkdir(parents=True,exist_ok=True)
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            if not member.isfile():continue
            path=(record/member.name).resolve()
            if record not in path.parents:raise ValueError('Archive path leaves record')
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(archive.extractfile(member).read())
    span,acceptance,clock=map(module,('int4_operator_span','int4_acceptance','int4_acceptance_clock'))
    failures=[];results=[];boundaries=[];preparation=[];a5=[];calibrations=[];profiles=[]
    binaries={row['path']:row for row in read(record/'validation/binaries.json')}
    frozen={row['path']:row for row in read(args.frozen_manifest)} if args.frozen_manifest else {}
    for name,item in binaries.items():
        try:
            if frozen:
                assert item['sha256']==frozen[name]['sha256'] and item['manifest']==frozen[name]['manifest']
            folder=record/'validation/generated'/Path(name).with_suffix('.sources').name
            for header,digest in item['manifest']['headers'].items():
                assert hashlib.sha256((folder/header).read_bytes()).hexdigest()==digest
        except (KeyError,OSError,AssertionError) as error:
            failures.append(dict(kind='Binary/header identity',library=name,error=repr(error)))
    status=read(record/'run/suite-status.json')
    try:
        assert status['state']=='complete' and status['distributed_initializations']==1
        assert len(status['rank_processes'])==16 and {r['rank'] for r in status['rank_processes']}==set(range(16))
        assert len({r['pid'] for r in status['rank_processes']})==16
        assert status['plan']['performance_cases']==8
        logs=list((record/'validation/launch').rglob('run.log'))
        assert len(logs)==1
        text=logs[0].read_text()
        assert text.count('SUITE_GROUP_BEGIN')==text.count('SUITE_GROUP_END')==len(status['completed_groups'])
    except (KeyError,OSError,AssertionError) as error:
        failures.append(dict(kind='Persistent suite session',error=repr(error)))
    for case in ('case3','case4'):
        shape=(3840,1280,24) if case=='case3' else (4096,1536,40)
        folder=record/'run/performance'/case
        for failed in folder.rglob('failure.json'):
            failures.append(dict(kind='Runtime failure',source=str(failed.relative_to(record)),data=read(failed)))
        for bs in (1,448):
            for load in ('balanced','p90'):
                key=dict(case=case,bs=bs,load=load)
                try:
                    inputs=[read(folder/f'rank_{rank:02d}/{bs}-{load}-inputs.json') for rank in range(16)]
                    profile=acceptance.route_profile([r['routes'] for r in inputs],shape[2])
                    assert all(r['profile']==profile and r['bs']==bs and r['load']==load for r in inputs)
                    profiles.append(dict(**key,profile=profile,p90_deviation=dict(
                        peak_mean=profile['peak_mean']-1.475,
                        max_rank_hot_share=max(abs(v-.318) for v in profile['rank_hot_share']),
                        top20_share=profile['top20_share']-.794) if load=='p90' else None))
                    retained=[]
                    identities=set()
                    for arm,on in enumerate((False,True,True,False)):
                        times=[];reports=[]
                        for rank in range(16):
                            local=folder/f'rank_{rank:02d}';prefix=local/f'{bs}-{load}-arm{arm}'
                            env=read(local/'environment.json');report=read(str(prefix)+'-summary.json')
                            assert env['standard_sha256']==STANDARD_SHA and not env['superkernel']
                            assert env['clock_calibration']=='replay' and env['calls_per_replay']==8 and env['replays']==1
                            assert len(set(env['l2_addresses']))==env['l2']['buffer_num']==3
                            assert env['l2']['buffer_bytes']>=env['l2']['l2_cache_bytes']
                            assert report['bs']==bs and report['load']==load and report['arm']==arm and report['candidate']==on
                            assert report['graph_correct'] and report['static_shape']==[*shape,bs] and report['profile']==profile
                            assert report['fragment'] and report['fragment_active_reset'] and report['baseline_active_reset']
                            assert report['fragment_route_adaptive'] and report['fragment_route_shortcut']
                            assert not report['fragment_bounded_reset'] and not report['fragment_activation_prefetch']
                            assert report['phase_cores']==report['baseline_phase_cores']==[17,11]
                            assert report['discard_first_calls_per_replay']==3
                            selected=report['selected_library'];identity=binaries[selected];identities.add(identity['sha256'])
                            assert identity['manifest']['shape']==[*shape,bs]
                            flags=identity['manifest']['flags']
                            for flag in ('STATIC','FIXED_SHAPE','FRAGMENT_OVERLAP','FRAGMENT_PHASE_SPLIT',
                                         'FRAGMENT_READY_CACHE','FRAGMENT_ROUTE_ADAPTIVE','FRAGMENT_ROUTE_SHORTCUT','FRAGMENT_ACTIVE_RESET'):
                                assert '-DDEEPEP_LIQUID_'+flag+'=1' in flags
                            assert not any('FRAGMENT_ROUTE_TRACE=1' in flag or 'DISPATCH_OVERLAP=1' in flag for flag in flags)
                            accuracy=read(str(prefix)+'-accuracy.json')
                            assert len(accuracy)==16 and all(r['mismatches']==0 and r['stats_match'] for r in accuracy)
                            samples=span.operator_spans(span.read_table(str(prefix)+'-op_summary.csv'),replays=1,calls_per_replay=8)
                            assert [s['call'] for s in samples]==list(range(8))
                            assert [s['call'] for s in samples if s['retained']]==list(range(3,8))
                            assert all(any('LiquidFragment' in t['Op Name'] for t in s['tasks']) for s in samples)
                            times.append([s['operator_span_us'] for s in samples]);reports.append(report)
                            boundaries.extend(dict(**key,arm=arm,rank=rank,**s) for s in samples)
                            tasks=span.read_table(str(prefix)+'-task_time.csv')
                            routes=[t for t in tasks if 'LiquidRoute' in t['kernel_name']]
                            assert len(routes)==8 and len({t['stream_id'] for t in routes})==1
                            stream_id=routes[0]['stream_id']
                            tasks=sorted((t for t in tasks if t['stream_id']==stream_id),key=lambda t:Decimal(t['task_start(us)'].strip()))
                            for call,index in enumerate(i for i,t in enumerate(tasks) if 'LiquidRoute' in t['kernel_name']):
                                prep=tasks[index-6:index]
                                assert len(prep)==6 and 'spot_l2_read_flush' in prep[0]['kernel_name']
                                assert [t['kernel_type'] for t in prep[1:4]]==['MEMCPY_ASYNC','CMO','CMO']
                                assert prep[4]['kernel_name']=='FlushICache' and prep[5]['kernel_name']=='SleepClock'
                                assert all(Decimal(prep[i]['task_stop(us)'].strip())<=Decimal(prep[i+1]['task_start(us)'].strip()) for i in range(5))
                                assert Decimal(prep[-1]['task_stop(us)'].strip())<=Decimal(tasks[index]['task_start(us)'].strip())
                                preparation.append(dict(**key,rank=rank,arm=arm,replay=0,call=call,stream=stream_id,tasks=prep,route_task=tasks[index]))
                            calibration=read(str(prefix)+'-replay0-clock-calibration.json')
                            model=clock.estimate_offset(calibration['calibration']['rows'])
                            assert list(model)==calibration['calibration']['per_rank_models'][rank]
                            assert len(calibration['calibration']['rows'])==64 and calibration['calls_per_replay']==8
                            assert len(set(calibration['call_deadline_addresses']))==8
                            calibrations.append(dict(**key,rank=rank,arm=arm,model=model))
                        summary=acceptance.summarize(times,calls_per_replay=8)
                        assert all(r['operator_span_summary']==summary for r in reports)
                        retained.extend(summary['rank_max_us'][3:8])
                        raw=read(folder/f'rank_00/{bs}-{load}-arm{arm}-raw.json')
                        assert len(raw)==1 and raw[0]['replay']==0 and len(raw[0]['calls'])==8
                        for call,item in enumerate(raw[0]['calls']):
                            assert item['call']==call and item['retained']==(call>=3)
                            ranks=item['ranks'];assert len(ranks)==16 and {r['rank'] for r in ranks}==set(range(16))
                            assert len({r['reference_cycle'] for r in ranks})==1
                            assert all(r['entered_cycle']+r['offset_cycles']<r['reference_cycle']<=r['released_cycle']+r['offset_cycles'] and r['completed_cycle']>r['released_cycle'] for r in ranks)
                            releases=[r['released_cycle']+r['offset_cycles'] for r in ranks]
                            a5.append(dict(**key,arm=arm,replay=0,call=call,retained=call>=3,ranks=ranks,skew_us=(max(releases)-min(releases))/1000))
                    assert len(retained)==20 and len(identities)==1
                    results.append(dict(**key,p50_us=median(retained),p95_us=quantiles(retained,n=100,method='inclusive')[94],
                        min_us=min(retained),max_us=max(retained),retained_rank_max_samples=20,replays=1,calls_per_replay=8,
                        discard_first_calls_per_replay=3,source_record=str(record),acceptance='正式验收待确认'))
                except (KeyError,OSError,AssertionError,ValueError,TypeError) as error:
                    failures.append(dict(**key,error=repr(error)))
    actual=dict(points=len(results),rank_calls=len(boundaries),preparation=len(preparation),a5_calls=len(a5),calibrations=len(calibrations))
    expected=dict(points=8,rank_calls=4096,preparation=4096,a5_calls=256,calibrations=512)
    complete=not failures and actual==expected
    for name,value in [('kernel-boundaries.json.gz',boundaries),('preparation-tasks.json.gz',preparation),
                       ('a5-release-audit.json.gz',a5),('clock-calibration-audit.json',calibrations),
                       ('route-profile-audit.json',profiles),('failures.json',failures)]:
        write(record/'validation'/name,value)
    write(record/'outcome.json',dict(round='R32',evidence_complete=complete,actual=actual,expected=expected,
          results=results,failures=len(failures),standard_sha256=STANDARD_SHA,acceptance='正式验收待确认',
          pending=['在线revision','客户StaticKernel解释','低BS整数P90偏差','物理跨rank时钟解释'],
          scalar='本次显式开启4场景；独立scalar-outcome.json验核' if status['plan']['scalar_scenarios'] else
                 '本次关闭；固定脚本显式可选'))
    if results:
        with (record/'performance.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    with (record/'rank-call-samples.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['case','bs','load','arm','rank','replay','call','retained','stream','operator_span_us']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({field:row[field] for field in fields} for row in boundaries)
    print('GPT_SUITE_AUDITED',json.dumps(dict(evidence_complete=complete,actual=actual,expected=expected,failures=failures,results=results),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
