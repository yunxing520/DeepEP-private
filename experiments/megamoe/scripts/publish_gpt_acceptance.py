"""Publish verified suite data and the reusable run instructions."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads((args.record/'outcome.json').read_text())
    scalar_path=args.record/'scalar-outcome.json'
    scalar=json.loads(scalar_path.read_text()) if scalar_path.exists() else None
    rows=data['results'];out=args.output;out.mkdir(parents=True,exist_ok=True)
    for name in ('performance.csv','rank-call-samples.csv','outcome.json'):
        path=args.record/name
        if path.exists():shutil.copy2(path,out/name)
    audit=out/'validation';audit.mkdir(exist_ok=True)
    for name in ('route-profile-audit.json','failures.json','clock-calibration-audit.json',
                 'a5-release-audit.json.gz','kernel-boundaries.json.gz','preparation-tasks.json.gz'):
        shutil.copy2(args.record/'validation'/name,audit/name)
    status=[]
    for case in ('case3','case4'):
        for bs in (1,448):
            for load in ('balanced','p90'):
                found=next((r for r in rows if (r['case'],r['bs'],r['load'])==(case,bs,load)),None)
                status.append(dict(case=case,bs=bs,load=load,status='已测量，正式验收待确认' if found else '未完成'))
    with (out/'performance-matrix-status.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['case','bs','load','status']);writer.writeheader();writer.writerows(status)
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    progress=dict(at=stamp,round='R32',performance_complete=len(rows),performance_expected=8,
                  evidence_complete=data['evidence_complete'],summary=rows,scalar=scalar or data['scalar'],
                  standard_sha256=data['standard_sha256'],formal_acceptance=data['acceptance'],pending=data['pending'])
    (out/'progress.json').write_text(json.dumps(progress,indent=2,ensure_ascii=False)+'\n')
    lines=['# GPT 性能测试结果','',f'更新时间：{stamp}。性能完成{len(rows)}/8，独立证据完整={data["evidence_complete"]}。',
           '', '范围：case3/case4 × BS1/448 × 均衡/P90。一次设备锁、一个torchrun、16rank持续进程。',
           '本次显式开启4个case3打点场景。' if scalar else data['scalar'],
           '固定脚本每次默认测性能，仅显式 `--diagnostics case3` 追加4个打点场景。','',
           '|模型|BS|负载|P50 µs|P95 µs|最小 µs|最大 µs|样本|','|---|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'|{row["case"]}|{row["bs"]}|{row["load"]}|{row["p50_us"]:.3f}|{row["p95_us"]:.3f}|{row["min_us"]:.3f}|{row["max_us"]:.3f}|{row["retained_rank_max_samples"]}|')
    lines+=['','每臂图内8次完整调用，replay一次，舍弃call0/1/2；四个相同冻结GPT内核臂合并20个rank-max样本。',
            '耗时为CANN真实Route开始到Combine结束，逐调用取16rank最大。原始4096个rank/call边界、缓存准备、A5校准及释放记录可复算。',
            '同stream L2容量刷新并只回装激活→64KiB NOP→A5→算子；SK关闭、完整shape静态编译。','',
            f'上传范式SHA-256：`{data["standard_sha256"]}`；在线revision尚无查看权限。',
            'P90目标1.475/31.8%/79.4%；实际路由整数偏差见validation/route-profile-audit.json。','',
            '**正式验收待确认**：'+ '、'.join(data['pending'])+'。','',
            '[性能CSV](performance.csv) · [逐rank/call样本](rank-call-samples.csv) · [验核结果](outcome.json)',
            '[固定脚本运行说明](test-suite/experiments/megamoe/docs/gpt-acceptance-suite.md)',
            '失败尝试及原始profiler保存在Git正式记录目录；复用脚本在test-suite目录，Git备份在backups目录。']
    if scalar:
        lines+=['',f'打点完成{scalar["scenarios"]}/4场景，原始rank/call记录{scalar["rank_calls"]}/512，'
                f'标量事件{scalar["event_points"]}条；证据完整={scalar["evidence_complete"]}。',
                '[4张核内打点图与Perfetto trace](scalar/README.md) · [全部打点CSV](scalar/scalar-points.csv)',
                '打点含观察开销，其耗时不混入上述独立性能表。']
    (out/'progress.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(progress,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
