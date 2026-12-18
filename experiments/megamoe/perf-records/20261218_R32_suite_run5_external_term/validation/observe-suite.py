from pathlib import Path
from datetime import datetime, timezone
import json
import re
import subprocess
import time

root = Path('/data03/rrh/code/improve/DeepEP-gpt/analysis/r32-20261218/output')
run = root / 'suite-run5'
logs = root / 'logs/suite-20261218T094752Z-2914229'
result = dict(at=datetime.now(timezone.utc).isoformat(), wrapper_alive=Path('/proc/2914229').exists())
status = run / 'suite-status.json'
if status.exists():
    result['suite_status'] = json.loads(status.read_text())
lease = logs / 'lease.log'
if lease.exists():
    result['lease_tail'] = lease.read_text().splitlines()[-3:]
npu = logs / 'npu-before.log'
if npu.exists():
    for attempt in range(5):
        text = npu.read_text()
        if len(re.findall(r'Ascend950PR +\| OK', text)) == 16 and 'Process id' in text:
            break
        if attempt < 4:
            time.sleep(.25)
    result['device_snapshot_complete'] = len(re.findall(r'Ascend950PR +\| OK', text)) == 16
    result.update(idle=text.count('No running processes found in NPU'),
                  healthy=len(re.findall(r'Ascend950PR +\| OK', text)), other_ranks=text.count('ubx16_diag'))
try:
    probe = subprocess.run(['bash', '-lc',
        'source /usr/local/Ascend/cann-9.2.T101/set_env.sh && '
        'export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:'
        '/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-} && exec npu-smi info'],
        capture_output=True, text=True, timeout=10)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (logs / ('npu-observation-' + stamp + '.log')).write_text(probe.stdout + probe.stderr)
    result['live_device_snapshot'] = dict(returncode=probe.returncode,
        healthy=len(re.findall(r'Ascend950PR +\| OK', probe.stdout)),
        idle=probe.stdout.count('No running processes found in NPU'),
        external_diag_ranks=probe.stdout.count('ubx16_diag'))
    if probe.returncode:
        result['live_device_snapshot']['error'] = probe.stderr[:1000]
except (OSError, subprocess.TimeoutExpired) as error:
    result['live_device_snapshot_error'] = repr(error)
exit_status = logs / 'exit-status.json'
if exit_status.exists():
    result['exit_status'] = json.loads(exit_status.read_text())
result['perf_arm_reports_rank0'] = len(list(run.glob('performance/*/rank_00/*-summary.json')))
result['scalar_reports_rank0'] = len(list(run.glob('scalar/*/rank_00/*-summary.json')))
runtime = logs / 'run.log'
if runtime.exists():
    with runtime.open() as stream:
        tail = []
        for line in stream:
            tail.append(line.rstrip()[:500])
            if len(tail) > 8:
                tail.pop(0)
    result['runtime_tail'] = tail
print(json.dumps(result, ensure_ascii=False))
