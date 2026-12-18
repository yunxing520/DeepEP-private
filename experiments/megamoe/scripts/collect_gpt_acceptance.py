"""Collect a complete or failed suite without launching any NPU workload."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='ubx1')
    parser.add_argument('--container',default='my_megamoe_node0')
    parser.add_argument('--remote-output',required=True)
    parser.add_argument('--archive',type=Path,required=True)
    args=parser.parse_args()
    if not args.remote_output.startswith('/') or args.archive.exists():
        parser.error('Use an absolute remote output and a new archive path')
    code='''from pathlib import Path
import hashlib,io,json,sys,tarfile
root=Path(REMOTE_OUTPUT)
names=set()
for path in root.rglob('*-static-shape.json'):
 data=json.loads(path.read_text());names.update(data[k] for k in ('baseline_library','candidate_library'))
for path in root.rglob('*-trace-environment.json'):
 data=json.loads(path.read_text());names.update(data[k] for k in ('library','normal_library') if data.get(k))
identities=[]
for name in sorted(names):
 path=Path(name);manifest=json.loads((path.with_suffix('.sources')/'manifest.json').read_text())
 identities.append(dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),manifest=manifest))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
 def member(name,data):
  payload=json.dumps(data,indent=2).encode();info=tarfile.TarInfo(name);info.size=len(payload)
  archive.addfile(info,io.BytesIO(payload))
 member('validation/binaries.json',identities)
 for item in identities:
  folder=Path(item['path']).with_suffix('.sources');archive.add(folder,arcname='validation/generated/'+folder.name)
 if root.exists():
  for path in sorted(root.rglob('*')):
   if any(part.endswith('-profiler') for part in path.relative_to(root).parts[:-1]):continue
   target='run/'+str(path.relative_to(root))
   if path.is_file():archive.add(path,arcname=target)
   elif path.name.endswith('-profiler'):
    output=io.BytesIO()
    with tarfile.open(fileobj=output,mode='w:gz') as nested:nested.add(path,arcname=path.name)
    payload=output.getvalue();info=tarfile.TarInfo(target+'.tar.gz');info.size=len(payload)
    archive.addfile(info,io.BytesIO(payload))
    for pattern,suffix in [('op_summary_*.csv','-op_summary.csv'),('task_time.csv','-task_time.csv')]:
     files=list(path.rglob(pattern))
     if len(files)==1:archive.add(files[0],arcname=target.replace('-profiler',suffix))
     else:member(target+suffix+'-incomplete.json',dict(files=len(files)))
 status=root/'suite-status.json'
 session=json.loads(status.read_text()).get('session') if status.exists() else None
 launches=[root.parent/'logs'/('suite-'+session)] if session else sorted((root.parent/'logs').glob('suite-*'))
 for path in launches:
  archive.add(path,arcname='validation/launch/'+path.name)
'''.replace('REMOTE_OUTPUT',repr(args.remote_output))
    args.archive.parent.mkdir(parents=True,exist_ok=True)
    with args.archive.open('wb') as output:
        subprocess.run(['ssh',args.host,'docker','exec','-i',args.container,'python3','-'],
                       input=code.encode(),stdout=output,check=True)
    print('GPT_SUITE_COLLECTED',args.archive,args.archive.stat().st_size,flush=True)


if __name__=='__main__':
    main()
