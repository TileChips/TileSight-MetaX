"""Copy pinned frozen inputs to a fresh external directory and actually replay."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--input-freeze-sha256',required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
source=a.case.resolve();target=a.external.resolve()
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
if sha(source/'input_freeze.json')!=a.input_freeze_sha256:raise ValueError('external input-freeze pin mismatch')
if target.exists() or target.is_relative_to(source):raise FileExistsError('fresh external replay directory required')
frozen=json.loads((source/'input_freeze.json').read_text());target.mkdir(parents=True)
for rel,digest in frozen['files'].items():
 path=(source/rel).resolve()
 if not path.is_relative_to(source) or sha(path)!=digest:raise ValueError('input drift '+rel)
 dest=target/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
for rel in ('input_freeze.json','input_freeze.sha256'):shutil.copy2(source/rel,target/rel)
r=subprocess.run([sys.executable,str(target/'cpu_worker.py'),'--mode','replay','--base',str(target)],capture_output=True,text=True)
checks={name:json.loads((source/(name+'.json')).read_text())==json.loads((target/('replay_'+name+'.json')).read_text()) for name in ('analysis_result','prediction','program_snapshot','configuration')} if r.returncode==0 else {}
if r.returncode==0:checks['perfetto']=json.loads((source/'perfetto.json').read_text())==json.loads((target/'replay_perfetto.json').read_text())
record={'status':'pass' if r.returncode==0 and all(checks.values()) else 'failed','exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'checks':checks,'input_freeze_sha256':a.input_freeze_sha256,'external':str(target),'source':str(source)}
a.receipt.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2));raise SystemExit(0 if record['status']=='pass' else 1)
