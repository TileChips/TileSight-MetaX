import sys,os,shutil,subprocess,tempfile,argparse,concurrent.futures,traceback
from pathlib import Path
from collections import Counter
from .common import *
from .policy import REGISTRY
OLD='predict18_20261030_f44aaedd';OLDSHAS={'input_freeze.json':'53ecf86cb818fbbdb33a018abda73a4939abcd5509d86d34125ad12c0d094884','output_freeze.json':'1109fb81b3c8cab704d228738a3f4ec55055aa4eea8f8025958f5f42f1f65deb','delivery_manifest.json':'2a3eb84909dfe9c0ef1fbc8012914efa231a6fb0cbaad9797c5a8109fd0a35b7'}
MODULE='coverage_v1';BASEPROJECT=Path(__file__).resolve().parents[4]

def code_files(root):
 return {str(p.relative_to(root)):sha(p) for p in (root/'tilesight/c500_prediction'/MODULE).glob('*.py')}|{'tools/c500_coverage.py':sha(root/'tools/c500_coverage.py')}
def copy_code(root,dest):
 names=[x['path'] for x in read(root/'provenance/baseline_manifest.json')['files']]+['tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json','tilesight/c500_prediction/__init__.py']+list(code_files(root))
 for n in names:
  t=dest/n;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,t)
 # The CPU reference frontend remains versioned and byte-identical.
 for module in ('stage2b_v1','stage2a_r1b'):
  for f in (root/'tilesight/c500_prediction'/module).glob('*.py'):
   d=dest/f.relative_to(root);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,d)

def script():
 return '''import sys,importlib.util
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE/'code/TileSight'
spec=importlib.util.spec_from_file_location('coverage_guard',ROOT/'tilesight/c500_prediction/coverage_v1/guard.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
events=g.install([sys.argv[i+1] for i,x in enumerate(sys.argv) if x=='--deny-root'])
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.coverage_v1.worker import main
if __name__=='__main__':main(BASE,events)
'''

def initialize(a,root):
 out=a.output_root;meta=out/'runs'/a.run_id
 if meta.exists():return read(meta/'selected360.json')
 for run,h in ((A,ASHA),(B,BSHA)):
  if sha(out/'runs'/run/'freeze.json')!=h:raise ValueError('trusted source core mismatch')
 if sha(out/'runs'/B/'completion_manifest.json')!=BCSHA:raise ValueError('trusted completion mismatch')
 for name,h in OLDSHAS.items():
  if sha(out/'runs'/OLD/name)!=h:raise ValueError('old18 external anchor mismatch')
 old=read(out/'current_prediction_index.json');assert old['success_count']==18;old18={r['case'] for r in old['cases']};assert len(old18)==18
 rows=read(out/'runs'/B/'index.json')['cases']+read(out/'runs'/A/'index.json')['cases'];rows=[r for r in rows if r['case'] not in old18];assert len(rows)==360 and len({r['case'] for r in rows})==360
 for r in rows:
  r.setdefault('category','Elementwise')
  r['source_run']=A if '/'+A in r['archive'] else B
  r['batch']='A138' if r.get('Program_present') or (out/r['archive']/'Program.snapshot.json').exists() else 'B222'
  if r['operator']=='034_relu':r['category']='ReLU'
 assert Counter(r['batch'] for r in rows)=={'A138':138,'B222':222}
 meta.mkdir(parents=True);dump(meta/'selected360.json',rows);dump(meta/'old18_cases.json',sorted(old18));shutil.copy2(out/'current_prediction_index.json',meta/'current_prediction_index.predict18.original.json');dump(meta/'historical_path_mapping.json',{'current_prediction_index.json':str((meta/'current_prediction_index.predict18.original.json').relative_to(out)),'old_delivery_external_sha256':OLDSHAS['delivery_manifest.json'],'old_manifest_not_resigned':True})
 dump(meta/'assumption_registry.json',REGISTRY);dump(meta/'initial_code_manifest.json',code_files(root));dump(meta/'identity.json',{'run_id':a.run_id,'target':378,'retained_old18':OLD,'new_cases':360,'scope':'coverage-first, frozen disclosed assumptions, target timing forbidden'})
 # Reuse the prior independently anchored all-history inventory, plus its outputs and delivery.
 seal=read(out/'runs'/OLD/'old_output_seal.json')
 for name in ('output_freeze.json','delivery_manifest.json'):
  seal.update(read(out/'runs'/OLD/name)['files'])
 for name,h in OLDSHAS.items():seal['runs/'+OLD+'/'+name]=h
 dump(meta/'old_output_seal.json',seal);dump(meta/'old_code_seal.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and MODULE not in p.parts and p.name!='c500_coverage.py' and '__pycache__' not in p.parts})
 return rows

def prepare_one(a,root,row):
 out=a.output_root;meta=out/'runs'/a.run_id;src=out/row['archive'];base=out/row['operator']/row['case']/'runs'/a.run_id
 if (base/'input_freeze.json').exists():return read(base/'prepared.json')
 if base.exists():
  history=base/'preparation_attempts';history.mkdir(exist_ok=True);n=1
  while (history/('attempt_%03d'%n)).exists():n+=1
  saved=history/('attempt_%03d'%n);saved.mkdir()
  for f in list(base.iterdir()):
   if f.name!='preparation_attempts':shutil.move(str(f),saved/f.name)
  dump(saved/'engineering_recovery.json',{'reason':'pre-freeze preparation failure retained; fresh code and inputs rebuilt, no old success consumed','new_attempt':n+1})
 else:base.mkdir(parents=True)
 run=row['source_run'];core=read(out/'runs'/run/'freeze.json');completion=read(out/'runs'/B/'completion_manifest.json') if run==B else {'files':{}}
 shutil.copy2(out/'runs'/run/'freeze.json',base/'source_freeze.original.json')
 if run==B:shutil.copy2(out/'runs'/B/'completion_manifest.json',base/'source_completion.original.json')
 prefix=row['archive']+'/';scope=[]
 for anchor,collection in [('core',core['files']),('completion',completion['files'])]:
  for k,h in collection.items():
   if not k.startswith(prefix):continue
   n=k[len(prefix):];p=Path(n)
   if p.parts[0]=='code' or p.suffix in ('.so','.pkl','.pickle') or p.name.endswith('.tar.gz') or p.name in ('result.json','samples.csv'):continue
   source=out/k
   if sha(source)!=h:raise ValueError('source hash drift '+k)
   target=base/'source'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);scope.append({'anchor':anchor,'source_key':k,'local_path':str(target.relative_to(base)),'sha256':h})
 dump(base/'freeze_scope.json',{'case':row['case'],'files':scope,'scope':'only this case subset of immutable original global source core/completion; no cross-case dependency'})
 dump(base/'artifact_locations.json',{'source_root_historical':str(src.resolve()),'mapping':{x['source_key']:x['local_path'] for x in scope}})
 dump(base/'admission_review.json',{'case':row['case'],'operator':row['operator'],'category':row['category'],'run_id':a.run_id,'coverage_authorized':True,'source_run':run,'source_core_sha256':ASHA if run==A else BSHA,'source_prefix':prefix,'historical_false_flags_unchanged':True,'new_authorization':'latest user coverage-first policy; explicit fixed assumptions permitted','target_timing_access':False})
 copy_code(root,base/'code/TileSight');(base/'replay.py').write_text(script());shutil.copy2(meta/'assumption_registry.json',base/'assumption_registry.json')
 receipt=invoke(base,'prepare',None,None,())
 if receipt.get('status')!='prepared':raise RuntimeError(str(receipt))
 dump(base/'prepared.json',receipt)
 dump(base/'input_freeze.json',{'case':row['case'],'files':manifest(base),'old18':read(meta/'old18_cases.json'),'assumption_sha256':sha(base/'assumption_registry.json'),'stage':'before any analyze'})
 return receipt

def invoke(base,command,out,anchor,deny):
 args=[sys.executable,str(base/'replay.py'),command]
 if out:args+=['--output',str(out)]
 if anchor:args+=['--input-sha256',anchor]
 for d in deny:args+=['--deny-root',str(d)]
 r=subprocess.run(args,text=True,capture_output=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
 if r.returncode:raise RuntimeError(r.stderr[-7000:]+r.stdout[-1000:])
 return json.loads(r.stdout.splitlines()[-1])

def one(a,root,row):
 out=a.output_root;meta=out/'runs'/a.run_id;base=out/row['operator']/row['case']/'runs'/a.run_id
 if (base/'archive_freeze.json').exists():
  f=read(base/'archive_freeze.json');check(base,f['files']);r=read(base/'delivery_row.json');r['archive_sha256']=sha(base/'archive_freeze.json');r['current_package']=str((base.parent.parent/'prediction_current').relative_to(out));return r
 try:
  prepare_one(a,root,row);anchor=sha(base/'input_freeze.json');attemptnum=1
  while (base/('attempt_%03d'%attemptnum)).exists():attemptnum+=1
  attempt=base/('attempt_%03d'%attemptnum)
  with tempfile.TemporaryDirectory(prefix='c500_coverage_analyze_') as tmp:
   temp=Path(tmp)/'output';receipt=invoke(base,'predict',temp,anchor,());shutil.copytree(temp,attempt)
  if receipt['status']!='success':raise ValueError(str(receipt))
  for f in attempt.iterdir():shutil.copy2(f,base/f.name)
  dump(base/'output_freeze.json',{'input_sha256':anchor,'files':{str(f.relative_to(base)):sha(f) for f in base.iterdir() if f.is_file() and f.name not in read(base/'input_freeze.json')['files'] and f.name not in ('input_freeze.json','output_freeze.json')},'attempt':attempt.name,'target_comparison':'pending'})
  deny=[BASEPROJECT/'src/TileSight_75428c41b7a1',BASEPROJECT/'TileOPs-Metax_20f4badf6919',BASEPROJECT/'run/150TestCASES_C500_20261029',root.resolve(),out.resolve()]
  with tempfile.TemporaryDirectory(prefix='c500_coverage_migrate_') as tmp:
   migrated=Path(tmp)/'case';shutil.copytree(base,migrated);dest=Path(tmp)/'replay';r=invoke(migrated,'predict',dest,anchor,deny)
   if r['status']!='success':raise ValueError('replay failed '+str(r))
   for name in ('AnalysisResult.json','Perfetto.json','prediction.json'):
    if read(dest/name)!=read(base/name):raise ValueError('replay semantic/value/structure mismatch '+name)
   migration={'status':'PASS','denied_roots':[str(x) for x in deny],'numeric_prediction_equal':True,'AnalysisResult_equal':True,'Perfetto_equal':True,'input_sha256':anchor,'actual_imports':read(dest/'import_receipt.json'),'guard':read(dest/'read_guard.json'),'independent_replay_scope':'official frozen Program deserialize + frozen configuration regenerate + full official analyze, not only hash check'}
  dump(base/'migration_receipt.json',migration)
  result={**receipt,'operator':row['operator'],'category':row['category'],'archive':str(base.relative_to(out)),'input_sha256':anchor,'output_sha256':sha(base/'output_freeze.json'),'replay_status':'PASS'}
  dump(base/'delivery_row.json',result);dump(base/'archive_freeze.json',{'files':manifest(base),'input_sha256':anchor,'output_sha256':sha(base/'output_freeze.json'),'comparison_status':'pending'});result['archive_sha256']=sha(base/'archive_freeze.json')
  publish(a,base,result);print(row['case']+' success '+str(receipt['prediction_us'])+' us',flush=True);return result
 except Exception as e:
  failure={'case':row['case'],'operator':row['operator'],'category':row['category'],'status':'engineering_failure','reason':str(e),'archive':str(base.relative_to(out)),'traceback':traceback.format_exc(),'counted_complete':False};dump(meta/'failures'/ (row['case']+'.json'),failure);print(row['case']+' FAILED '+str(e)[-350:],flush=True);return failure

def publish(a,base,row):
 case=base.parent.parent;dest=case/'prediction_current'
 if dest.exists():raise FileExistsError('new360 cannot consume prior current success '+str(dest))
 shutil.copytree(base,dest);row['current_package']=str(dest.relative_to(a.output_root));row['archive_sha256']=sha(base/'archive_freeze.json')
 (case/'prediction_report.md').write_bytes((base/'report.md').read_bytes())

def update_index(a,rows):
 meta=a.output_root/'runs'/a.run_id;old=read(meta/'current_prediction_index.predict18.original.json');success=[r for r in rows if r['status']=='success'];cases=old['cases']+success
 index={'run_id':a.run_id,'retained18_run':OLD,'success_count':len(cases),'candidate_total':378,'partial_prediction_delivery':len(cases)!=378,'comparison_status':'pending','cases':cases,'new_case_primary_groups':dict(Counter(r['primary_group'] for r in success)),'new_case_assumption_tags':dict(Counter(t for r in success for t in r['assumption_tags'])),'baseline_retained18':18,'unsuccessful':[r for r in rows if r['status']!='success'],'FP8_excluded':2,'statement':'预测已冻结，尚未进行本轮实测误差比较'}
 dump(meta/'index.json',index);dump(a.output_root/'current_prediction_index.json',index)
 return index

def run(a,root):
 rows=initialize(a,root);meta=a.output_root/'runs'/a.run_id;done=read(meta/'index.json')['cases'][18:] if (meta/'index.json').exists() else [];known={r['case'] for r in done if r['status']=='success'}
 order={'A138':0,'Elementwise':1,'ReLU':1,'Reduction':2,'Normalization':3,'GEMM':4,'Conv':5,'Pool':6};selected=[r for r in rows if (a.batch=='all' or r['batch']==a.batch or r['category']==a.batch) and r['case'] not in known];selected.sort(key=lambda r:(0 if r['batch']=='A138' else order[r['category']],r['case']))
 # Small deterministic batches publish incrementally, then continue to next family.
 for offset in range(0,len(selected),a.batch_size):
  group=selected[offset:offset+a.batch_size]
  with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:new=list(pool.map(lambda r:one(a,root,r),group))
  names={r['case'] for r in new};done=[r for r in done if r['case'] not in names]+new;index=update_index(a,done);print('CUMULATIVE '+str(index['success_count'])+'/378 '+str(index['new_case_primary_groups']),flush=True)
 return index['success_count'] if selected else len(known)+18

def verify(a,root):
 meta=a.output_root/'runs'/a.run_id
 if not a.freeze_sha256 or sha(meta/'campaign_freeze.json')!=a.freeze_sha256:raise ValueError('external campaign freeze SHA mandatory and must match')
 before=sha(meta/'campaign_freeze.json');f=read(meta/'campaign_freeze.json');check(a.output_root,f['files'])
 for r in read(meta/'index.json')['cases']:
  b=a.output_root/r['archive'];check(b,read(b/'input_freeze.json')['files']);check(b,read(b/'archive_freeze.json')['files'])
 for r in read(meta/'index.json')['cases'][18:]:
  for path in (r['archive'],r['current_package']):
   b=a.output_root/path;check(b,read(b/'archive_freeze.json')['files']);check(b/'delivery',read(b/'delivery/appendix_freeze.json')['files'])
 if sha(meta/'campaign_freeze.json')!=before:raise AssertionError('read-only verify changed freeze')
 return {'status':'PASS','read_only':True,'cases':read(meta/'index.json')['success_count']}

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['run','verify']);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--batch',default='all');p.add_argument('--workers',type=int,default=6);p.add_argument('--batch-size',type=int,default=24);p.add_argument('--freeze-sha256');a=p.parse_args();a.output_root=a.output_root.resolve();root=Path(__file__).resolve().parents[3];print(run(a,root) if a.command=='run' else verify(a,root))
