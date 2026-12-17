import sys,os,shutil,tempfile,subprocess,concurrent.futures,argparse,json,traceback
from pathlib import Path
from .common import *
from .policy import POLICY
from .worker import ADMITTED,CAMPAIGN_SHA
MODULE='reduction_v2';PROJECT=Path(__file__).resolve().parents[4]
def code_files(root):
 files={str(p.relative_to(root)):sha(p) for p in (root/'tilesight/c500_prediction'/MODULE).rglob('*') if p.is_file() and '__pycache__' not in p.parts};files['tools/c500_reduce20.py']=sha(root/'tools/c500_reduce20.py')
 scan=root/'tests/c500_prediction/test_reduction_v2_scan.py'
 if scan.exists():files[str(scan.relative_to(root))]=sha(scan)
 return files

def copy_code(root,dest,old):
 baseline=read(root/'provenance/baseline_manifest.json');names=[x['path'] for x in baseline['files']]+['tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json','tilesight/c500_prediction/__init__.py']+list(code_files(root));m=read(old/'archive_freeze.json')['files']
 for n in names:
  if n in [x['path'] for x in baseline['files']]+['tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json']:
   if m.get('code/TileSight/'+n)!=sha(root/n):raise ValueError('official baseline/loader/profile source drift '+n)
  p=dest/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,p)

def bootstrap():
 return '''import sys,importlib.util
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE/'code/TileSight'
spec=importlib.util.spec_from_file_location('reduce20_guard',ROOT/'tilesight/c500_prediction/reduction_v2/guard.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
events=g.install([sys.argv[i+1] for i,x in enumerate(sys.argv) if x=='--deny-root'])
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.reduction_v2.worker import main
if __name__=='__main__':main(BASE,events)
'''

def local_verifier():
 return '''"""Read-only case verification; external archive SHA required."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--archive-sha256',required=True);a=p.parse_args()
b=Path(__file__).resolve().parent
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
assert sha(b/'archive_freeze.json')==a.archive_sha256,'external archive SHA mismatch'
freeze=json.loads((b/'archive_freeze.json').read_text())
for n,h in freeze['files'].items():
 q=b/n;assert q.resolve().is_relative_to(b) and not q.is_symlink(),'unsafe path'
 assert sha(q)==h,'hash drift '+n
print(json.dumps({'status':'PASS','files':len(freeze['files']),'read_only':True,'scope':'archive byte integrity; independent CPU rebuild/analyze requires rebuild_replay.py predict'}))
'''

def invoke(base,command,out=None,anchor=None,deny=()):
 args=[sys.executable,str(base/'rebuild_replay.py'),command]
 if out:args+=['--output',str(out)]
 if anchor:args+=['--input-sha256',anchor]
 for x in deny:args+=['--deny-root',str(x)]
 r=subprocess.run(args,text=True,capture_output=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
 if r.returncode:raise RuntimeError(r.stderr[-10000:]+r.stdout[-1000:])
 return json.loads(r.stdout.splitlines()[-1])

def initialize(a,root):
 out=a.output_root;meta=out/'runs'/a.run_id
 if (meta/'source_index.json').exists():return read(meta/'source_index.json')
 if sha(out/'runs/coverage_20261030_04f16b96/campaign_freeze.json')!=CAMPAIGN_SHA:raise ValueError('source campaign anchor mismatch')
 frozen=read(out/'runs/coverage_20261030_04f16b96/campaign_freeze.json');idx=out/'current_prediction_index.json'
 if sha(idx)!=frozen['files']['current_prediction_index.json']:raise ValueError('expected original378 baseline index before this calibration')
 old=read(idx);assert len(old['cases'])==378
 selected=[r for r in old['cases'] if r['case'] in ADMITTED];assert len(selected)==20 and {x['case'] for x in selected}==set(ADMITTED)
 meta.mkdir(parents=True,exist_ok=True);shutil.copy2(idx,meta/'previous_global_index.original.json');dump(meta/'source_index.json',selected);dump(meta/'fixed_policy.json',POLICY);dump(meta/'code_manifest.json',code_files(root));dump(meta/'run_identity.json',{'run_id':a.run_id,'selected_exact20':ADMITTED,'source_campaign_sha256':CAMPAIGN_SHA,'method':'compiled structure correction, fixed independent cost policy; no target timing fit','source_input_payload_pruned':True})
 oldfiles={}
 for row in selected:
  b=out/row['current_package'];oldfiles.update({str((b/n).relative_to(out)):h for n,h in read(b/'archive_freeze.json')['files'].items()});oldfiles[str((b/'archive_freeze.json').relative_to(out))]=row['archive_sha256']
 dump(meta/'previous20_seal.json',oldfiles)
 dump(meta/'old_code_seal.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and MODULE not in p.parts and p.name!='c500_reduce20.py' and p.name!='test_reduction_v2_scan.py' and '__pycache__' not in p.parts})
 return selected

def prepare_one(a,root,row):
 out=a.output_root;meta=out/'runs'/a.run_id;old=out/row['current_package'];base=out/row['operator']/row['case']/'runs'/a.run_id
 if (base/'input_freeze.json').exists():return read(base/'prepared.json')
 if base.exists():raise ValueError('partial preparation retained; use explicit new engineering attempt '+str(base))
 base.mkdir(parents=True);shutil.copytree(old/'source',base/'source',ignore=shutil.ignore_patterns('*.so','*.pkl','*.pickle','*.pt','__pycache__','code'))
 prev=read(old/'archive_freeze.json')['files'];scope={str(f.relative_to(base)):sha(f) for f in (base/'source').rglob('*') if f.is_file()}
 if not all(prev.get(k)==h for k,h in scope.items()):raise ValueError('source subset mismatch')
 dump(base/'source_scope.json',{'files':scope,'scope':'only this case local compiled evidence; previous archive manifest is subset authority'})
 shutil.copy2(old/'archive_freeze.json',base/'previous_archive_freeze.original.json');shutil.copy2(meta/'previous_global_index.original.json',base/'previous_prediction_index.original.json');shutil.copy2(out/'runs/coverage_20261030_04f16b96/campaign_freeze.json',base/'previous_campaign_freeze.original.json')
 dump(base/'admission_review.json',{'case':row['case'],'operator':row['operator'],'run_id':a.run_id,'user_approved_structure_calibration':True,'scope':'exact selected20; official C500/KB/analyze; native compiled structure correction before cost calibration','previous_package_historical_path':str(old),'source_case_archive_sha256':row['archive_sha256'],'target_timing_not_an_input':True})
 dump(base/'artifact_locations.json',{'previous_source_prefix':str(old/'source'),'local_source_prefix':'source','previous_campaign':'previous_campaign_freeze.original.json','previous_case_manifest':'previous_archive_freeze.original.json','historical_paths_preserved_in_original_files':True})
 copy_code(root,base/'code/TileSight',old);(base/'rebuild_replay.py').write_text(bootstrap());(base/'verify_archive.py').write_text(local_verifier());shutil.copy2(meta/'fixed_policy.json',base/'fixed_policy.json')
 (base/'REPLAY.md').write_text('本地独立重建与CPU分析：使用兼容Python/NumPy/SciPy/ml-dtypes环境，运行 `python rebuild_replay.py predict --input-sha256 <input_freeze.json外部SHA> --output <新的外部输出目录>`。可重复传入 `--deny-root` 拒绝历史源根；模块只能来自本地code/TileSight。只读字节核验：`python verify_archive.py --archive-sha256 <archive_freeze.json外部SHA>`。每层Perfetto最多展示2周期，完整计数与时长在AnalysisResult；实际GPU执行、最终ISA和物理成本未认证。比较附件是独立comparison_freeze，不改输入/输出或archive冻结。\n')
 receipt=invoke(base,'prepare');assert receipt['status']=='prepared';dump(base/'prepared.json',receipt)
 dump(base/'input_freeze.json',{'case':row['case'],'files':manifest(base),'policy_sha256':sha(base/'fixed_policy.json'),'scope':'frozen before new TS analyze; no old/measured timing enters builder/cost policy'});return receipt

def prepare_all(a,root):
 rows=initialize(a,root);meta=a.output_root/'runs'/a.run_id
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
  receipts=list(ex.map(lambda r:prepare_one(a,root,r),rows))
 records=[{'case':r['case'],'operator':r['operator'],'archive':r['operator']+'/'+r['case']+'/runs/'+a.run_id,'input_sha256':sha(a.output_root/r['operator']/r['case']/'runs'/a.run_id/'input_freeze.json')} for r in rows]
 dump(meta/'input_index.json',records);dump(meta/'input_freeze_manifest.json',{'cases':records,'policy_sha256':sha(meta/'fixed_policy.json'),'code_manifest_sha256':sha(meta/'code_manifest.json'),'all20_prepared_before_any_analysis':True});print({'prepared':len(receipts),'input_manifest_sha256':sha(meta/'input_freeze_manifest.json')},flush=True)

def predict_all(a,root):
 meta=a.output_root/'runs'/a.run_id
 if not (meta/'input_freeze_manifest.json').exists():raise ValueError('all20 inputs must freeze first')
 check(root,read(meta/'code_manifest.json'))
 deny=[PROJECT/'src/TileSight_75428c41b7a1',PROJECT/'TileOPs-Metax_20f4badf6919',PROJECT/'run/150TestCASES_C500_20261029',root.resolve(),a.output_root.resolve()]
 def one(row):
  base=a.output_root/row['archive']
  if (base/'archive_freeze.json').exists():
   check(base,read(base/'archive_freeze.json')['files']);r=read(base/'delivery_row.json');r['archive_sha256']=sha(base/'archive_freeze.json');return r
  attempt=base/'attempt_001'
  if attempt.exists():raise ValueError('failed attempt retained, no reuse '+str(attempt))
  try:
   with tempfile.TemporaryDirectory(prefix='reduce20_analyze_') as tmp:
    dest=Path(tmp)/'output';r=invoke(base,'predict',dest,row['input_sha256']);shutil.copytree(dest,attempt)
   if r['status']!='success':raise ValueError(str(r))
   for p in attempt.iterdir():shutil.copy2(p,base/p.name)
   dump(base/'output_freeze.json',{'input_sha256':row['input_sha256'],'files':{str(p.relative_to(base)):sha(p) for p in attempt.iterdir()},'attempt':'attempt_001','before_target_comparison':True})
   with tempfile.TemporaryDirectory(prefix='reduce20_migrate_') as tmp:
    b=Path(tmp)/'case';shutil.copytree(base,b);dest=Path(tmp)/'replay';again=invoke(b,'predict',dest,row['input_sha256'],deny)
    if again['status']!='success':raise ValueError('migration replay failure '+str(again))
    for n in ('AnalysisResult.json','Perfetto.json','prediction.json'):
     if read(dest/n)!=read(base/n):raise ValueError('nondeterministic replay '+n)
    dump(base/'migration_receipt.json',{'status':'PASS','denied_roots':[str(x) for x in deny],'rebuild_snapshot_equal':True,'AnalysisResult_equal':True,'Perfetto_equal':True,'configuration_semantic_equal':True,'actual_imports':read(dest/'runtime_provenance.json'),'read_guard':read(dest/'read_guard.json'),'scope':'rebuild from local source + independent audit + analyze frozen snapshot, not only hash verification'})
   record={**row,**r,'status':'success','output_sha256':sha(base/'output_freeze.json'),'verified':True,'verification_paths':['independent_audit.json','CPU_check.json','migration_receipt.json']};dump(base/'delivery_row.json',record);dump(base/'archive_freeze.json',{'files':manifest(base),'input_sha256':row['input_sha256'],'output_sha256':record['output_sha256'],'comparison_status':'pending','scope':'compiled execution v2; fixed independent/declared costs, arg full-bound data path'})
   record['archive_sha256']=sha(base/'archive_freeze.json');print(row['case']+' success '+str(r['prediction_us'])+'us',flush=True);return record
  except Exception as e:
   failure={**row,'status':'failed','reason':str(e),'traceback':traceback.format_exc(),'old_success_consumed':False};dump(meta/'failures'/(row['case']+'.json'),failure);print(row['case']+' FAIL '+str(e)[-300:],flush=True);return failure
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:records=list(ex.map(one,read(meta/'input_index.json')))
 dump(meta/'index.json',{'run_id':a.run_id,'cases':records,'success':sum(r['status']=='success' for r in records),'failed':sum(r['status']!='success' for r in records),'formal_scope':'20 structure-calibrated cases only; historical378 preserved until validated publication'});print({'success':read(meta/'index.json')['success'],'failed':read(meta/'index.json')['failed']},flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','predict','compare','publish','freeze','verify']);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--freeze-sha256');a=p.parse_args();a.output_root=a.output_root.resolve();root=Path(__file__).resolve().parents[3]
 if a.command=='prepare':prepare_all(a,root)
 elif a.command=='predict':predict_all(a,root)
 elif a.command=='compare':
  from .comparison import compare_run
  print(compare_run(a.output_root,a.output_root/'runs'/a.run_id))
 elif a.command=='publish':
  from .publication import publish
  meta=a.output_root/'runs'/a.run_id;records=read(meta/'index.json')['cases'];print(publish(a.output_root,meta,records))
 elif a.command=='verify':
  from .verify import verify_run
  print(json.dumps(verify_run(a.output_root,a.run_id,a.freeze_sha256),ensure_ascii=False))
 else:
  meta=a.output_root/'runs'/a.run_id;dest=meta/'campaign_freeze.json'
  if dest.exists():raise ValueError('never re-sign an existing campaign freeze')
  if not (meta/'publication_receipt.json').exists():raise ValueError('publication must pass before campaign freeze')
  files={str(p.relative_to(a.output_root)):sha(p) for p in meta.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
  for row in read(meta/'index.json')['cases']:
   if row['status']!='success':raise ValueError('all20 must pass')
   b=a.output_root/row['archive']
   if not (b/'comparison_freeze.json').exists():raise ValueError('comparison appendix missing')
   files.update({str(p.relative_to(a.output_root)):sha(p) for p in b.rglob('*') if p.is_file()})
   current=a.output_root/row['operator']/row['case']/'prediction_current'
   files.update({str(p.relative_to(a.output_root)):sha(p) for p in current.rglob('*') if p.is_file()})
  files['current_prediction_index.json']=sha(a.output_root/'current_prediction_index.json')
  dump(dest,{'schema':'reduction-v2.campaign-freeze.1','files_root':'experiment','files':files,'run_id':a.run_id,'case_count':20,'retained_predictions':358,'target_time_used_for_parameter_fit':False,'historical_freezes_resigned':False})
  print(json.dumps({'campaign_freeze':str(dest),'sha256':sha(dest)}))
