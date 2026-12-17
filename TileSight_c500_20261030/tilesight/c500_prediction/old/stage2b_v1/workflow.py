import argparse,sys,os,re,json,shutil,subprocess,tempfile,concurrent.futures
from pathlib import Path
from collections import Counter,defaultdict
from .common import *
R1='stage2a_R1_20261030_f73293cc';R1_SHA='23e907934e9df2fd2af26ffce7083b8f6828308b4a9dab676945141ef136a905';STATIC='static_20261030_9e91a1e4'
GUARD='''import sys,os
from pathlib import Path
sys.dont_write_bytecode=True
roots=[os.path.realpath(sys.argv[i+1]) for i,x in enumerate(sys.argv) if x=='--deny-root']
def deny(event,args):
 if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
  p=os.path.realpath(os.fsdecode(args[0]))
  if any(p==r or p.startswith(r+os.sep) for r in roots):raise PermissionError('Stage2B source access denied: '+p)
sys.addaudithook(deny)
for r in roots:
 try:open(r+'/__explicit_denial_probe__','rb')
 except PermissionError:pass
 else:raise AssertionError('source denial hook failed')
'''

def code_files(root):
 return {str(p.relative_to(root)):sha(p) for p in sorted((root/'tilesight/c500_prediction/stage2b_v1').glob('*.py'))}|{'tools/c500_stage2b.py':sha(root/'tools/c500_stage2b.py')}
def copy_code(root,dest):
 files=[x['path'] for x in read(root/'provenance/baseline_manifest.json')['files']]+['tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json','tilesight/c500_prediction/__init__.py']+list(code_files(root))
 for n in files:
  p=dest/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,p)
 check(dest,{n:sha(root/n) for n in files})

def invoke(base,out,deny=()):
 cmd=[sys.executable,'-B',str(base/'rebuild.py'),'--output',str(out)]
 for r in deny:cmd+=['--deny-root',str(r)]
 r=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
 if r.returncode:raise RuntimeError(r.stderr+'\n'+r.stdout)
 return read(out/'result.json'),read(out/'configuration.json')

def check_sources(out,root):
 r1=out/'runs'/R1;assert sha(r1/'freeze.json')==R1_SHA,'trusted R1 anchor mismatch';f=read(r1/'freeze.json');check(out,f['files']);check(root,f['code'])
 b=read(root/'provenance/baseline_manifest.json');m={x['path']:x['sha256'] for x in b['files']};check(root,m);check(Path(b['source_root']),m);check(root,read(root/'provenance/package_manifest.json'))
 for entry in b['files']:
  original=Path(b['source_root'])/entry['path'];copy=root/entry['path'];assert (copy.stat().st_mode & 0o777)==entry['mode'];assert (original.stat().st_mode & 0o777)==entry['mode'];assert original.stat().st_ino!=copy.stat().st_ino or original.stat().st_dev!=copy.stat().st_dev,'baseline source physically shared'

def select(out,meta):
 static=read(out/'runs'/STATIC/'extracted_index.json');rows=static['cases'] if isinstance(static,dict) else static
 # Frozen indexes, never case planning or directory sorting.
 prior=read(out/'runs'/R1/'index.json')['cases'];excluded={r['case'] for r in rows if r.get('admission')=='excluded'}
 cand={r['case'] for r in rows if r['case'] not in excluded};q=read(out/'runs'/R1/'remaining358_queue.original.json');groups=q['groups'] if isinstance(q,dict) and 'groups' in q else q
 queue={c for g in groups for c in g['cases']};assert len(cand)==378 and len(excluded)==2 and len(prior)==20
 assert queue==cand-{x['case'] for x in prior} and len(queue)==358
 selected=read(meta/'selected358.json');no95=next(r for r in selected if r['case']=='095_group_norm_fwd_s2_d2');assert no95['selected_evidence']=='095_group_norm_fwd/095_group_norm_fwd_s2_d2/runs/pack_maca_fix_20261029'
 assert {r['case'] for r in selected}==queue and len(selected)==358
 assert dict(Counter(r['operator_label'].split(' / ')[0] for r in selected))=={'Elementwise':172,'Reduction':80,'Normalization':40,'GEMM':12,'Conv':22,'Pool':32}
 return selected

def build(a,root):
 meta=a.output_root/'runs'/a.run_id;check_sources(a.output_root,root);selected=select(a.output_root,meta)
 if (meta/'index.json').exists():raise FileExistsError('new run required; previous index cannot be overwritten')
 dump(meta/'old_code_seal.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and 'stage2b_v1' not in p.parts and p.name!='c500_stage2b.py' and '__pycache__' not in p.parts})
 def one(r):
  base=a.output_root/r['operator']/r['case']/'runs'/a.run_id
  if base.exists():raise FileExistsError('run already attempted '+str(base))
  old=a.output_root/r['archive'];base.mkdir(parents=True);category=r['operator_label'].split(' / ')[0];dump(base/'case_identity.json',{'run_id':a.run_id,'case':r['case'],'operator':r['operator'],'category':category,'source_static_archive':r['archive'],'R1_anchor':R1_SHA,'actual_implementation':r.get('implementation'),'measurement_label':'local_compile_fix_PASS' if r['case']=='095_group_norm_fwd_s2_d2' else 'PASS','formal_prediction_allowed':False});dump(base/'run_state.json',{'status':'building','run_id':a.run_id})
  dump(base/'static_index_row.original.json',r)
  dump(base/'artifact_locations.json',{'original_static_archive':str(old),'local_artifact_root':'.','mapping':{str(p.relative_to(old)):str(p.relative_to(old)) for folder in ('evidence','ir') for p in (old/folder).rglob('*') if p.is_file()},'scientific_JSON_copied_without_changes':True})
  for folder in ('evidence','ir'):shutil.copytree(old/folder,base/folder)
  check(base,{str(p.relative_to(old)):sha(p) for folder in ('evidence','ir') for p in (old/folder).rglob('*') if p.is_file()})
  if r['case']=='133_pointwise_conv2d_s2_d2':
   retained=a.output_root/'runs'/R1/'retained_133_proof';shutil.copytree(retained,base/'retained_133_limited_proof')
  copy_code(root,base/'code/TileSight');(base/'rebuild.py').write_text(GUARD+"BASE=Path(__file__).resolve().parent\nsys.path.insert(0,str(BASE/'code/TileSight'))\nfrom tilesight.c500_prediction.stage2b_v1.case import main\nif __name__=='__main__':main(BASE)\n")
  dump(base/'input_manifest.json',{k:v for k,v in manifest(base).items() if k!='run_state.json'})
  try:
   with tempfile.TemporaryDirectory(prefix='c500_stage2b_') as tmp:
    out=Path(tmp)/'attempt';result,cfg=invoke(base,out)
    for p in out.iterdir():shutil.copy2(p,base/p.name)
   state=result['status'];row={**result,'archive':str(base.relative_to(a.output_root))}
  except Exception as e:
   state='engineering_failure';dump(base/'engineering_failure.json',{'error':str(e)});row={'case':r['case'],'operator':r['operator'],'category':category,'archive':str(base.relative_to(a.output_root)),'status':state,'formal_prediction_allowed':False}
  dump(base/'run_state.json',{'status':state,'run_id':a.run_id});dump(base/'artifact_manifest.json',{k:v for k,v in manifest(base).items() if k!='artifact_manifest.json'});print(r['case']+' '+state,flush=True);return row
 rows=[]
 # Categories processed in the user's prescribed order; cases use isolated CPU subprocesses.
 for cat in ('Elementwise','Reduction','Normalization','GEMM','Conv','Pool'):
  batch=[r for r in selected if r['operator_label'].split(' / ')[0]==cat]
  with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:rows.extend(ex.map(one,batch))
 dump(meta/'index.json',{'run_id':a.run_id,'source_R1_anchor':R1_SHA,'cases':rows,'counts':dict(Counter(r['status'] for r in rows)),'formal_prediction_allowed':False,'no_prediction_index':True});return aggregate(a,root)

def aggregate(a,root):
 meta=a.output_root/'runs'/a.run_id;rows=read(meta/'index.json')['cases'];stats={cat:dict(Counter(x['status'] for x in rows if x['category']==cat)) for cat in ('Elementwise','Reduction','Normalization','GEMM','Conv','Pool')};dump(meta/'statistics.json',{'cases':358,'categories':stats,'status':dict(Counter(r['status'] for r in rows)),'Program_snapshots':sum((a.output_root/r['archive']/'Program.snapshot.json').exists() for r in rows),'formal_predictions':0})
 old=read(a.output_root/'runs'/R1/'index.json')['cases'];merged=[{'case':r['case'],'source_run':R1,'archive':r['archive'],'status':'blocked_cost' if r['operator']=='034_relu' else 'blocked_address' if r['status']=='blocked_address' else 'R1_model_review_passed_waiting_main_prediction_decision','formal_prediction_allowed_in_frozen_artifact':False,'old_scientific_artifact_changed':False} for r in old]+[{**r,'source_run':a.run_id} for r in rows]
 static=read(a.output_root/'runs'/STATIC/'extracted_index.json');static=static['cases'] if isinstance(static,dict) else static
 for r in static:
  if r['case'].startswith('118_gemm_fp8'):merged.append({'case':r['case'],'status':'excluded','source_run':STATIC,'reason':'FP8 candidates excluded by frozen measurement scope; no Program/prediction/APE'})
 assert len(merged)==380 and len({r['case'] for r in merged})==380;dump(meta/'overview380.json',{'cases':merged,'counts':dict(Counter(r['status'] for r in merged)),'prediction_executed':False})
 queue=[]
 for r in rows:
  b=a.output_root/r['archive'];s=read(b/'model_support.json') if (b/'model_support.json').exists() else {'reason':'engineering failure needs repair'}
  queue.append({'case':r['case'],'operator':r['operator'],'category':r['category'],'status':r['status'],'actual_implementation':read(b/'case_identity.json')['actual_implementation'],'reason':s['reason'],'cost_gaps':s.get('cost_gaps',[]),'obligations':read(b/'adapter_obligations.json') if (b/'adapter_obligations.json').exists() else None})
 dump(meta/'remaining_work_by_implementation.json',queue);return read(meta/'statistics.json')

def freeze(a,root):
 meta=a.output_root/'runs'/a.run_id
 if (meta/'freeze.json').exists():raise FileExistsError('no resign; use new run')
 index=read(meta/'index.json');assert len(index['cases'])==358;assert not any(r['status']=='engineering_failure' for r in index['cases']),'engineering failures must be repaired before freeze'
 code=code_files(root);dump(meta/'code_manifest.json',code);files={str(p.relative_to(a.output_root)):sha(p) for r in index['cases'] for p in (a.output_root/r['archive']).rglob('*') if p.is_file()};files.update({str(p.relative_to(a.output_root)):sha(p) for p in meta.rglob('*') if p.is_file() and 'receipts' not in p.parts})
 dump(meta/'freeze.json',{'schema':'c500.stage2b.static_modeling_freeze.v1','run_id':a.run_id,'R1_anchor':R1_SHA,'files':files,'code':code,'no_prediction_freeze':True,'post_freeze_receipts_excluded':True});return {'freeze_sha256':sha(meta/'freeze.json')}

def verify(a,root):
 if not a.freeze_sha256:raise ValueError('external --freeze-sha256 REQUIRED')
 meta=a.output_root/'runs'/a.run_id;assert sha(meta/'freeze.json')==a.freeze_sha256,'freeze anchor mismatch';f=read(meta/'freeze.json');check(a.output_root,f['files']);check(root,f['code']);check(a.output_root,read(meta/'old_output_seal.json'));check(root,read(meta/'old_code_seal.json'));check_sources(a.output_root,root);select(a.output_root,meta);rows=read(meta/'index.json')['cases']
 for r in rows:
  b=a.output_root/r['archive'];check(b,read(b/'artifact_manifest.json'));assert read(b/'run_state.json')['status']==r['status'] and read(b/'case_identity.json')['run_id']==a.run_id;assert read(b/'model_support.json')['formal_prediction_allowed'] is False
  assert (b/'Program.snapshot.json').exists()==bool(r['Program_present'])
 return {'status':'PASS','read_only':True,'cases':358,'old_runs_and_code_unchanged':True,'original_TS_and_179_baselines_unchanged':True,'external_freeze_sha256':a.freeze_sha256,'no_publish_no_resign':True}

def migrate(a,root):
 verify(a,root);meta=a.output_root/'runs'/a.run_id;denied=[Path(read(root/'provenance/baseline_manifest.json')['source_root']),root.parent/'TileOPs-Metax_20f4badf6919',root.parent/'run/150TestCASES_C500_20261029',root,a.output_root];rows=[]
 def one(r):
  src=a.output_root/r['archive']
  with tempfile.TemporaryDirectory(prefix='c500_stage2b_migrate_') as tmp:
   clone=Path(tmp)/'case';shutil.copytree(src,clone);check(clone,read(clone/'artifact_manifest.json'));out=Path(tmp)/'new';result,cfg=invoke(clone,out,denied);assert result==read(src/'result.json');assert cfg['semantic']==read(src/'configuration.json')['semantic']
   for n in ('Program.snapshot.json','source_execution_graph.json','implementation_analysis.json','independent_audit.json','CPU_validation.json','model_support.json','adapter_obligations.json','interface_probes.json','native_address_probe.json','normalized_work_audit.json','binding_audit.json','independent_reference.json','source_reference_check.json'):
    if (src/n).exists():assert sha(src/n)==sha(out/n),'migration rebuild differs '+n
   check(clone,read(clone/'artifact_manifest.json'));receipt={'case':r['case'],'status':result['status'],'local_rebuild_or_specific_obligation_reproduced':True,'Program_snapshot_equal':(src/'Program.snapshot.json').exists(),'configuration_semantics_equal':True,'actual_import_provenance':cfg['provenance'],'deny_roots':[str(x) for x in denied]};print(r['case']+' migrated',file=sys.stderr,flush=True);return receipt
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(one,read(meta/'index.json')['cases']))
 return {'status':'PASS','cases':rows,'external_dependencies':'existing Python interpreter, stdlib, NumPy/SciPy/Cython/shared libraries; not a bundled runtime','scope':'fresh Program rebuild or adapter-specific source graph/probe/obligation reproduction; hashes alone not acceptance','formal_prediction_allowed':False}

def main(root):
 p=argparse.ArgumentParser();p.add_argument('command',choices=['build','freeze','verify','migrate','test','aggregate','report']);p.add_argument('--run-id',required=True);p.add_argument('--output-root',required=True,type=Path);p.add_argument('--freeze-sha256');p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.output_root=a.output_root.resolve();assert re.fullmatch('[A-Za-z0-9_-]+',a.run_id)
 if a.command=='report':
  from .report import create
  result=create(a,root)
 elif a.command=='test':
  from .tests import run_tests
  result=run_tests(a,root)
 else:result={'build':build,'aggregate':aggregate,'freeze':freeze,'verify':verify,'migrate':migrate}[a.command](a,root)
 print(json.dumps(result,ensure_ascii=False,indent=2));return 0
