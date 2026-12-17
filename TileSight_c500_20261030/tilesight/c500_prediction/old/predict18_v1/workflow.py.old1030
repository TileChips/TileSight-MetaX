import sys,os,re,uuid,shutil,subprocess,tempfile,concurrent.futures,argparse,json
from pathlib import Path
from collections import Counter
from .common import *
MODULE='predict18_v1'
def code_files(root):return {str(p.relative_to(root)):sha(p) for p in sorted((root/'tilesight/c500_prediction'/MODULE).glob('*.py'))}|{'tools/c500_predict18.py':sha(root/'tools/c500_predict18.py')}
def baseline(root):return read(root/'provenance/baseline_manifest.json')
def copy_code(root,dest,source):
 newcode=code_files(root);names=[x['path'] for x in baseline(root)['files']]+['tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json','tilesight/c500_prediction/__init__.py']+list(newcode)
 for n in names:
  p=dest/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,p)
  if n not in newcode and (source/'code/TileSight'/n).exists():
   if sha(p)!=sha(source/'code/TileSight'/n):raise ValueError('source baseline mismatch '+n)

def case_script():
 return '''import sys,importlib.util
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE/'code/TileSight'
spec=importlib.util.spec_from_file_location('prediction_read_guard',ROOT/'tilesight/c500_prediction/predict18_v1/guard.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
denied=[sys.argv[i+1] for i,x in enumerate(sys.argv) if x=='--deny-root']
events=guard.install(denied)
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.predict18_v1.case import main
if __name__=='__main__':main(BASE,events)
'''

def legacy_check(out,root,meta):
 check(out,read(meta/'old_output_seal.json'));check(root,read(meta/'old_code_seal.json'));b=baseline(root);files={x['path']:x['sha256'] for x in b['files']};check(root,files);check(Path(b['source_root']),files)
 for x in b['files']:
  for folder in (root,Path(b['source_root'])):
   if folder.joinpath(x['path']).stat().st_mode & 0o777 != x['mode']:raise ValueError('baseline mode drift')
 return {'old_runs_scientific_JSON_freezes_unchanged':True,'original_TS_and179_baselines_unchanged':True}

def prepare(a,root):
 if not re.fullmatch('[A-Za-z0-9_-]+',a.run_id):raise ValueError('invalid run_id')
 out=a.output_root;meta=out/'runs'/a.run_id
 if meta.exists():raise FileExistsError('new unique run required')
 # External source anchors are fixed by the user, never inferred from the filesystem.
 for name,h in ((A,ASHA),(B,BSHA)):
  if sha(out/'runs'/name/'freeze.json')!=h:raise ValueError('source core anchor mismatch '+name)
 if sha(out/'runs'/B/'completion_manifest.json')!=BCSHA:raise ValueError('source completion anchor mismatch')
 # Preserve exact old bytes before adding any run output. No timing columns are parsed.
 old=manifest(out);meta.mkdir(parents=True);dump(meta/'old_output_seal.json',old);dump(meta/'old_code_seal.json',{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and MODULE not in p.parts and p.name!='c500_predict18.py' and '__pycache__' not in p.parts});dump(meta/'identity.json',{'run_id':a.run_id,'approved':APPROVED,'authority':'explicit user authorization for named18 native-normalized baseline','comparison_status':'pending'});dump(meta/'code_manifest.json',code_files(root));rows=[]
 for case,source_run in APPROVED:
  authorize(case,source_run);op=operator(case);source=out/op/case/'runs'/source_run;source_prefix=str(source.relative_to(out))+'/';f=read(out/'runs'/source_run/'freeze.json');completion=read(out/'runs'/B/'completion_manifest.json') if source_run==B else {'files':{}};base=out/op/case/'runs'/a.run_id
  if base.exists():raise FileExistsError('case run exists')
  base.mkdir(parents=True);shutil.copy2(out/'runs'/source_run/'freeze.json',base/'source_freeze.original.json')
  if source_run==B:shutil.copy2(out/'runs'/B/'completion_manifest.json',base/'source_completion.original.json')
  mappings=[]
  for anchor,collection in [('core',f['files']),('completion',completion['files'])]:
   for key,h in collection.items():
    if not key.startswith(source_prefix):continue
    rel=key[len(source_prefix):];path=Path(rel)
    if path.parts[0]=='code' or path.name=='result.json' or path.suffix in ('.so','.pkl','.pickle') or path.name.endswith('.tar.gz'):continue
    src=out/key
    if sha(src)!=h:raise ValueError('source drift '+key)
    dst=base/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);mappings.append({'anchor':anchor,'source_key':key,'local_path':str(dst.relative_to(base)),'sha256':h})
  for name in ('Program.snapshot.json','configuration.json','independent_audit.json','model_support.json'):
   if not (base/'source'/name).exists():raise ValueError('required approved source file absent '+name)
  shutil.copy2(base/'source/Program.snapshot.json',base/'Program.snapshot.json');cfg=read(base/'source/configuration.json');programhash=sha(base/'Program.snapshot.json');review=read(base/'source/independent_audit.json');assert review['status'].startswith('PASS')
  proofs=[x for x in mappings if any(w in x['local_path'] for w in ('audit','Program_CPU','CPU_validation','independent_reference','domain_audit','normalized_work','binding_audit'))]
  admission={'run_id':a.run_id,'case':case,'operator':op,'approved':True,'approval_scope':'18_named_native_normalized_baseline_user_authorization','source_run':source_run,'source_core_sha256':ASHA if source_run==A else BSHA,'source_completion_sha256':BCSHA if source_run==B else None,'Program_sha256':programhash,'source_configuration_sha256':sha(base/'source/configuration.json'),'approved_review_materials':proofs,'approved_model_scope':'frozen Program + identical official C500/profile/Options/Context; native normalized work only','unvalidated_physical_costs':['SFU implementation vs generic function capacity','normalized casts vs actual integer packing','BF16 alias if used','auto1 occupancy','official thread/memory/cache/port abstractions'],'historical_formal_prediction_allowed_false_retained':True,'new_formal_prediction_allowed':True,'comparison_status':'pending'}
  dump(base/'admission_review.json',admission)
  if source_run==B:
   binding=base/'source/binding_audit.json';assert read(binding)['status']=='PASS_exact_contiguous_binary_binding';dump(base/'binding_statement_correction.json',{'source_model_support_sha256':sha(base/'source/model_support.json'),'superseded_statement':'generic complete binding not yet certified for non-109 cases','correction':'For these specifically authorized Sub/Mul cases, binding_audit certifies exact contiguous BinaryOp/BinaryKernel/_flat input->a,other->b binding with alpha1. The generic statement does not apply within this proved scope.','binding_audit_sha256':sha(binding),'proof':'source/binding_audit.json','limited_to':case+' frozen shapes/strides/dtypes and compiled Program; not broadcast/noncontiguous/other kernels','original_scientific_files_changed':False})
  dump(base/'freeze_scope.json',{'source_run':source_run,'source_core_sha256':admission['source_core_sha256'],'source_completion_sha256':admission['source_completion_sha256'],'scope':'only copied matching case subset; global source freeze retained as original bytes, no other case needed at replay','files':mappings,'excluded':'old code replaced only by byte-matched baseline + new prediction module, target executable/pickle and CPU status result.json omitted'})
  dump(base/'artifact_locations.json',{'source_archive_historical':str(source),'local_source_root':'source','mapping':{x['source_key']:x['local_path'] for x in mappings},'historical_paths_in_original_JSON_not_rewritten':True})
  copy_code(root,base/'code/TileSight',source);(base/'replay.py').write_text(case_script());dump(base/'input_freeze.json',{'case':case,'source_run':source_run,'run_id':a.run_id,'files':manifest(base),'phase':'input_frozen_before_analyze','code_version':MODULE});rows.append({'case':case,'operator':op,'source_run':source_run,'archive':str(base.relative_to(out)),'input_sha256':sha(base/'input_freeze.json')})
 dump(meta/'admission_review18.json',{'run_id':a.run_id,'cases':[read(out/r['archive']/'admission_review.json') for r in rows],'explicitly_approved':18,'expansion_by_scan':False});dump(meta/'input_index.json',rows)
 files={str(p.relative_to(out)):sha(p) for r in rows for p in (out/r['archive']).rglob('*') if p.is_file()};files.update({str(p.relative_to(out)):sha(p) for p in meta.iterdir() if p.is_file()})
 dump(meta/'input_freeze.json',{'run_id':a.run_id,'files':files,'code':code_files(root),'only_approved18':True,'no_analyze_has_run':True});return {'run_id':a.run_id,'input_freeze_sha256':sha(meta/'input_freeze.json'),'cases':18}

def invoke(base,destination,anchor,deny):
 cmd=[sys.executable,'-B',str(base/'replay.py'),'--output',str(destination),'--input-sha256',anchor]
 for r in deny:cmd+=['--deny-root',str(r)]
 r=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
 if r.returncode:raise RuntimeError(r.stderr+'\n'+r.stdout)
 return read(destination/'attempt_receipt.json')

def check_global_input(a,root):
 meta=a.output_root/'runs'/a.run_id
 if not a.input_sha256 or sha(meta/'input_freeze.json')!=a.input_sha256:raise ValueError('external global input SHA required/mismatched')
 f=read(meta/'input_freeze.json');check(a.output_root,f['files']);check(root,f['code']);return meta

def execute(a,root):
 meta=check_global_input(a,root)
 if (meta/'index.json').exists():raise FileExistsError('execution already attempted; no old success fallback')
 deny=[Path(baseline(root)['source_root']),root.parent/'TileOPs-Metax_20f4badf6919',root.parent/'run/150TestCASES_C500_20261029',root];rows=[]
 def one(row):
  base=a.output_root/row['archive'];attempt=base/'attempts/attempt_001';attempt.mkdir(parents=True,exist_ok=False)
  with tempfile.TemporaryDirectory(prefix='c500_predict18_') as tmp:
   dest=Path(tmp)/'result';receipt=invoke(base,dest,row['input_sha256'],deny)
   for p in dest.iterdir():shutil.copy2(p,attempt/p.name)
  dump(attempt/'attempt_code_manifest.json',code_files(root));dump(attempt/'attempt_output_freeze.json',{'files':manifest(attempt),'input_sha256':row['input_sha256'],'code_version':MODULE})
  if receipt['status']=='success':
   for p in attempt.iterdir():
    if p.name not in ('attempt_output_freeze.json','attempt_code_manifest.json'):shutil.copy2(p,base/p.name)
  else:shutil.copy2(attempt/'failure.json',base/'failure.json')
  dump(base/'run_state.json',{'run_id':a.run_id,'status':receipt['status'],'attempt':'attempt_001','input_sha256':row['input_sha256']});dump(base/'output_freeze.json',{'files':manifest(base),'input_sha256':row['input_sha256'],'attempt':'attempt_001','status':receipt['status'],'no_target_comparison':True});print(row['case']+' '+receipt['status'],flush=True);return {**row,**receipt,'case_output_sha256':sha(base/'output_freeze.json')}
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(one,read(meta/'input_index.json')))
 dump(meta/'index.json',{'run_id':a.run_id,'cases':rows,'counts':dict(Counter(r['status'] for r in rows)),'partial_delivery':True,'candidate_total':378,'comparison_status':'pending','other350_adapter_or_review_incomplete':True,'ReLU_cost_blocked':4,'broadcast_Add_address_blocked':2,'GEMM_structural_cost_blocked':4,'FP8_excluded':2});return read(meta/'index.json')['counts']

def output_freeze(a,root):
 meta=a.output_root/'runs'/a.run_id
 if (meta/'output_freeze.json').exists():raise FileExistsError('output freeze write once')
 rows=read(meta/'index.json')['cases'];assert len(rows)==18 and {(r['case'],r['source_run']) for r in rows}==set(APPROVED)
 files={str(p.relative_to(a.output_root)):sha(p) for r in rows for p in (a.output_root/r['archive']).rglob('*') if p.is_file()};files.update({str(p.relative_to(a.output_root)):sha(p) for p in meta.iterdir() if p.is_file()})
 dump(meta/'output_freeze.json',{'run_id':a.run_id,'input_freeze_sha256':sha(meta/'input_freeze.json'),'files':files,'code':code_files(root),'first18_only':True,'comparison_status':'pending','post_freeze_receipts_and_publication_excluded':True});return {'output_freeze_sha256':sha(meta/'output_freeze.json')}

def verify(a,root):
 meta=a.output_root/'runs'/a.run_id
 if not a.output_sha256 or sha(meta/'output_freeze.json')!=a.output_sha256:raise ValueError('external output SHA REQUIRED/mismatched')
 f=read(meta/'output_freeze.json');check(a.output_root,f['files']);check(root,f['code']);assert f['input_freeze_sha256']==sha(meta/'input_freeze.json');check(a.output_root,read(meta/'input_freeze.json')['files']);legacy=legacy_check(a.output_root,root,meta)
 from .case import validate_input
 rows=read(meta/'index.json')['cases'];assert len(rows)==18
 for r in rows:
  b=a.output_root/r['archive'];authorize(r['case'],r['source_run']);validate_input(b,r['input_sha256']);assert sha(b/'output_freeze.json')==r['case_output_sha256'];check(b,read(b/'output_freeze.json')['files'])
  if r['status']=='success':
   duration=extract_duration(read(b/'AnalysisResult.json'),read(b/'Program.snapshot.json'));assert duration['kernel_body_us']==read(b/'prediction.json')['kernel_body_us'];assert read(b/'read_guard.json')['forbidden_timing_files_attempts']==0
  else:assert not (b/'prediction.json').exists()
 return {'status':'PASS','read_only':True,'cases':18,**legacy,'no_resign_no_publish':True}

def migrate(a,root):
 verify(a,root);meta=a.output_root/'runs'/a.run_id;deny=[Path(baseline(root)['source_root']),root.parent/'TileOPs-Metax_20f4badf6919',root.parent/'run/150TestCASES_C500_20261029',root,a.output_root]
 def one(row):
  source=a.output_root/row['archive']
  with tempfile.TemporaryDirectory(prefix='c500_predict18_relocate_') as tmp:
   b=Path(tmp)/'case';shutil.copytree(source,b);check(b,read(source/'output_freeze.json')['files']);dest=Path(tmp)/'new';r=invoke(b,dest,row['input_sha256'],deny);assert r['status']==row['status']
   if r['status']=='success':
    before=read(source/'prediction.json');after=read(dest/'prediction.json');assert before==after,'prediction numeric/identity drift';assert read(source/'configuration.json')['semantic']==read(dest/'configuration.json')['semantic'];assert read(source/'AnalysisResult.json')==read(dest/'AnalysisResult.json'),'full deterministic analysis drift';assert read(source/'Perfetto.json')==read(dest/'Perfetto.json')
   print(row['case']+' migrated',file=sys.stderr,flush=True);return {'case':row['case'],'status':'PASS','prediction_status':r['status'],'numeric_prediction_equal':r['status']=='success','AnalysisResult_and_Perfetto_structurally_equal':r['status']=='success','input_configuration_equal':True,'migrated_actual_provenance':read(dest/'configuration.json')['provenance'] if (dest/'configuration.json').exists() else None}
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(one,read(meta/'index.json')['cases']))
 return {'status':'PASS','cases':rows,'denied_roots':[str(p) for p in deny],'scope':'CPU prediction replay with deterministic input/config/numeric and complete official result structure, not measurement','external_dependencies':'existing Python/NumPy/SciPy/Cython/stdlib and shared libraries'}

def publish(a,root):
 verify(a,root);meta=a.output_root/'runs'/a.run_id
 receipt=read(meta/'receipts/migration18.json');assert receipt['status']=='PASS' and len(receipt['cases'])==18
 if (meta/'publication.json').exists():raise FileExistsError('publication already done')
 published=[]
 for r in read(meta/'index.json')['cases']:
  if r['status']!='success':continue
  parent=a.output_root/r['operator']/r['case'];src=a.output_root/r['archive'];dest=parent/'prediction_current';history=parent/'history'/('before_'+a.run_id)
  history.mkdir(parents=True,exist_ok=False);mapping={}
  # Keep every immutable old static-root file in place, AND preserve the prior root package in history.
  for p in sorted(parent.iterdir()):
   if p.name in ('runs','history','prediction_current'):continue
   q=history/p.name
   if p.is_dir():shutil.copytree(p,q)
   else:shutil.copy2(p,q)
   mapping[str(p.relative_to(a.output_root))]=str(q.relative_to(a.output_root))
  if dest.exists():shutil.move(str(dest),str(history/'previous_prediction_current'))
  dump(history/'history_mapping.json',{'reason':'full prior case-root static/current package preserved; original immutable static files stay at their paths','mapping':mapping,'files':manifest(history)})
  shutil.copytree(src,dest);check(dest,read(src/'output_freeze.json')['files'])
  (parent/'prediction_report.md').write_text((dest/'report.md').read_text()+'\n完整当前预测包：prediction_current/。本case原report.md与静态科学产物保留原字节。\n')
  published.append({**r,'current_package':str(dest.relative_to(a.output_root)),'case_report':str((parent/'prediction_report.md').relative_to(a.output_root)),'history':str(history.relative_to(a.output_root))})
 result={'run_id':a.run_id,'partial_prediction_delivery':True,'success_count':len(published),'candidate_total':378,'comparison_status':'pending','cases':published,'remaining_adapter_or_review_incomplete':350,'other_blocked_candidates':10,'FP8_excluded':2,'statement':'预测已冻结，尚未进行本轮实测误差比较'}
 dump(meta/'publication.json',result);dump(a.output_root/'current_prediction_index.json',result);legacy_check(a.output_root,root,meta);return {'published':len(published),'partial':True}

def main(root):
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','execute','freeze-output','verify','migrate','publish','test']);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--input-sha256');p.add_argument('--output-sha256');p.add_argument('--workers',type=int,default=3);a=p.parse_args();a.output_root=a.output_root.resolve()
 if a.command=='test':
  from .tests import run_tests
  result=run_tests(a,root)
 else:result={'prepare':prepare,'execute':execute,'freeze-output':output_freeze,'verify':verify,'migrate':migrate,'publish':publish}[a.command](a,root)
 print(json.dumps(result,ensure_ascii=False,indent=2));return 0
