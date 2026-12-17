import argparse,os,sys,shutil,subprocess,tempfile,re
from pathlib import Path
from collections import Counter
from .common import read,dump,sha,manifest,check
SOURCE='stage2a_20261030_c3b53bb8'
ANCHOR='3d73976b496afb646f892d19a05a027b208641f523f35cdfe9dcd639d89e3e65'
GUARD='''import sys,os
from pathlib import Path
sys.dont_write_bytecode=True
roots=[os.path.realpath(sys.argv[i+1]) for i,x in enumerate(sys.argv) if x=='--deny-root']
def deny(event,args):
 if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
  p=os.path.realpath(os.fsdecode(args[0]))
  if any(p==r or p.startswith(r+os.sep) for r in roots):raise PermissionError('R1 source access denied: '+p)
sys.addaudithook(deny)
'''

def copy_code(root,dest):
 files=[x['path'] for x in read(root/'provenance/baseline_manifest.json')['files']]+['tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json','tilesight/c500_prediction/__init__.py']
 files += [str(p.relative_to(root)) for p in (root/'tilesight/c500_prediction/stage2a_r1b').glob('*.py')]
 for name in files:
  p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,p)
 assert sha(dest/'tools/c500_profile.py')==sha(root/'tools/c500_profile.py')

def invoke(base,output,initial=False,deny=()):
 cmd=[sys.executable,'-B',str(base/'run_case.py'),'--output',str(output)]
 if initial:cmd+=['--initial']
 for root in deny:cmd+=['--deny-root',str(root)]
 r=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
 if r.returncode:raise RuntimeError(r.stderr)
 return read(output/'result.json'),read(output/'configuration.json')

def build(a,root):
 meta=a.output_root/'runs'/a.run_id;identity=read(meta/'identity.json');assert identity['source_freeze_sha256']==ANCHOR
 if (meta/'index.json').exists():raise FileExistsError('run already attempted')
 source=a.output_root/'runs'/SOURCE;assert sha(source/'freeze.json')==ANCHOR;f=read(source/'freeze.json');check(a.output_root,f['files']);check(root,f['code'])
 rows=[]
 for r in read(source/'index.json')['cases']:
  old=a.output_root/r['archive'];base=a.output_root/r['operator']/r['case']/'runs'/a.run_id
  if base.exists():raise FileExistsError('case run already exists')
  base.mkdir(parents=True);dump(base/'run_state.json',{'status':'building','run_id':a.run_id});dump(base/'case_identity.json',{'case':r['case'],'operator':r['operator'],'run_id':a.run_id,'source_run':SOURCE,'source_freeze_sha256':ANCHOR})
  for folder in ['evidence','ir']:shutil.copytree(old/folder,base/folder)
  copies={'semantic_overlay.json':'builder_input.original.json','configuration_draft.json':'source_configuration.original.json','address_audit.json':'native_address.original.json','Program.snapshot.json':'source_snapshot.original.json'}
  for oldname,newname in copies.items():
   if (old/oldname).exists():shutil.copy2(old/oldname,base/newname)
  copy_code(root,base/'code/TileSight');(base/'run_case.py').write_text(GUARD+"BASE=Path(__file__).resolve().parent\nsys.path.insert(0,str(BASE/'code/TileSight'))\nfrom tilesight.c500_prediction.stage2a_r1b.case import main\nif __name__=='__main__':main(BASE)\n")
  try:
   with tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_R1_build_') as tmp:
    output=Path(tmp)/'result';result,cfg=invoke(base,output,initial=True)
    for p in output.iterdir():shutil.copy2(p,base/p.name)
   state=result['status'];row={**r,'archive':str(base.relative_to(a.output_root)),'status':state,'source_status':r['status'],'formal_prediction_allowed':False,'ReLU_cost_classification':'unvalidated_execution_to_pricing_mapping_and_unmatched_capacity' if r['operator']=='034_relu' else None}
  except Exception as e:
   state='engineering_or_semantic_failure';dump(base/'failure.json',{'error':repr(e)});row={'case':r['case'],'operator':r['operator'],'archive':str(base.relative_to(a.output_root)),'status':state,'error':repr(e),'formal_prediction_allowed':False}
  dump(base/'run_state.json',{'status':state,'run_id':a.run_id});dump(base/'artifact_manifest.json',{k:v for k,v in manifest(base).items() if k!='artifact_manifest.json'});rows.append(row);print(r['case']+' '+state,flush=True)
 shutil.copytree(source/'overlay133',meta/'retained_133_proof');shutil.copy2(source/'remaining358_queue.json',meta/'remaining358_queue.original.json')
 dump(meta/'index.json',{'run_id':a.run_id,'source_freeze_sha256':ANCHOR,'cases':rows,'counts':dict(Counter(r['status'] for r in rows)),'formal_prediction_allowed':False,'remaining_candidates':358,'FP8_excluded':2})
 return read(meta/'index.json')['counts']

def freeze(a,root):
 meta=a.output_root/'runs'/a.run_id;p=meta/'freeze.json'
 if p.exists():raise FileExistsError('freeze exists; no resign')
 code={str(p.relative_to(root)):sha(p) for p in (root/'tilesight/c500_prediction/stage2a_r1b').glob('*.py')};code['tools/c500_r1b.py']=sha(root/'tools/c500_r1b.py');dump(meta/'code_manifest.json',code)
 files={str(p.relative_to(a.output_root)):sha(p) for r in read(meta/'index.json')['cases'] for p in (a.output_root/r['archive']).rglob('*') if p.is_file()}
 files.update({str(p.relative_to(a.output_root)):sha(p) for p in meta.rglob('*') if p.is_file() and 'receipts' not in p.parts})
 dump(p,{'run_id':a.run_id,'files':files,'code':code,'source_anchor':ANCHOR,'no_prediction_freeze':True,'receipts_excluded':True});return {'sha256':sha(p),'freeze':str(p)}

def verify(a,root):
 if not a.freeze_sha256:raise ValueError('external --freeze-sha256 is mandatory')
 meta=a.output_root/'runs'/a.run_id;assert sha(meta/'freeze.json')==a.freeze_sha256,'freeze anchor mismatch';f=read(meta/'freeze.json');check(a.output_root,f['files']);check(root,f['code']);check(a.output_root,read(meta/'old_output_seal.json'))
 prior=read(meta/'identity.json');prior_root=a.output_root/'runs'/prior['preserved_intermediate_R1'];assert sha(prior_root/'freeze.json')==prior['intermediate_freeze'];check(root,read(prior_root/'freeze.json')['code']);check(a.output_root,read(prior_root/'freeze.json')['files'])
 source=read(a.output_root/'runs'/SOURCE/'freeze.json');assert sha(a.output_root/'runs'/SOURCE/'freeze.json')==ANCHOR;check(root,source['code']);check(a.output_root,source['files'])
 check(root,read(root/'provenance/package_manifest.json'));baseline=read(root/'provenance/baseline_manifest.json');check(root,{x['path']:x['sha256'] for x in baseline['files']})
 rebuilt=[]
 if a.rebuild:
  with tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_R1_verify_') as tmp:
   for r in read(meta/'index.json')['cases']:
    base=a.output_root/r['archive'];check(base,read(base/'artifact_manifest.json'));result,cfg=invoke(base,Path(tmp)/r['case']);rebuilt.append({'case':r['case'],'status':result['status'],'configuration_semantics_equal':cfg['semantic']==read(base/'configuration.json')['semantic']})
 return {'status':'PASS','read_only':True,'old_frozen_artifacts_unchanged':True,'179_baseline_unchanged':True,'source_v1_code_unchanged':True,'rebuilt':rebuilt,'freeze_sha256':a.freeze_sha256,'formal_prediction_allowed':False}

def migrate(a,root):
 verify(a,root);meta=a.output_root/'runs'/a.run_id;denied=[root,Path(read(root/'provenance/baseline_manifest.json')['source_root']),root.parent/'TileOPs-Metax_20f4badf6919',root.parent/'run/150TestCASES_C500_20261029',a.output_root];rows=[]
 with tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_R1_migration_') as tmp:
  for r in read(meta/'index.json')['cases']:
   src=a.output_root/r['archive'];clone=Path(tmp)/r['case'];shutil.copytree(src,clone);check(clone,read(clone/'artifact_manifest.json'));result,cfg=invoke(clone,Path(tmp)/('rebuild_'+r['case']),deny=denied);oldcfg=read(src/'configuration.json');assert cfg['semantic']==oldcfg['semantic'];check(clone,read(clone/'artifact_manifest.json'))
   rows.append({'case':r['case'],'status':result['status'],'Program_snapshot_equal':not (src/'Program.snapshot.json').exists() or read(src/'Program.snapshot.json')==read(Path(tmp)/('rebuild_'+r['case'])/'Program.snapshot.json'),'configuration_semantics_equal':True,'migrated_actual_import_provenance':cfg['provenance'],'frozen_provenance_unchanged':True});print(r['case']+' migrated',file=sys.stderr,flush=True)
 return {'status':'PASS','cases':rows,'denied_roots':[str(p) for p in denied],'external_dependencies':'existing Python, NumPy/SciPy/Cython and stdlib/shared libraries; not a standalone interpreter','all_formal_prediction_allowed':False}

def main(root):
 p=argparse.ArgumentParser();p.add_argument('command',choices=['build','freeze','verify','migrate','test']);p.add_argument('--run-id',required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--freeze-sha256');p.add_argument('--rebuild',action='store_true');a=p.parse_args();a.output_root=a.output_root.resolve();assert re.fullmatch(r'[A-Za-z0-9_-]+',a.run_id)
 try:
  if a.command=='test':
   from .tests import run_tests
   r=run_tests(a,root)
  else:r={'build':lambda:build(a,root),'freeze':lambda:freeze(a,root),'verify':lambda:verify(a,root),'migrate':lambda:migrate(a,root)}[a.command]()
  print(__import__('json').dumps(r,ensure_ascii=False,indent=2));return 0
 except Exception as e:print(__import__('json').dumps({'status':'FAIL','error':repr(e)}),file=sys.stderr);return 1
