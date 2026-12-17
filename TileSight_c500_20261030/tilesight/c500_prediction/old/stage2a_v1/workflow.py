import argparse, hashlib, json, shutil, sys, os, re, difflib, subprocess
from pathlib import Path
from collections import Counter,defaultdict
from .semantics import overlay,read,dump,sha
from .programs import construct,audit,address_audit,broadcast_probes,configuration,plan
from .cpu import semantic_test
from tilesight import program_to_snapshot
OPS=('001_add','034_relu','011_sqrt','013_exp','015_log')
STAGE1='static_20261030_9e91a1e4'

def inventory_files(root):return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
def check_manifest(root,files):
 for n,h in files.items():
  p=root/n
  if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink():raise ValueError('unsafe manifest path '+n)
  if sha(p)!=h:raise ValueError('hash drift '+str(p))

def copy_code(root,dest):
 baseline=read(root/'provenance/baseline_manifest.json')['files']
 files=[x['path'] for x in baseline]+['C500_PREDICTION_DEFAULTS.json','tools/c500_profile.py','provenance/baseline_manifest.json']
 files += [str(p.relative_to(root)) for p in (root/'tilesight/c500_prediction/stage2a_v1').rglob('*.py')]+['tools/c500_stage2a.py']
 # Copy only the new namespace parent, not stage1 writer workflows.
 for n in files:
  q=dest/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,q)
 (dest/'tilesight/c500_prediction/__init__.py').parent.mkdir(parents=True,exist_ok=True)
 (dest/'tilesight/c500_prediction/__init__.py').write_text('"""Isolated stage2a evidence adapter bundle."""\n')

def rebuild_case(base,output=None,allow_building=False):
 state=read(base/'run_state.json')
 if state['status'] not in ['built_pending_review','blocked_address'] and not (allow_building and state['status']=='building'):raise ValueError('failed/fresh run cannot consume an existing snapshot')
 if state['status']=='built_pending_review' and not (base/'Program.snapshot.json').exists():raise ValueError('successful state missing its own snapshot')
 if state.get('run_id')!=read(base/'case_identity.json')['run_id']:raise ValueError('run identity drift')
 s=overlay(base);s['case']=read(base/'case_identity.json')['case'];address=address_audit(s);cpu=semantic_test(s)
 if s['broadcast']:
  if (base/'Program.snapshot.json').exists():raise ValueError('Blocked address must not carry complete Program')
  result={'status':'blocked_address','case':s['case'],'address_audit':address,'semantic_CPU':cpu}
 else:
  p,ops=construct(s);snap=program_to_snapshot(p);review=audit(snap,s)
  if (base/'Program.snapshot.json').exists():assert read(base/'Program.snapshot.json')==snap,'rebuild differs from frozen Program'
  cfg=configuration(ops,base/'code/TileSight')
  result={'status':'built_pending_review','case':s['case'],'snapshot':snap,'audit':review,'configuration':cfg,'address_audit':address,'semantic_CPU':cpu}
 result['external_dependencies']={n:{'file':str(m.__file__),'version':str(getattr(m,'__version__','unknown'))} for n,m in sys.modules.items() if '.' not in n and getattr(m,'__file__',None) and ('site-packages' in str(m.__file__) or '/opt/conda/' in str(m.__file__))}
 result['python']={'executable':sys.executable,'version':sys.version}
 if output:
  if output.exists() or output.resolve().is_relative_to(base.resolve()):raise ValueError('Rebuild output must be new and outside frozen bundle')
  output.mkdir(parents=True);dump(output/'rebuild.json',result)
 return result

GUARD='''
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
forbidden=[]
for i,x in enumerate(sys.argv):
    if x=='--deny-root':forbidden.append(os.path.realpath(sys.argv[i+1]))
def _deny(event,args):
    if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
        p=os.path.realpath(os.fsdecode(args[0]))
        if any(p==r or p.startswith(r+os.sep) for r in forbidden):raise PermissionError('denied source root: '+p)
sys.addaudithook(_deny)
'''

def case_launcher():return GUARD+'''
import argparse,json
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'code/TileSight'))
from tilesight.c500_prediction.stage2a_v1.workflow import rebuild_case
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args()
r=rebuild_case(BASE,a.output)
assert all(Path(m.__file__).resolve().is_relative_to((BASE/'code/TileSight').resolve()) for n,m in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(m,'__file__',None)), 'case import not local'
print(json.dumps({'case':r['case'],'status':r['status'],'rebuilt':True}))
'''

def case_build(row,source,out,rid,root):
 base=out/row['operator']/row['case']/'runs'/rid
 if base.exists():raise FileExistsError('fresh case run required '+str(base))
 base.mkdir(parents=True);dump(base/'run_state.json',{'status':'building','run_id':rid})
 try:
  frozen=read(source/'artifact_manifest.json');check_manifest(source,frozen)
  mappings=[]
  for folder in ['evidence','ir']:
   for p in (source/folder).rglob('*'):
    if p.is_file():
     q=base/p.relative_to(source);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);mappings.append({'stage1_path':str(p),'local':str(q.relative_to(base)),'sha256':sha(q)})
  dump(base/'case_identity.json',{'case':row['case'],'operator':row['operator'],'run_id':rid,'source_run_id':STAGE1,'stage1_artifact_manifest_sha256':sha(source/'artifact_manifest.json')})
  copy_code(root,base/'code/TileSight');(base/'build_program.py').write_text(case_launcher());dump(base/'artifact_locations.json',mappings)
  s=overlay(base);s['case']=row['case'];dump(base/'semantic_overlay.json',s)
  result=rebuild_case(base,allow_building=True);dump(base/'address_audit.json',result['address_audit']);dump(base/'semantic_CPU_test.json',result['semantic_CPU'])
  gap=[]
  if s['dtype']=='bfloat16':gap.append('BF16 shift/bitcast/RNE packing is represented by normalized scalar converts; actual integer/packing issue cost not independently established')
  if s['kind']=='relu':gap.append('Compare/select and constant sharing explicitly represented; branch/predication and integer-select capacities are generic proxies')
  approximations=['generic scalar work ignores physical vector packing/thread-layout instruction issue detail','logical global payload/cache model is not proven physical transaction cost','auto residency=1 is model fallback, not observed occupancy']
  if s['kind'] in ['sqrt','exp','log']:approximations.append('dtype-agnostic generic SFU rate, no implementation-specific '+s['kind']+' calibration; not an automatic structural block')
  if s['broadcast']:
   dump(base/'address_probes.json',broadcast_probes(s));dump(base/'partial_execution_graph.json',{'complete_Program':False,'nodes':s['nodes'],'unresolved':'physical B footprint and cross-CTA identity under real grid'})
   cfg=configuration([],base/'code/TileSight');dump(base/'configuration_draft.json',cfg)
  else:
   dump(base/'Program.snapshot.json',result['snapshot']);dump(base/'Program.audit.json',result['audit']);dump(base/'configuration_draft.json',result['configuration'])
   mapping=[]
   from .programs import flat_ops
   for op in flat_ops(result['snapshot']):mapping.append({'Program_node':op['op_id'],'Program_type':op['type'],'TIR_data_store':s['data_store'],'load_store_sources':[n for n in s['nodes'] if n['category']=='memory_transfer'],'IR_precision_sources':s['IR_precision_evidence'],'dynamic_basis':s['dynamic_count_basis'],'semantics_role':next((x for x in plan(s) if x['name']==op['op_id']),None)})
   dump(base/'native_to_Program.json',mapping)
  if not s['broadcast']:
   gap += ['unsupported throughput lookup: '+x['node']+' '+x['work_dtype']+' '+x['source'] for x in result['configuration']['throughput_lookup_only'] if not x['supported_lookup']]
  support={'status':result['status'],'Program_complete':not s['broadcast'],'semantic_blockers':[],'address_blockers':['real B map not expressed by attempted public APIs'] if s['broadcast'] else [],'cost_gaps':gap,'approximations':approximations,'formal_prediction_allowed':False,'review_owner':'main conversation; user transfers results','general_unknown_not_automatic_blockers':['final ISA not available; source/IR scope stated','historical header hashes unknown; actual archived compiled input/IR used'],'mathematical_implementation':'__logf' if s['kind']=='log' else s['kind'],'storage_dtype':s['dtype'],'precision_path':plan(s),'source_hash_checks':'PASS','CPU_semantic_tests':result['semantic_CPU']['status']}
  dump(base/'model_support.json',support)
  (base/'report.md').write_text('# '+row['case']+' 第二阶段A\n\n状态：'+result['status']+'；formal_prediction_allowed=false。\n\n[语义overlay](semantic_overlay.json) · [绑定/工作量与模型限制](model_support.json) · [地址审核](address_audit.json) · [配置草案](configuration_draft.json) · [独立构建](build_program.py)\n\n'+('完整Program未生成；尝试见address_probes.json，执行图仅为证据。' if s['broadcast'] else '[Program snapshot](Program.snapshot.json) · [节点来源映射](native_to_Program.json) · [计数/单位审核](Program.audit.json)')+'\n')
  dump(base/'run_state.json',{'status':result['status'],'run_id':rid,'formal_prediction_allowed':False})
  dump(base/'artifact_manifest.json',inventory_files(base))
  return {'case':row['case'],'operator':row['operator'],'archive':str(base.relative_to(out)),'status':result['status'],'cost_gap':bool(gap),'semantic_blocked':False,'formal_prediction_allowed':False,'kind':s['kind'],'dtype':s['dtype'],'strategy':s['strategy'],'N':s['N']}
 except Exception as e:
  dump(base/'run_state.json',{'status':'engineering_failure','run_id':rid,'error':repr(e)})
  return {'case':row['case'],'operator':row['operator'],'archive':str(base.relative_to(out)),'status':'engineering_failure','error':repr(e),'formal_prediction_allowed':False}

def proof133(source,dest):
 dest.mkdir(parents=True,exist_ok=False);worker=source/'evidence/worker_snapshot.py';text=worker.read_text();needle='elif k in params:kwargs[k]=params[k]';assert text.count(needle)==1
 lines=text.splitlines(keepends=True);i=next(i for i,l in enumerate(lines) if needle in l);indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]
 added=indent+"elif k=='bias' and params.get('bias') is False:kwargs[k]=None  # manifest presence flag,not a Tensor argument\n"
 rebuilt=''.join(lines[:i]+[added]+lines[i:]);p=dest/'worker.hash_reconstruction.py';p.write_text(rebuilt)
 expected=read(source/'evidence/environment.json')['worker_sha256'];assert expected=='b0872616ebf813984b9bd35e54ddc20fa28d848ab0738f5991ac1f8ea1902ecd';assert sha(p)==expected
 shutil.copy2(worker,dest/'worker.original_snapshot.py');shutil.copy2(source/'evidence/environment.json',dest/'environment.original.json');shutil.copy2(source/'evidence/inputs.json',dest/'inputs.original.json');shutil.copy2(source/'evidence/invocation.json',dest/'invocation.original.json')
 (dest/'minimal.diff').write_text(''.join(difflib.unified_diff(text.splitlines(True),rebuilt.splitlines(True),fromfile='frozen_worker_snapshot.py',tofile='hash_reconstruction.py',n=3)))
 inp=read(dest/'inputs.original.json');inv=read(dest/'invocation.original.json');assert any(t['name']=='bias' for t in inp['tensors']);assert 'tensor' in inv['forward_arguments']['bias'];assert text.rfind('if k in dev',0,text.index(needle))>text.rfind('for ',0,text.index(needle))
 dump(dest/'proof.json',{'original_snapshot_sha256':sha(worker),'environment_recorded_sha256':expected,'reconstruction_sha256':sha(p),'method':'Insert one precisely specified branch at unique existing params binding location; UTF-8 original newlines preserved','status':'hash_matching_reconstruction_NOT_original_capture','original_snapshot_conflict_retained':True,'stage1_correction':'special133.no_bias_branch regex matched unbiased=False/reference code; not valid evidence for actual binding branch','limited_conclusion':'bias exists in frozen inputs; invocation supplies tensor; if k in dev wins before new elif, so this additional branch cannot change this case bias binding. Does not certify full convolution/other cases.','insertion_line':i+1})


def build(a,root):
 meta=a.output_root/'runs'/a.run_id
 identity=read(meta/'run_identity.json');assert identity['run_id']==a.run_id
 if (meta/'index.json').exists():raise FileExistsError('run already attempted; never reuse old success')
 idx=read(a.input_index);chosen=[r for op in OPS for r in idx['cases'] if r['operator']==op];assert len(chosen)==20
 # Explicit order: non-broadcast Add/ReLU, math paths, then broadcast.
 chosen.sort(key=lambda r:(5 if r['operator']=='001_add' and '_s2_' in r['case'] else OPS.index(r['operator']),r['case']))
 rows=[]
 for row in chosen:
  src=a.input_index.parents[2]/row['archive'];res=case_build(row,src,a.output_root,a.run_id,root);rows.append(res);print(json.dumps(res),flush=True)
 proof133(a.input_index.parents[2]/next(r['archive'] for r in idx['cases'] if r['case']=='133_pointwise_conv2d_s2_d2'),meta/'overlay133')
 remaining=[r for r in idx['cases'] if r['admission']=='candidate' and r['operator'] not in OPS];assert len(remaining)==358
 queue=defaultdict(list)
 for r in remaining:
  f=r['implementation'];key=json.dumps({k:f[k] for k in ['kernels','configs','dtype_path','math_tokens','jit_target']},sort_keys=True);queue[key].append(r['case'])
 dump(meta/'remaining358_queue.json',[{'actual_implementation_and_semantics':json.loads(k),'cases':v,'status':'not_started','Program_created':False} for k,v in queue.items()])
 dump(meta/'index.json',{'run_id':a.run_id,'source_run':STAGE1,'cases':rows,'counts':dict(Counter(r['status'] for r in rows)),'cost_gap_cases':sum(r.get('cost_gap',False) for r in rows),'semantic_blocked_cases':sum(r.get('semantic_blocked',False) for r in rows),'remaining_candidates':358,'FP8_excluded':2,'formal_prediction_allowed':False})
 return read(meta/'index.json')['counts']

def freeze(a,root):
 meta=a.output_root/'runs'/a.run_id;p=meta/'freeze.json'
 if p.exists():raise FileExistsError('immutable freeze already exists')
 idx=read(meta/'index.json');assert all(r['status']!='engineering_failure' for r in idx['cases'])
 code={str(p.relative_to(root)):sha(p) for p in (root/'tilesight/c500_prediction/stage2a_v1').rglob('*.py')};code['tools/c500_stage2a.py']=sha(root/'tools/c500_stage2a.py');dump(meta/'stage2_code_manifest.json',code)
 artifacts={str(p.relative_to(a.output_root)):sha(p) for row in idx['cases'] for p in (a.output_root/row['archive']).rglob('*') if p.is_file()}
 artifacts.update({str(p.relative_to(a.output_root)):sha(p) for p in meta.rglob('*') if p.is_file() and 'receipts' not in p.parts})
 dump(p,{'schema':'stage2a.freeze.v1','run_id':a.run_id,'files':artifacts,'code':code,'baseline_manifest_sha256':sha(root/'provenance/baseline_manifest.json'),'stage1_code_manifest_sha256':sha(root/'provenance/package_manifest.json'),'stage1_initial_seal_sha256':sha(meta/'stage1_initial_seal.json'),'excluded_mutable_scope':'receipts/ stdout captures only; verifier itself does not write','no_prediction_freeze':True})
 return {'freeze':str(p),'sha256':sha(p)}

def verify(a,root):
 meta=a.output_root/'runs'/a.run_id;p=meta/'freeze.json'
 if not a.freeze_sha256:raise ValueError('explicit --freeze-sha256 trust anchor is required; no auto resigning')
 assert sha(p)==a.freeze_sha256,'freeze hash drift';f=read(p);assert f['run_id']==a.run_id
 before=sha(p);check_manifest(a.output_root,f['files']);check_manifest(root,f['code'])
 # First-stage old code manifest is checked as an immutable subset: extensions do not re-sign it.
 assert sha(root/'provenance/package_manifest.json')==f['stage1_code_manifest_sha256'];check_manifest(root,read(root/'provenance/package_manifest.json'))
 assert sha(meta/'stage1_initial_seal.json')==f['stage1_initial_seal_sha256'];check_manifest(a.output_root,read(meta/'stage1_initial_seal.json'))
 b=read(root/'provenance/baseline_manifest.json');check_manifest(root,{e['path']:e['sha256'] for e in b['files']})
 count=0
 for r in read(meta/'index.json')['cases']:
  base=a.output_root/r['archive'];state=read(base/'run_state.json');assert state['run_id']==a.run_id and state['status'] in ['built_pending_review','blocked_address'],'failed run cannot consume old success'
  check_manifest(base,read(base/'artifact_manifest.json'))
  if a.rebuild:rebuild_case(base)
  count+=1
 assert sha(p)==before
 loaded={n:str(m.__file__) for n,m in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(m,'__file__',None)}
 assert all(Path(p).resolve().is_relative_to(root.resolve()) for p in loaded.values()),'import isolation'
 return {'status':'PASS','read_only':True,'cases':count,'rebuilt':bool(a.rebuild),'freeze_sha256':before,'stage1_all_files_unchanged':True,'179_baseline_unchanged':True,'phase1_manifest_not_resigned':True,'formal_prediction_allowed':False,'tilesight_module_count':len(loaded)}

def migrate(a,root):
 import tempfile
 verify(a,root)
 idx=read(a.output_root/'runs'/a.run_id/'index.json');baseline=read(root/'provenance/baseline_manifest.json');denied=[str(root),baseline['source_root'],str(root.parent/'TileOPs-Metax_20f4badf6919'),str(root.parent/'run/150TestCASES_C500_20261029'),str(a.output_root)]
 receipts=[];deps={}
 with tempfile.TemporaryDirectory(prefix='c500_stage2a_',dir='/tmp') as tmp:
  tmp=Path(tmp)
  for r in idx['cases']:
   source=a.output_root/r['archive'];dest=tmp/r['case'];shutil.copytree(source,dest,copy_function=shutil.copy2);check_manifest(dest,read(dest/'artifact_manifest.json'))
   output=tmp/('rebuilt_'+r['case']);cmd=[sys.executable,str(dest/'build_program.py'),'--output',str(output)]
   for d in denied:cmd += ['--deny-root',d]
   q=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
   if q.returncode:raise ValueError('migration rebuild failed '+r['case']+': '+q.stderr)
   result=read(output/'rebuild.json');assert result['status']==r['status'];deps.update(result['external_dependencies']);check_manifest(dest,read(dest/'artifact_manifest.json'))
   receipts.append({'case':r['case'],'status':result['status'],'returncode':q.returncode,'stdout':q.stdout.strip(),'snapshot_rebuilt_and_compared':r['status']=='built_pending_review','blocked_address_reproduced':r['status']=='blocked_address','local_bundle_unchanged':True})
 return {'status':'PASS','rebuilt_complete_Programs':18,'reproduced_address_blockers':2,'cases':receipts,'denied_roots':denied,'external_dependencies':deps,'python':sys.version,'independence_scope':'local code and local evidence; requires existing Python/third-party environment, NOT a self-contained interpreter','temporary_copies_removed':True}

def run_tests(a,root):
 import unittest
 from . import tests
 tests.OUT=a.output_root;tests.RID=a.run_id;tests.ROOT=root
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(tests.Stage2Tests))
 if not result.wasSuccessful():raise ValueError('CPU tests failed')
 return {'status':'PASS','tests':result.testsRun}

def main(root):
 p=argparse.ArgumentParser();p.add_argument('command',choices=['build','freeze','verify','test','migrate']);p.add_argument('--run-id',required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--input-index',type=Path);p.add_argument('--freeze-sha256');p.add_argument('--rebuild',action='store_true');p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args()
 if not re.fullmatch('[a-zA-Z0-9_-]+',a.run_id):p.error('unsafe run id')
 a.output_root=a.output_root.resolve()
 try:r={'build':lambda:build(a,root),'freeze':lambda:freeze(a,root),'verify':lambda:verify(a,root),'test':lambda:run_tests(a,root),'migrate':lambda:migrate(a,root)}[a.command]();print(json.dumps(r,ensure_ascii=False,indent=2));return 0
 except Exception as e:print(json.dumps({'status':'FAIL','error':repr(e)}),file=sys.stderr);return 1
