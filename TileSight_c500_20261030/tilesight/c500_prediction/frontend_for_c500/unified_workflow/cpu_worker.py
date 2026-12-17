"""Actual subprocess worker, limited to current local bundle and CPU deps."""
from pathlib import Path
import argparse,sys,os,json,hashlib,importlib.util,importlib.abc
from dataclasses import asdict
from datetime import datetime,timezone
parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,required=True);parser.add_argument('--mode',choices=('freeze','analyze','replay'),required=True);args=parser.parse_args()
BASE=args.base.resolve();ROOT=Path('/data/c500/c500_learning');events=[];denials=[]
# Starting in a fresh process prevents working-copy imports from leaking in.
sys.path.insert(0,str(BASE/'code/ts'))
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','tileops','tilelang','tvm','tvm_ffi'} or any(fullname.startswith(('tilesight.c500_prediction.'+x,'tilesight.c500_prediction.frontend_for_c500.'+x)) for x in ('compiler_frontend','program_builder','execution_ir')):
   events.append('import:'+fullname);raise ImportError('CPU isolated prediction prohibited '+fullname)
sys.meta_path.insert(0,Guard())
def hook(event,values):
 if event in ('subprocess.Popen','os.system','os.exec','os.posix_spawn'):raise PermissionError('no child/runtime process in CPU worker')
 if event=='open' and values and isinstance(values[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(values[0])).resolve()
  if p.is_relative_to(ROOT) and not p.is_relative_to(BASE) and not p.is_relative_to(ROOT/'.venvs/c500-20261025'):
   events.append('read:'+str(p));raise PermissionError('isolated worker denies project outside case bundle')
  if p.is_relative_to(BASE/'static_evidence'):
   mode=values[1] if len(values)>1 else ''
   if isinstance(mode,str) and any(x in mode for x in 'wax+'):raise PermissionError('evidence readonly')
 if event=='ctypes.dlopen' and values and values[0] and '/run/' in str(values[0]):raise PermissionError('archived shared libraries forbidden')
sys.addaudithook(hook)
def dump(name,value): (BASE/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
cpu=load(BASE/'code/ts/tilesight/c500_prediction/frontend_for_c500/unified_workflow/cpu_prediction.py','local_cpu')
if args.mode=='freeze':
 if (BASE/'input_freeze.json').exists():raise FileExistsError('frozen attempt cannot be refreshed')
 import tilesight
 script=load(BASE/'program.py','local_program');p=script.build_program()
 profile=load(BASE/'code/ts/tools/c500_profile.py','canonical_c500_loader');arch,provenance=profile.load_c500();options,context=cpu.configuration(p,arch)
 settings={'options':asdict(options),'context':asdict(context),'options_canonical':options.canonical(),'context_canonical':context.canonical(),'architecture':vars(arch)}
 dump('configuration.json',settings);dump('architecture_provenance.json',provenance)
 dump('cost_policy.json',{'version':dict(p.launches[0].metadata)['policy'],'frozen_before_analyze':True,'native':{'scalar':'native cuda FP16/FP32 throughput with generic FMA-peak /2 exactly once; integer/control/copy/codec positive FP32 issue proxy','matrix':'official GemmOpSpec tensor compute-only; explicit source shared Loads own memory service','memory':'issued logical bytes at unchanged independent canonical C500 native capacities'},'assumptions':{'global':'cold miss/no RFO/no transaction amplification','residency':'official auto default1; logical registers not physical occupancy','address':'byte-flow projection; address-generation issue and final ISA unknown','initialization':('expanded source initializers retained numerically in IR; their native cost only appears if an actual native value primitive survives; no extra source initialization charge' if dict(p.launches[0].metadata)['policy']=='c500.m2.fixed/2' else 'positive FP32-equivalent logical value materialization proxy; source constants not claimed as retained LLVM instruction counts'),'control':('fixed source window Loop retains issued memory multiplicity; fully unrolled native value instructions charged once at end of region, not replayed by source trips; numeric carry/native phase schedule loss explicit' if dict(p.launches[0].metadata)['policy']=='c500.m2.fixed/2' else 'full source finite-bound searches; one first-hit assignment amortized per full search; absent-hit and actual trips unknown'),'rounding':'native LLVM packing/CSR support grouped; not final machine instruction timing'},'explicit_capacities':[],'latency_entries':[asdict(e) for e in context.latency_table.entries],'target_timing_used':False,'support':'current original configuration after three independent audits; typed native scalar/SFU demands where present; actual barrier/SMEM rows only; no fixed all-Compute issue floor'})
 # Existing audit outputs and code are input, not prediction outputs.
 files={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(BASE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in {'input_freeze.json','input_freeze.sha256'}}
 frozen={'schema':'ts-c500.m2.input-freeze/1','status':'frozen','case_status':'audits_pass','case':json.loads((BASE/'selection.json').read_text())['case'],'created_at_utc':datetime.now(timezone.utc).isoformat(),'files':files,'analyze_started':False}
 for name in ('evidence_audit.json','program_audit.json','export_audit.json'):
  if json.loads((BASE/name).read_text())['status']!='pass':raise ValueError('refuse input freeze with nonpass audit')
 dump('input_freeze.json',frozen);(BASE/'input_freeze.sha256').write_text(hashlib.sha256((BASE/'input_freeze.json').read_bytes()).hexdigest()+'\n')
 print('frozen',len(files),'files; analyze not called')
else:
 if args.mode=='replay':
  for path in (ROOT/'TileSight_c500_20261030/tilesight/__init__.py',ROOT/'src/TileSight_75428c41b7a1/tilesight/__init__.py',ROOT/'TileOPs-Metax_20f4badf6919/tileops/__init__.py',ROOT/'run/150TestCASES_C500_20261029/README.md',Path(json.loads((BASE/'origin.json').read_text())['attempt'])/'program.py'):
   try:path.read_bytes()
   except PermissionError:denials.append(str(path))
   else:raise AssertionError('forbidden original source was readable '+str(path))
  events.clear() # Deliberate negative probes recorded separately.
 result=cpu.run(BASE)
 if events:raise ValueError('unexpected guard events '+repr(events))
 prefix='replay_' if args.mode=='replay' else ''
 names=('analysis_result','prediction','perfetto','program_snapshot','configuration') if args.mode=='replay' else ('analysis_result','prediction','perfetto')
 for name in names:
  dump(prefix+name+'.json',result[name])
 frozen=json.loads((BASE/'input_freeze.json').read_text())
 for rel,digest in frozen['files'].items():
  if hashlib.sha256((BASE/rel).read_bytes()).hexdigest()!=digest:raise ValueError('post-analyze input freeze drift '+rel)
 dump(prefix+'execution_receipt.json',{'status':'pass','mode':args.mode,'guard_events':events,'explicit_read_denials':denials,'import_paths':result['import_paths'],'python':sys.executable,'scope':'actual official CPU analyze from local code, no target runtime/GPU/JIT','prediction':result['prediction'],'started_after_input_freeze':True})
 print(json.dumps(result['prediction']))
