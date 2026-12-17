"""Experiment-only Context injection; all TS library source files unmodified."""
import argparse,hashlib,importlib.abc,importlib.util,json,math,os,sys
from pathlib import Path
from dataclasses import asdict,replace
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--mode',choices=('configuration','analyze','replay'),required=True);p.add_argument('--batch-sha256');a=p.parse_args();B=a.base.resolve();R=Path('/data/c500/c500_learning');sys.path.insert(0,str(B/'code/ts'));events=[];denied=[]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(n,v):(B/n).write_text(json.dumps(json.loads(json.dumps(v,allow_nan=False)),indent=2,sort_keys=True,allow_nan=False)+'\n')
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0]in {'torch','tileops','tilelang','tvm','tvm_ffi'}or any(fullname.startswith('tilesight.c500_prediction.'+x)for x in('compiler_frontend','program_builder','execution_ir')):raise ImportError('CPU evaluator denies target/frontend dependency '+fullname)
sys.meta_path.insert(0,Guard())
def hook(event,values):
 if event in('subprocess.Popen','os.system','os.exec','os.posix_spawn'):raise PermissionError('no subprocess/JIT')
 if event=='open'and values and isinstance(values[0],(str,bytes,os.PathLike)):
  path=Path(os.fsdecode(values[0])).resolve()
  if path.is_relative_to(R)and not path.is_relative_to(B)and not path.is_relative_to(R/'.venvs/c500-20261025'):events.append(str(path));raise PermissionError('case-local frozen closure only')
  mode=values[1]if len(values)>1 else''
  if path.is_relative_to(B/'static_evidence')and isinstance(mode,str)and any(x in mode for x in'wax+'):raise PermissionError('read-only evidence')
 if event=='ctypes.dlopen'and values and values[0]and'/run/'in str(values[0]):raise PermissionError('archived binary loading denied')
sys.addaudithook(hook)
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
if a.mode!='configuration':
 if not a.batch_sha256 or sha(B/'BATCH_INPUT_FREEZE.json')!=a.batch_sha256:raise ValueError('batch external pin mismatch')
 batch=read(B/'BATCH_INPUT_FREEZE.json');assert len(batch['cases'])==2 and len({(x['case'],x['variant'])for x in batch['cases']})==2 and all(x['status']=='frozen'for x in batch['cases'])
 frozen=read(B/'input_freeze.json');assert frozen['status']=='frozen'and frozen['case_status']=='audits_pass';assert any(x['case']==frozen['case']and x['input_freeze_sha256']==sha(B/'input_freeze.json')for x in batch['cases'])
 for rel,h in frozen['files'].items():assert sha(B/rel)==h,rel
 if a.mode=='replay':
  for q in(R/'TileSight_c500_20261030/tilesight/__init__.py',R/'src/TileSight_75428c41b7a1/tilesight/__init__.py',Path(read(B/'origin.json')['attempt'])/'program.py'):
   try:q.read_bytes()
   except PermissionError:denied.append(str(q))
   else:raise AssertionError('original path readable')
  events.clear()
import tilesight
from tilesight import analyze,program_to_snapshot
from tilesight.modeling.program import perfetto_trace
if a.mode=='configuration':
 def forbidden(*args,**kwargs):raise AssertionError('no analyze before all12 input freeze')
 tilesight.analyze=forbidden
cpu=load(B/'code/ts/tilesight/c500_prediction/unified_workflow/cpu_prediction.py','frozen_config');script=load(B/'program.py','fixed_program');program=script.build_program();snap=json.loads(json.dumps(program_to_snapshot(program)));assert snap==read(B/'program_snapshot.json');assert json.loads(json.dumps(program_to_snapshot(script.build_variant(**script.ORIGINAL_PARAMETERS))))==snap
arch,provenance=load(B/'code/ts/tools/c500_profile.py','local_canonical_C500').load_c500();options,original=cpu.configuration(program,arch);assert arch.sm_count==104 and len(program.launches)==1
launch=program.launches[0];assert launch.residency=='auto'and options.resident_sharing=='equal_share'and options.tail_policy=='full_wave_costs'
units=math.prod(launch.physical_grid);active=min(units,int(arch.sm_count))
policy=read(B/'experiment_policy.json');fixed=read(B/'context_bandwidth.json')
assert fixed==policy['explicit_case_budgets'][fixed['case']]
assert fixed['expected_model_active_AP']==active
multipliers={'ddr':fixed['DDR_Bps']/arch.ddr_bandwidth,'l2':fixed['L2_Bps']/arch.l2_bandwidth}
assert all(0.0 < x <= 1.0 for x in multipliers.values())
selected=None if fixed['selection']=='explicit_architecture_budget' else {'DDR_GBps':fixed['DDR_GBps'],'HOT_GBps':fixed['L2_GBps']}
utils=tuple((k,v*multipliers.get(k,1.0))for k,v in original.max_util)
context=replace(original,max_util=utils)
settings={'options':asdict(options),'context':asdict(context),'options_canonical':options.canonical(),'context_canonical':context.canonical(),'architecture':vars(arch)};settings=json.loads(json.dumps(settings));old=read(B/'baseline_configuration.json');original_settings=json.loads(json.dumps({'options':asdict(options),'context':asdict(original),'options_canonical':options.canonical(),'context_canonical':original.canonical(),'architecture':vars(arch)}));assert original_settings==old
assert settings['architecture']==old['architecture']and settings['options']==old['options'];x=dict(settings['context']);y=dict(old['context']);x.pop('max_util');y.pop('max_util');assert x==y
receipt={'status':'pass','physical_CTAs':units,'model_active_SM':active,'microbenchmark_active_SM_certified':True,'target_GEMM_active_SM_hardware_trace':False,'original_residency':1,'lookup_row':selected,'DDR_L2_util_multipliers':multipliers,'full104_original_budget_preserved':active==104,'equivalence':'peak*original_util*(lookup_Bps/peak)/(active_SM*residency) = lookup_Bps*original_util/(active_SM*residency)','TS_source_changes':0,'explicit_case_input':fixed,'runtime_table_queries':0,'all_other_Context_Options_Program_arch_values_unchanged':True,'read_bandwidth_used_for_shared_read_write_budget':active<104}
if a.mode=='configuration':
 dump('configuration.json',settings);dump('budget_configuration_audit.json',receipt);dump('architecture_provenance.json',provenance);dump('configuration_preparation_receipt.json',{'status':'pass','analyze_calls':0,'TS_import':tilesight.__file__,'guard_events':events})
else:
 assert settings==read(B/'configuration.json')and receipt==read(B/'budget_configuration_audit.json')
 for f in('evidence_audit.json','program_audit.json','export_audit.json'):assert read(B/f)['status']=='pass'
 result=analyze(program,arch,options=options,context=context);assert len(result.launches)==1;micros=next(iter(result.launches.values())).kernel_body_s*1e6;assert micros>0
 prediction={'schema':'ts-c500.m1.prediction/1','case':frozen['case'],'core_launch':launch.name,'kernel_body_us':micros,'quantity':'complete core Launch.kernel_body_s * 1e6','target_timing_used':False,'comparison':'not_run','calibration':'not_run','experiment_stage':'bmm16_disjoint_read_service_corrected'}
 prefix='replay_'if a.mode=='replay'else''
 for n,v in {'configuration':settings,'program_snapshot':snap,'analysis_result':result.to_snapshot(),'prediction':prediction,'perfetto':perfetto_trace(result)}.items():
  if prefix or n not in('configuration','program_snapshot'):dump(prefix+n+'.json',v)
 paths={n:str(Path(m.__file__).resolve())for n,m in sys.modules.items()if n.startswith('tilesight')and getattr(m,'__file__',None)};assert all(Path(v).is_relative_to(B/'code/ts')for v in paths.values());assert not events
 dump(prefix+'execution_receipt.json',{'status':'pass','mode':a.mode,'guard_events':events,'explicit_read_denials':denied,'import_paths':paths,'budget_audit':receipt,'source_files_modified':False});print(json.dumps(prediction),flush=True)


