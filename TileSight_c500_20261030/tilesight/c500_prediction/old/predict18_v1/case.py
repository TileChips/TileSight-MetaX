import sys,os,json,math,traceback,importlib.metadata,argparse
from pathlib import Path
from .common import *

LIMITS=['Native normalized baseline, not physical cost or prediction accuracy validation','generic SFU function proxy does not prove device intrinsic ISA or bit accuracy','normalized cast charging is not integer packing instruction cost','official BF16 alias where actually used; no new dtype alias or explicit capacity','auto1 residency is official fallback, not measured occupancy','official thread layout, memory/cache/traffic and port abstractions retained','zero launch/host draft overhead is model policy, not measured launch latency','prediction frozen; comparison pending; no target latency read']

def validate_input(base,external):
 if not external:raise ValueError('external case --input-sha256 is mandatory')
 if sha(base/'input_freeze.json')!=external:raise ValueError('input freeze anchor mismatch')
 frozen=read(base/'input_freeze.json');check(base,frozen['files']);a=read(base/'admission_review.json');authorize(a['case'],a['source_run'])
 if not a.get('approved') or a.get('approval_scope')!='18_named_native_normalized_baseline_user_authorization':raise ValueError('explicit admission record required')
 if frozen['case']!=a['case'] or frozen['source_run']!=a['source_run']:raise ValueError('wrong case/source identity')
 f=base/'source_freeze.original.json';expected=ASHA if a['source_run']==A else BSHA
 if sha(f)!=expected or a['source_core_sha256']!=expected:raise ValueError('wrong trusted source freeze')
 if a['source_run']==B and sha(base/'source_completion.original.json')!=BCSHA:raise ValueError('wrong source completion')
 scope=read(base/'freeze_scope.json');origin=read(f)['files'];completion=read(base/'source_completion.original.json')['files'] if a['source_run']==B else {}
 prefix=a['operator']+'/'+a['case']+'/runs/'+a['source_run']+'/'
 for item in scope['files']:
  if not item['source_key'].startswith(prefix):raise ValueError('scope includes wrong case')
  collection=origin if item['anchor']=='core' else completion
  if collection.get(item['source_key'])!=item['sha256'] or sha(base/item['local_path'])!=item['sha256']:raise ValueError('source subset mismatch')
 if sha(base/'Program.snapshot.json')!=a['Program_sha256'] or sha(base/'source/configuration.json')!=a['source_configuration_sha256']:raise ValueError('wrong frozen Program/configuration')
 if (base/'Program.snapshot.json').read_bytes()!=(base/'source/Program.snapshot.json').read_bytes():raise ValueError('Program bytes changed')
 return a

def load(base):
 root=(base/'code/TileSight').resolve();sys.path.insert(0,str(root/'tools'));import c500_profile
 from tilesight import Options,Context,program_from_snapshot,program_to_snapshot
 from tilesight.modeling.ops.throughput import ThroughputRequest,resolve_throughput
 arch,provenance=c500_profile.load_c500();options=Options(kernel_launch_s=0,host_dispatch_s=0);context=Context.from_arch_utilization(arch);old=read(base/'source/configuration.json')['semantic'];snap=read(base/'Program.snapshot.json');p=program_from_snapshot(snap)
 if program_to_snapshot(p)!=snap:raise ValueError('official Program roundtrip mismatch')
 semantic={'Options':canonical(options.canonical()),'Context':canonical(context.canonical()),'parameters':provenance['parameters'],'architecture_hash':provenance['architecture_sha256'],'configuration_hash':provenance['configuration_sha256'],'profile_hash':provenance['microbenchmark_sha256'],'loader_hash':sha(c500_profile.__file__)}
 assert_configuration(semantic,old)
 if options.throughput_fallback.explicit_capacities:raise ValueError('explicit capacity not admitted')
 modules=module_paths(root);cfg={'semantic':semantic,'provenance':{'Python':sys.executable,'python_version':sys.version,'versions':{n:importlib.metadata.version(n) for n in ('numpy','scipy','Cython','tileops','tilelang')},'canonical_loader':provenance,'loader_actual_path':str(Path(c500_profile.__file__).resolve()),'tilesight_modules':modules},'source_options_context_fieldwise_equal':True,'scope':'unchanged user-approved native normalized baseline'}
 return p,snap,arch,options,context,cfg

def assert_configuration(semantic,old):
 for name,value in semantic.items():
  if value!=old[name]:raise ValueError('source configuration mismatch: '+name)

def module_paths(root):
 modules={n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(m,'__file__',None)}
 if not all(Path(x).is_relative_to(root) for x in modules.values()):raise ValueError('nonlocal tilesight module loaded')
 return modules

def run(base,out,external,guard_events):
 if out.exists() or out.resolve().is_relative_to(base.resolve()):raise ValueError('fresh external output required; old successful artifacts never consumed')
 admission=validate_input(base,external);out.mkdir(parents=True)
 try:
  p,snap,arch,options,context,cfg=load(base);dump(out/'configuration.json',cfg)
  from tilesight import analyze,export_perfetto
  result=analyze(p,arch,options=options,context=context);analysis=result.to_snapshot();dump(out/'AnalysisResult.json',analysis);validate_finite(analysis);duration=extract_duration(analysis,snap)
  costs=[]
  # Retain official per-node cost groups and oracle provenance, not hand-recomputed timing.
  for path,op in analysis['ops']:costs.append({'path':path,**op})
  dump(out/'node_costs_throughput.json',{'nodes':costs,'issue_units':'CUDA scalar instruction-equivalent; generic FMA peak /2. SFU sfu_op; normalized casts separate. Official cost-group provenance is authoritative.','no_roundtrip_capacity_injected':True})
  export_perfetto(result,str(out/'Perfetto.json'));trace=read(out/'Perfetto.json')
  if trace['metadata']['program_total_s']!=analysis['program']['total_s']:raise ValueError('Perfetto/AnalysisResult total mismatch')
  dump(out/'diagnostics.json',{'official':analysis['diagnostics'],'native_approximations':LIMITS,'target_latency_access':False,'comparison_status':'pending'})
  cfg['provenance']['tilesight_modules_after_analyze']=module_paths((base/'code/TileSight').resolve());dump(out/'configuration.json',cfg)
  prediction={'case':admission['case'],'status':'success','run_id':admission['run_id'],'input_freeze_sha256':external,'Program_sha256':admission['Program_sha256'],**duration,'model_baseline':'approved native normalized baseline','comparison_status':'pending','statement':'预测已冻结，尚未进行本轮实测误差比较'};dump(out/'prediction.json',prediction)
  (out/'report.md').write_text('# '+admission['case']+' CPU预测\n\n核心kernel预测：'+format(duration['kernel_body_us'],'.12g')+' 微秒（'+format(duration['kernel_body_s'],'.12g')+' 秒）。\n\n取自官方AnalysisResult的完整Launch.kernel_body_s，覆盖'+str(duration['physical_ctas'])+'个CTA；不是单CTA时间。launch/host/gap为零，Program总量与Launch body相同。\n\n预测已冻结，尚未进行本轮实测误差比较。\n\n'+ '\n'.join('- '+x for x in LIMITS)+'\n\n源Program、配置与准入证明见本地source/、admission_review.json、freeze_scope.json；输出证据见AnalysisResult.json、node_costs_throughput.json、diagnostics.json、Perfetto.json。\n')
  receipt={'case':admission['case'],'status':'success','prediction_us':duration['kernel_body_us'],'input_freeze_sha256':external}
 except Exception as e:
  dump(out/'failure.json',{'error_type':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc(),'science_inputs_or_strategy_changed':False,'zero_prediction_substituted':False});receipt={'case':admission['case'],'status':'failed','error_type':type(e).__name__,'reason':str(e),'input_freeze_sha256':external}
 dump(out/'read_guard.json',guard_events);dump(out/'attempt_receipt.json',receipt);return receipt

def main(base,guard_events):
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--input-sha256',required=True);p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args();print(json.dumps(run(base,a.output,a.input_sha256,guard_events),ensure_ascii=False))
