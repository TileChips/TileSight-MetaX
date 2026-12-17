"""Fresh CPU process: build/audit/freeze inputs, then analyze frozen inputs only."""
import sys,os,argparse,math,traceback,importlib.metadata,json
from pathlib import Path
from .common import *
from .policy import POLICY,configure
CAMPAIGN_SHA='55fc4820d7bc1ee09ba067208d56f5f63b448685ce066bff5660f1e29a466782'
OPS=('063_reduce_prod','066_argmax','067_argmin','074_cumsum','075_cumprod')
ADMITTED=tuple(op+'_s'+str(s)+'_d'+str(d) for op in OPS for s in (1,2) for d in (1,2))
def family(case):
 if case not in ADMITTED:raise ValueError('case outside authorized20')
 if case.startswith('063_'):from . import family_prod as module
 elif case.startswith(('074_','075_')):from . import family_scan as module
 else:from . import family_arg as module
 return module

def modules(root):
 paths={n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(m,'__file__',None)}
 if not all(Path(x).is_relative_to(root.resolve()) for x in paths.values()):raise ValueError('nonlocal TS import')
 if any(n in sys.modules for n in ('torch','tileops','tilelang')):raise ValueError('target runtime import not allowed')
 return paths

def architecture(base):
 root=base/'code/TileSight';sys.path.insert(0,str(root/'tools'));import c500_profile
 arch,prov=c500_profile.load_c500();return arch,prov,{'loader_actual_path':str(Path(c500_profile.__file__).resolve()),'loader_sha256':sha(c500_profile.__file__),'TS_modules':modules(root),'Python':sys.executable,'python_version':sys.version,'versions':{n:importlib.metadata.version(n) for n in ('numpy','scipy','Cython','tileops','tilelang')}}

def configuration(base,snapshot):
 arch,prov,runtime=architecture(base);opt,ctx,sources=configure(arch,snapshot)
 semantic={'Options':opt.canonical(),'Context':ctx.canonical(),'parameters':prov['parameters'],'architecture_sha256':prov['architecture_sha256'],'profile_sha256':prov['microbenchmark_sha256'],'defaults_sha256':prov['configuration_sha256'],'loader_sha256':runtime['loader_sha256'],'cost_policy':POLICY,'capacity_latency_sources':sources,'Perfetto_max_periods':2}
 return arch,opt,ctx,json.loads(json.dumps(semantic)),{'canonical_loader':prov,**runtime}

def validate_source(base):
 a=read(base/'admission_review.json');family(a['case'])
 if sha(base/'previous_campaign_freeze.original.json')!=CAMPAIGN_SHA:raise ValueError('trusted campaign SHA mismatch')
 camp=read(base/'previous_campaign_freeze.original.json');idx=base/'previous_prediction_index.original.json'
 if sha(idx)!=camp['files']['current_prediction_index.json']:raise ValueError('source index drift')
 row=next(r for r in read(idx)['cases'] if r['case']==a['case'])
 if sha(base/'previous_archive_freeze.original.json')!=row['archive_sha256']:raise ValueError('source case archive mismatch')
 prev=read(base/'previous_archive_freeze.original.json')['files']
 for local,h in read(base/'source_scope.json')['files'].items():
  if not local.startswith('source/') or prev.get(local)!=h or sha(base/local)!=h:raise ValueError('frozen source scope drift '+local)
 return a

def prepare(base):
 if (base/'input_freeze.json').exists():raise ValueError('frozen preparation never rewritten')
 a=validate_source(base);module=family(a['case']);p,info=module.build(base)
 from tilesight import program_to_snapshot,program_from_snapshot
 snapshot=json.loads(json.dumps(program_to_snapshot(p)))
 if json.loads(json.dumps(program_to_snapshot(program_from_snapshot(snapshot))))!=snapshot:raise ValueError('contract roundtrip failed')
 independent=module.audit_program(base,p)
 from .audit_core import audit as core_audit
 independent['generic_invariants']=core_audit(base,snapshot,info['facts'])
 if independent.get('status')!='PASS':raise ValueError('independent structural audit failed')
 if hasattr(module,'cpu_program_check'):cpu=module.cpu_program_check(base,p)
 elif hasattr(module,'cpu_program_probe'):cpu=module.cpu_program_probe(base,p)
 else:cpu=independent.get('CPU',independent.get('cpu'))
 if not isinstance(cpu,dict):raise ValueError('independent Program CPU execution receipt required')
 if cpu.get('status')!='PASS':raise ValueError('CPU semantic check failed')
 facts=info['facts'];launch=snapshot['launches'][0]
 if launch['threads']!=facts['threads'] or math.prod(x['extent'] for x in launch['work_axes'])!=math.prod(facts['grid'].values()):raise ValueError('native launch drift')
 arch,opt,ctx,sem,run=configuration(base,snapshot)
 dump(base/'Program.snapshot.json',snapshot);dump(base/'native_execution.json',facts);dump(base/'adapter_evidence.json',info);dump(base/'node_evidence_mapping.json',info.get('node_mapping',[]));dump(base/'independent_audit.json',independent);dump(base/'CPU_check.json',cpu);dump(base/'configuration.json',{'semantic':sem,'provenance':run})
 dump(base/'model_support.json',{'status':'structurally_revised_fixed_cost_assumptions','family':facts['family'],'program_contract_and_independent_audit':'PASS','formal_prediction_allowed':True,'physical_cost_verified':False,'actual_data_dependent_path_known':not a['case'].startswith(('066_','067_')),'data_dependent_policy':'native early-break semantics with explicit4096 full-bound cost path' if a['case'].startswith(('066_','067_')) else None,'assumption_tags':['N2','M2','L2','P2','S2']+(['E2'] if a['case'].startswith(('066_','067_')) else []),'primary_group':'mixed','limitations':info.get('limitations',[]),'deleted_full_input_not_reconstructed':True})
 return {'status':'prepared','case':a['case'],'snapshot_sha256':sha(base/'Program.snapshot.json'),'independent_audit':'PASS','CPU_check':'PASS'}

def validate(base,external):
 if not external or sha(base/'input_freeze.json')!=external:raise ValueError('external input SHA mandatory/mismatch')
 f=read(base/'input_freeze.json');check(base,f['files']);a=validate_source(base)
 if f['case']!=a['case'] or not a['user_approved_structure_calibration']:raise ValueError('wrong admission')
 if read(base/'fixed_policy.json')!=POLICY:raise ValueError('policy differs from frozen code')
 return a

def duration(analysis,snapshot):
 if analysis['diagnostics']['unsupported']:raise ValueError('unsupported '+str(analysis['diagnostics']['unsupported']))
 if len(analysis['launches'])!=1 or len(snapshot['launches'])!=1:raise ValueError('one core launch required')
 l=analysis['launches'][0][1];secs=l['kernel_body_s']
 if not math.isfinite(secs) or secs<=0:raise ValueError('nonpositive/nonfinite prediction')
 if l['name']!=snapshot['launches'][0]['name'] or l['physical_ctas']!=math.prod(a['extent'] for a in snapshot['launches'][0]['work_axes']):raise ValueError('wrong core launch')
 if l['launch_overhead_s'] or l['host_dispatch_s'] or analysis['program']['inter_launch_gap_s']:raise ValueError('overhead policy changed')
 if not math.isclose(secs,l['total_s'],rel_tol=1e-12) or not math.isclose(secs,analysis['program']['total_s'],rel_tol=1e-12):raise ValueError('core total mismatch')
 return {'kernel_body_s':secs,'kernel_body_us':secs*1e6,'physical_ctas':l['physical_ctas'],'core_launch':l['name'],'source_field':'AnalysisResult.launches[core].kernel_body_s','unit':'seconds / microseconds; NOT single CTA','waves':l['waves'],'residency':l['residency'],'residency_source':l['residency_source']}

def predict(base,out,external,events):
 if out.exists() or out.resolve().is_relative_to(base.resolve()):raise ValueError('fresh external output directory required')
 a=validate(base,external);out.mkdir(parents=True)
 try:
  module=family(a['case']);p,info=module.build(base)
  from tilesight import program_to_snapshot,program_from_snapshot,analyze,export_perfetto
  snapshot=read(base/'Program.snapshot.json')
  if json.loads(json.dumps(program_to_snapshot(p)))!=snapshot:raise ValueError('independent local reconstruction differs from frozen Program')
  audit=module.audit_program(base,p)
  from .audit_core import audit as core_audit
  audit['generic_invariants']=core_audit(base,snapshot,info['facts'])
  if audit.get('status')!='PASS':raise ValueError('rebuild audit failed')
  arch,opt,ctx,sem,run=configuration(base,snapshot)
  if sem!=read(base/'configuration.json')['semantic']:raise ValueError('configuration not frozen fieldwise')
  # Analyze only the official deserialized frozen snapshot, after independent rebuild check.
  p=program_from_snapshot(snapshot);result=analyze(p,arch,options=opt,context=ctx);analysis=result.to_snapshot();d=duration(analysis,snapshot)
  dump(out/'AnalysisResult.json',analysis);export_perfetto(result,str(out/'Perfetto.json'),max_periods=2)
  dump(out/'node_costs_throughput.json',{'nodes':analysis['ops'],'capacity_latency_sources':sem['capacity_latency_sources'],'units':'scalar CUDA instruction-equivalent raw FMA/2 once; logical memory bytes; real serial loop multiplicity; native scope vs physical issue cost distinct'})
  dump(out/'diagnostics.json',analysis['diagnostics']);dump(out/'runtime_provenance.json',run);dump(out/'reconstruction.json',{'status':'PASS','rebuild_snapshot_equal':True,'independent_source_audit':audit['status'],'configuration_semantic_equal':True,'not_only_hash_replay':True})
  support=read(base/'model_support.json');prediction={'case':a['case'],'run_id':a['run_id'],'status':'success','input_sha256':external,'Program_sha256':sha(base/'Program.snapshot.json'),**d,'model_version':'reduction_v2','assumption_tags':support['assumption_tags'],'primary_group':'mixed','data_dependent_policy':support['data_dependent_policy'],'comparison_status':'pending','physical_cost_verified':False};dump(out/'prediction.json',prediction)
  (out/'report.md').write_text('# '+a['case']+'\n\n结构修订核心kernel预测 '+format(d['kernel_body_us'],'.12g')+'µs。\n\n实际串行/SMEM/CTA与warp范围见native_execution、Program、adapter_evidence及独立审核；不是物理成本或原始输入精确路径认证。arg搜索使用明示4096 full-bound路径。成本政策先冻，未用目标时延拟合。原始完整输入已授权删除。\n\n输出包含官方AnalysisResult和Perfetto（每层最多2个周期并有省略marker，完整计数在AnalysisResult）；配置/来源/假设随包冻结。\n')
  receipt={'status':'success','case':a['case'],'prediction_us':d['kernel_body_us'],'assumption_tags':prediction['assumption_tags'],'primary_group':'mixed'}
 except Exception as e:
  dump(out/'failure.json',{'type':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc(),'zero_substituted':False,'old_success_consumed':False});receipt={'status':'failed','case':a['case'],'reason':str(e)}
 dump(out/'read_guard.json',events);dump(out/'attempt_receipt.json',receipt);return receipt

def main(base,events):
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','predict']);p.add_argument('--input-sha256');p.add_argument('--output',type=Path);p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args();r=prepare(base) if a.command=='prepare' else predict(base,a.output,a.input_sha256,events);print(json.dumps(r,ensure_ascii=False))
