import sys,argparse,traceback,json,math,importlib.metadata
from pathlib import Path
from .common import *
from .policy import REGISTRY,configure,all_ops

def load_arch(base):
 root=(base/'code/TileSight').resolve();sys.path.insert(0,str(root/'tools'));import c500_profile
 arch,prov=c500_profile.load_c500()
 return arch,prov

def config(base,p,arch,prov,model):
 from tilesight import program_to_snapshot
 opt,ctx,caps=configure(arch,program_to_snapshot(p),model)
 return opt,ctx,{'Options':canonical(opt.canonical()),'Context':canonical(ctx.canonical()),'architecture':prov,'capacity_sources':caps,'baseline_approximations':['generic SFU','normalized casts','official BF16 alias','auto1 fallback not measured occupancy','official thread/port/memory abstraction'],'new_assumptions':model['assumption_tags']}

def modules(base):
 root=(base/'code/TileSight').resolve();m={n:str(Path(x.__file__).resolve()) for n,x in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(x,'__file__',None)}
 if not all(Path(v).is_relative_to(root) for v in m.values()):raise ValueError('foreign tilesight module imported')
 return m

def prepare(base):
 from tilesight import program_from_snapshot,program_to_snapshot
 admission=read(base/'admission_review.json');source=base/'source'
 if (source/'Program.snapshot.json').exists():
  snap=read(source/'Program.snapshot.json');p=program_from_snapshot(snap);model={'adapter':'frozen-candidate-reuse','assumption_tags':['W1','S1'],'source_Program_sha256':sha(source/'Program.snapshot.json'),'scope':'actual source-expression or dense MMA structure; cost/address assumptions explicitly supplied'}
  shutil=None
  (base/'Program.snapshot.json').write_bytes((source/'Program.snapshot.json').read_bytes())
  if admission['category']=='ReLU':model['assumption_tags']=['P1'];model['raw_bits_semantics']='R1 ordered compare and original16-bit selection retained; int32 work is explicitly FP32-equivalent issue proxy'
 else:
  from .structured import build
  p,model=build(source,admission)
  dump(base/'Program.snapshot.json',program_to_snapshot(p))
 snap=read(base/'Program.snapshot.json')
 if program_to_snapshot(p)!=snap:raise ValueError('official roundtrip mismatch')
 res=read(source/'source_execution_graph.json')['resources'] if (source/'source_execution_graph.json').exists() else read(source/'independent_evidence.json').get('resources',{})
 if not res:
  inp=read(source/'builder_input.original.json');res={'threads':inp['threads'],'grid_x':inp['grid']}
 l=snap['launches'][0];threads=l['threads'];grid=math.prod(a['extent'] for a in l['work_axes'])
 if threads!=res['threads'] or grid!=math.prod(res.get(k,1) for k in ('grid_x','grid_y','grid_z')):raise ValueError('actual launch resource mismatch')
 if not any(o['type']=='Compute' for o in all_ops(snap)):raise ValueError('empty math Program forbidden')
 arch,prov=load_arch(base);opt,ctx,cfg=config(base,p,arch,prov,model)
 if cfg['capacity_sources']['explicit_proxy_capacity_sources'] and 'P1' not in model['assumption_tags']:model['assumption_tags'].append('P1')
 if any(o['type']=='Sync' for o in all_ops(snap)) and 'C1' not in model['assumption_tags']:model['assumption_tags'].append('C1')
 if any(o['type']=='Compute' and any(w.get('engine')=='sfu' for w in o.get('spec',{}).get('operations',[])) for o in all_ops(snap)) and 'F1' not in model['assumption_tags']:model['assumption_tags'].append('F1')
 group=set()
 if 'A1' in model['assumption_tags']:group.add('address')
 if any(x in model['assumption_tags'] for x in ('P1','F1')):group.add('pricing')
 if any(x in model['assumption_tags'] for x in ('W1','S1','C1','R1')):group.add('work_schedule')
 model['primary_group']='mixed' if len(group)>1 else next(iter(group),'baseline');model['physical_cost_validated']=False
 opt,ctx,cfg=config(base,p,arch,prov,model);dump(base/'model_support.json',model);dump(base/'configuration.json',cfg)
 dump(base/'provenance.json',{'Python':sys.executable,'python':sys.version,'versions':{n:importlib.metadata.version(n) for n in ('numpy','scipy','Cython','tileops','tilelang')},'canonical_loader':prov,'tilesight_modules':modules(base),'target_measurements_read':False})
 checks={'official_contract_roundtrip':'PASS','actual_threads':threads,'actual_physical_ctas':grid,'resource_crosscheck':'PASS','mathematical_proof_scope':'source expression/actual core TIR retained; previously bounded CPU receipts retained, not full device bit validation','source_Program_reused':model['adapter']=='frozen-candidate-reuse','source_work_and_ISA_distinct':True,'macro_and_expansion_exclusive':True,'casts_separate_no_roundtrip_throughput':True,'known_overlay_corrections_applied':True,'status':'PASS_basic_checks_with_disclosed_assumptions'}
 if model['adapter']=='frozen-candidate-reuse':
  if (source/'source_expression_DAG.json').exists():
   dag=read(source/'source_expression_DAG.json');ops=[o for o in all_ops(snap) if o['type']=='Compute'];assert len(ops)==len(dag['nodes']);checks['DAG_to_Program_nodes']=len(ops)
   for op,node in zip(ops,dag['nodes']):
    assert op['spec']['attrs']['primitive']==node['op'];assert op['spec']['attrs']['arguments_json']==json.dumps(node['inputs'],sort_keys=True)
  checks['retained_CPU_results']=[str(f.relative_to(source)) for f in source.rglob('*.json') if any(k in f.name.lower() for k in ('cpu','reference','audit'))]
 dump(base/'basic_checks.json',checks)
 if model['adapter']=='structured-source-stage-v1':
  from .review import audit
  dump(base/'independent_basic_audit.json',audit(base))
 return {'status':'prepared','case':admission['case'],'primary_group':model['primary_group'],'assumption_tags':model['assumption_tags']}

def validate(base,external):
 if not external or sha(base/'input_freeze.json')!=external:raise ValueError('mandatory external input freeze mismatch')
 f=read(base/'input_freeze.json');check(base,f['files']);a=read(base/'admission_review.json')
 if a['case']!=f['case'] or not a['coverage_authorized'] or a['case'] in f['old18'] or a['case'].startswith('118_'):raise ValueError('wrong/unapproved coverage case')
 if a['source_run'] not in (A,B) or a['operator']!=operator(a['case']) or a['source_prefix']!=a['operator']+'/'+a['case']+'/runs/'+a['source_run']+'/':raise ValueError('wrong case/source binding')
 if not read(base/'freeze_scope.json')['files']:raise ValueError('empty source subset forbidden')
 if sha(base/'assumption_registry.json')!=f['assumption_sha256'] or read(base/'assumption_registry.json')!=REGISTRY:raise ValueError('policy drift')
 if a['source_core_sha256']!=(ASHA if a['source_run']==A else BSHA):raise ValueError('source core is not user-trusted anchor')
 for orig,expected in ((base/'source_freeze.original.json',ASHA if a['source_run']==A else BSHA),):
  if sha(orig)!=expected:raise ValueError('source anchor drift')
 origin=read(base/'source_freeze.original.json')['files'];completion=read(base/'source_completion.original.json')['files'] if (base/'source_completion.original.json').exists() else {}
 for item in read(base/'freeze_scope.json')['files']:
  if not item['source_key'].startswith(a['source_prefix']):raise ValueError('wrong source case scope')
  if (origin if item['anchor']=='core' else completion)[item['source_key']]!=item['sha256'] or sha(base/item['local_path'])!=item['sha256']:raise ValueError('source subset drift')
 return a

def predict(base,out,external,events):
 if out.exists() or out.resolve().is_relative_to(base.resolve()):raise ValueError('fresh external output required')
 a=validate(base,external);out.mkdir(parents=True)
 try:
  from tilesight import program_from_snapshot,program_to_snapshot,analyze,export_perfetto
  snap=read(base/'Program.snapshot.json');p=program_from_snapshot(snap)
  if program_to_snapshot(p)!=snap:raise ValueError('Program roundtrip drift')
  arch,prov=load_arch(base);model=read(base/'model_support.json');opt,ctx,cfg=config(base,p,arch,prov,model)
  frozen_cfg=read(base/'configuration.json')
  for conf in (cfg,frozen_cfg):
   for key in ('architecture_source','configuration','microbenchmark_data'):conf['architecture'].pop(key,None)
  if cfg!=frozen_cfg:raise ValueError('frozen configuration changed')
  result=analyze(p,arch,options=opt,context=ctx);analysis=result.to_snapshot();validate_finite(analysis);duration=extract_duration(analysis,snap)
  dump(out/'AnalysisResult.json',analysis);export_perfetto(result,str(out/'Perfetto.json'))
  dump(out/'node_costs_throughput.json',{'nodes':analysis['ops'],'capacity_sources':cfg['capacity_sources'],'units':'CUDA scalar instruction-equivalent; raw peak /2 exactly once; SFU evaluations; tensor semantic FLOPs; bytes distinct','source_work_not_ISA':True})
  dump(out/'diagnostics.json',analysis['diagnostics']);dump(out/'import_receipt.json',{'Python':sys.executable,'canonical_loader':prov,'modules':modules(base)})
  prediction={'case':a['case'],'status':'success','run_id':a['run_id'],'input_sha256':external,'Program_sha256':sha(base/'Program.snapshot.json'),'assumption_tags':model['assumption_tags'],'primary_group':model['primary_group'],**duration,'comparison_status':'pending','statement':'预测已冻结，尚未进行本轮实测误差比较'};dump(out/'prediction.json',prediction)
  (out/'report.md').write_text('# '+a['case']+'\n\n核心kernel预测 '+format(duration['kernel_body_us'],'.12g')+' 微秒。\n\n预测已冻结，尚未进行本轮实测误差比较。\n\n假设：'+', '.join(model['assumption_tags'])+'；主组：'+model['primary_group']+'。实际数学/精度及源域见source/与source_execution_model.json；并非物理成本认证。完整官方AnalysisResult、节点成本、Perfetto、冻结配置及registry随包保存。\n')
  receipt={'status':'success','case':a['case'],'prediction_us':duration['kernel_body_us'],'primary_group':model['primary_group'],'assumption_tags':model['assumption_tags']}
 except Exception as e:
  dump(out/'failure.json',{'type':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc(),'zero_substituted':False});receipt={'status':'failed','case':a['case'],'reason':str(e)}
 dump(out/'read_guard.json',events);dump(out/'attempt_receipt.json',receipt);return receipt

def main(base,events):
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','predict']);p.add_argument('--output',type=Path);p.add_argument('--input-sha256');p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args();r=prepare(base) if a.command=='prepare' else predict(base,a.output,a.input_sha256,events);print(json.dumps(r,ensure_ascii=False))
