import argparse,sys,re
from pathlib import Path
from .common import read,dump,sha,operations
from .evidence import extract
from .review import independent_audit
from .execution import compare_three
from .builder import construct
from .configuration import load_configuration
from tilesight import program_to_snapshot

def relu_mapping(e):
 return {'storage_input_dtype':e['dtype'],'storage_output_dtype':e['dtype'],'comparison_semantic_precision':'ordered half' if e['dtype']=='fp16' else 'ordered FP32 after exact BF16 widening','selected_value':'original 16-bit input storage encoding, or positive zero encoding','LLVM_select_types':e['select_types'],'effective_data_bits_per_select':16,'SSA_lane_proof':e['lane_pairs'],'Program_execution':'raw_bits_select; Elementwise compute_dtype denotes selected storage interpretation, not integer hardware','Program_compute_dtype':e['dtype'],'ScalarWorkSpec_pricing_dtype':'int32','normalized_unit':'one hypothetical cuda_instruction-equivalent per selected 16-bit element','mapping_status':'UNVALIDATED_PRICING_HYPOTHESIS','evidence_does_not_establish':'neither LLVM i64/i16 nor raw16 identifies final hardware instruction width/pipeline or int32 capacity','blocked_reason':'execution-to-pricing mapping and independent select capacity not validated; int32 lookup absence is conditional on this proxy, not a confirmed hardware int32 requirement','no_dtype_alias_added':True,'no_max_or_zero_cost_substitution':True}

def differences(a,b,path=''):
 if type(a)!=type(b):return [path]
 if isinstance(a,dict):
  return [p for k in sorted(set(a)|set(b)) for p in (differences(a[k],b[k],path+'/'+k) if k in a and k in b else [path+'/'+k])]
 if isinstance(a,list):
  if len(a)!=len(b):return [path+'/length']
  return [p for i,(x,y) in enumerate(zip(a,b)) for p in differences(x,y,path+'/'+str(i))]
 return [] if a==b else [path]

def run_case(base,output,initial=False):
 identity=read(base/'case_identity.json');state=read(base/'run_state.json');assert state['run_id']==identity['run_id']
 if initial:
  assert state['status']=='building' and not (base/'Program.snapshot.json').exists()
 else:assert state['status'] in ['built_pending_review','blocked_address'];assert (base/'Program.snapshot.json').exists() or state['status']=='blocked_address'
 if output.exists() or output.resolve().is_relative_to(base.resolve()):raise ValueError('fresh external output required')
 output.mkdir(parents=True)
 e=extract(base);dump(output/'independent_evidence.json',e)
 s=read(base/'builder_input.original.json');assert s['case']==identity['case']
 assert e['kind']=={'001_add':'add','034_relu':'relu','011_sqrt':'sqrt','013_exp':'exp','015_log':'log'}[identity['operator']]
 if e['broadcast']:
  assert not (base/'Program.snapshot.json').exists();ops=[];result={'status':'blocked_address','Program_semantics':'not_applicable_no_complete_Program','dynamic_work':'native evidence only','formal_prediction_allowed':False}
 else:
  p,ops=construct(s);snap=program_to_snapshot(p);audit=independent_audit(snap,e);numeric=compare_three(base,e,snap);dump(output/'Program.snapshot.json',snap);dump(output/'independent_audit.json',audit);dump(output/'Program_CPU.json',numeric)
  if e['kind']=='relu':dump(output/'ReLU_all_65536.json',compare_three(base,e,snap,exhaustive=True));dump(output/'ReLU_type_mapping.json',relu_mapping(e))
  if not initial:assert read(base/'Program.snapshot.json')==snap,'rebuild snapshot drift'
  result={'status':'built_pending_review','Program_semantics':'PASS_independent_dataflow_and_CPU','dynamic_work':'PASS_independent_TIR_domain_target_SSA','formal_prediction_allowed':False}
 cfg=load_configuration(ops,base/'code/TileSight');dump(output/'configuration.json',cfg)
 if not initial:assert read(base/'configuration.json')['semantic']==cfg['semantic'],'configuration semantics drift'
 oldcfg=read(base/'source_configuration.original.json')
 diff={'Program_field_differences':differences(read(base/'source_snapshot.original.json'),snap) if not e['broadcast'] else 'no Program in either run','Options_equal':oldcfg['Options']==cfg['semantic']['Options'],'Context_equal':oldcfg['Context']==cfg['semantic']['Context'],'capacity_request_dtype_equal':[x['work_dtype'] for x in oldcfg['throughput_lookup_only']]==[x['work_dtype'] for x in cfg['semantic']['bindings']],'C500_loader_change':'direct C500 instantiation -> unmodified local tools/c500_profile.py in fresh subprocess','audit_change':'self-reconstruction/TIR-only reference -> independent target SSA evidence + actual Program dataflow CPU','ReLU_conclusion_correction':'int32 is unvalidated pricing proxy; cannot infer hardware demand from LLVM type' if e['kind']=='relu' else None}
 dump(output/'source_run_diff.json',diff)
 support={'formal_prediction_allowed':False,'status':result['status'],'validation_dimensions':{'file_hash':'upstream anchor + new manifest checked separately','source_parse':'PASS_target_function_only_TIR_SSA','Program_semantics':result['Program_semantics'],'normalized_work':result['dynamic_work'],'capacity_mapping':'UNVALIDATED_select_proxy' if e['kind']=='relu' else 'normalized macro policy; no physical cost validation','snapshot':'CPU roundtrip, independent audit + fresh rebuild'},'cost_blockers':['select execution-to-pricing mapping unvalidated; independently matched capacity absent; int32 lookup is hypothetical only'] if e['kind']=='relu' else [],'remaining_cost_limits':(['BF16 normalized conversions do not certify integer packing issue costs'] if e['dtype']=='bf16' else [])+(['generic SFU macro rate is not matched implementation capacity; LLVM helper expansion is evidence, not silently zero or double-priced'] if e['kind'] in ['sqrt','exp','log'] else [])+['index/thread layout/cache transactions and actual occupancy not validated'],'ISA_scope':'LLVM is intermediate, not hardware instruction proof','formal_admission_recommendation':'main-conversation review required; no automatic admission'}
 dump(output/'model_support.json',support)
 result.update(case=identity['case'],configuration_semantics=cfg['semantic'],python=sys.executable,dependency_scope='existing Python environment, local TS/profile/evidence; NumPy/SciPy and stdlib remain external')
 dump(output/'result.json',result);return result

def main(base):
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--initial',action='store_true');p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args();r=run_case(base,a.output,a.initial);print({'case':r['case'],'status':r['status']})
