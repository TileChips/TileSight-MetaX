import sys,argparse,json,ast,re
from pathlib import Path
from .common import *
from .source import extract
from .analysis import analyze_structure,interface_probes,next_work
from .configuration import load

def process(base,output):
 if output.exists() or output.resolve().is_relative_to(base.resolve()):raise ValueError('fresh external output required; no old success fallback')
 ident=read(base/'case_identity.json');check(base,read(base/'input_manifest.json'));output.mkdir(parents=True);g=extract(base);structure=analyze_structure(base,g,ident['category']);dump(output/'source_execution_graph.json',g);dump(output/'implementation_analysis.json',structure)
 from .addresses import probe as address_probe
 dump(output/'native_address_probe.json',address_probe(base,g))
 state='adapter_not_implemented';ops=[];audit={'status':'NOT_RUN_no_complete_Program'};cpu={'status':'NOT_RUN_no_complete_Program'};program=False;why=None
 if ident['category']=='Elementwise':
  from .expressions import straight_input,build_dag,construct
  from .review import audit as independent_audit,numeric
  try:s=straight_input(base,g)
  except (PendingAdapter,AddressCondition) as e:why=str(e)
  else:
   try:dag=build_dag(s)
   except PendingAdapter as e:why=str(e)
   else:
    from tilesight import program_to_snapshot
    p,ops=construct(s,dag);snap=program_to_snapshot(p);audit=independent_audit(base,s,snap,g);cpu=numeric(base,s,snap);program=True;state='adapter_not_implemented';dump(output/'builder_input.json',s);dump(output/'source_expression_DAG.json',dag);dump(output/'Program.snapshot.json',snap)
    why='Program core expression/dataflow and logical source counts pass; target LLVM def-use/CSE/FMA/shared-constant normalization and full wrapper binding are not certified; unsupported/unvalidated primitive pricing stays explicit'
    from .native_simple import audit as normalize
    norm=normalize(g,s,audit);dump(output/'normalized_work_audit.json',norm)
    if norm['status'].startswith('PASS'):
     from .binding import prove
     binding=prove(base,g,s);dump(output/'binding_audit.json',binding)
     if binding['status'].startswith('PASS'):
      from .review import binary_reference
      ref=binary_reference(base,s,snap,norm['operation']);dump(output/'independent_reference.json',ref);state='built_pending_review';why='direct sub/mul target SSA scalar-lane and normalized BF16 conversions, exact contiguous input binding, independent Program dataflow/source-domain counts and bounded scalar reference pass under accepted native baseline approximations'

 elif ident['operator']=='109_gemm':
  from . import gemm
  from tilesight import program_to_snapshot
  s=gemm.parameters(base,g);p,ops=gemm.construct(s);snap=program_to_snapshot(p);audit=gemm.independent_audit(base,snap,g);program=True;state='blocked_cost';dump(output/'builder_input.json',s);dump(output/'Program.snapshot.json',snap);cpu={'status':'STRUCTURAL_AND_BOUNDED_CONTRACTION_ONLY','full_Program_CPU':'NOT_RUN'};why='actual MMA dense structural Program retained; initialization and barrier costs unpriced, FP accumulation/fragment layout not fully execution-validated'
 probes=interface_probes(base,g,structure);dump(output/'interface_probes.json',probes)
 if state=='adapter_not_implemented':
  if not program:
   from .cpu_tir import probe
   cpu=probe(base,g)
  pending=next_work(structure,g,why);dump(output/'adapter_obligations.json',pending);why=why or '; '.join(pending['specific_remaining_steps'])
 from .references import probe as reference_probe
 dump(output/'source_reference_check.json',reference_probe(base,g,ident['operator']))
 cfg=load(ops,base/'code/TileSight');dump(output/'configuration.json',cfg);dump(output/'independent_audit.json',audit);dump(output/'CPU_validation.json',cpu)
 costs=[]
 for b in cfg['semantic']['bindings']:
  if not b['lookup_supported'] or b['mapping_validation']=='unvalidated':costs.append({'node':b['node'],'operation':b['operation'],'dtype':b['pricing_dtype'],'reason':'capacity absent' if not b['lookup_supported'] else 'execution-to-pricing mapping unresolved'})
 if g['communication_IR']:costs.append({'kind':'communication','reason':'native synchronization/exchange retained; generic zero Sync is not accepted cost; shared-memory latency does not establish barrier delay','source_sites':len(g['communication_IR']),'site_count_is_not_dynamic_count':True})
 if program and state!='built_pending_review':costs.append({'kind':'normalization_or_validation','reason':why})
 support={'case':ident['case'],'status':state,'candidate_Program_snapshot_present':program,'native_Program_review_complete':state=='built_pending_review','formal_prediction_allowed':False,'reason':why,'validation_dimensions':{'source_hash':'input_manifest_verified','source_parse':'PASS_multi_store_loops_CFG_target_only_IR','Program_semantics':audit['status'],'CPU_validation':cpu['status'],'source_dynamic_work':audit.get('dynamic_work','domain_formulas_only_not_normalized'),'LLVM_normalized_work':'PASS_native_scalar_normalized_v1' if state=='built_pending_review' else 'NOT_CERTIFIED' if ident['category']=='Elementwise' else 'partial_structural_or_not_implemented','capacity':'LOOKUP_ONLY; unvalidated mapping/missing costs remain blocked','public_to_core_bindings':'source wrapper/host/TIR chain retained; complete binding not yet certified' if ident['operator']!='109_gemm' else 'public a,b shapes match core a,b; dense transposeB verified; wrapper callable chain retained','snapshot':'official contract and roundtrip' if program else 'no complete Program claimed'},'cost_gaps':costs,'adapter_not_implemented_is_TS_gap':False,'accepted_native_baseline_approximations':['normalized conversion accounting only after actual path/work confirmed','generic SFU for explicitly covered function macro','official BF16 alias','auto1 occupancy fallback','existing thread/memory abstraction'],'scope':'first modeling pass; source graph, contracts, counts, CPU and physical costs are separate','prediction_admission_recommendation':'not admitted, main-conversation review required'}
 dump(output/'model_support.json',support);dump(output/'result.json',{'case':ident['case'],'operator':ident['operator'],'category':ident['category'],'status':state,'Program_present':program,'source_parse':'PASS','CPU':cpu['status'],'independent_review':audit['status'],'formal_prediction_allowed':False});return read(output/'result.json')

def main(base):
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args();print(json.dumps(process(base,a.output),ensure_ascii=False))
