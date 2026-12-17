"""Evidence-only plans; no target timing, costs or prior Program input."""
from dataclasses import replace
import math
from .parsers.static import llvm_module
from .literal_native_demands import demands_literal
from .parsers.value_work import type_info
from ..execution_ir.schema import encode,Expr,Unknown
from ..execution_ir.compiled_accounting import digest,lane_masks,value_store_groups,split_output_chunks,closed_output_regions,matrix_read_pairs
SCHEMA='ts-c500.compiled-accounting-plan/1'

def guard_facts(bundle,ir):
 if not any(a.id=='all_bin_guards_proved'and a.relation=='proved_optimization'for a in ir.alignments):return ()
 from .adaptive_average_contract import validate_sources
 _data,f=validate_sources(bundle)
 # This registered source domain has uniform full 7x7 or10x10 bins. The
 # archived source validator and independent spatial audit establish it.
 if f['K']not in {7,10}or f['total']!=math.prod(x.value for x in ir.stages[0].grid)*math.prod(x.value for x in ir.stages[0].block):raise ValueError('exact full output grid required')
 ids=tuple(n.id for n in ir.nodes if n.kind=='if')
 if set(ids)!={'bin_guard','output_guard'}:raise ValueError('unregistered extra average guard')
 return tuple({'node':k,'evidence':'qualified adaptive-average source and full spatial proof','H':f['H'],'P':f['P'],'K':f['K'],'total':f['total']}for k in ids)

def source_view(ir,guards):
 ids={x['node']for x in guards}
 return replace(ir,nodes=tuple(replace(n,kind='sequence',condition=None)if n.id in ids else n for n in ir.nodes))

def make_plan(bundle,ir):
 by={a.id:a for a in bundle.artifacts}
 if bundle.status!='ready'or len(ir.stages)!=1 or not ir.native_functions:raise ValueError('ready single core evidence required')
 if any(i.source.sha256!=by['llvm'].receipt.sha256 for f in ir.native_functions for i in f.instructions):raise ValueError('native/source hash mismatch')
 plan={'schema':SCHEMA,'case':ir.case_id,'source_IR_sha256':digest(ir),'llvm_sha256':by['llvm'].receipt.sha256,'compiled_source_sha256':by['compile_input'].receipt.sha256,'numeric_cost_changes':False,'guards':[],'chunks':[],'native_regions':[],'matrix_phases':[],'gaps':[]}
 if any(n.matrix for n in ir.nodes):
  plan['matrix_phases']=list(matrix_read_pairs(ir));plan['mode']='matrix_phase'if plan['matrix_phases']else'unchanged'
  if plan['matrix_phases']:
   if not any(any('mma'in c for c in i.callees)for f in ir.native_functions for i in f.instructions):raise ValueError('matrix source calls missing')
  return plan
 guards=guard_facts(bundle,ir);view=source_view(ir,guards);view,chunks=split_output_chunks(view);plan['guards']=list(guards);plan['chunks']=list(chunks)
 if len(ir.native_functions)!=1:raise ValueError('scalar accounting needs one closed native function')
 fn=ir.native_functions[0];threads=math.prod(x.value for x in ir.stages[0].block);masks=lane_masks(fn,threads);regions=closed_output_regions(view);stores=value_store_groups(fn,masks)
 ll=llvm_module(by['llvm'].payload,ir.stages[0].symbol)
 from .native_loop_domains import prove_loop_domains
 domain_proof=prove_loop_domains(fn)
 if domain_proof.diagnostics:raise ValueError('native multiplicities incomplete')
 weights=dict(domain_proof.block_multiplicity_envelope)
 branches=tuple(i.id for i in fn.instructions if len(i.successors)>1 and i.block not in {x.latch for x in domain_proof.loops})
 raw={i['id']:i for i in ll['reachable'][0]['instructions']};native_by_line={str(i.source.locator):i for i in fn.instructions}
 used=set()
 for store_group in stores:
  fits=[r for r in regions if r['participants']==store_group['participants']and r['parent']not in used]
  if len(fits)!=1:
   plan['gaps'].append({'reason':'no unique closed output value region','participants':store_group['participants'],'eligible_parents':[r['parent']for r in fits]});continue
  region=fits[0];parts=[raw[i.id]for i in store_group['instructions']];work,_=demands_literal(by,ll,parts,1,branches);charged=[]
  for w in work:
   refs=[];amount=0
   for r in w.source_instructions:
    i=native_by_line[r.locator];count=type_info(i.expression_syntax)[1]*weights[i.block]*masks[i.block].bit_count()
    if count:refs.append(r);amount+=count
   if not refs:continue
   charged.append(replace(w,source_instructions=tuple(refs),numerator=amount,denominator=region['participants'],actual_count=Unknown('data dependent value paths use a reachable envelope','only thread-id masks and literal counters are proved; no input-value path probabilities'),coverage='unique native lane equivalents x literal CFG multiplicity x proved lane participation / source region participants',path_policy='source value-closure envelope with sound lane masks'))
  if not charged:raise ValueError('no positive native value demand for admitted output region')
  plan['native_regions'].append({**region,'id':region['parent']+'__compiled_value_cost','primitive_work':encode(tuple(charged)),'source_store_ids':list(store_group['stores']),'source_result_ids':list(store_group['source_results']),'lane_mask':store_group['mask'],'block_participants':{b:m.bit_count()for b,m in masks.items()},'literal_block_weights':weights,'counter_scope':'per entered literal native loop; conditional value paths remain envelope'})
  used.add(region['parent'])
 # Never partially replace a multi-output numeric phase when a member lacks proof.
 if len(plan['native_regions'])!=len(stores):plan['native_regions']=[]
 plan['mode']='scalar_value'if plan['native_regions']else'chunk_only'if chunks else'unchanged'
 plan['scope']='original numeric IR remains; admitted unique native value ownership and exact chunk unfolding; no final ISA cycle/cache/residency/overlap calibration'
 return plan
