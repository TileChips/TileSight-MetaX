"""Independent evidence/whole-IR/official Program audit for accounting views.

Does not import/call plan generation or the projection producer. Shared
lexers, typed CFG counters and the pure finite-lane verifier are reused.
"""
import json,math
from dataclasses import replace
from ..execution_ir.schema import encode,decode,Unknown
from ..execution_ir.validation import validate_ir
from ..execution_ir.native_groups import groups
from ..execution_ir.compiled_accounting import digest,lane_masks,value_store_groups,split_output_chunks,closed_output_regions,matrix_read_pairs
from .native_loop_domains import prove_loop_domains
from .parsers.static import llvm_module
from .parsers.value_work import type_info
from .literal_native_demands import demands_literal


def source_audit(bundle,ir,result):
 plan=result.plan;view=result.billing_ir;checks=[]
 def ck(k,v):
  checks.append((k,bool(v)))
  if not v:raise ValueError(k)
 try:
  by={a.id:a for a in bundle.artifacts};ck('original_identity',plan['source_IR_sha256']==digest(ir)and plan['case']==ir.case_id and plan['schema']=='ts-c500.compiled-accounting-plan/1')
  ck('source_pins',plan['llvm_sha256']==by['llvm'].receipt.sha256 and plan['compiled_source_sha256']==by['compile_input'].receipt.sha256)
  ck('whole_native_and_launch',ir.native_functions==view.native_functions and ir.stages==view.stages and ir.resources==view.resources and ir.symbols==view.symbols and ir.buffers==view.buffers and ir.scopes==view.scopes)
  guard_ids={v['node']for v in plan['guards']}
  if guard_ids:
   from .adaptive_average_contract import validate_sources
   _,f=validate_sources(bundle);ck('guard_qualified_source',guard_ids=={'bin_guard','output_guard'}and any(a.id=='all_bin_guards_proved'and a.relation=='proved_optimization'for a in ir.alignments))
   ck('full_average_geometry',f['total']==math.prod(x.value for x in ir.stages[0].grid)*math.prod(x.value for x in ir.stages[0].block)and f['K']in{7,10})
   for v in plan['guards']:ck('guard_profile_'+v['node'],all(v[k]==f[k]for k in ('H','P','K','total')))
  initial=replace(ir,nodes=tuple(replace(n,kind='sequence',condition=None)if n.id in guard_ids else n for n in ir.nodes));expected,chunks=split_output_chunks(initial)
  ck('literal_chunk_proof',json.loads(json.dumps(chunks))==json.loads(json.dumps(plan['chunks'])))
  validate_ir(view)
  original_nodes={n.id:n for n in expected.nodes};actual_nodes={n.id:n for n in view.nodes};modified={};extra=set()
  eligible={r['parent']:r for r in closed_output_regions(expected)}
  if plan['native_regions']:
   fn=ir.native_functions[0];threads=math.prod(x.value for x in ir.stages[0].block);masks=lane_masks(fn,threads);store_groups=value_store_groups(fn,masks);ck('complete_output_closures',len(plan['native_regions'])==len(store_groups))
   ll=llvm_module(by['llvm'].payload,ir.stages[0].symbol);raw={x['id']:x for x in ll['reachable'][0]['instructions']};counter=prove_loop_domains(fn);ck('literal_counters',not counter.diagnostics);weights=dict(counter.block_multiplicity_envelope);branches=tuple(i.id for i in fn.instructions if len(i.successors)>1 and i.block not in{x.latch for x in counter.loops});lines={str(i.source.locator):i for i in fn.instructions};owned=set();members=set()
   for p in plan['native_regions']:
    ck('eligible_parent_'+p['id'],p['parent']in eligible);e=eligible[p['parent']];ck('full_region_'+p['id'],tuple(p['members'])==e['members']and tuple(p['domains'])==e['domains']and p['participants']==e['participants'])
    ss=[v for v in store_groups if v['mask']==p['lane_mask']];ck('unique_store_region_'+p['id'],len(ss)==1);sg=ss[0];ck('output_binding_'+p['id'],tuple(p['source_store_ids'])==sg['stores']and set(p['source_result_ids'])==set(sg['source_results'])and sg['participants']==p['participants'])
    work,_=demands_literal(by,ll,[raw[i.id]for i in sg['instructions']],1,branches);claimed=decode(p['primitive_work']);budget={}
    for w in work:
     refs=tuple(r for r in w.source_instructions if masks[lines[r.locator].block]);total=sum(type_info(lines[r.locator].expression_syntax)[1]*weights[lines[r.locator].block]*masks[lines[r.locator].block].bit_count()for r in refs)
     if refs:budget[(w.op_class,w.execution_dtype,w.pricing_dtype,w.engine,w.unit,w.semantic_flops_per_op)]=(refs,total)
    ck('category_inventory_'+p['id'],len(claimed)==len(budget))
    for w in claimed:
     key=(w.op_class,w.execution_dtype,w.pricing_dtype,w.engine,w.unit,w.semantic_flops_per_op);ck('category_'+w.id,key in budget);refs,total=budget[key];ck('count_'+p['id']+'_'+w.id,w.source_instructions==refs and w.numerator==total and w.denominator==p['participants']and isinstance(w.actual_count,Unknown)and 'envelope'in w.path_policy)
     locations={(r.artifact_id,r.sha256,r.locator)for r in refs};ck('unique_global_owner_'+p['id']+'_'+w.id,not locations&owned);owned|=locations
    macro=actual_nodes[p['id']];ck('macro_work_matches_'+p['id'],macro.primitive_work==claimed)
    parent=original_nodes[p['parent']];region=p['id']+'__region';ck('region_order_'+p['id'],actual_nodes[p['parent']].children==(region,)and actual_nodes[region].children==parent.children+(p['id'],))
    extra|={p['id'],region};modified[p['parent']]=replace(actual_nodes[p['parent']],children=parent.children)
    for k in p['members']:
     ck('one_expanded_owner_'+k,k not in members);members.add(k);old=original_nodes[k];n=actual_nodes[k];modified[k]=replace(n,primitive_work=old.primitive_work,work=replace(n.work,billed_amount=old.work.billed_amount,billing_unit=old.work.billing_unit,conversion_rule=old.work.conversion_rule))
   groups(view);ck('scalar_coverage_inventory',len(view.coverage)==len(expected.coverage)+len(plan['native_regions']))
  else:ck('no_hidden_scalar_coverage',view.coverage==expected.coverage)
  ck('all_original_nodes_preserved',set(actual_nodes)==set(original_nodes)|extra)
  for k,old in original_nodes.items():ck('unchanged_value_'+k,modified.get(k,actual_nodes[k])==old)
  ck('source_dependence_and_domains',view.dependencies==expected.dependencies and view.domains==expected.domains)
  ck('original_alignments_retained',view.alignments[:len(expected.alignments)]==expected.alignments)
  ck('no_unregistered_extra_alignments',len(view.alignments)==len(expected.alignments)+len(plan['native_regions']))
  ck('matrix_plan_exact',json.loads(json.dumps(plan['matrix_phases']))==json.loads(json.dumps(matrix_read_pairs(ir))))
  ck('numeric_costs_unchanged',plan['numeric_cost_changes']is False)
  return {'status':'pass','checks':checks,'source_IR_sha256':digest(ir),'source_instructions_verified':sum(len(w.source_instructions)for p in plan['native_regions']for w in decode(p['primitive_work'])),'scope':'exact compiler value/participation and IR structure audit; no physical issue/overlap timing certification'}
 except Exception as ex:return {'status':'failed','checks':checks,'error':type(ex).__name__+': '+str(ex)}


def program_audit(ir,result):
 from tilesight import program_to_snapshot
 from tilesight.modeling.program.contract import Sequence,Loop,Load
 from ..program_builder.api import audit_program
 base=result.baseline or result.built;audit=audit_program(result.billing_ir,base);checks=[('baseline_official',audit.status=='pass')]
 try:
  if audit.status!='pass':raise ValueError(str(audit.diagnostics))
  if not result.plan['matrix_phases']:return {'status':'pass','checks':checks,'official_audit':encode(audit),'matrix_phase_projection':False}
  ns={n.id:n for n in ir.nodes};sites={s.op.op_id:s for s in base.program.op_sites()};plans={p['id']:p for p in result.plan['matrix_phases']};actual_paths={s.op.op_id:s.path for s in result.built.program.op_sites()};metadata={}
  for ident,p in plans.items():
   a,b=(sites[k].op for k in p['nodes'])
   if type(a)is not Load or type(b)is not Load or(a.source,a.destination,b.source,b.destination)!=('smem','register','smem','register'):raise ValueError('pure shared operand phase required')
   if set(a.writes)&(set(b.reads)|set(b.writes))or set(b.writes)&set(a.reads):raise ValueError('request data dependency')
   md={'rule_id':p['rule'],'ir_nodes':list(p['nodes']),'matrix_consumer':p['matrix'],'segments':[{'ir_node':k,'source_address':encode(ns[k].address),'destination_address':encode(ns[k].destination_address),'logical_bytes':op.bytes,'original_metadata':dict(op.metadata)}for k,op in zip(p['nodes'],(a,b))],'total_logical_bytes':a.bytes+b.bytes,'completion_assumption':'one conservative completion boundary for an independently addressed matrix operand acquisition phase; total service bytes retained; actual machine pipelining and exact partial-wait timing not certified'};metadata[ident]=md
  replaced={k for p in plans.values()for k in p['nodes']}
  def transform(node):
   if isinstance(node,Sequence):
    cs=list(node.children)
    for ident,p in plans.items():
     pos=[i for i,n in enumerate(cs)if getattr(n,'op_id',None)in p['nodes']]
     if not pos:continue
     if len(pos)!=2 or pos[1]!=pos[0]+1:raise ValueError('phase crossed original value/sync/control')
     a,b=(cs[i]for i in pos);cs[pos[0]]=replace(a,op_id=ident,bytes=a.bytes+b.bytes,reads=tuple(dict.fromkeys(a.reads+b.reads)),writes=tuple(dict.fromkeys(a.writes+b.writes)),metadata=metadata[ident]);cs.pop(pos[1])
    return replace(node,children=tuple(transform(n)for n in cs))
   if isinstance(node,Loop):return replace(node,body=transform(node.body),prologue=transform(node.prologue),epilogue=transform(node.epilogue))
   return node
  expected=replace(base.program,launches=tuple(replace(l,body=transform(l.body))for l in base.program.launches))
  if program_to_snapshot(expected)!=program_to_snapshot(result.built.program):raise ValueError('whole official Program differs beyond admitted operand grouping')
  if [m for m in result.built.node_mapping if not set(m.ir_nodes)&replaced]!=[m for m in base.node_mapping if not set(m.ir_nodes)&replaced]:raise ValueError('unrelated mapping changed')
  if [p for p in result.built.projections if not set(p.ir_nodes)&replaced]!=[p for p in base.projections if not set(p.ir_nodes)&replaced]:raise ValueError('unrelated projection changed')
  for ident,p in plans.items():
   mm=[m for m in result.built.node_mapping if m.ir_nodes==tuple(p['nodes'])];pp=[x for x in result.built.projections if x.ir_nodes==tuple(p['nodes'])]
   if len(mm)!=1 or len(pp)!=1 or mm[0].program_paths!=(actual_paths[ident],)or mm[0].rule_id!=p['rule']or pp[0].count_formula.value!=metadata[ident]['total_logical_bytes']or not pp[0].lost_information or not pp[0].evidence:raise ValueError('phase mapping, byte conservation or disclosure mismatch')
  return {'status':'pass','checks':checks+[('whole_official_program',True)],'matrix_phases':len(plans),'scope':'all other math/loops/sync/memory/launch/resources untouched; one logical completion boundary is an explicit approximation'}
 except Exception as ex:return {'status':'failed','checks':checks,'error':type(ex).__name__+': '+str(ex)}
