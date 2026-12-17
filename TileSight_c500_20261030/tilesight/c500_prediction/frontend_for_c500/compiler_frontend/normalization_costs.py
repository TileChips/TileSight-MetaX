"""Source-only experimental facts. No predictions, measurements or configuration costs."""
from dataclasses import replace
from collections import Counter
from tilesight.c500_prediction.compiler_frontend.parsers.static import llvm_module,maca_model
from tilesight.c500_prediction.compiler_frontend.literal_native_demands import demands_literal
from tilesight.c500_prediction.compiler_frontend.native_loop_domains import prove_loop_domains
from tilesight.c500_prediction.compiler_frontend.parsers.value_work import type_info
from tilesight.c500_prediction.execution_ir.schema import encode,Expr,Unknown
RULE='normalization.native_value_ownership/1'
def facts(bundle,ir):
 by={a.id:a for a in bundle.artifacts};ll=llvm_module(by['llvm'].payload,ir.stages[0].symbol);fn=ll['reachable'][0];assert len(ll['reachable'])==1
 assert len(fn['parameters'])==len(maca_model(by['compile_input'].payload)['parameters'])
 params=dict(zip(fn['parameters'],maca_model(by['compile_input'].payload)['parameters']));defs={i['result']:i for i in fn['instructions']if i['result']};positions={i['id']:k for k,i in enumerate(fn['instructions'])}
 def root(k,seen=()):
  if k in params:return params[k]
  if k in seen or k not in defs:return None
  i=defs[k]
  if i['opcode']in {'getelementptr','addrspacecast','bitcast'}and i['operands']:return root(i['operands'][0],seen+(k,))
  return None
 def closure(keys,stop=()):
  seen=set();stop=set(stop)
  def visit(k):
   if k in seen or k in stop or k not in defs:return
   i=defs[k];seen.add(k)
   if i['opcode']!='load':
    for s in i['operands']:visit(s)
  for k in keys:visit(k)
  return seen
 ins=fn['instructions'];proof=prove_loop_domains(ir.native_functions[0]);assert not proof.diagnostics
 weights=dict(proof.block_multiplicity_envelope);latches={v.latch for v in proof.loops};branches=tuple(i['id']for i in ins if len(i['successors'])>1 and i['block']not in latches)
 ns={n.id:n for n in ir.nodes};ds={d.id:d for d in ir.domains};out=[]
 if 'affine_output'in ns and 'rounded_residual_value'in ns:
  owner=ns['affine_output'];allrefs={r.locator for w in owner.primitive_work for r in w.source_instructions};stores=[i for i in ins if i['opcode']=='store'and len(i['operands'])>=2 and root(i['operands'][-1])=='residual_out'];assert stores
  previous={s.locator for n in ir.nodes if n.id!=owner.id for w in n.primitive_work for s in w.source_instructions};stop={i['result']for i in ins if str(i['line'])in previous and i['result']};residual=closure([i['operands'][0]for i in stores],stop)
  selected={str(defs[k]['line'])for k in residual}&allrefs;assert selected
  moved=[];retained=[]
  for w in owner.primitive_work:
   yes=tuple(s for s in w.source_instructions if s.locator in selected);no=tuple(s for s in w.source_instructions if s.locator not in selected)
   for refs,dest in [(yes,moved),(no,retained)]:
    if not refs:continue
    amount=sum(type_info(next(i['text']for i in ins if str(i['line'])==r.locator))[1]*weights[next(i['block']for i in ins if str(i['line'])==r.locator)]for r in refs)
    dest.append(replace(w,source_instructions=refs,numerator=amount,actual_count=Expr('const','i64',value=amount)if isinstance(w.actual_count,Expr)else w.actual_count))
  assert moved and retained
  assert sum(x.numerator for x in moved)+sum(x.numerator for x in retained)==sum(x.numerator for x in owner.primitive_work)
  out.append({'kind':'move_codec','source_owner':'affine_output','target_owner':'rounded_residual_value','moved':encode(tuple(moved)),'retained':encode(tuple(retained)),'source_store_ids':[i['id']for i in stores],'source_instruction_locators':sorted(selected,key=int),'logical_cast_retained':True})
 elif 'input_reduction_tile_loop'in ns or 'reduction_tile_loop'in ns:
  is_fwd='input_reduction_tile_loop'in ns;loopid='input_reduction_tile_loop'if is_fwd else'reduction_tile_loop';loop=ns[loopid];trip=ds[loop.domain].extent.value
  stores=[i for i in ins if i['opcode']=='store'and i['text'].lstrip().startswith('store float ')and'addrspace(3)'in i['text']];assert len(stores)==2
  keys=closure([s['operands'][0]for s in stores]);part=[i for i in ins if i['result']in keys];assert not any(set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}for i in part)
  pw,_=demands_literal(by,ll,part,1,branches)
  parent=next(n for n in ir.nodes if loopid in n.children);j=parent.children.index(loopid);segment=parent.children[:j+3];assert all(ns[k].kind in {'math','read'}for k in segment if k!=loopid)
  members=[]
  def expanded(k):
   n=ns[k]
   if n.kind=='math':members.append(k)
   else:
    for c in n.children:expanded(c)
  for k in segment:expanded(k)
  assert not any(ns[k].primitive_work for k in members)
  out.append({'kind':'native_group','id':'normalization_input_value_cost','parent':parent.id,'replace_children':list(segment),'members':members,'primitive_work':encode(pw),'domains':['threads'],'source_store_ids':[s['id']for s in stores],'source_instruction_locators':sorted({s.locator for w in pw for s in w.source_instructions},key=int),'source_original_trip':trip,'normalization_denominator':1})
  bars=[i for i in ins if'llvm.mxc.barrier'in i['callees']];lastbar=max(positions[i['id']]for i in bars)
  output_buffer='y'if is_fwd else'grad_x';sources={'x'}if is_fwd else{'x','grad_out'}
  loads=[i for i in ins if i['opcode']=='load'and i['operands']and root(i['operands'][0])in sources and positions[i['id']]>lastbar];stores=[i for i in ins if i['opcode']=='store'and len(i['operands'])>=2 and root(i['operands'][-1])==output_buffer];assert loads and stores
  start=min(positions[i['id']]for i in loads);end=max(positions[i['id']]for i in stores);stop={i['result']for i in ins[:start]if i['result']};extra=[i for i in ins[start:end+1]if'Llvm.mxc.sethwreg'.lower()in{c.lower()for c in i['callees']}];keys=closure([i['operands'][0]for i in stores]+[k for i in extra for k in i['operands']],stop);part=[i for i in ins if i['result']in keys or i in extra];loop=ns['output_tile_loop'];trip=ds[loop.domain].extent.value;pw,_=demands_literal(by,ll,part,trip,branches)
  segment=loop.children[:-1];assert ns[loop.children[-1]].kind=='write';members=[k for k in segment if ns[k].kind=='math'];assert members and not any(ns[k].primitive_work for k in members)
  out.append({'kind':'native_group','id':'normalization_output_value_cost','parent':loop.id,'replace_children':list(segment),'members':members,'primitive_work':encode(pw),'domains':['threads',loop.domain],'source_store_ids':[s['id']for s in stores],'source_instruction_locators':sorted({s.locator for w in pw for s in w.source_instructions},key=int),'source_original_trip':trip,'normalization_denominator':trip,'first_output_load':loads[0]['id']})
 return {'schema':RULE,'case':ir.case_id,'llvm_sha256':by['llvm'].receipt.sha256,'source_IR_sha256':__import__('hashlib').sha256(__import__('json').dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest(),'plans':out,'numeric_costs_changed':False,'limits':'native LLVM lane equivalents, not ISA issue timing; source numeric loops/control retained; cost-only groups occur at end of explicit value phase'}
