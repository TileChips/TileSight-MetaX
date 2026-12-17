"""Independent native ownership audit, reparsing raw evidence, no producer import."""
from dataclasses import replace,fields
import hashlib,json
from .parsers.static import llvm_module,maca_model
from .literal_native_demands import demands_literal
from .parsers.value_work import type_info
from .native_loop_domains import prove_loop_domains
from ..execution_ir.schema import encode,decode,Expr,Node,Work,Coverage
from ..execution_ir.native_groups import groups,RULE,ROLE
from ..execution_ir.validation import validate_ir

def audit(bundle,original,view,plan):
 checks=[]
 def ck(key,condition):
  checks.append((key,bool(condition)))
  if not condition:raise ValueError('normalization cost audit: '+key)
 try:
  pin=hashlib.sha256(json.dumps(encode(original),sort_keys=True,separators=(',',':')).encode()).hexdigest();ck('identity',plan['source_IR_sha256']==pin and plan['case']==original.case_id and plan['schema']=='normalization.native_value_ownership/1')
  by={v.id:v for v in bundle.artifacts};ck('raw_source_pin',by['llvm'].receipt.sha256==plan['llvm_sha256'] and hashlib.sha256(by['llvm'].payload.encode()).hexdigest()==plan['llvm_sha256']);ll=llvm_module(by['llvm'].payload,original.stages[0].symbol);fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};line={str(i['line']):i for i in ins};params=dict(zip(fn['parameters'],maca_model(by['compile_input'].payload)['parameters']));pos={v['id']:i for i,v in enumerate(ins)}
  bound=original.native_functions[0]
  ck('full_native_graph_binding',len(original.native_functions)==1 and bound.symbol==fn['symbol'] and bound.parameters==tuple(fn['parameters']) and bound.blocks==tuple(fn['blocks']) and len(bound.instructions)==len(ins) and all((a.id,a.result,a.opcode,a.representation_type,a.operands,a.successors,a.callees,a.block,a.expression_syntax,a.source.locator,a.source.sha256)==(b['id'],b['result'],b['opcode'],b['representation_type'],tuple(b['operands']),tuple(b['successors']),tuple(b['callees']),b['block'],b['text'],str(b['line']),plan['llvm_sha256']) for a,b in zip(bound.instructions,ins)))
  def ptr(key):
   done=set()
   while key not in params:
    ck('pointer_no_cycle',key not in done);done.add(key)
    if key not in defs or defs[key]['opcode']not in {'getelementptr','addrspacecast','bitcast'}or not defs[key]['operands']:return None
    key=defs[key]['operands'][0]
   return params[key]
  def graph(roots,stop=()):
   pending=list(roots);seen=set();stop=set(stop)
   while pending:
    k=pending.pop()
    if k not in defs or k in seen or k in stop:continue
    seen.add(k);v=defs[k]
    if v['opcode']!='load':pending.extend(v['operands'])
   return seen
  proof=prove_loop_domains(original.native_functions[0]);ck('literal_cfg',not proof.diagnostics);weights=dict(proof.block_multiplicity_envelope);latches={l.latch for l in proof.loops};branches=tuple(i['id']for i in ins if len(i['successors'])>1 and i['block']not in latches)
  old={n.id:n for n in original.nodes};new={n.id:n for n in view.nodes};ds={d.id:d for d in original.domains};expected={};structural={};added={};added_coverage=[];claimed=plan['plans']
  if 'affine_output'in old and 'rounded_residual_value'in old:
   ck('one_codec_plan',len(claimed)==1 and claimed[0]['kind']=='move_codec');spec=claimed[0];a=old['affine_output'];b=old['rounded_residual_value'];ck('codec_shape',spec['source_owner']==a.id and spec['target_owner']==b.id and a.primitive_work and not b.primitive_work)
   writes=[v for v in ins if v['opcode']=='store'and len(v['operands'])>=2 and ptr(v['operands'][-1])=='residual_out'];ck('residual_stores',bool(writes)and spec['source_store_ids']==[v['id']for v in writes])
   elsewhere={s.locator for n in original.nodes if n.id!=a.id for w in n.primitive_work for s in w.source_instructions};stop={v['result']for v in ins if str(v['line'])in elsewhere and v['result']};seen=graph([v['operands'][0]for v in writes],stop)
   selected={str(defs[k]['line'])for k in seen}&{r.locator for w in a.primitive_work for r in w.source_instructions};ck('nonempty_residual_codec',bool(selected)and selected==set(spec['source_instruction_locators']))
   moved=[];retained=[]
   for w in a.primitive_work:
    for refs,dst in [(tuple(r for r in w.source_instructions if r.locator in selected),moved),(tuple(r for r in w.source_instructions if r.locator not in selected),retained)]:
     if not refs:continue
     count=sum(type_info(line[r.locator]['text'])[1]*weights[line[r.locator]['block']]for r in refs);dst.append(replace(w,source_instructions=refs,numerator=count,actual_count=Expr('const','i64',value=count)if isinstance(w.actual_count,Expr)else w.actual_count))
   ck('codec_native_allocation',tuple(moved)==decode(spec['moved'])and tuple(retained)==decode(spec['retained']))
   expected[a.id]=replace(a,primitive_work=tuple(retained));expected[b.id]=replace(b,primitive_work=tuple(moved))
  elif 'input_reduction_tile_loop'in old or 'reduction_tile_loop'in old:
   ck('two_phase_plans',len(claimed)==2 and all(x['kind']=='native_group'for x in claimed));forward='input_reduction_tile_loop'in old;lid='input_reduction_tile_loop'if forward else'reduction_tile_loop';loop=old[lid]
   scratch=[v for v in ins if v['opcode']=='store'and v['text'].lstrip().startswith('store float ')and'addrspace(3)'in v['text']];ck('two_scratch_stores',len(scratch)==2)
   keys=graph([v['operands'][0]for v in scratch]);input_part=[v for v in ins if v['result']in keys];ck('input_has_no_helper_work',not any(set(v['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}for v in input_part))
   bars=[pos[v['id']]for v in ins if'llvm.mxc.barrier'in v['callees']];lastbar=max(bars);loads=[v for v in ins if v['opcode']=='load'and v['operands']and ptr(v['operands'][0])in({'x'}if forward else{'x','grad_out'})and pos[v['id']]>lastbar];stores=[v for v in ins if v['opcode']=='store'and len(v['operands'])>=2 and ptr(v['operands'][-1])==('y'if forward else'grad_x')];ck('output_input_store',bool(loads)and bool(stores))
   begin=min(pos[v['id']]for v in loads);end=max(pos[v['id']]for v in stores);stop={v['result']for v in ins[:begin]if v['result']};csr=[v for v in ins[begin:end+1]if'llvm.mxc.sethwreg'in v['callees']];keys=graph([v['operands'][0]for v in stores]+[a for v in csr for a in v['operands']],stop);output_part=[v for v in ins if v['result']in keys or v in csr]
   parent=next(n for n in original.nodes if lid in n.children);split=parent.children.index(lid);input_segment=parent.children[:split+3];output_loop=old['output_tile_loop'];output_segment=output_loop.children[:-1];ck('output_store_outside_group',old[output_loop.children[-1]].kind=='write')
   def leaves(ids):
    found=[];todo=list(reversed(ids))
    while todo:
     n=old[todo.pop()]
     if n.kind=='math':found.append(n.id)
     else:todo.extend(reversed(n.children))
    return found
   descriptions=[('normalization_input_value_cost',parent,input_segment,leaves(input_segment),input_part,1,('threads',),scratch),('normalization_output_value_cost',output_loop,output_segment,[k for k in output_segment if old[k].kind=='math'],output_part,ds[output_loop.domain].extent.value,('threads',output_loop.domain),stores)]
   for spec,(ident,p,segment,members,part,den,domains,store_part)in zip(claimed,descriptions):
    ck('phase_location_'+ident,spec['id']==ident and spec['parent']==p.id and tuple(spec['replace_children'])==segment and spec['members']==members and tuple(spec['domains'])==domains and spec['normalization_denominator']==den)
    pw,_=demands_literal(by,ll,part,den,branches);ck('phase_native_'+ident,decode(spec['primitive_work'])==pw and set(spec['source_instruction_locators'])=={r.locator for w in pw for r in w.source_instructions}and spec['source_store_ids']==[x['id']for x in store_part])
    count=1
    for d in domains:count*=ds[d].extent.value
    for k in members:
     n=old[k];ck('expanded_pure_'+k,n.kind=='math'and not n.primitive_work);expected[k]=replace(n,work=replace(n.work,billed_amount=Expr('const','i64',value=0),billing_unit='included_native_group',conversion_rule=RULE))
    refs=tuple(r for w in pw for r in w.source_instructions);read=tuple(sorted({b for k in members for b in old[k].buffer_reads}));write=tuple(sorted({b for k in members for b in old[k].buffer_writes}));region=ident+'_region';added[ident]=Node(ident,'macro',p.scope,refs,work=Work(0,Expr('const','i64',value=1),'scalar_evaluations',domains,(),Expr('const','i64',value=count),Expr('const','fp64',value=sum(w.numerator/w.denominator for w in pw)*count),'native_lane_equivalents',RULE),buffer_reads=read,buffer_writes=write,semantic_role=ROLE,primitive_work=pw);added[region]=Node(region,'sequence',p.scope,refs,children=segment+(ident,));i=p.children.index(segment[0]);structural[p.id]=replace(p,children=p.children[:i]+(region,)+p.children[i+len(segment):]);added_coverage.append(Coverage(ident+'_coverage',ident,tuple(members),'macro',RULE))
  else:ck('unsupported_unchanged',not claimed)
  ck('node_inventory',set(new)==set(old)|set(added))
  for k,n in old.items():ck('node_'+k,new[k]==expected.get(k,structural.get(k,n)))
  for k,n in added.items():ck('added_'+k,new[k]==n)
  ck('coverage',view.coverage==original.coverage+tuple(added_coverage))
  for f in fields(original):
   if f.name not in {'nodes','coverage','alignments'}:ck('unchanged_'+f.name,getattr(original,f.name)==getattr(view,f.name))
  ck('original_alignments',view.alignments[:len(original.alignments)]==original.alignments);validate_ir(view);groups(view)
  return {'status':'pass','checks':checks,'original_math_control_addresses_native_graph_retained':True,'cost_parameters_changed':False,'scope':'unique LLVM native value work projection; no hardware/ISA timing certification'}
 except Exception as ex:return {'status':'failed','checks':checks,'error':type(ex).__name__+': '+str(ex)}
