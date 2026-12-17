"""Retain genuine fmod header phi/counter control and serial Program projection.

Native scalar SSA values remain symbolic, bound to exact native instruction
IDs for each source lane. They are not fabricated numeric initial values.
"""
from dataclasses import replace
import json
from .families.compiled import c,s,e
from .parsers.value_work import demands,type_info
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir

def attach(ir,data,p):
 by,t,m,h,ll,r=data;fn=ll['reachable'][0];table={i['result']:i for i in fn['instructions']if i['result']};loops=p['loops'];bodylines={line for loop in loops for line in loop['lines']};head_ids=set()
 def ancestors(key):
  if key in head_ids or key not in table or table[key]['line']in bodylines:return
  head_ids.add(key)
  for v in table[key]['operands']:ancestors(v)
 bindings=[]
 for loop in loops:
  ax,nb=(table[v]for v in loop['phi']);starts=[]
  for phi in(ax,nb):
   choices=[v for v in phi['operands']if v in table and table[v]['line']not in bodylines]
   if len(choices)!=1:raise ValueError('fmod initial native phi edge ambiguous')
   starts.append(choices[0]);ancestors(choices[0])
  bindings.append({'native_header':loop['block'],'ax_phi':ax['id'],'nb_phi':nb['id'],'initial_ax':starts[0],'initial_nb':starts[1],'original_latch_condition':loop['condition'],'canonical_predicate':'current nb >12; old nb>24 after nb_next=nb-12 is equivalent within proved finite integer range'})
 heads={table[v]['line']for v in head_ids};view=[]
 for f in ll['reachable']:
  view.append({**f,'instructions':[{**i,'successors':tuple(b for b in i['successors']if not(b==i['block']and i['line']in bodylines))}for i in f['instructions']]})
 works,coverage=demands(by,{**ll,'reachable':tuple(view)},4);byline={i['line']:i for i in fn['instructions']}
 def part(label,predicate):
  out=[]
  for w in works:
   refs=tuple(r for r in w.source_instructions if predicate(int(r.locator)))
   if not refs:continue
   amount=sum(type_info(byline[int(r.locator)]['text'])[1]for r in refs)
   out.append(replace(w,id=label+'_'+w.id,numerator=amount,source_instructions=refs,actual_count=Unknown('value-dependent helper invocation/trips; original tensors not read','source conditions and native SSA retained; finite-b full-bound/branch-union work policy'),path_policy='one native occurrence per site; serial trip multiplication belongs to explicit While/official Loop, never numerator'))
  return tuple(out)
 head=part('fmod_head',lambda n:n in heads and n not in bodylines);body=part('fmod_body',lambda n:n in bodylines);tail=part('pow_tail',lambda n:n not in heads and n not in bodylines)
 if not all((head,body,tail)):raise ValueError('qualified native phases missing work')
 refs=lambda lines:tuple(SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(v),'compile_00/jit_00')for v in sorted(lines));allrefs=refs(set(byline));symbols=list(ir.symbols);buffers=list(ir.buffers);nodes=list(ir.nodes);domains=list(ir.domains);deps=list(ir.dependencies);resources=list(ir.resources);links=[v for v in ir.alignments if v.id not in {'native_value_unique_ownership','direct_native_unique_work'}];scalar=next(n for n in nodes if n.id=='scalar_value');state='native_fmod_ax_state';storage=next(b for b in buffers if b.id==scalar.buffer_writes[0]);buffers.append(replace(storage,id=state,shape=(c(4),),strides=(c(1),),storage_dtype='fp32',alias_of=None,byte_offset=c(0),identity='native_symbolic_loop_carry',sources=allrefs,lifetime='four logical source-lane fmod ax carry values; unknown numerics are bound to complete native SSA, not physical register allocation'))
 for ident,dt in(('fmod_initial_nb','i32'),('fmod_initial_ax','fp32'),('fmod_nb','i32'),('fmod_ax','fp32'),('fmod_next_nb','i32'),('fmod_next_ax','fp32'),('fmod_step','i64')):symbols.append(Symbol(ident,dt,'root','loop'if ident=='fmod_step'else'phi'))
 domain='fmod_iterations';bound=loops[0]['nominal_finite_path_trips'];domains.append(Domain(domain,'root','serial','fmod_step',c(bound),None,'public_fmod_while','maximum finite-b path; actual header predicate retained. Nominal full bound, not actual dynamic trips; input finite distribution recorded separately',allrefs))
 unknown=Unknown('native initial ax/nb depend on source exponent input; no original tensor values are loaded','exact instruction bindings retained per source lane in native SSA; CPU checks use qualified full helper values, official Program interprets performance dependencies only')
 resources.append(Resource('native_fmod_initial_values','per_thread','unknown',Fact('unknown',unknown,'typed symbolic ax:fp32, nb:i32',allrefs),False));resources.append(Resource('fmod_finite_path_bound','per_thread','configuration',Fact('assumption',bound,'serial_iterations',allrefs,'finite input b; get.exp(abs(round(b)))-2 <=14/126 by FP16/BF16 storage exponent, decrement12; full finite-b path projection. Original input metadata exponent distribution finite. Nonfinite generic kernel paths not numerically certified.'),False))
 def support(key,work,reads,writes,ins,inputs=(),outputs=()):
  return Node(key,'macro','root',refs(ins),inputs=inputs,outputs=outputs,types=MathTypes('fp32/i32','fp32','complete typed native SSA','native scalar/SFU value slice','mixed explicit primitive pricing','closed helper state phase; no numeric stand-in or extra source math'),work=Work(len(ins),c(1),'scalar_evaluations',('threads','lanes')+((domain,)if key=='fmod_body_work'else()),(),unknown,Unknown('builder binds declared domain factors','native source slice owns work once'),'unbound',Unknown('no timing chosen','fixed M2 native lane policy')),buffer_reads=reads,buffer_writes=writes,native_support=NativeSupport('qualified_public_math_slice',tuple(byline[n]['id']for n in sorted(ins)),len(ins),'unique native site per serial invocation, normalized over four source lanes','c500.public_math.native_lane/1',('exact native value/CFG retained','symbolic ax/nb transition, not numeric interpreter','full-bound While projection preserves serial iteration')),primitive_work=work,semantic_role='qualified_public_math_slice')
 headrefs={int(r.locator)for w in head for r in w.source_instructions};bodyrefs={int(r.locator)for w in body for r in w.source_instructions};headnode=support('fmod_initial_work',head,scalar.buffer_reads,(state,),headrefs,outputs=('fmod_initial_nb','fmod_initial_ax'));bodynode=support('fmod_body_work',body,(state,),(state,),bodyrefs,inputs=('fmod_nb','fmod_ax'),outputs=('fmod_next_nb','fmod_next_ax'))
 phinb=Node('fmod_nb_phi','phi','root',allrefs,outputs=('fmod_nb',),expression=e('phi',s('fmod_initial_nb','i32'),s('fmod_next_nb','i32'),dtype='i32'),semantic_role='native header phi, resolved before header predicate; native exact per-lane incoming blocks retained')
 phiax=Node('fmod_ax_phi','phi','root',allrefs,outputs=('fmod_ax',),expression=e('phi',s('fmod_initial_ax','fp32'),s('fmod_next_ax','fp32'),dtype='fp32'),semantic_role='real native residual carry; no zero initial value guessed')
 loop=Node('fmod_while','while','root',allrefs,children=(phinb.id,phiax.id,bodynode.id),domain=domain,condition=e('gt',s('fmod_nb','i32'),c(12,'i32'),dtype='bool'),semantic_role='qualified actual fmod header/latch control and two SSA phi recurrences; source-lane alpha correspondence in alignment')
 nodes=[replace(n,primitive_work=tail,buffer_reads=n.buffer_reads+(state,))if n.id=='scalar_value'else replace(n,children=tuple(v for child in n.children for v in ((headnode.id,loop.id,'scalar_value')if child=='scalar_value'else(child,))))if n.id=='scalar_lanes'else n for n in nodes];nodes.extend((headnode,bodynode,phinb,phiax,loop));deps.extend((Dependency('fmod_nb_carry','carry',bodynode.id,phinb.id,'fmod_next_nb',loop.id,1,allrefs),Dependency('fmod_ax_carry','carry',bodynode.id,phiax.id,'fmod_next_ax',loop.id,1,allrefs),Dependency('fmod_tail_value','memory',bodynode.id,'scalar_value',None,None,0,allrefs)))
 links.append(Alignment('public_fmod_control_normalization','lowered',allrefs,(headnode.id,bodynode.id,phinb.id,phiax.id,loop.id,'scalar_value'),json.dumps({'native_lane_bindings':bindings,'trip_bound':bound,'initial_values':{'status':'symbolic, exact native SSA retained','unknown_reason':unknown.reason},'work_ownership':'head/body/tail disjoint native instruction refs; body numerator is one trip, official Loop owns serial multiplier','support_domain':'original finite input distributions; original conditional branches and nonfinite native paths remain in full native CFG','numerical_audit':'complete qualified public helper macro values; not an arbitrary native SSA numeric interpreter'},sort_keys=True)))
 result=replace(ir,symbols=tuple(symbols),buffers=tuple(buffers),nodes=tuple(nodes),domains=tuple(domains),dependencies=tuple(deps),resources=tuple(resources),alignments=tuple(links));validate_ir(result);return result
