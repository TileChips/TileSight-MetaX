"""Shared independent checker of source-authored execution specifications.

No source-family IR assembler/Builder imports. Specifications must be authored
by an auditor from admitted raw evidence, not obtained from candidate IR.
No automatic semantic completeness claim follows from using this checker.
"""
import math
from .additive_audit import C,E,SIZE
from .rich_audit import require_work
from ..execution_ir.schema import Address,Unknown

def check_spec(ir,expected,controls,maths,moves,syncs,domains,dependencies,exchanges,lane_sites,lane_normalization,check,*,primitive_specs=None,type_specs=None,support_specs=None):
 primitive_specs=primitive_specs or {};type_specs=type_specs or {};support_specs=support_specs or {}
 nodes={n.id:n for n in ir.nodes};bufs={b.id:b for b in ir.buffers};ds={d.id:d for d in ir.domains};stage=ir.stages[0];bad=[]
 for key,b in expected.items():
  a=bufs.get(key)
  if a is None:
   if not b.get('optional_source_temporary'):bad.append(key+':missing')
   continue
  identity=b.get('identity','public_input' if key=='x' else 'public_output' if key=='out' else 'workspace');offset=a.byte_offset.value if a.byte_offset else None
  if (tuple(v.value for v in a.shape),tuple(v.value for v in a.strides),a.storage_dtype,a.space,a.identity,a.alias_of,a.scope,offset)!=(tuple(b['shape']),tuple(b['strides']),b['dtype'],b['space'],identity,b['alias'],'root',b['offset']):bad.append(key+':shape/stride/type/space/identity/alias/offset/scope')
 if set(bufs)-set(expected):bad.append('extra allocations '+str(set(bufs)-set(expected)))
 check('all_buffers',not bad,'every source/compiled public/private/shared buffer root/view/identity/alias/offset matched '+repr(bad))
 check('closed_tree',set(nodes)==set(controls)|set(maths)|set(moves)|set(syncs)|({'lane_identity_support'} if lane_sites is not None else set())|set(support_specs) and stage.roots==('thread_region',) and all((nodes[k].kind,nodes[k].children,nodes[k].domain,nodes[k].condition,nodes[k].scope)==v for k,v in controls.items()) and all(not n.children and n.domain is None and n.condition is None for n in ir.nodes if n.id not in controls),'complete ordered source/native execution tree; no unaccounted Compute, branch or loop')
 check('domains',set(ds)==set(domains) and all((ds[k].kind,ds[k].iterator,ds[k].extent,ds[k].scope,ds[k].active)==(v[0],v[1],C(v[2]),v[3],None) and (len(v)<6 or (ds[k].dimension,ds[k].participation)==(v[4],v[5])) for k,v in domains.items()),'thread/vector/source serial/private serial domains remain separate, each factor once; optional active-count dimensions/participation are exact')
 check('carry_dependencies',len(ir.dependencies)==len(dependencies) and all(d.value is None for d in ir.dependencies) and {(d.source,d.target,d.loop,d.distance) for d in ir.dependencies if d.kind=='carry'}==dependencies,'all and only proved source/native carries, loop scope and distance')
 def addr(key,index,flat=None,mask=None):
  b=expected[key]
  if flat is not None:index=(flat,) if len(b['shape'])==1 else (E('floordiv',flat,C(b['shape'][1])),E('mod',flat,C(b['shape'][1])));offset=E('mul',flat,C(dict(SIZE,i8=1,u8=1)[b['dtype']]))
  else:
   offset=C(0)
   for i,stride in zip(index,b['strides']):offset=E('add',offset,E('mul',i,C(stride)))
   offset=E('mul',offset,C(dict(SIZE,i8=1,u8=1)[b['dtype']]))
  return Address(key,tuple(index),offset,mask if mask is not None else C(True,'bool'),b['space'])
 work={};bad=[]
 for key,entry in maths.items():
  expr,reads,writes,index,amount,wds,scope=entry[:7];inc=entry[7] if len(entry)>7 else ()
  n=nodes[key];typ=n.types
  if n.kind!='math' or n.expression!=expr or n.buffer_reads!=reads or n.buffer_writes!=writes or n.destination_address!=addr(writes[0],index) or n.address is not None or n.scope!=scope or typ is None or (typ.mathematical,typ.storage,typ.execution_work,typ.program_pricing)!=type_specs.get(key,(expr.dtype,expected[writes[0]]['dtype'],expr.dtype,'fp32')):bad.append(key)
  work[key]=(amount,'scalar_evaluations',wds,inc) if inc else (amount,'scalar_evaluations',wds)
 check('all_math',not bad,'every mathematical operator, operands, destination, precision/pricing and address scope '+repr(bad));bad=[]
 for key,entry in moves.items():
  if len(entry)==8:src,dst,si,di,amount,wds,scope,physical=entry;smask=dmask=None;inc=()
  elif len(entry)==10:src,dst,si,di,amount,wds,scope,physical,smask,dmask=entry;inc=()
  elif len(entry)==11:src,dst,si,di,amount,wds,scope,physical,smask,dmask,inc=entry
  else:bad.append(key+':invalid expected move tuple');continue
  n=nodes[key]
  if n.kind!=('write' if expected[dst]['space']=='global' else 'read') or n.buffer_reads!=(src,) or n.buffer_writes!=(dst,) or n.address!=addr(src,si,physical[0] if physical else None,smask) or n.destination_address!=addr(dst,di,physical[1] if physical else None,dmask) or n.expression is not None or n.scope!=scope:bad.append(key)
  work[key]=(amount,'bytes',wds,inc) if inc else (amount,'bytes',wds)
 check('all_memory',not bad,'every issued byte copy: actual operands, indices, byte offsets, masks and physical spaces '+repr(bad));bad=[]
 for key,(operation,reads,writes) in exchanges.items():
  n=nodes[key]
  if n.exchange!=operation or n.buffer_reads!=reads or n.buffer_writes!=writes:bad.append(key)
 for key,kind in syncs.items():
  n=nodes[key]
  if n.kind!='sync' or n.sync is None or n.sync.kind!=kind or n.sync.scope!=('cta' if kind=='barrier' else 'native64') or n.sync.participants!=('threads',) or n.scope!='root' or n.expression is not None or n.address is not None or n.destination_address is not None or (kind=='barrier' and (n.buffer_reads or n.buffer_writes or n.exchange)):bad.append(key)
  work[key]=(1,'exchange_rounds' if kind=='shuffle' else 'barrier_rounds',('source_tiles',) if 'source_tiles' in ds else ())
 check('collectives',not bad,'complete typed group/control/mask/old/source exchange and exact CTA collective round participation '+repr(bad))
 if lane_sites is not None:
  n=nodes['lane_identity_support'];ns=n.native_support;nominal=len(lane_sites)//lane_normalization
  check('native_support',len(lane_sites)%lane_normalization==0 and ns is not None and n.kind=='macro' and n.buffer_writes==('lane_identity_token',) and n.buffer_reads==() and ns.kind=='lane_identity' and ns.instruction_ids==tuple(v['id'] for v in lane_sites) and ns.nominal_work==nominal and ns.pricing_rule=='c500.native_laneid.fp32_proxy/1' and ns.side_effects==('read physical active lane identity',),'all native lane-id source sites mapped with explicit source unroll normalization; never another exchange/barrier')
  work[n.id]=(nominal,'scalar_evaluations',('threads','source_tiles') if 'source_tiles' in ds else ('threads',))
 for key,(support,reads,writes,amount,wds) in support_specs.items():
  n=nodes.get(key);check('support_'+key,n is not None and n.kind=='macro' and n.scope=='root' and n.types is None and n.native_support==support and n.buffer_reads==reads and n.buffer_writes==writes and not n.children and n.expression is None and n.address is None and n.destination_address is None and n.sync is None and n.exchange is None and n.matrix is None,'exact explicitly qualified additional native support identity/effects, no hidden executable payload');work[key]=(amount,'scalar_evaluations',wds)
 check('all_work',require_work(nodes,work) and {n.id for n in ir.nodes if n.work}==set(work) and not any(n.matrix for n in ir.nodes) and all(n.primitive_work==primitive_specs.get(n.id,()) for n in ir.nodes) and all(n.work.source_sites==1 and set(n.work.incorporated_domains)==set(work[n.id][3] if len(work[n.id])>3 else ()) and isinstance(n.work.billed_amount,Unknown) and n.work.billing_unit=='unbound' and isinstance(n.work.conversion_rule,Unknown) for n in ir.nodes if n.work),'source sites, actual executions and billing amounts/units separate; masked active domains explicitly incorporate physical lanes without multiplying them twice')
 check('known_counts',all(n.work.actual_executions==C(math.prod(ds[k].extent.value for k in n.work.domains)) for n in ir.nodes if n.work),'all activity is known in this closed support domain, actual counts equal declared domains; no zero/unknown substitution')
 check('node_field_exclusivity',all(not n.outputs and not n.inputs for n in ir.nodes) and all(n.native_support is None for n in ir.nodes if n.id!='lane_identity_support' and n.id not in support_specs) and all(n.exchange is None and n.sync is None for n in ir.nodes if n.id not in syncs) and all(n.expression is None and n.types is None for n in ir.nodes if n.id not in maths) and all(n.address is None and n.destination_address is None and not n.buffer_reads and not n.buffer_writes for n in ir.nodes if n.id in controls),'non-executing/control nodes cannot hide extra executable payloads or memory/math work')
