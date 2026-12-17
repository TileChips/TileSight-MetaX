"""IR-only read motion to a virtual per-iteration view; no files/target data."""
from dataclasses import replace
import hashlib,json
from ..execution_ir.schema import encode,Expr,Alignment
from ..execution_ir.validation import validate_ir

RULE='normalization.independent_read_phase/1'
def project(ir,plan):
 digest=hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if plan['schema']!=RULE or plan['source_IR_sha256']!=digest:raise ValueError('read-phase IR identity')
 if not plan['plans']:return ir
 nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};buffers={b.id:b for b in ir.buffers}
 added=[];alignments=list(ir.alignments)
 def rewrite(e,ident,index):
  if e is None:return None
  args=tuple(rewrite(x,ident,index)for x in e.args)
  if e.op=='load'and e.buffer==ident:
   if len(args)!=1 or args[0].op!='const'or args[0].value!=0:raise ValueError('not scalar temporary use')
   args=(index,)
  return replace(e,args=args)
 for spec in plan['plans']:
  loop=nodes[spec['loop']];read=nodes[spec['read']];d=domains[loop.domain]
  if loop.kind!='for'or read.id!=loop.children[0]or loop.children[1:]!=tuple(spec['math_nodes']):raise ValueError('read-phase source structure')
  if d.extent.op!='const'or d.extent.value!=spec['trip_count']or d.id!=spec['domain']or d.iterator!=spec['iterator']:raise ValueError('read-phase count or iterator')
  ident=spec['destination_buffer'];n=spec['trip_count'];width=spec['element_bytes']
  if n<=1 or width not in(2,4)or spec['total_bytes']!=width*spec['active_lanes']*n:raise ValueError('read-phase byte work')
  vector_id=d.id+'_immutable_read_window'
  if vector_id in domains:raise ValueError('duplicate phase domain')
  phase=replace(d,id=vector_id,kind='vector',dimension='virtual read instances of '+loop.id,
    participation='original active lanes; immutable source requests grouped once, not additional hardware threads')
  domains[phase.id]=phase;added.append(phase)
  parent=next((v for v in nodes.values()if loop.id in v.children),None)
  if parent is None:raise ValueError('missing source loop parent')
  at=parent.children.index(loop.id);nodes[parent.id]=replace(parent,children=parent.children[:at]+(read.id,loop.id)+parent.children[at+1:])
  nodes[loop.id]=replace(loop,children=loop.children[1:])
  index=Expr('symbol','i64',symbol=d.iterator)
  buf=buffers[ident];size=max(buf.shape[0].value,n)
  buffers[ident]=replace(buf,shape=(Expr('const','i64',value=size),),
    layout='virtual temporal read view; source physical scalar allocation remains in original IR; no occupancy or physical register allocation inferred')
  destination=replace(read.destination_address,indices=(index,),byte_offset=Expr('mul','i64',args=(index,Expr('const','i64',value=width))))
  work=replace(read.work,domains=tuple(vector_id if k==d.id else k for k in read.work.domains),
    billed_amount=Expr('const','i64',value=spec['total_bytes']),billing_unit='bytes',conversion_rule=RULE)
  nodes[read.id]=replace(read,destination_address=destination,work=work)
  for key in spec['math_nodes']:
   v=nodes[key];nodes[key]=replace(v,expression=rewrite(v.expression,ident,index))
  alignments.append(Alignment('read_phase_'+loop.id,'legal_read_motion_and_explicit_completion_projection',read.sources,(read.id,loop.id),
    json.dumps({'rule':RULE,'read':read.id,'source_loop':loop.id,'source_trip_count':n,'total_issued_bytes':spec['total_bytes'],
       'temporary_binding':ident+'[iteration] replaces the original overwritten scalar slot0 inside this loop only',
       'numeric_loop_carry_unchanged':True,'completion_policy':plan['assumption'],
       'native_group_note':'Pure noncharging numeric loops may use the preexisting native-group retained-scope contract; native work and source carries are not removed.'},sort_keys=True)))
 out=replace(ir,nodes=tuple(nodes[n.id]for n in ir.nodes),buffers=tuple(buffers[b.id]for b in ir.buffers),
   domains=ir.domains+tuple(added),alignments=tuple(alignments),rule_versions=ir.rule_versions+(RULE,))
 validate_ir(out);return out
