"""Independent exact delta and virtual-view audit; no producer/builder imports."""
from dataclasses import replace
import hashlib,json,itertools,math
from ..execution_ir.schema import encode,Expr,Alignment
from ..execution_ir.validation import validate_ir

RULE='normalization.independent_read_phase/1'
ASSUMPTION='one logical immutable read window -> one official bulk Load completion domain; no physical prefetch-depth/occupancy certification; original numeric order/carry and all requested bytes retained'
def audit(bundle,original,view,plan):
 checks=[]
 def ck(key,ok):
  checks.append((key,bool(ok)))
  if not ok:raise ValueError(key)
 def digest(x):return hashlib.sha256(json.dumps(encode(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 def integer(e):
  ck('literal integer',isinstance(e,Expr)and e.op=='const'and type(e.value)is int);return e.value
 def evaluate(e,values):
  if e.op=='const':return e.value
  if e.op=='symbol':return values[e.symbol]
  v=[evaluate(x,values)for x in e.args]
  if e.op=='add':return v[0]+v[1]
  if e.op=='sub':return v[0]-v[1]
  if e.op=='mul':return v[0]*v[1]
  if e.op=='mod':return v[0]%v[1]
  if e.op=='floordiv':return v[0]//v[1]
  if e.op=='cast':return int(v[0])
  raise ValueError('nonstatic address')
 try:
  ck('plan exact schema',set(plan)=={'schema','source_IR_sha256','compiler_sha256','plans','exclusions','assumption'} and plan['schema']==RULE and plan['assumption']==ASSUMPTION)
  ck('complete original IR pin',plan['source_IR_sha256']==digest(original))
  artifacts={a.id:a for a in bundle.artifacts}
  ck('three raw compiler pins',set(plan['compiler_sha256'])=={'llvm','tir','compile_input'}and all(hashlib.sha256(artifacts[k].payload.encode()).hexdigest()==v==artifacts[k].receipt.sha256 for k,v in plan['compiler_sha256'].items()))
  ns={n.id:n for n in original.nodes};ds={d.id:d for d in original.domains};bs={b.id:b for b in original.buffers}
  flow=[]
  def flatten(key):
   flow.append(key)
   for child in ns[key].children:flatten(child)
  for root in original.stages[0].roots:flatten(root)
  positions={key:i for i,key in enumerate(flow)}
  actual={n.id:n for n in view.nodes};expected=dict(ns);expected_buffers=dict(bs);new_domains=[];new_alignments=[]
  ck('node set unchanged',set(actual)==set(ns));ck('unique loops',len({p['loop']for p in plan['plans']})==len(plan['plans']))
  for spec in plan['plans']:
   ck('no hidden plan fields',set(spec)=={'loop','read','domain','iterator','trip_count','destination_buffer','element_bytes','active_lanes','total_bytes','source_offset_set_sha256','math_nodes','carry_ids'})
   loop=ns[spec['loop']];read=ns[spec['read']];dom=ds[loop.domain];count=integer(dom.extent)
   ck('source loop structure',loop.kind=='for'and len(loop.children)>1 and loop.children[0]==read.id and tuple(spec['math_nodes'])==loop.children[1:] and all(ns[k].kind=='math'for k in loop.children[1:]))
   ck('source serial bounds',dom.kind=='serial'and 1<count<=4096 and spec['trip_count']==count and spec['domain']==dom.id and spec['iterator']==dom.iterator)
   ck('unique read bindings',len(read.buffer_reads)==len(read.buffer_writes)==1 and read.kind=='read')
   source=bs[read.buffer_reads[0]];dest=bs[read.buffer_writes[0]]
   ck('source immutable and private scalar',source.space=='shared'and dest.space=='private'and dest.alias_of is None and len(dest.shape)==1 and integer(dest.shape[0])==1 and spec['destination_buffer']==dest.id)
   ck('matching actual word types',dest.storage_dtype==source.storage_dtype and dest.storage_dtype in {'fp16','bf16','fp32'})
   size={'fp16':2,'bf16':2,'fp32':4}[dest.storage_dtype]
   ck('source masks preserved',all(x.op=='const'and x.value is True for x in (read.address.mask,read.destination_address.mask)))
   ck('original numerical loop cannot mutate source/temp',all(dest.id not in ns[k].buffer_writes and all(bs[b].space!='shared'for b in ns[k].buffer_reads+ns[k].buffer_writes)for k in loop.children[1:]))
   for key in flow[max(positions[k]for k in loop.children)+1:]:
    later=ns[key]
    ck('no scalar final-value observer',not(later.expression and dest.id in later.buffer_reads))
    if dest.id in later.buffer_writes:break
   others=[ds[k]for k in read.work.domains if k!=dom.id]
   ck('same actual active lanes',read.work.domains.count(dom.id)==1 and not read.work.incorporated_domains and all(d.kind in {'threads','parallel_group'}and d.active is None for d in others))
   active=math.prod(integer(d.extent)for d in others)
   ck('no multiplied participants',active==spec['active_lanes']and active>0 and active<=math.prod(v.value for v in original.stages[0].block))
   ck('same byte counts',integer(read.work.per_invocation)==size==spec['element_bytes']and spec['total_bytes']==active*count*size)
   offsets=[];capacity=math.prod(integer(e)for e in source.shape)*size
   for ordinal,values in enumerate(itertools.product(*(range(integer(d.extent))for d in others))):
    env=dict(zip((d.iterator for d in others),values))
    for k in range(count):
     env[dom.iterator]=k;offset=evaluate(read.address.byte_offset,env)
     if not(type(offset)is int and 0<=offset and offset+size<=capacity and offset%size==0):raise ValueError('original requested byte out of bounds')
     if not(evaluate(read.destination_address.byte_offset,env)==0 and all(evaluate(x,env)==0 for x in read.destination_address.indices)):raise ValueError('original scalar slot changed')
     offsets.append((ordinal,k,offset))
   ck('all original byte bounds and scalar slots enumerated',len(offsets)==active*count)
   ck('address set/count',len({x[2]for x in offsets})==len(offsets)and hashlib.sha256(json.dumps(offsets,separators=(',',':')).encode()).hexdigest()==spec['source_offset_set_sha256'])
   ck('carry retained',spec['carry_ids']==[d.id for d in original.dependencies if d.kind=='carry'and d.loop==loop.id] and bool(spec['carry_ids']))
   index=Expr('symbol','i64',symbol=dom.iterator)
   def subst(e):
    if e is None:return None
    args=tuple(subst(a)for a in e.args)
    if e.op=='load'and e.buffer==dest.id:
     ck('only read-temporary indexing changes',len(args)==1 and args[0].op=='const'and args[0].value==0);args=(index,)
    return replace(e,args=args)
   parent=next(n for n in expected.values()if loop.id in n.children);at=parent.children.index(loop.id)
   expected[parent.id]=replace(parent,children=parent.children[:at]+(read.id,loop.id)+parent.children[at+1:])
   expected[loop.id]=replace(loop,children=loop.children[1:])
   vec=replace(dom,id=dom.id+'_immutable_read_window',kind='vector',dimension='virtual read instances of '+loop.id,participation='original active lanes; immutable source requests grouped once, not additional hardware threads')
   new_domains.append(vec)
   oldbuf=expected_buffers[dest.id]
   expected_buffers[dest.id]=replace(oldbuf,shape=(Expr('const','i64',value=max(integer(oldbuf.shape[0]),count)),),layout='virtual temporal read view; source physical scalar allocation remains in original IR; no occupancy or physical register allocation inferred')
   address=replace(read.destination_address,indices=(index,),byte_offset=Expr('mul','i64',args=(index,Expr('const','i64',value=size))))
   work=replace(read.work,domains=tuple(vec.id if k==dom.id else k for k in read.work.domains),billed_amount=Expr('const','i64',value=spec['total_bytes']),billing_unit='bytes',conversion_rule=RULE)
   expected[read.id]=replace(read,destination_address=address,work=work)
   for key in loop.children[1:]:expected[key]=replace(expected[key],expression=subst(expected[key].expression))
   new_alignments.append(Alignment('read_phase_'+loop.id,'legal_read_motion_and_explicit_completion_projection',read.sources,(read.id,loop.id),json.dumps({'rule':RULE,'read':read.id,'source_loop':loop.id,'source_trip_count':count,'total_issued_bytes':spec['total_bytes'],'temporary_binding':dest.id+'[iteration] replaces the original overwritten scalar slot0 inside this loop only','numeric_loop_carry_unchanged':True,'completion_policy':ASSUMPTION,'native_group_note':'Pure noncharging numeric loops may use the preexisting native-group retained-scope contract; native work and source carries are not removed.'},sort_keys=True)))
  expected_ir=replace(original,nodes=tuple(expected[n.id]for n in original.nodes),buffers=tuple(expected_buffers[b.id]for b in original.buffers),domains=original.domains+tuple(new_domains),alignments=original.alignments+tuple(new_alignments),rule_versions=original.rule_versions+((RULE,)if plan['plans']else()))
  ck('entire projected IR exact allowed delta',encode(view)==encode(expected_ir))
  ck('native graph/launch/resources/carry/control preserved',view.native_functions==original.native_functions and view.stages==original.stages and view.resources==original.resources and view.dependencies==original.dependencies)
  validate_ir(view)
  return {'status':'pass','checks':checks,'phases':len(plan['plans']),'physical_pipeline_certified':False,'new_or_fitted_cost_parameters':False}
 except(ValueError,KeyError,TypeError,StopIteration)as error:
  return {'status':'failed','checks':checks,'error':str(error)}
