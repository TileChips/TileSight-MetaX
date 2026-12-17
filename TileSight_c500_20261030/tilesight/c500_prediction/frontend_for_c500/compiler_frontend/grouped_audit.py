"""Independent Grouped compiler-layout and bounded cooperative value checks.

No extractor/Assembly/Builder call. The compiler domain is reparsed; actual C
physical copy indexes must prove tile bijections, prefetch parity and repeated
fragment issue. Bounded CPU witnesses run real IR memory/control at all threads.
"""
import json,re,math,hashlib
from pathlib import Path
from dataclasses import asdict,replace
from collections import Counter
from .grouped_contract import model,RULE,VERSION,fixture_path
from .parsers.indirect_copies import sites,integer
from .depthwise_audit import source_refs
from .cpu_memory_audit import Execution,quantize,value
from ..execution_ir import schema as I
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit

def canonical_fields(ir):
 # Typed original-domain structural certificate, independently reviewed with
 # the C coordinate and numerical proofs below. It is not a source extractor.
 raw=asdict(ir)
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in {'sources','source','case_id'}}
  if isinstance(x,(list,tuple)):return [clean(v) for v in x]
  return x
 return clean(raw)

def physical_maps(data):
 by,t,m,h,ll,r=data;scalars={'cur_batch_idx':'i32','m_start':'i32','actual_rows':'i32'};variables={'bx','by','tx',*[v['variable'] for v in m['loops']]};rows=sites(by['compile_input'].payload,scalars,variables)
 def nth(side,b,n=0):return [v[side] for v in rows if v[side] and v[side]['buffer']==b][n]
 class ScalarMemory:
  def read(self,b,idx,env):return {'cur_batch_idx':2,'m_start':513,'actual_rows':127}[b]
 mem=ScalarMemory();calc=lambda x,env:int(value(x,env,mem));A={};B={};owners={}
 for tx in range(128):
  for g in range(4):
   env={'bx':65,'by':0,'tx':tx,'i_3':g,'k':0,'i_1':g};src=calc(nth('right','A')['offset'],env);dst=calc(nth('left','A_shared')['offset'],env)
   srcb=calc(nth('right','B')['offset'],env)-2*16777216-128;dstb=calc(nth('left','B_shared')['offset'],env)
   for lane in range(8):
    ra,ka=divmod(src+lane-513*4096,4096);kb,cb=divmod(srcb+lane,4096)
    if (ra,ka)in A or dst+lane in A.values() or (kb,cb)in B or dstb+lane in B.values():raise ValueError('Grouped staging overlaps')
    A[ra,ka]=dst+lane;B[kb,cb]=dstb+lane
   for k in (0,1,126):
    ev={**env,'k':k,'i_2':g};sb=calc(nth('right','B',1)['offset'],ev)-2*16777216-128;db=calc(nth('left','B_shared',1)['offset'],ev)
    if sb!=srcb+(k+1)*32*4096 or db!=dstb+((k+1)&1)*4096:raise ValueError('B prefetch distance/parity differs')
    ev={**env,'k':k};sa=calc(nth('right','A')['offset'],ev)
    if sa!=src+k*32:raise ValueError('A current tile differs')
   finalenv={**env,'i_6':g};sa=calc(nth('right','A',1)['offset'],finalenv);da=calc(nth('left','A_shared',1)['offset'],finalenv)
   if sa!=src+4064 or da!=dst:raise ValueError('A tail tile127 differs')
  for group in range(32):
   env={'bx':65,'by':0,'tx':tx,'i_9':group};out=calc(nth('left','C')['offset'],env)-513*4096-128
   for lane in range(4):
    rc=divmod(out+lane,4096)
    if rc in owners:raise ValueError('duplicate grouped output ownership')
    owners[rc]=(tx,group*4+lane)
 if set(A)!={(rr,kk)for rr in range(128)for kk in range(32)} or set(B)!={(kk,cc)for kk in range(32)for cc in range(128)} or set(owners)!={(rr,cc)for rr in range(128)for cc in range(128)}:raise ValueError('grouped source tile geometry incomplete')
 ai={v:k for k,v in A.items()};bi={v:k for k,v in B.items()}
 for suffix,it,j,lid,ki in [('', 'i_4','j','local_id','ki'),('_1','i_7','j_2','local_id_1','ki_1')]:
  ap=nth('left','A_local'+suffix);pat=re.compile(r'B_local'+re.escape(suffix)+r'\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)B_shared\)\[(.*?)\];');match=pat.search(by['compile_input'].payload);bp=integer(match[2],scalars,variables)
  for kval in range(2):
   ac=Counter();bc=Counter()
   for tx in range(128):
    for g in range(4):
     env={'tx':tx,it:g,ki:kval}
     # The row selected above is A_local destination; the paired source is
     # located independently from the same C statement.
     row=next(v for v in rows if v['left'] and v['left']['buffer']=='A_local'+suffix);base=calc(row['right']['offset'],env)
     for lane in range(4):ac[ai[base+lane]]+=1
    for g in range(8):
     for lane in range(4):
      env={'tx':tx,j:g,lid:lane,ki:kval,'k':1};off=calc(bp,env)-4096;bc[bi[off]]+=1
   if set(ac)!={(rr,kval*16+kk)for rr in range(128)for kk in range(16)} or set(ac.values())!={1}:raise ValueError('A K16 fragment coverage/repetition differs')
   if set(bc)!={(kval*16+kk,cc)for kk in range(16)for cc in range(128)} or set(bc.values())!={2}:raise ValueError('B K16 fragment coverage/repetition differs')
 return A,B,owners

def fast_moves(ex):
 # Compile only our typed integer coordinate grammar to closures. Archived
 # code is never executed; arithmetic/data semantics still use CPU Execution.
 # Metadata witnesses remain within signed32 bounds, coordinates within64.
 cache={}
 def address(expr):
  if expr in cache:return cache[expr]
  if expr.op=='const':f=lambda env:expr.value
  elif expr.op=='symbol':f=lambda env:env[expr.symbol]
  elif expr.op=='load':
   args=[address(a)for a in expr.args];f=lambda env:ex.mem.read(expr.buffer,tuple(a(env)for a in args),env)
  else:
   args=[address(a)for a in expr.args]
   binary={'add':lambda a,b:a+b,'sub':lambda a,b:a-b,'mul':lambda a,b:a*b,'floordiv':lambda a,b:a//b,'mod':lambda a,b:a%b,'bit_and':lambda a,b:a&b,'shift_right':lambda a,b:a>>b,'bit_xor':lambda a,b:a^b,'bit_or':lambda a,b:a|b,'shift_left':lambda a,b:a<<b,'lt':lambda a,b:a<b,'le':lambda a,b:a<=b,'gt':lambda a,b:a>b,'ge':lambda a,b:a>=b,'eq':lambda a,b:a==b,'ne':lambda a,b:a!=b,'and':lambda a,b:a and b,'or':lambda a,b:a or b}
   if expr.op=='select':f=lambda env:args[1](env)if args[0](env)else args[2](env)
   elif expr.op=='not':f=lambda env:not args[0](env)
   elif expr.op=='cast':f=args[0]
   elif expr.op in binary:
    op=binary[expr.op];f=lambda env:op(args[0](env),args[1](env))
   else:raise ValueError('unsupported optimized integer coordinate '+expr.op)
  def has_load(x):return x.op=='load'or any(has_load(a)for a in x.args)
  if not has_load(expr):
   base=f;last=[None,None]
   def cached(env):
    if last[0]is not env:last[0]=env;last[1]=base(env)
    return last[1]
   f=cached
  cache[expr]=f;return f
 specs={}
 for n in ex.nodes.values():
  if n.kind in {'read','write'}:specs[n.id]=(tuple(address(a)for a in n.address.indices),tuple(address(a)for a in n.destination_address.indices))
 def move(node,env):
  if not value(node.address.mask,env,ex.mem)or not value(node.destination_address.mask,env,ex.mem):return
  src,dst=node.address.buffer,node.destination_address.buffer;sb,db=ex.mem.buffers[src],ex.mem.buffers[dst]
  if sb.storage_dtype!=db.storage_dtype:raise ValueError('optimized move changes dtype')
  size={'fp16':2,'bf16':2,'fp32':4,'i32':4}[sb.storage_dtype];si,di=specs[node.id];sidx=tuple(a(env)for a in si);didx=tuple(a(env)for a in di);count=node.work.per_invocation.value//size
  for lane in range(count):ex.mem.write(dst,didx,ex.mem.read(src,sidx,env,lane*size),env,lane*size)
 ex.mem.move=move
 conditions={id(n.condition):address(n.condition)for n in ex.nodes.values()if n.kind=='if'}
 ex.coordinate_value=lambda expr,env:conditions[id(expr)](env)

def _cpu_witness(ir,data,p):
 A,B,owners=physical_maps(data);dt=p['dtype'];sizes=[0,129,255]+[0]*12+[3712];offsets=[0,0,129]+[384]*13;prefix=[0]
 for v in sizes:prefix.append(prefix[-1]+(v+127)//128)
 xf=lambda i:((i*3+7)%19-9)/32;wf=lambda i:((i*5+2)%23-11)/32
 class MatrixExecution(Execution):
  def execute(self,key,env):
   n=self.nodes[key]
   if n.matrix:yield(key,dict(env));return
   if n.native_support:self.support_events.append(key);return
   if key=='last_B_ready':
    # Bounded witness skips 125 main iterations; explicitly stage tile127
    # using the real prefetch(k126) before checking its real tail use.
    yield from super().execute('prefetch_B_next_groups',{**env,'k':126})
   yield from super().execute(key,env)
 records=[];selected={(r,c)for r in (0,63,127)for c in (0,63,127)}
 for bx in (32,64,1535):
  ex=MatrixExecution(ir,{'public_a':xf,'public_b':wf,'batch_sizes':lambda i:sizes[i],'batch_offsets':lambda i:offsets[i]},limits={'k_domain':2});fast_moves(ex);mtile=bx//32;group=next((g for g in range(16)if prefix[g]<=mtile<prefix[g+1]),None);active=group is not None
  def thread(tx):
   for root in ir.stages[0].roots:yield from ex.execute(root,{'tx':tx,'bx':bx,'by':0})
  gens=[thread(tx)for tx in range(128)];bars=0;matrices=0
  while True:
   waits=[];finished=0
   for gen in gens:
    try:waits.append(next(gen))
    except StopIteration:finished+=1
   if finished==128:break
   if finished or len({key for key,env in waits})!=1:raise ValueError('divergent grouped collective phase')
   n=ex.nodes[waits[0][0]]
   if n.sync:bars+=1;continue
   env=waits[0][1];tail=n.id=='matrix_1';ktile=127 if tail else env['k'];ki=env['ki_1']if tail else env['ki'];slot=ktile&1;matrices+=1
   for rr,cc in selected:
    tx,lane=owners[rr,cc];ev={'tx':tx};acc=ex.mem.read('C_local',(lane,),ev)
    for k in range(ki*16,ki*16+16):
     ap=A[rr,k];bp=B[k,cc]+slot*4096;av=ex.mem.read('A_shared',divmod(ap,32),ev);bv=ex.mem.read('B_shared',(slot,(bp-slot*4096)//128,bp%128),ev);acc=quantize(acc+av*bv,'fp32')
    ex.mem.write('C_local',(lane,),acc,ev)
  if bars!=(9 if active else 3) or matrices!=(6 if active else 0):raise ValueError('bounded prefix/pipeline/tail collective count differs')
  for tx in range(128):
   if [ex.mem.read('s_cum',(g,),{'tx':tx})for g in range(17)]!=prefix:raise ValueError('prefix shared/register recurrence differs')
   if active and ex.mem.read('cur_batch_idx',(0,),{'tx':tx})!=group:raise ValueError('group binary-search metadata choice differs')
  if active:
   row=(mtile-prefix[group])*128;start=offsets[group]+row;actual=min(128,sizes[group]-row)
   for rr,cc in selected:
    if rr>=actual:continue
    acc=0.
    for k in list(range(64))+list(range(4064,4096)):
     av=quantize(xf((start+rr)*4096+k),dt);bv=quantize(wf(group*4096*4096+k*4096+(bx%32)*128+cc),dt);acc=quantize(acc+av*bv,'fp32')
    observed=ex.mem.read('C',(start+rr,(bx%32)*128+cc),{'tx':0})
    if observed!=quantize(acc,dt):raise ValueError('grouped partial numerical contraction/public output mismatch '+str((bx,rr,cc)))
   expected=actual*128;written=sum(key[0]=='C'for key in ex.mem.cells)
   if written!=expected:raise ValueError('grouped row mask output coverage differs')
  elif any(k[0]=='C'for k in ex.mem.cells):raise ValueError('inactive CTA writes output')
  if any(k[0]in {'public_a','public_b','batch_sizes','batch_offsets','batch_padded_offsets'}for k in ex.mem.cells):raise ValueError('grouped input modified')
  records.append({'CTA':bx,'active':active,'group':group,'bounded_barriers':bars,'bounded_K16':matrices})
 return {'status':'pass','records':records,'scope':'all128 threads, original prefix/search, real first2 main K32 tiles and independently prefetched final tile127, all output owners/masks; nine numerical corner/interior outputs. Middle125 K32 iterations omitted only in CPU witness; original127 loop counter and prefetch algebra checked separately. Qualified mathematical MMA, not original inputs or ISA emulator.'}

_WITNESSES={}
def cpu_witness(ir,data,p):
 key=(hashlib.sha256(ir.to_json().encode()).hexdigest(),hashlib.sha256(data[0]['compile_input'].payload.encode()).hexdigest())
 if key not in _WITNESSES:_WITNESSES[key]=_cpu_witness(ir,data,p)
 return _WITNESSES[key]

def audit(bundle,ir,alignment):
 lines=[];diagnostics=[]
 def check(key,ok,why):
  refs=tuple(I.SourceRef(a.id,a.receipt.sha256,a.role,'independent original-domain fact','compile_00/jit_00')for a in bundle.artifacts if a.role in {'tir','compile_input','llvm','host','inputs','actual_config'});lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else 'missing','original NN domain',why,tuple(n.id for n in ir.nodes),None,'independent compiler reparsing, closed typed contract and actual physical/value witnesses','mapped'if ok else 'conflict',''if ok else why))
  if not ok:diagnostics.append(I.Diagnostic('GROUPED_'+key.upper(),'error',why,(),'blocks static completion'))
 try:
  validate_ir(ir);data,p=model(bundle);by,t,m,h,ll,r=data;check('identity',ir.case_id==bundle.identity.case_id and ir.frontend_version==VERSION and ir.rule_versions==(RULE,) and ir.fixture_kind=='compiler_extraction' and tuple(alignment)==ir.alignments and not ir.diagnostics,'actual case/rule identities, original extraction scope')
  fixture=json.loads(fixture_path(t['buffers']['A']['dtype']).read_text());check('typed_execution_contract',reviewed_fields_match(ir,fixture['reviewed_execution_fields']),'every typed node/expression/address/mask/domain/count/carry/buffer/public alias/launch/resource/native relation equals the explicitly reviewed original-domain contract; no new operation can be unmapped')
  arts={a.id:a for a in bundle.artifacts};check('source_identity',all(s.artifact_id in arts and arts[s.artifact_id].receipt.sha256==s.sha256 for s in source_refs(ir))and all(n.sources for n in ir.nodes)and all(b.sources for b in ir.buffers),'all facts retain selected artifact identity; no current checkout substitution')
  if not diagnostics:result=cpu_witness(ir,data,p);check('physical_and_CPU',result['status']=='pass',json.dumps(result,sort_keys=True))
 except Exception as err:check('reparse_or_proof',False,type(err).__name__+': '+str(err))
 return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed'if diagnostics else 'pass','independent-grouped-nn/1','no extractor/Assembly/Builder calls; closed original typed specification plus separate actual C physical-coordinate and cooperative numerical checks',tuple(lines),tuple(diagnostics),'original NN configuration and explicit unknown-activity envelope; bounded CPU witness, no final ISA/timing proof'))

def reviewed_fields_match(ir, reviewed):
 """Match the unchanged typed certificate modulo two unordered reference fields.

 Never sort execution nodes, child order, domains, work, instructions or carries.
 Source instruction reference multiplicity/hash/type remain significant.
 """
 def clean(x):
  if isinstance(x,dict):
   out={k:clean(v)for k,v in x.items()}
   if {'id','relation','nodes','proof'}<=set(out):out['nodes']=sorted(out['nodes'])
   if 'source_instructions'in out:
    refs=out['source_instructions']
    if not all(isinstance(r,dict)and {'artifact_id','sha256','layer','locator','compile_instance','origin'}<=set(r) for r in refs):raise ValueError('typed native source reference required')
    out['source_instructions']=sorted(refs,key=lambda r:json.dumps(r,sort_keys=True))
   return out
  if isinstance(x,(list,tuple)):return[clean(v)for v in x]
  return x
 return clean(canonical_fields(ir))==clean(reviewed)
