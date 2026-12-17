"""Independent finite spatial, physical-copy and bounded cooperative NN64 audit.

No extractor, Assembly or Builder calls. Canonical typed certificates only
close the reviewed original domain; source-coordinate SMT and CPU witnesses
supply checks independent of those certificates. Not an ISA/timing proof.
"""
import re,json,hashlib,math
from collections import Counter
from .nchw64_contract import model,RULE,VERSION,fixture_path
from .nchw64_spatial import prove_gathers
from .grouped_audit import canonical_fields,reviewed_fields_match,fast_moves
from .depthwise_audit import source_refs
from .parsers.c_coordinates import coordinate
from .cpu_memory_audit import Execution,quantize,value
from ..execution_ir import schema as I
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit

def physical_maps(data,p):
 by,t,m,h,ll,r=data;inv=p['coordinates'];records=inv['records'];byline={r.line:r for r in records};variables=set(inv['bounds']);rows=inv['vector_rows'];calc=lambda expr,env:int(value(expr,env,None));K=p['k_tiles'];Ktot=p['k_total'];W=inv['weight'][0]['right']['bytes']//2;A={};B={};owners={};checks=0
 def guard(rec):
  fs=[(coordinate(s,variables),truth)for s,truth in rec.guards];return lambda env:all(bool(fn(env))==truth for fn,truth in fs)
 for phase,(source,dest)in enumerate(zip(inv['weight'],inv['weight_destinations'])):
  rec=byline[source['line']];it,extent=rec.loops[-1];test=guard(rec);wp=inv['weight_profiles'][phase];W=wp['width']
  for bz in range(p['grid'][2]):
   for group in range(extent):
    for tx in range(128):
     env={'bx':0,'by':0,'bz':bz,'tx':tx,it:group};row=calc(wp['row'],env);col=calc(wp['column'],env);src=calc(source['right']['offset'],env);dst=calc(dest['left']['offset'],env);localrow=row-bz*p['group_outputs'];localcol=col-phase*64
     # Later fully unrolled source loads include their literal K offset.
     actualcol=phase*64+localcol
     if src!=row*Ktot+actualcol or test(env)!=(row<p['outputs']and actualcol+W<=Ktot):raise ValueError('actual C weight address/vector mask differs')
     for lane in range(W):
      key=(localrow,localcol+lane)
      if phase==bz==0:
       if key in A or dst+lane in A.values():raise ValueError('overlapping weight staging')
       A[key]=dst+lane
      elif A[key]!=dst+lane:raise ValueError('weight staging changes across K/group')
     checks+=1
 for phase,(it,dests)in enumerate(inv['gather_destinations'].items()):
  for g in range(32):
   for tx in range(128):
    env={'bx':0,'by':0,'bz':0,'tx':tx,it:g};addresses={calc(v['address'].expression,env)for v in dests};logical=(2*g+tx//64,tx%64)
    if len(addresses)!=1:raise ValueError('conditional data destinations disagree')
    physical=next(iter(addresses))
    if phase==0:
     if logical in B or physical in B.values():raise ValueError('overlapping input staging')
     B[logical]=physical
    elif B[logical]!=physical:raise ValueError('input K phase layout differs')
 if set(A)!={(r,k)for r in range(64)for k in range(64)}or set(B)!={(k,c)for k in range(64)for c in range(64)}:raise ValueError('operand physical bijection incomplete')
 ai={v:k for k,v in A.items()};bi={v:k for k,v in B.items()}
 for phase in range(K):
  suffix=''if phase==0 else'_'+str(phase);ar=next(v for v in rows if v['left']and v['left']['buffer']=='A_local'+suffix);avars=byline[ar['line']].loops[-2:];pat=re.compile(r'B_local'+re.escape(suffix)+r'\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\];');match=pat.search(by['compile_input'].payload);rec=next(r for r in records if match[2]in r.text);bvars=rec.loops[-3:];bp=coordinate(match[2],variables)
  for ki in range(4):
   ac=Counter();bc=Counter()
   for tx in range(128):
    for g in range(p['A_groups']):
     env={'tx':tx,avars[0][0]:ki,avars[1][0]:g};base=calc(ar['right']['offset'],env)
     for lane in range(4):ac[ai[base+lane]]+=1
    for g in range(4):
     for lane in range(4):bc[bi[bp({'tx':tx,bvars[0][0]:ki,bvars[1][0]:g,bvars[2][0]:lane})]]+=1
   if set(ac)!={(rr,ki*16+k)for rr in p['retained_source_rows']for k in range(16)}or set(ac.values())!={1}:raise ValueError('retained native A fragment rows/count differ')
   if set(bc)!={(ki*16+k,cc)for k in range(16)for cc in range(64)}or set(bc.values())!={2}:raise ValueError('B fragment repeated issue differs')
 stores=[v for v in rows if v['left']and v['left']['buffer']=='out_shared'];assert len(stores)==1;st=stores[0];rec=byline[st['line']];it,extent=rec.loops[-1];V=st['left']['bytes']//2
 for tx in range(128):
  for g in range(extent):
   base=calc(st['left']['offset'],{'tx':tx,it:g})
   for lane in range(V):
    idx=g*V+lane;rc=(tx//64*32+idx//16*16+tx%16,idx%16//4*16+(tx%64)//16*4+idx%4)
    if base+lane!=rc[0]*64+rc[1]or rc in owners:raise ValueError('actual source output lane/storage map differs')
    owners[rc]=(tx,idx)
 if set(owners)!={(r,c)for r in range(64)for c in range(64)}:raise ValueError('output shared coverage incomplete')
 public='out_flat'if'out_flat'in m['parameters']else'out';outrows=[v for v in rows if v['left']and v['left']['buffer']==public]
 if outrows:
  site=outrows[0];rec=byline[site['line']];V=site['left']['bytes']//2;src=lambda env:calc(site['right']['offset'],env);dst=lambda env:calc(site['left']['offset'],env)
 else:
  rec=next(r for r in records if re.match(public+r'\[',r.text));match=re.search(public+r'\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)out_shared\)\[(.*?)\];',rec.text);V=1;src=coordinate(match[2],variables);dst=coordinate(match[1],variables)
 test=guard(rec);it,extent=rec.loops[-1];S=math.prod(p['output_shape'][2:]);outputchecks=0
 for bx in (0,p['grid'][0]-1):
  for bz in range(p['grid'][2]):
   observed=set()
   for tx in range(128):
    for g in range(extent):
     env={'bx':bx,'by':0,'bz':bz,'tx':tx,it:g};base=src(env);rr,cc=divmod(base,64);valid=rr<p['group_outputs']and bx*64+cc+V<=S
     if test(env)!=valid:raise ValueError('actual final row/spatial vector mask differs')
     for lane in range(V):
      r,c=divmod(base+lane,64);expected=(bz*p['group_outputs']+r)*S+bx*64+c
      if dst(env)+lane!=expected:raise ValueError('actual public NCHW/group output coordinate differs')
      if valid:
       if(r,c)in observed:raise ValueError('duplicate actual output owner')
       observed.add((r,c))
      outputchecks+=1
   if len(observed)!=min(64,p['group_outputs'])*min(64,S-bx*64):raise ValueError('final public output coverage incomplete')
 return A,B,owners,{'weight_coordinate_checks':checks,'output_coordinate_checks':outputchecks,'source_output_owners':4096,'retained_M':p['matrix_m'],'retained_rows':p['retained_source_rows'],'A_issue_repetition':1,'B_issue_repetition':2,'scope':'all threads/K phases/group identities and CTA output corners; complete physical tile/fragment bijections. Input gather complete domain is separately SMT-proved.'}

_WITNESSES={}
def cpu_witness(ir,data,p):
 key=hashlib.sha256(ir.to_json().encode()).hexdigest()
 if key in _WITNESSES:return _WITNESSES[key]
 A,B,owners,physical=physical_maps(data,p);spatial=prove_gathers(data,p)
 if spatial['status']!='pass':raise ValueError('source spatial proof failed: '+json.dumps(spatial))
 dt=p['dtype'];X=p['input_shape'];KS=p['kernel'];OS=p['output_shape'][2:];S=math.prod(OS);IS=math.prod(X[2:]);Ktot=p['k_total'];G=p['groups'];OG=p['group_outputs'];CG=p['group_channels'];K=p['k_tiles']
 xf=lambda i:((i*3+7)%17-8)/32;wf=lambda i:((i*5+2)%19-9)/32;bf=lambda i:((i*7+3)%13-6)/32
 class MatrixExecution(Execution):
  def execute(self,key,env):
   n=self.nodes[key]
   if n.kind=='if':
    if self.coordinate_value(n.condition,env):
     for child in n.children:yield from self.execute(child,env)
    return
   if n.matrix:yield key,dict(env);return
   if n.native_support:self.support_events.append(key);return
   yield from super().execute(key,env)
 chosen={(rr,cc)for rr in (0,min(7,OG-1),p['retained_source_rows'][-1])for cc in(0,31,63)};records=[]
 for bx,bz in ((0,0),(p['grid'][0]-1,p['grid'][2]-1)):
  ex=MatrixExecution(ir,{'x':xf,'weight':wf,'bias':bf});fast_moves(ex)
  def thread(tx):
   for root in ir.stages[0].roots:yield from ex.execute(root,{'tx':tx,'bx':bx,'by':0,'bz':bz})
  generators=[thread(tx)for tx in range(128)];bars=0;matrices=0
  while True:
   waits=[];done=0
   for gen in generators:
    try:waits.append(next(gen))
    except StopIteration:done+=1
   if done==128:break
   if done or len({key for key,env in waits})!=1:raise ValueError('divergent NN64 collective')
   n=ex.nodes[waits[0][0]]
   if n.sync:bars+=1;continue
   phase=int(n.id[1]);ki=waits[0][1]['ki_'+str(phase)];matrices+=1
   for rr,cc in chosen:
    tx,lane=owners[rr,cc];env={'tx':tx};acc=ex.mem.read('out_local',(lane,),env)
    for k in range(ki*16,ki*16+16):
     ap=A[rr,k];bp=B[k,cc];av=ex.mem.read('weight_shared',divmod(ap,64),env);bv=ex.mem.read('data_shared',divmod(bp,64),env);acc=quantize(acc+av*bv,'fp32')
    ex.mem.write('out_local',(lane,),acc,env)
  if bars!=2*K+1 or matrices!=4*K:raise ValueError('actual K/barrier schedule differs')
  checked=0
  for rr,cc in chosen:
   oc=bz*OG+rr;sp=bx*64+cc
   if rr>=OG or sp>=S:continue
   outcoords=[(sp//math.prod(OS[d+1:]))%OS[d]for d in range(len(OS))];acc=0.
   for q in range(Ktot):
    ci=q//math.prod(KS);indices=[outcoords[d]*p['stride'][d]+(q%math.prod(KS[d:]))//math.prod(KS[d+1:])*p['dilation'][d]-p['padding'][d]for d in range(len(OS))]
    if any(v<0 or v>=X[d+2]for d,v in enumerate(indices)):continue
    xi=bz*CG+ci
    for d,v in enumerate(indices):xi=xi*X[d+2]+v
    acc=quantize(acc+quantize(wf(oc*Ktot+q),dt)*quantize(xf(xi),dt),'fp32')
   if p['has_bias']:acc=quantize(acc+quantize(bf(oc),dt),'fp32')
   expected=quantize(acc,dt);actual=ex.mem.read('out',(0,oc,*outcoords),{'tx':0})
   if actual!=expected:raise ValueError('actual IR NCHW gather/matrix/bias/output value mismatch '+str((bx,bz,rr,cc,actual,expected)))
   checked+=1
  written=sum(key[0]=='out'for key in ex.mem.cells)
  if written!=min(64,OG)*min(64,S-bx*64):raise ValueError('actual IR output-mask coverage differs')
  if any(key[0]in {'x','weight','bias'}for key in ex.mem.cells):raise ValueError('public input modified')
  records.append({'CTA':[bx,0,bz],'threads':128,'original_K64_tiles':K,'K16_matrix_steps':matrices,'barriers':bars,'output_stores':written,'numerical_outputs':checked})
 result={'status':'pass','physical':physical,'spatial':spatial,'records':records,'scope':'all128 threads, full original K at two CTA/group corners; selected numerical matrix outputs, every output store/mask. Source storage rounding and mathematical FP32 MMA, not final ISA/hardware timing.'};_WITNESSES[key]=result;return result

def audit(bundle,ir,alignment):
 lines=[];diagnostics=[]
 def check(key,ok,why):
  refs=tuple(I.SourceRef(a.id,a.receipt.sha256,a.role,'independent original NN64 execution fact','compile_00/jit_00')for a in bundle.artifacts if a.role in {'tir','compile_input','llvm','host','inputs','actual_config'});lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else'missing','original NN64 profiles',why,tuple(n.id for n in ir.nodes),None,'independent actual C physical maps/full spatial SMT/qualified cooperative CPU and reviewed typed certificate','mapped'if ok else'conflict',''if ok else why))
  if not ok:diagnostics.append(I.Diagnostic('NCHW64_'+key.upper(),'error',why,(),'blocks static completion'))
 try:
  validate_ir(ir);data,p=model(bundle);check('identity',ir.case_id==bundle.identity.case_id and ir.frontend_version==VERSION and ir.rule_versions==(RULE,)and ir.fixture_kind=='compiler_extraction'and tuple(alignment)==ir.alignments and not ir.diagnostics,'actual source/case/rule identity')
  fixture=json.loads(fixture_path(p).read_text());check('typed_execution_contract',reviewed_fields_match(ir,fixture['reviewed_execution_fields']),'all typed fields; native row pruning, distinct public views, exact eligible threads, SSA/carry, full native graph and explicit cross-layer alignments; no unmatched Compute')
  arts={a.id:a for a in bundle.artifacts};check('sources',all(s.artifact_id in arts and arts[s.artifact_id].receipt.sha256==s.sha256 for s in source_refs(ir))and all(n.sources for n in ir.nodes)and all(b.sources for b in ir.buffers),'every retained execution/storage fact has selected evidence provenance')
  if not diagnostics:check('independent_source_and_CPU',True,json.dumps(cpu_witness(ir,data,p),sort_keys=True))
 except Exception as err:check('reparse_or_proof',False,type(err).__name__+': '+str(err))
 return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed'if diagnostics else'pass','independent-nchw64/1','does not invoke extractor/Assembly/Builder; finite source spatial proof, actual physical maps and cooperative CPU',tuple(lines),tuple(diagnostics),'only registered original profiles, bounded mathematical MMA values, not universal compiler/ISA or timing certification'))
