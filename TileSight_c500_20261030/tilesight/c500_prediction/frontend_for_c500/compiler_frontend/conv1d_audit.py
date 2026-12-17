"""Independent original Conv1d source-coordinate and cooperative CPU audit."""
import re,json,hashlib,math
from collections import Counter
from .conv1d_contract import model,RULE,VERSION,fixture_path
from .grouped_audit import canonical_fields,reviewed_fields_match,fast_moves
from .depthwise_audit import source_refs
from .parsers.copy_sites import named_storage_copy_sites
from .parsers.c_coordinates import coordinate,guarded_lines
from .cpu_memory_audit import Execution,quantize,value
from ..execution_ir import schema as I
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit

def physical_maps(data,p):
 by,t,m,h,ll,r=data;text=by['compile_input'].payload;records=guarded_lines(text);record={v.line:v for v in records};variables={'bx','by','bz','tx',*[l['variable']for l in m['loops']]};rows=named_storage_copy_sites(text,set(t['buffers'])|{v['buffer']for v in m['private_arrays']});C=p['channels'];L=p['input_length'];O=p['outputs'];KW=p['kernel'];OL=p['output_length'];K=p['k_tiles'];Ktot=p['k_total'];stride=p['stride'];gx,gy,_=p['grid']
 def guard(rec):
  parts=[(coordinate(text,variables),truth)for text,truth in rec.guards];return lambda env:all(bool(fn(env))==truth for fn,truth in parts)
 def offset(expr):
  # Re-read the actual C expression where possible; this function only
  # handles already parsed pure integer coordinates for fragment sites.
  def walk(x):
   if x.op=='const':return lambda env:x.value
   if x.op=='symbol':return lambda env:env[x.symbol]
   fs=[walk(a)for a in x.args];ops={'add':lambda a,b:a+b,'sub':lambda a,b:a-b,'mul':lambda a,b:a*b,'floordiv':lambda a,b:a//b,'mod':lambda a,b:a%b,'bit_and':lambda a,b:a&b,'shift_right':lambda a,b:a>>b,'shift_left':lambda a,b:a<<b,'bit_xor':lambda a,b:a^b}
   if x.op not in ops:raise ValueError('non-pure Conv1d fragment coordinate')
   return lambda env:ops[x.op](*(f(env)for f in fs))
  return walk(expr)
 wr=[v for v in rows if v['right']and v['right']['buffer']=='weight_flat'];wd=[v for v in rows if v['left']and v['left']['buffer']=='weight_shared'];W=wr[0]['right']['bytes']//2;groups=8192//(128*W)
 if len(wr)!=K or len(wd)!=K:raise ValueError('actual unrolled weight phases differ')
 A={}
 for kk,(sr,dr)in enumerate(zip(wr,wd)):
  src=offset(sr['right']['offset']);dst=offset(dr['left']['offset']);allowed=guard(record[sr['line']]);it=record[sr['line']].loops[-1][0]
  for tx in range(128):
   for g in range(groups):
    env={'bx':0,'by':0,'bz':0,'tx':tx,it:g};rr=g*W+tx//(128//W);col=(tx%(128//W))*W;base=dst(env);expected=rr*Ktot+kk*128+col
    if src(env)!=expected or allowed(env)!=(kk*128+col+W<=Ktot):raise ValueError('weight global coordinate/vector mask differs')
    for lane in range(W):
     if kk==0:
      if(rr,col+lane)in A or base+lane in A.values():raise ValueError('weight physical staging overlaps')
      A[rr,col+lane]=base+lane
     elif A[rr,col+lane]!=base+lane:raise ValueError('unrolled weight physical layout changed')
 if set(A)!={(rr,kk)for rr in range(64)for kk in range(128)}:raise ValueError('weight staging tile incomplete')
 # Validate all actual C input paths, including optimized masks, against the
 # source TIR gather on every logical X tile, K tile, thread and gather row.
 inputs={};destinations={}
 for rec in records:
  found=re.search(r'\bx\[(.*?)\]',rec.text)
  if found:
   gather=[(it,n)for it,n in rec.loops if n==128]
   if len(gather)!=1:raise ValueError('input gather domain is ambiguous')
   it=gather[0][0];inputs.setdefault(it,[]).append((coordinate(found[1],variables),guard(rec)))
  found=re.search(r'\(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\] =',rec.text)
  if found:
   it=next(it for it,n in rec.loops if n==128);destinations.setdefault(it,[]).append(coordinate(found[1],variables))
 if len(inputs)!=K or set(inputs)!=set(destinations):raise ValueError('source im2col phase coverage')
 B={};checks=0
 for kk,(it,sites)in enumerate(inputs.items()):
  for bx in range(gx):
   for g in range(128):
    kval=kk*128+g;ci=kval%C;kw=kval//C
    for tx in range(128):
     env={'bx':bx,'by':0,'bz':0,'tx':tx,it:g};ol=bx*128+tx;il=ol*stride+kw;valid=kval<Ktot and ol<OL and 0<=il<L;active=[fn for fn,test in sites if test(env)]
     if len(active)!=int(valid):raise ValueError('C fast/masked gather path differs at '+str((kk,bx,g,tx)))
     if active and active[0](env)!=ci*L+il:raise ValueError('C gather address differs from OCiKw contraction')
     physical={fn(env)for fn in destinations[it]}
     if len(physical)!=1:raise ValueError('fast/slow shared destinations differ')
     base=next(iter(physical))
     if kk==bx==0:
      if(g,tx)in B or base in B.values():raise ValueError('input shared staging overlaps')
      B[g,tx]=base
     elif B[g,tx]!=base:raise ValueError('input physical layout depends on unnormalized K/CTA')
     if (bx+1)*128<=OL and (bx*128*stride)>=0 and ((bx+1)*128-1)*stride+KW-1<L and(kk+1)*128<=Ktot and not valid:raise ValueError('fast=>valid factorization not proved')
     checks+=1
 if set(B)!={(kk,cc)for kk in range(128)for cc in range(128)}:raise ValueError('input tile incomplete')
 ai={v:k for k,v in A.items()};bi={v:k for k,v in B.items()}
 acopies=[v for v in rows if v['left']and v['left']['buffer'].startswith('A_local')];scalarB=re.findall(r'B_local(?:_\d+)?\[.*?\] = \(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\];',text)
 if len(acopies)!=K or len(scalarB)!=K:raise ValueError('native fragment phase count')
 for kk in range(K):
  ar=acopies[kk];arec=record[ar['line']];avars=arec.loops[-2:];ap=offset(ar['right']['offset']);bp=coordinate(scalarB[kk],variables);ki=avars[0][0];ag=avars[1][0];bline=next(v for v in records if scalarB[kk]in v.text);bg,bl=bline.loops[-2][0],bline.loops[-1][0]
  for k16 in range(8):
   aset=Counter();bset=Counter()
   for tx in range(128):
    for g in range(2):
     base=ap({'bx':0,'by':0,'bz':0,'tx':tx,ki:k16,ag:g})
     for lane in range(4):aset[ai[base+lane]]+=1
    for g in range(8):
     for lane in range(4):bset[bi[bp({'bx':0,'by':0,'bz':0,'tx':tx,ki:k16,bg:g,bl:lane})]]+=1
   if set(aset)!={(rr,k16*16+k)for rr in range(64)for k in range(16)}or set(aset.values())!={1}:raise ValueError('A K16 fragment issue differs')
   if set(bset)!={(k16*16+k,cc)for k in range(16)for cc in range(128)}or set(bset.values())!={2}:raise ValueError('B K16 fragment repeated issue differs')
 owners={};outphysical={}
 # Actual shared output write is uint1 pair for S1 and scalar for S2.
 stores=[v for v in rows if v['left']and v['left']['buffer']=='out_shared']
 if C==80:
  if len(stores)!=1:raise ValueError('paired shared output site')
  st=stores[0];it=record[st['line']].loops[-1][0];fn=offset(st['left']['offset']);V=2
 else:
  rec=next(v for v in records if re.search(r'\(\((?:half_t|bfloat16_t)\*\)out_shared\)\[.*?\] =',v.text));found=re.search(r'\(\((?:half_t|bfloat16_t)\*\)out_shared\)\[(.*?)\] =',rec.text);fn=coordinate(found[1],variables);it=rec.loops[-1][0];V=1
 for tx in range(128):
  for g in range(64//V):
   base=fn({'bx':0,'by':0,'bz':0,'tx':tx,it:g})
   for lane in range(V):
    idx=g*V+lane;rc=(tx//64*32+idx//32*16+tx%16,(idx%32)//4*16+(tx%64)//16*4+idx%4)
    if base+lane!=rc[0]*128+rc[1]or rc in owners:raise ValueError('actual shared output/accumulator owner map differs')
    owners[rc]=(tx,idx);outphysical[base+lane]=rc
 if set(owners)!={(rr,cc)for rr in range(64)for cc in range(128)}:raise ValueError('output owners incomplete')
 # Final native transposition/gather to public NCL is separate from the MMA.
 if C==80:
  recrow=next(v for v in rows if v['left']and v['left']['buffer']=='out');rec=record[recrow['line']];outidx=offset(recrow['left']['offset']);smemidx=offset(recrow['right']['offset'])
 else:
  rec=next(v for v in records if re.match(r'out\[',v.text));found=re.search(r'out\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)out_shared\)\[(.*?)\];',rec.text);outidx=coordinate(found[1],variables);smemidx=coordinate(found[2],variables)
 it=rec.loops[-1][0];test=guard(rec)
 for bx in (0,gx-1):
  for byidx in (0,gy-1):
   observed=set()
   for tx in range(128):
    for g in range(64//V):
     env={'bx':bx,'by':byidx,'bz':0,'tx':tx,it:g};source=smemidx(env);dest=outidx(env)
     for lane in range(V):
      rr,cc=outphysical[source+lane];valid=bx*128+cc<OL
      if test(env)!=valid:raise ValueError('final vector mask differs')
      if dest+lane!=(byidx*64+rr)*OL+bx*128+cc:raise ValueError('final public output index differs')
      if valid:observed.add((rr,cc))
   if len(observed)!=64*min(128,OL-bx*128):raise ValueError('public output coverage differs')
 return A,B,owners,{'source_coordinate_checks':checks,'A_repetition':1,'B_repetition':2,'output_owners':8192,'K_tiles':K,'scope':'all logical X tiles/K/gather/thread coordinates; actual fast/slow guards, physical staging/fragment and global output maps'}

_WITNESSES={}
def cpu_witness(ir,data,p):
 key=hashlib.sha256(ir.to_json().encode()).hexdigest()
 if key in _WITNESSES:return _WITNESSES[key]
 A,B,owners,physical=physical_maps(data,p);dt=p['dtype'];C=p['channels'];L=p['input_length'];O=p['outputs'];KW=p['kernel'];OL=p['output_length'];stride=p['stride'];K=p['k_tiles'];Ktot=p['k_total'];gx,gy,_=p['grid']
 xf=lambda i:((i*3+7)%17-8)/32;wf=lambda i:((i*5+2)%19-9)/32;bf=lambda i:((i*7+3)%13-6)/32
 def flatweight(i):
  oc,k=divmod(i,Ktot);kw,ci=divmod(k,C);return wf((oc*C+ci)*KW+kw)
 class MatrixExecution(Execution):
  def execute(self,key,env):
   n=self.nodes[key]
   if n.kind=='if':
    if self.coordinate_value(n.condition,env):
     for child in n.children:yield from self.execute(child,env)
    return
   if n.matrix:yield(key,dict(env));return
   if n.native_support:self.support_events.append(key);return
   yield from super().execute(key,env)
 # Independent inverse of the qualified rasterization maps logical CTA
 # corners to actual physical launch coordinates. All CTA pairs bijective.
 coord={}
 for py in range(gy):
  for px in range(gx):
   linear=py*gx+px;panel,rem=divmod(linear,2*gx);height=min(2,gy-panel*2);lx=rem//height;lx=gx-1-lx if panel&1 else lx;ly=panel*2+rem%height
   if(lx,ly)in coord:raise ValueError('duplicate rasterized CTA')
   coord[lx,ly]=(px,py)
 if set(coord)!={(x,y)for x in range(gx)for y in range(gy)}:raise ValueError('rasterization not bijective')
 records=[];chosen={(rr,cc)for rr in (0,31,63)for cc in (0,63,127)}
 for logical in ((0,0),(gx-1,gy-1)):
  bx,byidx=logical;px,py=coord[logical];ex=MatrixExecution(ir,{'x':xf,'weight_flat':flatweight,'public_weight':wf,'bias':bf});fast_moves(ex)
  def thread(tx):
   for root in ir.stages[0].roots:yield from ex.execute(root,{'tx':tx,'bx':px,'by':py,'bz':0})
  gens=[thread(tx)for tx in range(128)];bars=0;matrices=0
  while True:
   waits=[];done=0
   for gen in gens:
    try:waits.append(next(gen))
    except StopIteration:done+=1
   if done==128:break
   if done or len({key for key,env in waits})!=1:raise ValueError('divergent Conv1d collective')
   n=ex.nodes[waits[0][0]]
   if n.sync:bars+=1;continue
   env=waits[0][1];kk,ki=env['kk'],env['ki'];matrices+=1
   for rr,cc in chosen:
    tx,lane=owners[rr,cc];ev={'tx':tx};acc=ex.mem.read('out_local',(lane,),ev)
    for k in range(ki*16,ki*16+16):
     ap=A[rr,k];bp=B[k,cc];av=ex.mem.read('weight_shared',divmod(ap,128),ev);bv=ex.mem.read('data_shared',divmod(bp,128),ev);acc=quantize(acc+av*bv,'fp32')
    ex.mem.write('out_local',(lane,),acc,ev)
  if bars!=2*K+1 or matrices!=8*K:raise ValueError('Conv1d original K/barrier schedule differs')
  for rr,cc in chosen:
   oc=byidx*64+rr;ol=bx*128+cc
   if ol>=OL:continue
   acc=0.
   for kw in range(KW):
    for ci in range(C):
     av=quantize(wf((oc*C+ci)*KW+kw),dt);bv=quantize(xf(ci*L+ol*stride+kw),dt);acc=quantize(acc+av*bv,'fp32')
   expected=quantize(quantize(acc+quantize(bf(oc),dt),'fp32'),dt);actual=ex.mem.read('out',(0,oc,ol),{'tx':0})
   if actual!=expected:raise ValueError('Conv1d materialized weight/gather/matrix/bias/output value mismatch '+str((logical,rr,cc)))
  written=sum(key[0]=='out'for key in ex.mem.cells)
  if written!=64*min(128,OL-bx*128):raise ValueError('Conv1d actual output mask coverage differs')
  if any(key[0]in {'x','weight_flat','public_weight','bias'}for key in ex.mem.cells):raise ValueError('Conv1d input modified')
  records.append({'physical_CTA':[px,py],'logical_CTA':[bx,byidx],'threads':128,'full_K128_tiles':K,'K16':matrices,'barriers':bars,'output_stores':written})
 result={'status':'pass','physical':physical,'records':records,'scope':'original full K/gather/fragment memory/control for all128 threads at two CTA corners; nine numerical matrix outputs per CTA, all output masks/owners. Mathematical FP32 MMA reference with source storage rounding; not final ISA or all original inputs.'};_WITNESSES[key]=result;return result

def audit(bundle,ir,alignment):
 lines=[];diagnostics=[]
 def check(key,ok,why):
  refs=tuple(I.SourceRef(a.id,a.receipt.sha256,a.role,'independent original Conv1d fact','compile_00/jit_00')for a in bundle.artifacts if a.role in {'tir','compile_input','llvm','host','inputs','actual_config'});lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else 'missing','original Conv1d domain',why,tuple(n.id for n in ir.nodes),None,'independent actual C coordinate and bounded numerical checks, closed typed original-domain specification','mapped'if ok else'conflict',''if ok else why))
  if not ok:diagnostics.append(I.Diagnostic('CONV1D_'+key.upper(),'error',why,(),'blocks static completion'))
 try:
  validate_ir(ir);data,p=model(bundle);by,t,m,h,ll,r=data;check('identity',ir.case_id==bundle.identity.case_id and ir.frontend_version==VERSION and ir.rule_versions==(RULE,)and ir.fixture_kind=='compiler_extraction'and tuple(alignment)==ir.alignments and not ir.diagnostics,'actual case/source rule and extraction scope')
  fixture=json.loads(fixture_path(p['channels'],p['input_length'],t['buffers']['x']['dtype']).read_text());check('typed_execution_contract',reviewed_fields_match(ir,fixture['reviewed_execution_fields']),'all typed fields, public/materialized identities, actual native CSE, scalar/packed conversions, conditions/phi, address/count/domain/carry/sync and complete native graph checked; no unmatched Compute')
  arts={a.id:a for a in bundle.artifacts};check('source_identity',all(s.artifact_id in arts and arts[s.artifact_id].receipt.sha256==s.sha256 for s in source_refs(ir))and all(n.sources for n in ir.nodes)and all(b.sources for b in ir.buffers),'every execution/storage fact carries selected artifact identity')
  if not diagnostics:result=cpu_witness(ir,data,p);check('source_coordinates_and_CPU',result['status']=='pass',json.dumps(result,sort_keys=True))
 except Exception as err:check('reparse_or_proof',False,type(err).__name__+': '+str(err))
 return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed'if diagnostics else'pass','independent-conv1d/1','does not call extractor/Assembly/Builder; actual compiled C paths checked against source contraction and typed IR cooperative value paths',tuple(lines),tuple(diagnostics),'original two shape profiles/dtypes, all source spatial coordinates and bounded numerical outputs; no universal compiler/ISA or timing certificate'))
