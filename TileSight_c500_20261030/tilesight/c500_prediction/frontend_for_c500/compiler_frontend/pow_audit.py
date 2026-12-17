"""Original conditional Pow audit: full geometry, qualified helpers, real bytes.

Native loop values are symbolic; this checks public helper macro values and
IR copies/control/value stores, not an arbitrary native-intrinsic interpreter.
"""
import json,math,hashlib
from .pow_contract import model,fixture_path,RULE,VERSION
from .pow_spatial import spatial,PowCParser,PowCValues
from .grouped_audit import canonical_fields,reviewed_fields_match
from .depthwise_audit import source_refs
from .register_audit import public_bindings,source_value_tuple,semantic_value
from .direct_value_audit import reference
from .direct_address import value as qvalue
from .cpu_memory_audit import Memory,value,quantize
from .value_machine import Ptr,cast,size
from .direct_machine import LazyCells
from .native_value_audit import equal_value
from ..execution_ir import schema as I
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit
_CACHE={}
def numerical(ir,data,p):
 by,t,m,h,ll,r=data;dt=p['dtype'];bindings=public_bindings(by,t,['a','b']);ctree=PowCParser(by['compile_input'].payload,m['symbol']).tree
 if p['style']=='register':source=source_value_tuple(p['store'].value,t['buffers'],p['bindings'],dt);loadmeta=None
 else:source,loadmeta=reference(t,p)
 bases=(-2.,-1.,-.5,-0.,0.,.5,1.,2.);exponents=(-3.,-2.,-1.,0.,.5,1.,2.,3.,16.,65504.)
 # Broad finite input witnesses; large exponents exercise the registered
 # finite-loop envelope. LLVM numerical equivalence is qualified by complete
 # SDK helper graph matching, not by directly interpreting its target calls.
 samples=0;corner_records=[]
 for probe in range(len(exponents)):
  factories={'a':lambda i,probe=probe:bases[(i*3+probe)%len(bases)],'b':lambda i,probe=probe:exponents[(i+probe)%len(exponents)]};expected_roots={root:('public_'+meta['name']if meta['name']!=root else root)for root,meta in bindings.items()};mem=Memory(ir,{expected_roots[k]:v for k,v in factories.items()});nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains}
  def math_value(expr,env):
   def tree(x):
    if x.op=='select':return tree(x.args[1]if semantic_value(tree(x.args[0]),{})else x.args[2])
    if x.op=='load':return('const',x.dtype,mem.read(x.buffer,tuple(value(v,env,mem)for v in x.args),env))
    if x.op=='const':return('const',x.dtype,x.value)
    if x.op=='symbol':return('const',x.dtype,env[x.symbol])
    return(x.op,x.dtype,tuple(tree(a)for a in x.args))
   return semantic_value(tree(expr),{})
  def execute(key,env):
   n=nodes[key]
   if n.native_support or n.kind in('phi','while'):
    # Complete helper qualification supplies its ideal value inside the
    # source expression. Neither symbolic phi initial values nor official
    # performance tokens are assigned invented numerical zeros.
    return
   if n.kind in('parallel','sequence'):
    for child in n.children:execute(child,env)
   elif n.kind=='vector':
    d=domains[n.domain]
    for lane in range(d.extent.value):
     for child in n.children:execute(child,{**env,d.iterator:lane})
   elif n.kind=='if':
    if value(n.condition,env,mem):
     for child in n.children:execute(child,env)
   elif n.kind in('read','write'):mem.move(n,env)
   elif n.kind=='math':mem.write(n.destination_address.buffer,tuple(value(v,env,mem)for v in n.destination_address.indices),math_value(n.expression,env),env)
   else:raise ValueError('unqualified Pow CPU node '+n.kind)
  for bx in(0,t['grid'][0]//2,t['grid'][0]-1):
   for tx in(0,1,63,127):
    cm=PowCValues(ctree,m['parameters'],[(k,'half'if dt=='fp16'else'bf16',[])for k in m['parameters']],coordinates={'blockIdx.x':bx,'blockIdx.y':0,'threadIdx.x':tx})
    for root in m['parameters']:cm.mem.roots[root]=LazyCells(math.prod(t['buffers'][root]['shape']),'half'if dt=='fp16'else'bf16',factories.get(root),root in factories)
    cm.run();env={'bx':bx,'by':0,'tx':tx}
    for root in ir.stages[0].roots:execute(root,env)
    for lane in range(4):
     linear=bx*512+(tx*4+lane if p['style']=='register'else tx+128*lane);bi=linear if p['style']=='register'else(linear//3136)%256;av=quantize(factories['a'](linear),dt);bv=quantize(factories['b'](bi),dt)
     if p['style']=='register':expected=semantic_value(source,{'a_reg':av,'b_reg':bv})
     else:
      logical={**env,'tx':(tx+128*lane)//4,'lane':(tx+128*lane)%4,'ty':0,'tz':0};loads={ident:quantize(factories[root](qvalue(q,logical)),dt)for ident,(root,q)in loadmeta.items()};expected=semantic_value(source,loads)
     actual=mem.read('y',(linear,),env);cv=cm.mem.load(Ptr('y',linear*2,'half'if dt=='fp16'else'bf16')).data
     if not equal_value(expected,actual)or not equal_value(expected,cv):raise ValueError('TIR/C/IR Pow byte/value disagreement '+str((probe,bx,tx,lane,av,bv,expected,actual,cv)))
     if bv in(-3.,-2.,-1.,0.,1.,2.,3.)and av!=0:
      standard=quantize(math.pow(av,bv),dt)
      if not equal_value(expected,standard):raise ValueError('finite integer Pow independent math reference mismatch')
     samples+=1
    observed={start+j for root,start,width in cm.mem.writes if root=='y'for j in range(width)};want={2*(bx*512+(tx*4+lane if p['style']=='register'else tx+128*lane))+j for lane in range(4)for j in range(2)}
    if observed!=want:raise ValueError('actual C output byte ownership differs')
  if any(key[0]in expected_roots.values()for key in mem.cells):raise ValueError('IR modified readonly public input')
 return{'status':'pass','outputs':samples,'CTA_corners':[0,t['grid'][0]//2,t['grid'][0]-1],'threads':[0,1,63,127],'finite_exponent_probes':exponents,'scope':'actual archived C interpreted as static data with qualified public fmodf; raw TIR math and IR aliases/copies/value/output executed at nonzero coordinates; integer-power math reference. Helper native CFG/SSA and serial-loop proof separately audited. Not final ISA, all-input/NaN-payload/FTZ/ULP or restored original inputs.'}

def witness(ir,data,p):
 key=hashlib.sha256(ir.to_json().encode()).hexdigest()
 if key not in _CACHE:_CACHE[key]={'status':'pass','spatial':spatial(data,p),'numerical':numerical(ir,data,p)}
 return _CACHE[key]

def audit(bundle,ir,alignment):
 lines=[];diagnostics=[]
 def check(key,ok,why):
  refs=tuple(I.SourceRef(a.id,a.receipt.sha256,a.role,'independent original conditional Pow fact','compile_00/jit_00')for a in bundle.artifacts if a.role in{'tir','compile_input','llvm','host','inputs','actual_config'});lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else'missing','original register/direct Pow geometry',why,tuple(n.id for n in ir.nodes),None,'independent full spatial proof, qualified public SDK helper graph/counter structure and C/TIR/IR bytes; reviewed original-domain typed certificate','mapped'if ok else'conflict',''if ok else why))
  if not ok:diagnostics.append(I.Diagnostic('POW_'+key.upper(),'error',why,(),'blocks static completion'))
 try:
  validate_ir(ir);data,p=model(bundle);check('identity',ir.case_id==bundle.identity.case_id and ir.frontend_version==VERSION and ir.rule_versions==(RULE,)and ir.fixture_kind=='compiler_extraction'and tuple(alignment)==ir.alignments and not ir.diagnostics,'actual source/case/rule scope')
  record=json.loads(fixture_path(p['dtype'],p['n']).read_text());check('typed_execution_contract',reviewed_fields_match(ir,record['reviewed_execution_fields']),'all typed fields; actual source/hardware lane permutation, B traffic, real header phi/carry/While and qualified native slices, precision/alias/address/counts checked; no unmatched Compute')
  arts={a.id:a for a in bundle.artifacts};check('source_identity',all(s.artifact_id in arts and arts[s.artifact_id].receipt.sha256==s.sha256 for s in source_refs(ir))and all(n.sources for n in ir.nodes)and all(b.sources for b in ir.buffers),'every fact source bound to selected trusted artifacts')
  if not diagnostics:check('independent_spatial_and_values',True,json.dumps(witness(ir,data,p),sort_keys=True))
 except Exception as e:check('reparse_or_proof',False,type(e).__name__+': '+str(e))
 return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed'if diagnostics else'pass','independent-conditional-pow/1','does not invoke extractor/Assembly/Builder; complete spatial, public helper and cooperative byte/value audit',tuple(lines),tuple(diagnostics),'original profiles, finite-input full-bound work policy and bounded macro numerical witnesses; no arbitrary native intrinsic/ISA or hardware timing certification'))
