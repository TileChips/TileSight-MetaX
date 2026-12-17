"""Independent held TIR/C/LLVM bounded byte-value audit, not IR extraction."""
import copy,ast,math
from .parsers.static import name
from .direct_space import *
from .direct_machine import MapCParser,MapCValues,LazyCells
from .direct_llvm_machine import LLVMMapValues
from .value_machine import Ptr,cast
from .native_value_audit import PROBES,equal_value
from .register_audit import source_value_tuple,semantic_value
_CACHE={}

def reference(t,maps):
    output=maps['output'][0];bufs={};loadmeta={}
    def source_address(n):
     root=name(n.value);bb=t['buffers'][root];ix=n.slice.elts if isinstance(n.slice,ast.Tuple) else [n.slice];stride=bb['strides'] or tuple(math.prod(bb['shape'][i+1:]) for i in range(len(bb['shape'])));return root,plus(*(scale(from_ast(v,maps['domain'],maps['environment'],maps['bindings']),s) for v,s in zip(ix,stride)))
    class Normalize(ast.NodeTransformer):
     def visit_Subscript(self,n):
      a=source_address(n);ident='input_'+str(maps['loads'].index(a));bufs[ident]={'dtype':t['buffers'][a[0]]['dtype']};loadmeta[ident]=a;return ast.Subscript(value=ast.Name(id=ident),slice=ast.Constant(0),ctx=ast.Load())
    tree=source_value_tuple(Normalize().visit(copy.deepcopy(maps['expanded_value'])),bufs,{}, {'half':'fp16','bf16':'bf16','i8':'i8'}[DT[t['buffers'][output]['dtype']]])
    return tree,loadmeta

def cross_values(by,t,m,ll,maps,native,c_receipt,*,probes=PROBES):
    key=tuple(by[k].receipt.sha256 for k in ('tir','compile_input','llvm','actual_config'))+(repr(probes),)
    if key in _CACHE:return copy.deepcopy(_CACHE[key])
    L=maps['lanes'];output=maps['output'][0];inputs=list(dict.fromkeys(root for root,q in maps['loads']));coords={'threadIdx.x':0,'blockIdx.x':0,'blockIdx.y':0};origin={'bx':0,'by':0,'tx':0,'ty':0,'tz':0,'lane':0}
    tree,loadmeta=reference(t,maps)
    ctree=MapCParser(by['compile_input'].payload,m['symbol']).tree;checks=0
    for probe in range(len(probes)):
     def factory(root):
      ordinal=inputs.index(root)
      return lambda i:probes[(probe+3*(i^(i>>7)^(i>>13))+5*ordinal)%len(probes)]
     public=[(root,DT[t['buffers'][root]['dtype']],[]) for root in m['parameters']];cm=MapCValues(ctree,m['parameters'],public,coordinates=coords);lm=LLVMMapValues(ll['reachable'][0],public,coordinates=coords,proved_address_ids=native['proved_address_SSA'])
     for machine in (cm,lm):
      for root in m['parameters']:machine.mem.roots[root]=LazyCells(math.prod(t['buffers'][root]['shape']),DT[t['buffers'][root]['dtype']],factory(root) if root in inputs else None,root in inputs)
      machine.run();observed={j for root,start,width in machine.mem.writes if root==output for j in range(start,start+width)}
      if observed!=set(range(L*size(DT[t['buffers'][output]['dtype']]))):raise ValueError('CPU output byte window mismatch')
     for lane in range(L):
      env={**origin,'lane':lane};loads={ident:cast(factory(root)(value(q,env)),DT[t['buffers'][root]['dtype']]).data for ident,(root,q) in loadmeta.items()};expected=semantic_value(tree,loads);cv=cm.mem.load(Ptr(output,lane*size(DT[t['buffers'][output]['dtype']]),DT[t['buffers'][output]['dtype']])).data;lv=lm.mem.load(Ptr(output,lane*size(DT[t['buffers'][output]['dtype']]),DT[t['buffers'][output]['dtype']])).data
      if not equal_value(expected,cv) or not equal_value(expected,lv):raise ValueError('TIR/C/LLVM value disagreement '+str((probe,lane,expected,cv,lv)))
      checks+=1
    result={'status':'pass','checks':checks,'probes':len(probes),'original_shape_lazy_byte_memory':True,'source_inputs_readonly':True,'spatial_first':True,'scope':'complete source/C/native address and coordinate closure before origin finite byte-value witness; source typed casts/ordered selects and exact LLVM/native helper graph','limits':'finite data, ideal recognized helpers; no all-input/FTZ/NaN-payload/final ISA/physical-cost or original inputs.pt claim'}
    _CACHE[key]=result;return copy.deepcopy(result)
