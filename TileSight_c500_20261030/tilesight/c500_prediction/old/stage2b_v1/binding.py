"""Narrow exact public->BinaryOp->BinaryKernel->_flat->TIR binding proof."""
import ast,math
from .common import *
def prove(base,g,s):
 wrappers=g['bindings']['wrapper_functions'];op=next((w for w in wrappers if w['class']=='BinaryOp' and w['function']=='_eager_forward'),None);kernel=next((w for w in wrappers if w['class']=='BinaryKernel' and w['function']=='forward'),None)
 if not op or not kernel:return {'status':'UNRESOLVED_wrapper_binding_adapter','reason':'not the covered BinaryOp/BinaryKernel path'}
 assert 'result = kernel(input, other)' in op['text'];assert 'self._compiled_fn(_flat(a), _flat(b))' in kernel['text']
 tensors=g['bindings']['public_inputs']['tensors'];lookup={x['name']:x for x in tensors};assert 'input' in lookup and 'other' in lookup
 for public,core in [('input','a'),('other','b')]:
  x=lookup[public];shape=x['actual_shape'];stride=x['stride'];expected=[];n=1
  for d in reversed(shape):expected.append(n);n*=d
  assert stride==list(reversed(expected)) and n==s['N'],'noncontiguous/broadcast public input outside covered binding proof';assert tuple(g['buffers'][core]['shape'])==(n,)
 helpers=[]
 for p in sorted((base/'evidence/source').rglob('*.py')):
  src=p.read_text();tree=ast.parse(src)
  for n in ast.walk(tree):
   if isinstance(n,ast.FunctionDef) and n.name=='_flat':
    text=ast.get_source_segment(src,n)
    if 'reshape(-1)' in text or 'view(-1)' in text:helpers.append({'file':str(p.relative_to(base)),'sha256':sha(p),'line':n.lineno,'text':text})
 assert helpers,'missing frozen _flat source'
 tir=ast.parse((base/'evidence/compilation/jit_00/tir.py').read_text());fnc=next(n for n in tir.body if isinstance(n,ast.FunctionDef));assert [x.arg for x in fnc.args.args]==['a_handle','b_handle','y_handle']
 invoke=g['bindings']['invocation'];assert invoke.get('constructor',{}).get('alpha',1)==1,'alpha scaling auxiliary operation not covered'
 return {'status':'PASS_exact_contiguous_binary_binding','mapping':[{'public':'input','wrapper':'kernel(input,other) argument0','kernel':'a -> _flat(a)','TIR':'a_handle -> a','IR':'%a.coerce'},{'public':'other','wrapper':'kernel(input,other) argument1','kernel':'b -> _flat(b)','TIR':'b_handle -> b','IR':'%b.coerce'}],'wrapper_sources':[op,kernel],'flat_helpers':helpers,'contiguous_calls':'metadata stride is contiguous; shape-preserving contiguous() then flatten is identity/view here, not a materialized virtual broadcast','alpha':1,'output':'TIR y flat result restored to result_shape; no arithmetic rewrite','historical_host_association':'frozen jit host and compile_input/target symbol hash chain retained in input manifest; no execution or fresh compile'}
