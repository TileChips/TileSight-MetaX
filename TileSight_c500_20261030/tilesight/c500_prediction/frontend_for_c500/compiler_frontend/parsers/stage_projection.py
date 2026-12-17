"""Non-executing, line-preserving views of a jointly selected launch.

The original bundle/hash remains the identity. These are parser input views,
never rewritten historical files or replacement EvidenceBundle artifacts.
"""
import ast,re
from .static import tir_model,maca_model,host_model,name,UnsupportedSyntax
from .launch_regions import tir_launch_regions,c_kernel_definitions,host_call_bindings

def models(bundle,selection):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});core=selection.core
 source=by['tir'].payload;tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef));regions=tir_launch_regions(source);selected=[r for r in regions if r.start_line==core.tir_start_line and r.end_line==core.tir_end_line]
 if len(selected)!=1:raise UnsupportedSyntax('selected TIR region identity drift')
 keep=set(range(core.tir_start_line,core.tir_end_line+1))
 for n in fn.body:
  if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and name(n.value.func).endswith('.match_buffer'):keep.update(range(n.lineno,n.end_lineno+1))
 # Keep original header/decorator/PrimFunc identity and direct buffer binds;
 # blank other launch statements while preserving every retained line.
 keep.update(range(1,fn.body[0].lineno));text='\n'.join(line if i in keep else''for i,line in enumerate(source.splitlines(),1))+'\n';t=tir_model(text)
 definitions=[d for d in c_kernel_definitions(by['compile_input'].payload)if d.symbol==core.symbol]
 if len(definitions)!=1:raise UnsupportedSyntax('selected C definition identity drift')
 d=definitions[0];csource='\n'*(d.line-1)+d.source;m=maca_model(csource);call=host_call_bindings(by['host'].payload,m['symbol'],m['parameters']);public=tuple((v[1],int(v[2]))for v in re.finditer(r'int32_t (\w+)_handle_type_index = \(\(\(TVMFFIAny\*\)args\)\[(\d+)\].type_index\)',by['host'].payload));h={'public_order':public,'bindings':call['bindings'],'launch_integers':tuple(enumerate(call['launch_integers'],len(m['parameters'])))};ll=core.native;r=by['actual_config'].payload['resources']
 if t['grid']!=core.grid or t['block']!=core.block or m['threads']!=math_product(core.block):raise UnsupportedSyntax('parser projection launch drift')
 return(by,t,m,h,ll,r),{'TIR':text,'MACA':csource,'nature':'line-preserving static parser projection; original source identities and full stage association remain required','core':core.symbol,'excluded_stages':tuple(s.symbol for s in selection.stages if s.symbol!=core.symbol)}

def math_product(xs):
 import math
 return math.prod(xs)
