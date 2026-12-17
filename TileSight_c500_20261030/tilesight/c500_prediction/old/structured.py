"""Pure AST/LLVM-text extraction. Values remain expressions when not literals."""
import ast
from collections import Counter
from pathlib import Path
import re
from .workflow import sha

def dotted(n):
 if isinstance(n,ast.Name):return n.id
 if isinstance(n,ast.Attribute):return dotted(n.value)+'.'+n.attr
 return ''

def literal(n):
 try:return {'value':ast.literal_eval(n),'certainty':'literal'}
 except (ValueError,TypeError,SyntaxError):return {'value':None,'expression':ast.unparse(n),'certainty':'unknown_symbolic'}

def extract_tir(path,base):
 tree=ast.parse(path.read_text());facts=[];digest=sha(path)
 def add(name,value,node,kind='static_parse'):
  facts.append({'name':name,'value':value,'kind':kind,'source':str(path.relative_to(base)),'location':{'line':node.lineno,'end_line':getattr(node,'end_lineno',node.lineno)},'sha256':digest,'method':'python_ast_no_execution'})
 for n in ast.walk(tree):
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   v=n.value
   if isinstance(v,ast.Call) and dotted(v.func) in ('T.match_buffer','T.alloc_buffer','T.sblock_alloc_buffer'):
    name=ast.unparse(n.targets[0] if isinstance(n,ast.Assign) else n.target)
    match=dotted(v.func)=='T.match_buffer';args=v.args
    shape_pos=1 if match else 0;dtype_pos=2 if match else 1
    value={'buffer':name,'operation':dotted(v.func),'shape':literal(args[shape_pos]) if len(args)>shape_pos else {'value':None,'certainty':'missing'},'dtype':literal(args[dtype_pos]) if len(args)>dtype_pos else {'value':None,'certainty':'missing'},'keywords':{k.arg:literal(k.value) for k in v.keywords},'handle':ast.unparse(args[0]) if match and args else None}
    add('tir.buffer_descriptor',value,n)
  if isinstance(n,ast.For):
   v=n.iter
   add('tir.loop_descriptor',{'variable':ast.unparse(n.target),'iterator':ast.unparse(v),'call':dotted(v.func) if isinstance(v,ast.Call) else None,'arguments':[literal(a) for a in v.args] if isinstance(v,ast.Call) else [],'keywords':{k.arg:literal(k.value) for k in v.keywords} if isinstance(v,ast.Call) else {}},n)
  if isinstance(n,ast.Call):
   fn=dotted(n.func)
   if fn in ('T.region','T.copy','T.gemm','T.reduce','T.tvm_storage_sync') or 'allreduce' in fn.lower() or 'shuffle' in fn.lower():
    mode=literal(n.args[1]) if fn=='T.region' and len(n.args)>1 else None
    add('tir.memory_or_collective',{'operation':fn,'arguments':[ast.unparse(a) for a in n.args],'region_mode':mode,'direction':'read' if mode and mode['value']==1 else 'write' if mode and mode['value']==2 else 'unknown_or_operation_defined'},n)
   if fn in ('T.Cast','T.cast','T.exp','T.log','T.sqrt','T.rsqrt','T.sigmoid','T.if_then_else'):
    add('tir.math_call',{'function':fn,'arguments':[ast.unparse(a) for a in n.args]},n)
  if isinstance(n,ast.Subscript) and isinstance(n.ctx,ast.Store):
   add('tir.direct_store',{'buffer':ast.unparse(n.value),'index':ast.unparse(n.slice)},n)
  if isinstance(n,ast.BinOp):
   add('tir.arithmetic_expression',{'operator':type(n.op).__name__,'expression':ast.unparse(n),'note':'source AST site, not dynamic instruction count or final fusion'},n)
 if not any(f['name']=='tir.buffer_descriptor' for f in facts):raise ValueError('No TIR buffers recognized: '+str(path))
 return facts

def extract_ir(path,base):
 facts=[];digest=sha(path);function=None;counts=Counter()
 for line,text in enumerate(path.read_text().splitlines(),1):
  if text.startswith('define '):
   m=re.search(r'@([^ (]+)',text);function=m[1] if m else 'unknown'
  m=re.match(r'\s*(?:%[^=]+\s*=\s*)?(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fpext|fptrunc|fptosi|fptoui|sitofp|uitofp|load|store|atomicrmw|cmpxchg|fence|alloca|getelementptr)\b(.*)',text)
  if m:
   counts[(function,m[1])]+=1
   if m[1] in ('fpext','fptrunc','fptosi','fptoui','sitofp','uitofp'):
    facts.append({'name':'llvm.precision_conversion','value':{'function':function,'opcode':m[1],'operands_and_types':m[2].strip()},'kind':'static_parse','method':'llvm_text_opcode_parse','source':str(path.relative_to(base)),'location':{'line':line},'sha256':digest})
 return {'facts':facts,'opcode_sites':[{'function':f,'opcode':op,'static_sites':n} for (f,op),n in sorted(counts.items(),key=lambda x:str(x[0]))],'scope':'IR sites only; not dynamic work counts, hardware instructions or final ISA fusion'}
