"""Independent target SSA normalization for exact two-input sub/mul paths only."""
import re,ast,math
from .common import *

def audit(g,s,review):
 tree=ast.parse(s['store_expr'],mode='eval').body
 if not(isinstance(tree,ast.BinOp) and isinstance(tree.op,(ast.Sub,ast.Mult)) and isinstance(tree.left,ast.Subscript) and isinstance(tree.right,ast.Subscript)):
  return {'status':'UNRESOLVED_normalization_adapter_not_implemented','reason':'not the independently covered direct sub/mul source expression'}
 f='sub' if isinstance(tree.op,ast.Sub) else 'mul';functions=g['IR']['functions'];assert len(functions)==1;fun=functions[0]
 if fun['has_CFG']:return {'status':'UNRESOLVED_CFG_dynamic_count','reason':'normalization requires path/loop domains'}
 nodes={n['id']:n for n in fun['nodes']};stores=[n for n in fun['nodes'] if n['text'].startswith('store ')];live=set()
 def anc(k):
  if k in live:return
  live.add(k)
  for u in nodes.get(k,{}).get('uses',[]):anc(u)
 for n in stores:anc(n['id'])
 roots=[n for n in fun['nodes'] if n['id'] in live and n['text'].startswith('f'+f+' ')];lanes=sum(int(m[1]) if (m:=re.search(r'<(\d+) x half>',n['text'])) else 1 for n in roots);assert lanes*s['threads']==s['tile'],'target arithmetic lane count differs'
 names=[fn(tree.left.value),fn(tree.right.value)];handles=['%'+s['input_aliases'][x]+'.coerce' for x in names]
 for n in roots:
  assert len(n['uses'])==2
  actual=[nodes[u]['input_handles'] for u in n['uses']];assert actual==[[h] for h in handles],'ordered native operands differ'
 d=s['output_dtype'];promotes=[n for n in fun['nodes'] if n['id'] in live and re.search(r'^bitcast i32 .* to float',n['text'])];rounds=[n for n in fun['nodes'] if n['id'] in live and re.search(r'^add i32 .*32767',n['text'])]
 if d=='bf16':assert len(promotes)*s['threads']==2*s['tile'] and len(rounds)*s['threads']==s['tile'],'BF16 live promotions/RNE multiplicity differs'
 else:assert d=='fp16' and not promotes and not rounds and all('half' in n['text'] for n in roots)
 other=[n for n in fun['nodes'] if n['id'] in live and re.match(r'^f(add|sub|mul|div|neg) ',n['text']) and n not in roots];assert not other,'unaccounted native floating work'
 return {'status':'PASS_direct_binary_target_SSA_normalization','operation':f,'storage_dtype':d,'arithmetic_dtype':'fp32' if d=='bf16' else 'fp16','scalar_math_per_CTA':lanes*s['threads'],'input_promotions_per_CTA':len(promotes)*s['threads'],'output_RNE_per_CTA':len(rounds)*s['threads'],'target_roots':[{'id':n['id'],'file':n['file'],'line':n['line'],'sha256':n['sha256'],'ordered_input_handles':handles} for n in roots],'source_work_aggregate':review['source_counts'],'vector_lanes_not_physical_instructions':True,'count_policy':'native-scalar-normalized-v1, data math/normalized conversions; integer packing separately disclosed','scope':'live target SSA arithmetic and BF16 RNE/widen paths, scalar lane counts; not final hardware issue/packing instruction cost'}
