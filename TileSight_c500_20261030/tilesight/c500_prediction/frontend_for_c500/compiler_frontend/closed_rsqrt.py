"""Whole public MACA3.5.3.20 rsqrtf6value DAG, no standalone target ISA claim.

SDK mc_math_func_rsqrtf + public device rsqrtf mapping. Typed constants,
shared branch predicate, def-use and sole escape checked. LLVM multiplication
operand commutation is the sole additional allowed algebraic normalization.
Ideal public-helper value in bounded witnesses is not a device ULP/FTZ claim.
"""
import re
from .closed_sqrt import normalized,SSA
PATTERN='''%cmp = fcmp contract olt float %x, 0x39B0000000000000
%scale = select contract i1 %cmp, float 0x4630000000000000, float 1.000000e+00
%scaled = fmul contract float %scale, %x
%rescale = select contract i1 %cmp, float 0x4310000000000000, float 1.000000e+00
%r = tail call contract float @llvm.mxc.rsq.f32(float %scaled)
%result = fmul contract float %rescale, %r'''
ROWS={a[1:]:normalized(b) for a,b in (line.split(' = ',1) for line in PATTERN.splitlines())}
def match_helpers(fn):
 by={i['result']:i for i in fn['instructions'] if i['result']};out=[]
 def attempt(output,commute):
  mapping={};used=set()
  def compare(p,a):
   a=a.removeprefix('%')
   if p in mapping:
    if mapping[p]!=a:raise ValueError('rsqrt shared operand differs')
    return
   mapping[p]=a
   if p=='x':return
   if a not in by:raise ValueError('missing rsqrt input')
   body=normalized(by[a]['text'].split(' = ',1)[-1]);want=ROWS[p]
   if p=='scaled' and commute:want='fmul float %x, %scale'
   if SSA.sub('%SSA',body)!=SSA.sub('%SSA',want):raise ValueError('rsqrt typed operator/constant/predicate differs')
   used.add(a)
   for q,v in zip(SSA.findall(want),SSA.findall(body)):compare(q[1:],v)
  compare('result',output)
  if len(used)!=6 or len(set(mapping.values()))!=7:raise ValueError('rsqrt DAG merged/missing')
  for ins in fn['instructions']:
   if ins['result'] in used:continue
   refs={v[1:] for v in SSA.findall(ins['text'].split(' = ',1)[-1])}
   if refs&used-{output}:raise ValueError('internal rsqrt value escapes macro')
  return {'rule':'maca3.5.3.20.public_rsqrtf.closed/1','input':mapping['x'],'output':output,'covered_ssa':tuple(sorted(used)),'scope':'whole public6value helper; ideal bounded semantics, target rsq not registered in isolation'}
 for ins in fn['instructions']:
  if ins['opcode']!='fmul':continue
  for commute in (False,True):
   try:result=attempt(ins['result'],commute)
   except ValueError:continue
   out.append(result);break
 covered={v for m in out for v in m['covered_ssa']}
 if any('llvm.mxc.rsq.f32' in i['callees'] and i['result'] not in covered for i in fn['instructions']):raise ValueError('rsq outside complete public rsqrtf helper')
 return out
