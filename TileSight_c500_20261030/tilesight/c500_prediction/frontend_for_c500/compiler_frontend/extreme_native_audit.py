"""Native output activity and fully-unrolled extreme count normalization."""
import re
from .native_loop_domains import prove_loop_domains
from ..execution_ir.schema import Unknown

def check_native_counts(ir,tiles,minimum):
 fn=ir.native_functions[0];proof=prove_loop_domains(fn);weights=dict(proof.block_multiplicity_envelope)
 if proof.diagnostics or any(isinstance(v,Unknown) for v in weights.values()):raise ValueError('unknown native induction/multiplicity')
 if proof.loops:raise ValueError('registered extreme target macro is fully unrolled, unexpected native loop')
 by={i.result:i for i in fn.instructions if i.result};thread={i.result for i in fn.instructions if 'llvm.mxc.thread.id.x' in i.callees};edges={b:set() for b in fn.blocks};leaders=set();matches=[]
 for ins in fn.instructions:
  edges[ins.block].update(ins.successors)
  if ins.opcode!='br' or len(ins.successors)!=2:continue
  m=re.fullmatch(r'br i1 %([\w.$-]+), label %[\w.$-]+, label %[\w.$-]+',ins.expression_syntax.split(' = ',1)[-1])
  if not m or m[1] not in by:continue
  cm=re.fullmatch(r'icmp eq i32 %([\w.$-]+), 0',by[m[1]].expression_syntax.split(' = ',1)[-1])
  if cm and cm[1] in thread:matches.append(ins)
 if len(matches)!=1:raise ValueError('unique native tx0 output predicate not proved')
 branch=matches[0]
 def reach(skip):
  seen=set();todo=[fn.blocks[0]]
  while todo:
   b=todo.pop()
   if b in seen:continue
   seen.add(b);todo.extend(v for v in edges[b] if (b,v)!=skip)
  return seen
 leaders=reach(None)-reach((branch.block,branch.successors[0]));counts={'maxnum':0,'minnum':0,'fneg':0,'fadd':0,'fmul':0}
 for ins in fn.instructions:
  key='maxnum' if 'llvm.maxnum.f32' in ins.callees else 'minnum' if 'llvm.minnum.f32' in ins.callees else ins.opcode
  if key not in counts:continue
  if ins.representation_type!='float':raise ValueError('unexpected extreme native math type')
  counts[key]+=weights[ins.block]*(1 if ins.block in leaders else 256)
 expected={'maxnum':5889*tiles+(tiles if tiles>1 and not minimum else 0),'minnum':tiles if tiles>1 and minimum else 0,'fneg':(16*256+1)*tiles if minimum else 0,'fadd':0,'fmul':0}
 if counts!=expected:raise ValueError('source/native active dynamic math conflict '+repr((counts,expected)))
 bars=sum('llvm.mxc.barrier' in i.callees for i in fn.instructions);calls=sum(bool(set(i.callees)&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}) for i in fn.instructions)
 if bars!=(48 if tiles==8 else 5) or calls!=7*tiles:raise ValueError('native source-site / serial-execution normalization conflict')
 return {'status':'pass','native_per_CTA':counts,'native_barrier_sites':bars,'native_exchange_sites':calls,'source_tiles':tiles,'leader_blocks':sorted(leaders),'scope':'complete native typed graph plus explicit tx0dominance and full unroll/source normalization; math/participants/collective round units separate, no targettiming'}
