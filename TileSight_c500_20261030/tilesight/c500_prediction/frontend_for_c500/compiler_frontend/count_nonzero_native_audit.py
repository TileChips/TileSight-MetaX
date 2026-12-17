"""Independent predicate SSA-edge and native loop/precision/count reconciliation.

Does not import the IR family's primitive collector or assembler. Select value
precision is taken from its value operands, separately from its i1 condition.
"""
import re
from .native_loop_domains import prove_loop_domains
from ..execution_ir.schema import *

from .boolean_native_audit import predicate_spec as _predicate_spec
def predicate_spec(by,ll,dtype):return _predicate_spec(by,ll,dtype,stop_mode='sum')

def check_counts(ir,tiles,all_values):
 fn=ir.native_functions[0];report=prove_loop_domains(fn);weights=dict(report.block_multiplicity_envelope)
 if report.diagnostics or any(not isinstance(v,int) for v in weights.values()):raise ValueError('native multiplicity not proved')
 if (len(report.loops)!=1 or report.loops[0].iterations_per_entry!=8) if tiles>1 else bool(report.loops):raise ValueError('count native source8loop counter mismatch')
 # Predicate, FP32count and int64output activity remain distinct typed facts.
 by={v.result:v for v in fn.instructions if v.result};threads={v.result for v in fn.instructions if 'llvm.mxc.thread.id.x' in v.callees};edges={b:set() for b in fn.blocks};branches=[]
 for ins in fn.instructions:
  edges[ins.block].update(ins.successors)
  if ins.opcode!='br' or len(ins.successors)!=2:continue
  m=re.fullmatch(r'br i1 %([\w.$-]+), label %[\w.$-]+, label %[\w.$-]+',ins.expression_syntax.split(' = ',1)[-1]);cond=by.get(m[1]) if m else None
  match=re.fullmatch(r'icmp eq i32 %([\w.$-]+), 0',cond.expression_syntax.split(' = ',1)[-1]) if cond else None
  if match and match[1] in threads:branches.append(ins)
 if len(branches)!=1:raise ValueError('unique actual output leader predicate absent')
 branch=branches[0]
 def reach(skip):
  seen=set();todo=[fn.blocks[0]]
  while todo:
   b=todo.pop()
   if b in seen:continue
   seen.add(b);todo.extend(v for v in edges[b] if (b,v)!=skip)
  return seen
 leaders=reach(None)-reach((branch.block,branch.successors[0]));wanted='fadd';math_count=0;barriers=0;exchanges=0
 for ins in fn.instructions:
  if set(ins.callees)&{'llvm.maxnum.f32','llvm.minnum.f32'}:raise ValueError('count requires FP32addition, extreme reducer unsupported')
  if ins.opcode==wanted:math_count+=weights[ins.block]*(1 if ins.block in leaders else 256)
  if 'llvm.mxc.barrier' in ins.callees:barriers+=weights[ins.block]
  if set(ins.callees)&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}:exchanges+=weights[ins.block]
 expected_math=24*256*8 if tiles>1 else 22*256+1
 if math_count!=expected_math or barriers!=(56 if tiles>1 else 6) or exchanges!=7*tiles:raise ValueError('actual native conditional/serial/participant counts mismatch '+str((math_count,barriers,exchanges)))
 return {'status':'pass','native_reducer_perCTA':math_count,'barrier_rounds':barriers,'native_exchange_rounds':exchanges,'loop_iterations':[v.iterations_per_entry for v in report.loops],'leader_blocks':sorted(leaders),'scope':'actual literal-loop multiplicity and tx0 branch; carried multi lasthelper/row merge all256threads, source sites and execution count separate'}
