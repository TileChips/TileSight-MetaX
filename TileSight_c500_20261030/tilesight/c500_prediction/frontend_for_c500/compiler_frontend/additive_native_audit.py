"""Native literal-loop and active-output arithmetic normalization proof.

Reuses existing typed induction proofs. Per-entered-lane counts, conditional
leader activity and scalar vector lanes remain separate multiplicities.
"""
import re
from .native_loop_domains import prove_loop_domains
from ..execution_ir.schema import Unknown

def check_native_counts(ir,columns,slots,mean):
 fn=ir.native_functions[0];report=prove_loop_domains(fn);weights=dict(report.block_multiplicity_envelope)
 if report.diagnostics or any(isinstance(v,Unknown) for v in weights.values()):raise ValueError('unproved native loop multiplicity '+str(report))
 if slots and any(not isinstance(v.iterations_per_entry,int) for v in report.loops):raise ValueError('unknown native input loop count')
 by={v.result:v for v in fn.instructions if v.result};thread={v.result for v in fn.instructions if 'llvm.mxc.thread.id.x' in v.callees};leaders=set()
 if not slots:
  branches=[v for v in fn.instructions if v.opcode=='br' and len(v.successors)==2];matches=[]
  for br in branches:
   body=br.expression_syntax.split(' = ',1)[-1];m=re.fullmatch(r'br i1 %([\w.$-]+), label %[\w.$-]+, label %[\w.$-]+',body)
   if not m or m[1] not in by:continue
   cmp=by[m[1]];cm=re.fullmatch(r'icmp eq i32 %([\w.$-]+), 0',cmp.expression_syntax.split(' = ',1)[-1])
   if cm and cm[1] in thread:matches.append(br)
  if len(matches)!=1:raise ValueError('native single tx0 branch not proved')
  branch=matches[0];edges={b:set() for b in fn.blocks}
  for ins in fn.instructions:edges[ins.block].update(ins.successors)
  def reachable(skip):
   seen=set();todo=[fn.blocks[0]]
   while todo:
    b=todo.pop()
    if b in seen:continue
    seen.add(b);todo.extend(c for c in edges[b] if (b,c)!=skip)
   return seen
  leaders=reachable(None)-reachable((branch.block,branch.successors[0]))
  if not leaders:raise ValueError('native tx0-only output region absent')
 counts={'fadd':0,'fmul':0}
 for ins in fn.instructions:
  if ins.opcode not in counts:continue
  ty=ins.representation_type;m=re.fullmatch(r'<(\d+) x float>',ty);width=int(m[1]) if m else 1
  if ty!='float' and m is None:raise ValueError('unexpected native arithmetic representation '+ty)
  counts[ins.opcode]+=weights[ins.block]*width*(1 if ins.block in leaders else 256)
 expected_add=(columns//256+8+1+8)*256 if slots else (16+7)*256+1
 expected_mul=(256 if slots else 1) if mean else 0
 if counts!={'fadd':expected_add,'fmul':expected_mul}:raise ValueError('source/native dynamic arithmetic normalization conflict '+repr((counts,expected_add,expected_mul)))
 return {'status':'pass','native_per_CTA':counts,'loop_proofs':[{'iterations_per_entry':v.iterations_per_entry,'step':v.step,'limit':v.limit,'proof':v.proof} for v in report.loops],'leader_blocks':sorted(leaders),'scope':'perenteredlane induction envelope + independently proved tx0 region + scalar/vector representation; no timing fitted and no whole ISA interpreter'}
