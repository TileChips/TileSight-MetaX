"""Scalar native billing with independently proved literal CFG multiplicities.

Complete native IR stays untouched. Only a pricing view omits control edges
AFTER proving every conditional branch is a literal-loop latch. Static type/
category parsing is reused, each instruction gets its proven block multiplicity
once. This is an LLVM lane-equivalent policy, not final ISA or device timing.
"""
from dataclasses import replace
from .native_loop_domains import prove_loop_domains
from .parsers.value_work import demands,type_info
from ..execution_ir.schema import *
POLICY='proved literal native loop lane count / logical output lanes'
def function(by,fn):
 return NativeFunction(fn['symbol'],fn['parameters'],tuple(fn['blocks']),tuple(NativeInstruction(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(i['line']),'compile_00/jit_00')) for i in fn['instructions']),fn['symbol'])
def proof(by,ll,conditional_branches=()):
 fn=ll['reachable'][0];p=prove_loop_domains(function(by,fn));weights=dict(p.block_multiplicity_envelope)
 if p.diagnostics or any(type(v)!=int or v<1 for v in weights.values()):raise ValueError('known positive literal native block multiplicities required')
 latches={v.latch for v in p.loops};branches={i['id'] for i in fn['instructions'] if len(i['successors'])>1 and i['block'] not in latches}
 if branches!=set(conditional_branches):raise ValueError('non-literal-loop conditional path requires exact registered branch evidence')
 return p,weights
def demands_literal(by,ll,parts,lanes,conditional_branches=()):
 p,weights=proof(by,ll,conditional_branches);fn=ll['reachable'][0];part={**fn,'instructions':[i for i in parts if i['opcode']!='br']};work,receipt=demands(by,{**ll,'reachable':[part]},lanes);byline={str(i['line']):i for i in parts};out=[]
 for w in work:
  count=sum(type_info(byline[v.locator]['text'])[1]*weights[byline[v.locator]['block']] for v in w.source_instructions)
  if conditional_branches:out.append(replace(w,numerator=count,actual_count=Unknown('conditional compiler blocks have value-independent thread masks but exact per-lane issued native count is not simulated','charged work uses the complete reachable conditional-block envelope; exact source mask and branch predicates remain in IR'),path_policy='reachable-path envelope'))
  else:out.append(replace(w,numerator=count,actual_count=Expr('const','i64',value=count),path_policy=POLICY))
 return tuple(out),{'literal_loops':[(v.induction,v.iterations_per_entry,v.step) for v in p.loops],'block_multiplicity':weights,'scope':'unique weighted native lane-equivalents, no extra source-loop multiplier; exact conditional guard facts stay in native/IR, and only the admitted owner charges the complete reachable-block envelope' if conditional_branches else 'unique weighted native lane-equivalents, no extra source-loop multiplier; control retained in original native and execution IR'}
