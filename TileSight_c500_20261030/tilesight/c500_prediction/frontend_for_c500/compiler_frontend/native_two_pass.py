"""Narrow typed proof for a literal true/false two-entry natural loop.

LLVM can replace an original two-iteration integer counter with a header i1
phi: true on the unique outside edge, false on the backedge. The unchanged
latch tests that phi to revisit the header once, then exit. This rule does not
interpret arbitrary CFG or suppress unrelated counter/structure diagnostics.
"""
import re
from dataclasses import replace
from .native_loop_domains import prove_loop_domains

def prove_two_pass(function):
    report=prove_loop_domains(function)
    if len(report.loops)!=1:raise ValueError('two-pass proof requires exactly one natural loop')
    loop=report.loops[0]
    if loop.status!='unsupported' or loop.proof!='literal counter absent/ambiguous or unsafe recurrence' or len(report.diagnostics)!=1 or report.diagnostics[0].message!=loop.header+': '+loop.proof:raise ValueError('two-pass proof cannot replace other CFG/counter diagnostics')
    instructions=function.instructions;by={b:[i for i in instructions if i.block==b] for b in function.blocks};region=set(loop.blocks)
    if loop.exits!=((loop.latch,next(s for s in by[loop.latch][-1].successors if s not in region)),):raise ValueError('two-pass loop has non-latch/ambiguous exits')
    branch=by[loop.latch][-1];body=branch.expression_syntax.split(' = ',1)[-1]
    m=re.fullmatch(r'br i1 %([\w.$-]+), label %([\w.$-]+), label %([\w.$-]+)',body)
    if not m or m[2]!=loop.header or m[3] in region:raise ValueError('two-pass latch must continue on true directly to header and exit on false')
    defs={i.result:i for i in instructions if i.result};condition=defs.get(m[1])
    if condition is None or condition.block!=loop.header or condition.opcode!='phi' or condition.representation_type!='i1':raise ValueError('two-pass condition is not a dominating header i1 phi')
    text=condition.expression_syntax.split(' = ',1)[-1]
    phi=re.fullmatch(r'phi i1 \[ true, %([\w.$-]+) \], \[ false, %([\w.$-]+) \]',text)
    if not phi or phi[1] in region or phi[2]!=loop.latch:raise ValueError('two-pass flag requires literal true outside and literal false on the exact backedge')
    predecessors={b for b,v in by.items() if loop.header in v[-1].successors}
    if predecessors!={phi[1],loop.latch}:raise ValueError('two-pass header predecessor inventory differs')
    iv=[]
    for i in by[loop.header]:
        if i.opcode!='phi':continue
        match=re.fullmatch(r'phi i(32|64) \[ 0, %'+re.escape(phi[1])+r' \], \[ 1, %'+re.escape(loop.latch)+r' \]',i.expression_syntax.split(' = ',1)[-1])
        if match:iv.append((i,int(match[1])))
    if len(iv)!=1:raise ValueError('two-pass source index 0/1 phi is absent or ambiguous')
    # The generic proof already checked the complete reachable CFG, header
    # domination, unique latch, residual cycles and phi placement. Its only
    # unresolved item was a non-additive literal induction representation.
    proved=replace(loop,induction=iv[0][0].result,integer_bits=iv[0][1],initial=0,step=None,predicate='literal_i1_true_then_false',limit=1,comparison_operand=condition.result,iterations_per_entry=2,status='proved_two_pass_literal_phi',proof='exact predecessor-bound i1 true/outside and false/backedge phi; latch true revisits header, false exits; source integer phi 0/outside and 1/backedge; no other loop exit/cycle')
    return replace(report,loops=(proved,),block_multiplicity_envelope=tuple((b,2 if b in region else 1) for b in function.blocks),status='proved',diagnostics=(),scope='two entered iterations only, literal source indices0/1; entry/path/lane activity remains separately audited')
