"""Typed, fail-closed literal induction proofs from immutable native IR.

Counts are per *entered native lane loop*. Entry/path activity, lane masks,
math, memory association and barrier collective units remain separate facts.
No files, source execution, operator dispatch, timing or Program inputs.
"""
import re,math
from dataclasses import dataclass
from ..execution_ir.schema import NativeFunction,SourceRef,Unknown,Diagnostic
from .parsers.static import split_args
VERSION='ts-c500.native-loop-domains/1'

@dataclass(frozen=True)
class LoopDomain:
    header: str
    latch: str
    blocks: tuple[str,...]
    exits: tuple[tuple[str,str],...]
    induction: str | None
    integer_bits: int | None
    initial: int | None
    step: int | None
    predicate: str | None
    limit: int | None
    comparison_operand: str | None
    iterations_per_entry: int | Unknown
    actual_entry_activity: Unknown
    sources: tuple[SourceRef,...]
    status: str
    proof: str

@dataclass(frozen=True)
class LoopReport:
    schema: str
    function: str
    loops: tuple[LoopDomain,...]
    block_multiplicity_envelope: tuple[tuple[str,int | Unknown],...]
    status: str
    diagnostics: tuple[Diagnostic,...]
    scope: str

class UnsupportedCounter(ValueError):pass

def _need(ok,message):
    if not ok:raise UnsupportedCounter(message)
def _body(i):return i.expression_syntax.split(' = ',1)[-1]
def _compare(p,a,b):
    return {'eq':a==b,'ne':a!=b,'slt':a<b,'ult':a<b,'sle':a<=b,'ule':a<=b,'sgt':a>b,'ugt':a>b,'sge':a>=b,'uge':a>=b}[p]
def _ceil(a,b):return -(-a//b)
def _integer(value,bits,signed):
    _need(-(1<<(bits-1))<=value<(1<<bits),'literal outside LLVM integer bit width')
    v=value% (1<<bits)
    return v-(1<<bits) if signed and v>=(1<<(bits-1)) else v

def _counter(phi,update,condition,latch_branch,region,pred,dom,by):
    _need(condition.opcode=='icmp' and phi.opcode=='phi' and update.opcode in {'add','sub'} and latch_branch.opcode=='br','counter instruction kind/syntax mismatch')
    cm=re.fullmatch(r'icmp (eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge) i(32|64) %([\w.$-]+), (-?\d+)',_body(condition))
    _need(cm is not None,'latch requires direct literal integer induction comparison')
    predicate,bits,operand,raw_limit=cm[1],int(cm[2]),cm[3],int(cm[4]);signed=not predicate.startswith('u')
    bm=re.fullmatch(r'br i1 %([\w.$-]+), label %([\w.$-]+), label %([\w.$-]+)',_body(latch_branch));_need(bm is not None,'unsupported latch branch')
    _need(tuple(bm.groups()[1:])==latch_branch.successors,'counter branch text/CFG successor mismatch')
    inside=bm[2] in region;_need(inside!=(bm[3] in region),'latch needs one loop successor and one exit')
    if not inside:predicate={'eq':'ne','ne':'eq','ult':'uge','ule':'ugt','ugt':'ule','uge':'ult','slt':'sge','sle':'sgt','sgt':'sle','sge':'slt'}[predicate]
    pm=re.fullmatch(r'phi i'+str(bits)+r' (.*)',_body(phi));_need(pm is not None,'counter phi type mismatch')
    pairs=[]
    for text in split_args(pm[1]):
        m=re.fullmatch(r'\[ ([-\w.%$]+), %([\w.$-]+) \]',text);_need(m is not None,'counter phi incoming syntax');pairs.append((m[1],m[2]))
    _need(len(pairs)==len({b for _,b in pairs}) and {b for _,b in pairs}==pred[phi.block],'phi does not bind exactly its true CFG predecessors')
    outside=[(v,b) for v,b in pairs if b not in region];rec=[(v,b) for v,b in pairs if b in region]
    _need(len(outside)==len(rec)==1 and rec[0]==('%'+update.result,latch_branch.block),'counter needs one constant incoming edge and one exact latch recurrence')
    _need(re.fullmatch(r'-?\d+',outside[0][0]) is not None,'dynamic initial counter requires another proof')
    um=re.fullmatch(r'(add|sub)((?: nsw| nuw)*) i'+str(bits)+r' %'+re.escape(phi.result)+r', (-?\d+)',_body(update));_need(um is not None,'counter update is not a literal additive recurrence')
    _need(um[1]==update.opcode,'recurrence opcode/syntax mismatch')
    _need(update.block in dom[latch_branch.block] and condition.block in dom[latch_branch.block],'counter update/condition does not dominate latch')
    _need(phi.block in dom[update.block] and update.block in dom[condition.block] if operand==update.result else phi.block in dom[condition.block],'comparison uses an undominated counter')
    for a,b in ((phi,update),(update,condition) if operand==update.result else (phi,condition),(condition,latch_branch)):
        if a.block==b.block:_need(by[a.block].index(a)<by[b.block].index(b),'counter definition occurs after its use')
    _need(operand in {phi.result,update.result},'condition does not use the counter or its direct update')
    _need(phi.representation_type==update.representation_type=='i'+str(bits) and condition.representation_type=='i1','counter LLVM result types differ from explicit syntax')
    start=_integer(int(outside[0][0]),bits,signed);limit=_integer(raw_limit,bits,signed);constant=_integer(int(um[3]),bits,True);step=constant*(-1 if um[1]=='sub' else 1);_need(step!=0,'zero counter step')
    observed=start+(step if operand==update.result else 0)
    if predicate=='ne':
        distance=limit-observed;_need(distance*step>=0 and distance%step==0,'equality exit not reached monotonically without wrap');count=distance//step+1
    elif predicate in {'ult','ule','slt','sle'} and step>0:count=max(0,_ceil(limit+int(predicate.endswith('le'))-observed,step))+1
    elif predicate in {'ugt','uge','sgt','sge'} and step<0:count=max(0,_ceil(observed-(limit-int(predicate.endswith('ge'))),-step))+1
    else:raise UnsupportedCounter('unsupported counter direction or equality continuation')
    lo=-(1<<(bits-1)) if signed else 0;hi=(1<<(bits-1))-1 if signed else (1<<bits)-1;last=start+count*step
    _need(count>0 and min(start,last)>=lo and max(start,last)<=hi,'counter may wrap before or at exit')
    # Independent arithmetic endpoint witnesses guard the closed-form count.
    _need(not _compare(predicate,observed+(count-1)*step,limit),'last latch does not exit')
    if count>1:_need(_compare(predicate,observed+(count-2)*step,limit),'counter exits earlier than claimed')
    before=(min(start,start+(count-1)*step),max(start,start+(count-1)*step));modulus=1<<bits
    unsigned_before=tuple(v%modulus for v in before)
    if signed and before[0]<0<=before[1]:unsigned_before=(0,modulus-1)
    if 'nuw' in um[2]:
        raw_const=int(um[3])%modulus
        _need(max(unsigned_before)+raw_const<modulus if um[1]=='add' else min(unsigned_before)>=raw_const,'nuw recurrence can be poison')
    if 'nsw' in um[2]:
        if signed:signed_before=before
        else:
            _need((before[0]<(1<<(bits-1)))==(before[1]<(1<<(bits-1))),'nsw unsigned range crosses sign boundary')
            signed_before=tuple(v-modulus if v>=(1<<(bits-1)) else v for v in before)
        true_step=constant*(-1 if um[1]=='sub' else 1)
        _need(min(signed_before)+true_step>=-(1<<(bits-1)) and max(signed_before)+true_step<(1<<(bits-1)),'nsw recurrence can be poison')
    return bits,start,step,predicate,limit,operand,count


def prove_loop_domains(function:NativeFunction)->LoopReport:
    if not isinstance(function,NativeFunction):raise TypeError('typed NativeFunction required')
    diagnostics=[];loops=[];unknown=Unknown('native loop entry/path activity is not proved by an induction counter','requires source/control/participation audit before actual work or collective accounting')
    def fail(message):diagnostics.append(Diagnostic('NATIVE_LOOP_DOMAIN_GAP','error',message,(),'blocks complete native instruction multiplicity'))
    graph={b:set() for b in function.blocks};pred={b:set() for b in graph};by={b:[] for b in graph};defs={i.result:i for i in function.instructions if i.result}
    try:
        _need(bool(graph) and len(graph)==len(function.blocks),'empty or duplicate native blocks')
        _need(not set(defs)&set(function.parameters),'native SSA redefines a formal parameter')
        _need(len(defs)==sum(i.result is not None for i in function.instructions),'ambiguous native SSA results')
        for i in function.instructions:
            _need(i.block in graph and set(i.successors)<=set(graph),'native CFG reference missing');by[i.block].append(i);graph[i.block].update(i.successors)
        for b,ss in graph.items():
            terminators={'br','ret','unreachable','switch','indirectbr','invoke','callbr','resume','catchswitch','catchret','cleanupret'}
            _need(by[b] and by[b][-1].opcode in {'br','ret','unreachable'} and all(not i.successors and i.opcode not in terminators for i in by[b][:-1]),'unterminated block or misplaced terminator')
            non_phi_seen=False
            for ins in by[b]:
                if ins.opcode=='phi':_need(not non_phi_seen,'phi must precede every non-phi instruction in its block')
                else:non_phi_seen=True
            terminator=by[b][-1]
            if terminator.opcode=='br':
                labels=tuple(re.findall(r'label %([\w.$-]+)',_body(terminator)))
                _need(labels==terminator.successors and len(labels) in {1,2},'branch text/CFG edges mismatch')
            else:_need(not terminator.successors,'terminal node has CFG successor')
            for s in ss:pred[s].add(b)
        entry=function.blocks[0];reachable=set();pending=[entry]
        while pending:
            b=pending.pop()
            if b in reachable:continue
            reachable.add(b);pending.extend(graph[b])
        _need(reachable==set(graph),'unreachable blocks need explicit exclusion evidence')
        dom={b:({b} if b==entry else set(graph)) for b in graph};changed=True
        while changed:
            changed=False
            for b in graph:
                if b==entry:continue
                _need(bool(pred[b]),'reachable block lacks predecessor');new={b}|set.intersection(*(dom[p] for p in pred[b]))
                if new!=dom[b]:dom[b]=new;changed=True
        back={(s,h) for s in graph for h in graph[s] if h in dom[s]}
        # All residual cycles must be accounted for. No irreducible CFG is
        # silently treated as loop-free work.
        seen=set();active=set()
        def visit(b):
            _need(b not in active,'irreducible/unaccounted native cycle')
            if b in seen:return
            active.add(b)
            for s in graph[b]:
                if (b,s) not in back:visit(s)
            active.remove(b);seen.add(b)
        visit(entry)
        regions=[]
        for latch,header in sorted(back):
            region={header,latch};todo=[latch] if latch!=header else []
            while todo:
                b=todo.pop()
                for p in pred[b]-region:
                    region.add(p)
                    if p!=header:todo.append(p)
            exits=tuple(sorted((b,s) for b in region for s in graph[b]-region));sources=tuple(i.source for b in function.blocks if b in region for i in by[b] if i.opcode in {'br','phi','icmp','add','sub'})
            try:
                _need(sum(h==header for _,h in back)==1,'multiple latches require another recurrence proof')
                _need(exits and all(b==latch for b,s in exits),'non-latch early exit changes body multiplicity')
                _need(all(header in dom[b] for b in region),'loop header does not dominate its natural region')
                branch=by[latch][-1];bm=re.fullmatch(r'br i1 %([\w.$-]+), label %([\w.$-]+), label %([\w.$-]+)',_body(branch));_need(bm is not None and bm[1] in defs,'latch condition missing');condition=defs[bm[1]];candidates=[]
                for phi in by[header]:
                    if phi.opcode!='phi':continue
                    for update in function.instructions:
                        if update.opcode not in {'add','sub'}:continue
                        try:proof=_counter(phi,update,condition,branch,region,pred,dom,by);candidates.append((phi,proof))
                        except UnsupportedCounter:pass
                _need(len(candidates)==1,'literal counter absent/ambiguous or unsafe recurrence')
                phi,(bits,start,step,predicate,limit,operand,count)=candidates[0]
                loops.append(LoopDomain(header,latch,tuple(b for b in function.blocks if b in region),exits,phi.result,bits,start,step,predicate,limit,operand,count,unknown,sources,'proved_counter_per_entry','single-latch literal recurrence, exact phi predecessors, update/compare dominance, one latch exit, monotone typed interval/no poison, last/prior latch arithmetic witnesses'))
            except UnsupportedCounter as error:
                loops.append(LoopDomain(header,latch,tuple(sorted(region)),exits,None,None,None,None,None,None,None,Unknown(str(error),'native loop body multiplicity unproved'),unknown,sources,'unsupported',str(error)));fail(header+': '+str(error))
            regions.append(region)
        for a in regions:
            for b in regions:_need(not(a&b) or a<=b or b<=a,'overlapping nonnested native loop regions')
        counts=[]
        for b in function.blocks:
            containing=[l for l in loops if b in l.blocks]
            counts.append((b,math.prod(l.iterations_per_entry for l in containing) if all(type(l.iterations_per_entry)==int for l in containing) else Unknown('enclosing loop multiplicity unproved','cannot count this block as a single definition site')))
    except (UnsupportedCounter,KeyError,IndexError,TypeError,RecursionError) as error:
        fail(type(error).__name__+': '+str(error));counts=[(b,Unknown('CFG/counter proof incomplete','instruction multiplicity unavailable')) for b in function.blocks]
    return LoopReport(VERSION,function.symbol,tuple(loops),tuple(counts),'counter_domains_proved' if not diagnostics else 'partial',tuple(diagnostics),'per entered native lane loop; union of reachable paths only. Not a complete case audit, actual execution count, mask, memory or CTA barrier proof.')
