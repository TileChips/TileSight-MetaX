"""Native value-demand extraction in an explicit loop-free structural domain.

Counts LLVM instruction-equivalent lane work, not final ISA. Coordinate/GEP
work has a separate declared byte-flow projection. Branches are retained and
union-of-reachable-path work is explicitly an assumption, never actual trips.
"""
import json,re,collections
from pathlib import Path
from .static import split_args,UnsupportedSyntax
from .pointwise import COORDINATES,NO_VALUE
from ...execution_ir.schema import PrimitiveWork,SourceRef,Unknown,Expr
TYPE=r'<\d+ x (?:half|float|i\d+)>|ptr(?: addrspace\(\d+\))?|void|double|float|half|i\d+'
REGISTRY=json.loads(Path(__file__).with_name('native_value_registry.json').read_text())
RULES={r['symbol']:r for r in REGISTRY['rules']}
FP={'fadd':'add','fsub':'sub','fmul':'mul','fdiv':'native_div','fneg':'native_neg','frem':'native_frem','fcmp':'native_compare'}
INTEGER={'add','sub','mul','udiv','sdiv','urem','srem','shl','lshr','ashr','and','or','xor','icmp','select','zext','sext','trunc','fptosi','fptoui','sitofp','uitofp'}
CONVERSION={'fptrunc','fpext'}
REPRESENTATION={'bitcast','ptrtoint','inttoptr','addrspacecast','phi','extractelement','insertelement','shufflevector','freeze'}

def type_info(text):
    body=text.split(" = ",1)[-1]
    if body.startswith('select '):
        fields=split_args(body[len('select '):])
        if len(fields)==3:body=fields[1]
    words=re.findall(TYPE,body);rep=next((x for x in words if x!='void' and not x.startswith('ptr')),'i32');m=re.match(r'<(\d+) x (.*)>',rep);width=int(m[1]) if m else 1;scalar=m[2] if m else rep
    dtype={'half':'fp16','float':'fp32','double':'fp64','i1':'bool'}.get(scalar,scalar)
    return dtype,width

def target_registry(by,ll):
    declarations={}
    for line in by['llvm'].payload.splitlines():
        found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
        if found:declarations[found[2]]=(re.findall(TYPE,found[1])[-1],tuple(re.match(TYPE,a).group(0) for a in split_args(found[3]) if a))
    used={c for f in ll['reachable'] for i in f['instructions'] for c in i['callees']};defined={f['symbol'] for f in ll['reachable']}
    for symbol in used-defined:
        # Coordinates and memory/synchronization calls are represented by
        # address, transfer, or sync IR. They are not scalar compute work.
        if symbol in COORDINATES or symbol in NO_VALUE:continue
        rule=RULES.get(symbol)
        if rule is None or declarations.get(symbol)!=(rule['returns'],tuple(rule['arguments'])):raise UnsupportedSyntax('unregistered native value target signature '+symbol)
    return tuple(RULES[k] for k in sorted(used-defined) if k in RULES)

def demands(by,ll,lanes):
    target_registry(by,ll);groups=collections.defaultdict(list);excluded=[];path_unknown=False
    for fn in ll['reachable']:
        # A backedge must not be silently priced as one static occurrence.
        successors={b:set() for b in fn['blocks']}
        for ins in fn['instructions']:successors[ins['block']].update(ins['successors'])
        seen=set();active=set()
        def walk(block):
            if block in active:raise UnsupportedSyntax('native data-dependent/serial CFG loop needs registered macro or explicit domain: '+fn['symbol'])
            if block in seen:return
            active.add(block)
            for child in successors[block]:walk(child)
            active.remove(block);seen.add(block)
        walk(fn['blocks'][0])
        path_unknown |= any(len(i['successors'])>1 for i in fn['instructions'])
        table={i['result']:i for i in fn['instructions'] if i['result']};address=set();stack=[]
        for i in fn['instructions']:
            if i['opcode']=='getelementptr':stack.extend(i['operands'][1:])
            if any(c in COORDINATES for c in i['callees']) and i['result']:stack.append(i['result'])
        while stack:
            key=stack.pop()
            if key in address:continue
            address.add(key)
            if key in table:stack.extend(table[key]['operands'])
        for ins in fn['instructions']:
            op=ins['opcode'];dtype,width=type_info(ins['text']);engine='cuda';flops=0.;category=None
            if ins['result'] in address and op not in set(FP)|CONVERSION:category='address_byte_flow'
            elif op in FP:category=FP[op];flops=1. if op in {'fadd','fsub','fmul'} else 0.
            elif op in CONVERSION:category='native_convert'
            elif op in INTEGER:category='native_'+op
            elif op=='call':
                callee=ins['callees'][0]
                if callee in COORDINATES:category='address_byte_flow'
                elif callee in NO_VALUE:category='memory_or_lifetime'
                elif callee in {f['symbol'] for f in ll['reachable']}:category='helper_call_expanded'
                else:
                    category='native_'+callee.replace('.','_')
                    if callee in {'llvm.exp2.f32','llvm.log.f32','llvm.sqrt.f32','llvm.mxc.rcp.f32','llvm.mxc.rsq.f32'}:engine='sfu';category=callee.split('.')[-2] if callee.startswith('llvm.mxc.') else callee.split('.')[1]
                    if callee.startswith('llvm.fma.'):category='fma';flops=2.
                    rule=RULES[callee];dtype,width=type_info(rule['returns'] if rule['returns']!='void' else rule['arguments'][0])
            elif op in REPRESENTATION:category='representation_relation'
            elif op in {'load','store','getelementptr','alloca','br','ret','fence','unreachable'}:category='memory_control_relation'
            else:raise UnsupportedSyntax('unregistered LLVM value opcode '+op)
            if category in {'address_byte_flow','memory_or_lifetime','helper_call_expanded','representation_relation','memory_control_relation'}:
                excluded.append({'id':fn['symbol']+'/'+ins['id'],'category':category,'reason':'not another scalar math work charge; source address/transfer/CFG/SSA relation retained'})
                continue
            if dtype not in {'fp16','bf16','fp32','fp64','i8','i16','i32','i64','bool'}:raise UnsupportedSyntax('native primitive representation outside registered type domain '+dtype)
            price=dtype if category in {'add','sub','mul','fma'} and dtype in {'fp16','fp32'} else 'fp32'
            groups[(category,dtype,price,engine,flops)].append((fn,ins,width))
    work=[];owner=[]
    for ordinal,((kind,dt,price,engine,flops),items) in enumerate(sorted(groups.items())):
        refs=tuple(SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(ins['line']),'compile_00/jit_00') for f,ins,width in items);count=sum(w for _,_,w in items)
        actual=Unknown('conditional native paths; input values unavailable','nominal union of reachable loop-free paths is an explicit work-envelope projection') if path_unknown else Expr('const','i64',value=count)
        work.append(PrimitiveWork('native_value_'+str(ordinal),kind,dt,price,engine,count,lanes,'sfu_instruction_equivalent' if engine=='sfu' else 'scalar_instruction_equivalent',refs,'one canonical value owner; no source-expression work added','reachable-path envelope' if path_unknown else 'loop-free native static lane count / logical output lanes',actual,flops))
        owner.extend({'source':f['symbol']+'/'+ins['id'],'owner':'scalar_value','demand':work[-1].id,'native_width':width} for f,ins,width in items)
    if not work:raise UnsupportedSyntax('native value work fully eliminated; requires explicit proved value-alias projection')
    return tuple(work),{'count_normalization':'sum retained native lane demand per thread / source per-thread output lanes; frontend source sites never added','covered_value_instructions':owner,'relations_not_charged_as_extra_math':excluded,'path_count':'unknown envelope' if path_unknown else 'static loop-free','not_claimed':['final ISA instruction count','physical address/transaction cost','exact data-dependent path']}


def result_representation(ins):
    """LLVM result type, separate from the operand execution precision."""
    body=ins['text'].split(' = ',1)[-1];op=ins['opcode']
    if op in {'fcmp','icmp'}:
        ty=re.search(r'<(\d+) x ',body);return '<'+ty[1]+' x i1>' if ty else 'i1'
    if op=='select':return re.match(TYPE,split_args(body[7:])[1]).group(0)
    if op in {'bitcast','addrspacecast','ptrtoint','inttoptr','fptrunc','fpext','trunc','zext','sext','fptosi','fptoui','sitofp','uitofp'}:return re.findall(TYPE,body.rsplit(' to ',1)[-1])[0]
    return ins['representation_type']
