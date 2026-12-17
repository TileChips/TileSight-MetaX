"""Independent native-work reconciliation, separate from extraction/grouping.

Re-reads the admitted LLVM and exact target signature registry. Each native
instruction is either an explicit relation or has one and only one primitive
owner. This certifies this loop-free accounting policy, not final ISA costs.
"""
import re,json,collections
from pathlib import Path
from .parsers.static import split_args
from ..execution_ir.schema import Unknown,Expr
RULES={r['symbol']:r for r in json.loads(Path(__file__).parent.joinpath('parsers/native_value_registry.json').read_text())['rules']}
TYPE=r'<\d+ x (?:half|float|i\d+)>|ptr(?: addrspace\(\d+\))?|void|double|float|half|i\d+'
COORD={'llvm.mxc.block.id.x','llvm.mxc.block.id.y','llvm.mxc.block.id.z','llvm.mxc.thread.id.x','llvm.mxc.dispatch.ptr','llvm.mxc.implicitarg.ptr'}
MEMORY={'llvm.lifetime.start.p5','llvm.lifetime.end.p5','llvm.memcpy.p1.p3.i64','llvm.memcpy.p3.p1.i64','llvm.memcpy.p3.p4.i64'}


def representation(text):
    body=text.split(' = ',1)[-1]
    if body.startswith('select '):body=split_args(body[7:])[1]
    typ=next((x for x in re.findall(TYPE,body) if x!='void' and not x.startswith('ptr')),'i32')
    v=re.fullmatch(r'<(\d+) x (.*)>',typ);width=int(v[1]) if v else 1;scalar=v[2] if v else typ
    return {'half':'fp16','float':'fp32','double':'fp64','i1':'bool'}.get(scalar,scalar),width


def check_native_work(by,ll,node,lanes,conditional_override=False):
    errors=[];expected={};relations=[];conditional=bool(conditional_override);defined={f['symbol'] for f in ll['reachable']}
    decl={}
    for text in by['llvm'].payload.splitlines():
        m=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',text)
        if m:decl[m[2]]=(re.findall(TYPE,m[1])[-1],tuple(re.match(TYPE,a).group(0) for a in split_args(m[3]) if a))
    for f in ll['reachable']:
        table={x['result']:x for x in f['instructions'] if x['result']};address=set()
        def ancestors(symbol):
            if symbol in address:return
            address.add(symbol)
            for p in table.get(symbol,{}).get('operands',()):ancestors(p)
        for ins in f['instructions']:
            if ins['opcode']=='getelementptr':
                for symbol in ins['operands'][1:]:ancestors(symbol)
            if set(ins['callees'])&COORD and ins['result']:ancestors(ins['result'])
        graph={b:set() for b in f['blocks']}
        for ins in f['instructions']:graph[ins['block']].update(ins['successors']);conditional|=len(ins['successors'])>1
        pending=set(graph)
        while pending:
            leaves={b for b in pending if not graph[b]&pending}
            if not leaves:raise ValueError('native serial/cyclic CFG not covered by loop-free accounting')
            pending-=leaves
        for ins in f['instructions']:
            op=ins['opcode'];dt,width=representation(ins['text']);kind=None;engine='cuda';flops=0.
            float_names={'fadd':'add','fsub':'sub','fmul':'mul','fdiv':'native_div','fneg':'native_neg','frem':'native_frem','fcmp':'native_compare'}
            if ins['result'] in address and op not in {*float_names,'fptrunc','fpext'}:relations.append(ins['line']);continue
            if op in float_names:kind=float_names[op];flops=float(op in {'fadd','fsub','fmul'})
            elif op in {'fptrunc','fpext'}:kind='native_convert'
            elif op in {'add','sub','mul','udiv','sdiv','urem','srem','shl','lshr','ashr','and','or','xor','icmp','select','zext','sext','trunc','fptosi','fptoui','sitofp','uitofp'}:kind='native_'+op
            elif op=='call':
                symbol=ins['callees'][0]
                if symbol in COORD|MEMORY|defined:relations.append(ins['line']);continue
                r=RULES.get(symbol)
                if not r or decl.get(symbol)!=(r['returns'],tuple(r['arguments'])):raise ValueError('unreviewed target signature '+symbol)
                if r['target']!='mxc-metax-macahca/xcore1000' or r['compiler']!='TileLang0.1.13+maca.gitee99db66/LLVM19.1.3':raise ValueError('wrong native rule target/version')
                kind='native_'+symbol.replace('.','_');dt,width=representation(r['returns'] if r['returns']!='void' else r['arguments'][0])
                if symbol in {'llvm.exp2.f32','llvm.log.f32','llvm.sqrt.f32','llvm.mxc.rcp.f32','llvm.mxc.rsq.f32'}:engine='sfu';kind=symbol.split('.')[-2] if symbol.startswith('llvm.mxc.') else symbol.split('.')[1]
                if symbol.startswith('llvm.fma.'):kind='fma';flops=2.
            elif op in {'bitcast','ptrtoint','inttoptr','addrspacecast','phi','extractelement','insertelement','shufflevector','freeze','load','store','getelementptr','alloca','br','ret','fence','unreachable'}:relations.append(ins['line']);continue
            else:raise ValueError('uncovered native opcode '+op)
            price=dt if kind in {'add','sub','mul','fma'} and dt in {'fp16','fp32'} else 'fp32'
            expected[str(ins['line'])]=(kind,dt,price,engine,flops,width)
    owners=collections.Counter();observed={}
    for work in node.primitive_work:
        if work.denominator!=lanes:errors.append(work.id+': logical lane denominator')
        total=0
        for ref in work.source_instructions:
            owners[ref.locator]+=1
            if ref.artifact_id!=by['llvm'].id or ref.sha256!=by['llvm'].receipt.sha256:errors.append(work.id+': source identity')
            actual=expected.get(ref.locator)
            if actual is None:errors.append(work.id+': non-value source '+ref.locator);continue
            if (work.op_class,work.execution_dtype,work.pricing_dtype,work.engine,work.semantic_flops_per_op)!=actual[:5]:errors.append(work.id+': native category/type/engine/semantic FLOPs')
            total+=actual[5]
        if total!=work.numerator:errors.append(work.id+': native lane count')
        if work.unit!=('sfu_instruction_equivalent' if work.engine=='sfu' else 'scalar_instruction_equivalent'):errors.append(work.id+': count unit')
        if conditional:
            if not isinstance(work.actual_count,Unknown) or not work.actual_count.reason or work.path_policy!='reachable-path envelope':errors.append(work.id+': conditional actual count must be unknown')
        elif not isinstance(work.actual_count,Expr) or work.actual_count.op!='const' or work.actual_count.value!=total or work.path_policy!='loop-free native static lane count / logical output lanes':errors.append(work.id+': static actual count/policy')
    if set(owners)!=set(expected) or any(n!=1 for n in owners.values()):errors.append('native coverage is not a bijection; missing/duplicate/unowned value instructions')
    conditional|=bool(conditional_override)
    # Recheck after the optional independent source-policy flag: the override
    # only preserves an already audited external branch policy when the native
    # partition view omits branch nodes for value accounting.
    for work in node.primitive_work:
        if conditional_override and (not isinstance(work.actual_count,Unknown) or not work.actual_count.reason or work.path_policy!='reachable-path envelope'):
            if work.id+': conditional override without explicit unknown envelope' not in errors:errors.append(work.id+': conditional override without explicit unknown envelope')
    return {'status':'partial' if errors else 'pass','errors':errors,'value_instruction_sites':len(expected),'explicit_relation_sites':len(relations),'count_scope':'LLVM lane instruction-equivalents / source logical lanes; no final ISA/physical transactions claim','conditional_actual_path':'unknown, declared reachable envelope' if conditional else 'loop-free'}
