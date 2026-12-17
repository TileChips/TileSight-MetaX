"""IR/config-only projection: two contracted operations become one FMA issue."""
from dataclasses import replace
from collections import defaultdict
import hashlib,json
from ..execution_ir.schema import Expr,PrimitiveWork,encode
from ..execution_ir.validation import validate_ir
RULE='native.compiled_fma_contraction/1'

def ir_digest(ir):
    return hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def project(ir,contract):
    if contract.get('status')!='qualified'or contract.get('rule')!=RULE:
        raise ValueError('qualified compiled contraction contract required')
    if contract['execution_ir_sha256']!=ir_digest(ir)or contract.get('numeric_costs_changed')is not False:
        raise ValueError('contraction IR identity/cost boundary differs')
    nodes=[]
    for node in ir.nodes:
        pairs=[x for x in contract['pairs']if x['node']==node.id]
        if not pairs:nodes.append(node);continue
        removal={line:p['width']for p in pairs for line in (p['mul_line'],p['add_line'])}
        refs={r.locator:r for w in node.primitive_work for r in w.source_instructions}
        if len(removal)!=2*len(pairs)or not set(removal)<=set(refs):raise ValueError('duplicate/missing contraction source')
        work=[]
        for w in node.primitive_work:
            kept=tuple(r for r in w.source_instructions if r.locator not in removal)
            numerator=w.numerator-sum(removal[r.locator]for r in w.source_instructions if r.locator in removal)
            if numerator<0:raise ValueError('negative projected work')
            if numerator:
                work.append(replace(w,numerator=numerator,source_instructions=kept,
                                    actual_count=Expr('const','i64',value=numerator)))
        groups=defaultdict(list)
        for p in pairs:groups[(p['execution_dtype'],p['pricing_dtype'])].append(p)
        for ordinal,((dt,price),items)in enumerate(sorted(groups.items())):
            numerator=sum(x['width']for x in items)
            sources=tuple(refs[line]for p in items for line in (p['mul_line'],p['add_line']))
            denominator=next(w.denominator for w in node.primitive_work)
            work.append(PrimitiveWork('compiled_contracted_fma_'+str(ordinal),'fma',dt,price,'cuda',numerator,
                denominator,'scalar_instruction_equivalent',sources,
                'two original contract SSA operations owned by one actual native FMA issue; no extra expression charge',
                RULE,Expr('const','i64',value=numerator),2.))
        nodes.append(replace(node,primitive_work=tuple(work)))
    projected=replace(ir,nodes=tuple(nodes))
    validate_ir(projected)
    return projected
