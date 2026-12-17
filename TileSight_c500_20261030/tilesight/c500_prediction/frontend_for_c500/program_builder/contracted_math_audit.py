"""Independent checks of contraction pairs, full source ownership and deltas."""
from dataclasses import replace
from collections import Counter
import hashlib,re

def audit(original,projected,contract,assembly):
    try:
        if hashlib.sha256(assembly.encode()).hexdigest()!=contract['assembly_sha256']:
            raise ValueError('assembly hash mismatch')
        if replace(original,nodes=())!=replace(projected,nodes=()):raise ValueError('non-node IR changed')
        new={n.id:n for n in projected.nodes}
        records={i.source.locator:i for f in original.native_functions for i in f.instructions}
        uses=Counter(x for f in original.native_functions for i in f.instructions for x in i.operands)
        seen=set();expected_delta=Counter();new_fma_refs=set()
        for pair in contract['pairs']:
            mul,add=(records[pair[k]]for k in ('mul_line','add_line'))
            if mul.opcode!='fmul'or add.opcode not in ('fadd','fsub')or mul.result not in add.operands:
                raise ValueError('false contraction pair')
            if uses[mul.result]!=1 or mul.block!=add.block or any(' contract 'not in i.expression_syntax for i in (mul,add)):
                raise ValueError('contraction not one-use/same-block/allowed')
            if mul.representation_type!=add.representation_type:raise ValueError('mixed precision pair')
            width=re.search(r'<(\d+) x ',mul.representation_type);width=int(width[1])if width else 1
            if width!=pair['width']:raise ValueError('vector width mismatch')
            for key in (pair['mul_line'],pair['add_line']):
                if key in seen:raise ValueError('duplicate contracted source')
                seen.add(key);new_fma_refs.add((pair['node'],key))
            expected_delta[('mul',pair['execution_dtype'],pair['pricing_dtype'])]-=width
            expected_delta[({'fadd':'add','fsub':'sub'}[add.opcode],pair['execution_dtype'],pair['pricing_dtype'])]-=width
            expected_delta[('fma',pair['execution_dtype'],pair['pricing_dtype'])]+=width
        actual_delta=Counter()
        for old in original.nodes:
            n=new[old.id]
            if replace(old,primitive_work=())!=replace(n,primitive_work=()):raise ValueError('math/addresses/control changed')
            before=[r.locator for w in old.primitive_work for r in w.source_instructions]
            after=[r.locator for w in n.primitive_work for r in w.source_instructions]
            if Counter(before)!=Counter(after)or len(after)!=len(set(after)):raise ValueError('source lost/duplicated')
            for sign,items in [(-1,old.primitive_work),(1,n.primitive_work)]:
                for w in items:actual_delta[(w.op_class,w.execution_dtype,w.pricing_dtype)]+=sign*w.numerator
            for w in n.primitive_work:
                if w.id.startswith('compiled_contracted_fma_'):
                    if w.op_class!='fma'or w.engine!='cuda'or w.semantic_flops_per_op!=2.:
                        raise ValueError('invalid FMA unit')
                    for r in w.source_instructions:
                        if (n.id,r.locator)not in new_fma_refs:raise ValueError('unrelated FMA source')
        if {k:v for k,v in actual_delta.items()if v}!={k:v for k,v in expected_delta.items()if v}:
            raise ValueError('non-contraction cost work changed')
        if sum(p['width']for p in contract['pairs'])!=contract['fused_scalar_lanes']:
            raise ValueError('contraction total differs')
        # Parse the machine core separately from the frontend's regex scanner.
        active=False;native=Counter()
        for line in assembly.splitlines():
            t=line.strip()
            if t.startswith(('main_kernel:','flat_main_kernel:')):active=True;continue
            if active and t=='endk':break
            if not active or not t or t[0]in'.;':continue
            op=t.split()[0]
            if op in ('fma_f16','fmac_f16','fmak_f16','fmka_f16'):native['fp16']+=1
            if op in ('fma_f32','fmac_f32','fmak_f32','fmka_f32'):native['fp32']+=1
        projected_counts=Counter()
        for n in projected.nodes:
            for w in n.primitive_work:
                if w.op_class=='fma':projected_counts[w.execution_dtype]+=w.numerator
        if native!=projected_counts:raise ValueError('projected FMA count differs from actual machine core')
        return {'status':'pass','pairs':len(contract['pairs']),
                'fused_scalar_lanes':contract['fused_scalar_lanes'],'native_FMA_counts':dict(native),
                'full_source_ownership_retained':True,'all_other_IR_fields_unchanged':True,
                'numeric_parameters_changed':False}
    except (KeyError,ValueError,TypeError)as error:
        return {'status':'failed','error':str(error)}
