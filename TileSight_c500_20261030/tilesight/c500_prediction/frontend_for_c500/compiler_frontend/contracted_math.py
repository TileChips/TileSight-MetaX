"""Qualified, non-timing contract for actual backend mul/add contraction.

Full original execution IR remains authoritative. The contract describes only
one work projection; it does not assign native throughput or remove packing.
"""
from collections import Counter
import hashlib,json,re
from ..execution_ir.schema import encode

RULE='native.compiled_fma_contraction/1'

def ir_digest(ir):
    return hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def make_contract(ir,assembly,machine_proof):
    if len(ir.native_functions)!=1 or len(ir.native_functions[0].blocks)!=1:
        return {'status':'not_applicable','reason':'requires one loop-free native SSA block'}
    if not machine_proof.get('executable_sections_direct_bytes_equal'):
        raise ValueError('actual executable-section byte proof required')
    cmds=machine_proof['commands']
    asmsha=hashlib.sha256(assembly.encode()).hexdigest()
    if any(x['exit_code']!=0 for x in cmds) or cmds[0]['output_sha256']!=asmsha:
        raise ValueError('assembly compiler/hash proof mismatch')
    if '-ffp-contract=fast'not in cmds[0]['argv'] or '-fmad=true'not in cmds[0]['argv']:
        raise ValueError('compiler contraction policy not admitted')
    start=re.search(r'(?m)^(?:main_kernel|flat_main_kernel):[ \t]*(?:;[^\n]*)?$',assembly)
    if not start:raise ValueError('kernel assembly entry absent')
    body=assembly[start.end():].split('\n\tendk',1)[0]
    if re.search(r'(?m)^\s*bra\w*\s',body):
        return {'status':'not_applicable','reason':'native branch activity outside contraction-only domain'}
    fn=ir.native_functions[0];table={i.result:i for i in fn.instructions if i.result}
    uses=Counter(x for i in fn.instructions for x in i.operands)
    owners={r.locator:(n.id,w.execution_dtype,w.pricing_dtype)for n in ir.nodes for w in n.primitive_work for r in w.source_instructions}
    pairs=[];used=set()
    for add in fn.instructions:
        if add.opcode not in ('fadd','fsub')or ' contract 'not in add.expression_syntax:continue
        for operand in add.operands:
            mul=table.get(operand)
            if not mul or mul.opcode!='fmul'or uses[operand]!=1 or ' contract 'not in mul.expression_syntax:continue
            left=owners.get(mul.source.locator);right=owners.get(add.source.locator)
            if left is None or left!=right or mul.block!=add.block:continue
            if left[1]not in ('fp16','fp32'):continue
            if mul.representation_type!=add.representation_type:continue
            keys=(mul.source.locator,add.source.locator)
            if any(x in used for x in keys):continue
            width=re.search(r'<(\d+) x ',mul.expression_syntax)
            pairs.append({'node':left[0],'mul_line':keys[0],'add_line':keys[1],
                'mul_id':mul.id,'add_id':add.id,'add_opcode':add.opcode,
                'execution_dtype':left[1],'pricing_dtype':left[2],
                'width':int(width[1])if width else 1})
            used.update(keys);break
    if not pairs:return {'status':'not_applicable','reason':'no uniquely used contract mul/add pair'}
    expected=Counter()
    for n in ir.nodes:
        for w in n.primitive_work:
            if w.op_class=='fma':expected[w.execution_dtype]+=w.numerator
    for p in pairs:expected[p['execution_dtype']]+=p['width']
    native=Counter()
    for m in re.finditer(r'(?m)^\s*(?:fma|fmac|fmak|fmka)_(f16|f32)\s+([^\n]+)',body):
        dt={'f16':'fp16','f32':'fp32'}[m[1]]
        if dt=='fp16'and not re.match(r'[rs]\d+_(?:lo|hi),',m[2]):
            return {'status':'not_applicable','reason':'unqualified packed half FMA issue width'}
        native[dt]+=1
    if expected!=native:
        return {'status':'not_applicable','reason':'backend FMA count needs additional expansion/CSE mapping',
                'source_expected':dict(expected),'native_observed':dict(native)}
    return {'schema':'ts-c500.compiled-fma-contract/1','rule':RULE,'status':'qualified',
        'execution_ir_sha256':ir_digest(ir),'assembly_sha256':asmsha,
        'original_binary_sha256':machine_proof['original_binary_sha256'],
        'executable_sections':machine_proof['executable_sections'],
        'pairs':pairs,'fused_scalar_lanes':sum(x['width']for x in pairs),
        'native_FMA_counts':dict(native),'numeric_costs_changed':False,
        'scope':'one native block and no machine branches; uniquely used contract mul/add only; all other original work retained'}
