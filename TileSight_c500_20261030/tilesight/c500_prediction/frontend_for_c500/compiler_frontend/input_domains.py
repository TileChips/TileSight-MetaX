"""Pinned historical input-generator contracts; never load tensor payloads.

The admitted worker revisions were read as source, not imported. The range is
a non-timing workload contract, including dtype rounding, not an observation
of regenerated samples or a claim of arbitrary-input native certification.
"""
import ast
import hashlib
import json
import re
from ..execution_ir.input_domains import SCHEMA, RULE, ir_digest, check_contract

WORKERS = {
    '47211799184431391ddb39e85f921bb121f2d2a5af6dd1f5132a53784735d407',
    '7d638c758c95f2245c19c91c014d511350cd19a6a9f5df8a2928c4d1260b0289',
}
GENERATOR_AST = 'e4e352d85d03322c9160f5aa56a0e8126a0d3f8aeb4eef3e08c49aebfeb7410d'


def _payload(bundle, ident):
    a = bundle.artifact(ident)
    raw = a.payload if isinstance(a.payload, str) else json.dumps(a.payload)
    return a, raw


def _interval(text):
    m = re.fullmatch(r'uniform\[([-+0-9.]+),([-+0-9.]+)\)', text)
    if not m:
        raise ValueError('input distribution not an admitted finite uniform interval')
    return float(m[1]), float(m[2])


def _source_protocol(bundle):
    worker, text = _payload(bundle, 'frozen_source')
    actual = hashlib.sha256(text.encode()).hexdigest()
    if worker.receipt.sha256 != actual or actual not in WORKERS:
        raise ValueError('input-generator source is not a pinned admitted revision')
    tree = ast.parse(text)
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'spec']
    if len(loops) != 1 or hashlib.sha256(ast.dump(loops[0], include_attributes=False).encode()).hexdigest() != GENERATOR_AST:
        raise ValueError('input generator range/conversion protocol changed')
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'uniform']
    wanted = ast.parse('def uniform(shape,g,lo,hi):return torch.rand(shape,generator=g)*(hi-lo)+lo').body[0]
    if len(funcs) != 1 or ast.dump(funcs[0], include_attributes=False) != ast.dump(wanted, include_attributes=False):
        raise ValueError('uniform generator arithmetic differs')
    return worker


def create_input_domain(bundle, ir):
    _source_protocol(bundle)
    artifact = bundle.artifact('inputs')
    data = json.loads(artifact.payload) if isinstance(artifact.payload, str) else artifact.payload
    distributions = data['distribution']
    tensors = {v['name']: v for v in data['tensors']}
    buffers = {b.id: b for b in ir.buffers}
    ranges = []
    for bind in ir.stages[0].bindings:
        b = buffers[bind.actual]
        public = buffers.get(b.alias_of)
        if public is None or public.identity != 'public_input':
            continue
        name = next((name for name in tensors if public.id == 'public_' + name), None)
        if name is None:
            raise ValueError('public tensor name not matched through admitted ABI alias')
        if name == 'input':
            descriptor = distributions.get('base', distributions.get('primary'))
        else:
            descriptor = distributions.get(name)
        if descriptor is None:
            raise ValueError('no range evidence for input tensor')
        lo, hi = _interval(descriptor)
        # These source revisions explicitly implement only these two generator
        # modes for the admitted scalar pointwise expressions. No general
        # inferred input distribution or per-case override is accepted.
        if (lo, hi) not in {(-1., 1.), (.5, 1.5)}:
            raise ValueError('range requires another generator qualification')
        ranges.append({'parameter_position': bind.position, 'kernel_buffer': b.id,
                       'public_buffer': public.id, 'tensor': name, 'dtype': b.storage_dtype,
                       'lower': lo, 'upper': hi, 'finite': True,
                       'basis': 'archived uniform generation, conservatively closed after exact endpoint dtype rounding'})
    contract = {'schema': SCHEMA, 'rule': RULE, 'execution_ir_sha256': ir_digest(ir),
                'source_pins': {key: bundle.artifact(key).receipt.sha256
                                for key in ('llvm', 'inputs', 'frozen_source', 'compile_input', 'host')},
                'ranges': ranges, 'scope': 'explicit original input domain; no arbitrary-value or final ISA claim'}
    check_contract(ir, contract)
    return contract


def audit_input_domain(bundle, ir, contract):
    """Evidence-side check, separate from Program projection/constructor.

    Rechecks actual source bytes and each interval against the archived input
    record. It never trusts a caller's branch list or exclusion count.
    """
    try:
        check_contract(ir, contract)
        _source_protocol(bundle)
        for key, expected in contract['source_pins'].items():
            item = bundle.artifact(key)
            if item.receipt.sha256 != expected:
                raise ValueError('domain source identity mismatch: ' + key)
        a = bundle.artifact('inputs')
        inputs = json.loads(a.payload) if isinstance(a.payload, str) else a.payload
        names = {v['name']: v for v in inputs['tensors']}
        for interval in contract['ranges']:
            name = interval['tensor']
            if name not in names or interval['public_buffer'] != 'public_' + name:
                raise ValueError('domain tensor binding differs from archived inputs')
            dist = inputs['distribution']
            description = dist.get('base', dist.get('primary')) if name == 'input' else dist.get(name)
            bounds = re.findall(r'[-+]?(?:\d*\.)?\d+', description or '')
            if len(bounds) != 2 or [interval['lower'], interval['upper']] != list(map(float, bounds)):
                raise ValueError('domain range differs from archived input distribution')
            dtype = names[name]['actual_dtype'].replace('torch.', '')
            if {'float16': 'fp16', 'bfloat16': 'bf16'}.get(dtype) != interval['dtype']:
                raise ValueError('domain dtype differs from actual tensor')
        if len(contract['ranges']) != len(names):
            raise ValueError('domain omitted an actual input')
        return {'status': 'pass', 'rule': RULE, 'source_pins': contract['source_pins'],
                'full_ir_unchanged': True, 'input_tensor_payload_read': False,
                'scope': 'finite archived generator contract and ABI; not exact original sample values'}
    except (ValueError, KeyError, TypeError) as error:
        return {'status': 'failed', 'errors': [str(error)]}
