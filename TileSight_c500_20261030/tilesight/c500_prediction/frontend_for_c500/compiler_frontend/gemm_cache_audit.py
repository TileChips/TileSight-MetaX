"""Independent MACA vector-address and whole-Program cache audit.

Affine CTA/K coefficients are proved syntactically. All local thread/vector
addresses are enumerated, rather than inferring reuse from timing or sizes.
The original multi-source evidence auditor remains a required upstream gate.
"""
import ast
import hashlib
import json
import math
import operator
import re

RULE = 'c500.gemm.tile-cache/1'
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.RShift: operator.rshift, ast.BitAnd: operator.and_, ast.FloorDiv: operator.floordiv,
       ast.Mod: operator.mod}


def _raw_address(text, tensor, vector):
    token = '*(%s*)(%s + ' % (vector, tensor)
    if text.count(token) != 1:
        raise ValueError('one global vector site required: ' + tensor)
    start = text.index(token) + len(token)
    depth = 0
    for pos in range(start, len(text)):
        c = text[pos]
        if c == '(':
            depth += 1
        elif c == ')':
            if depth == 0:
                expr = text[start:pos]
                for name, alias in [('blockIdx.x', 'bx'), ('blockIdx.y', 'by'), ('threadIdx.x', 'tx')]:
                    expr = expr.replace('(int)' + name, alias)
                return ast.parse(expr.strip(), mode='eval').body
            depth -= 1
    raise ValueError('unclosed address')


def _eval(node, env):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    raise ValueError('unsupported source address expression')


def _affine(node):
    """Return exact CTA/K coefficients and axis-free residual syntax."""
    axes = ('bx', 'by', 'kk')
    if isinstance(node, ast.Name) and node.id in axes:
        return tuple(int(node.id == a) for a in axes), ast.Constant(0)
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    if not names.intersection(axes):
        _eval(node, {'tx': 0, 'i_1': 0, 'i_2': 0})
        return (0, 0, 0), node
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        a, ra = _affine(node.left); b, rb = _affine(node.right)
        sign = 1 if isinstance(node.op, ast.Add) else -1
        return tuple(x + sign * y for x, y in zip(a, b)), ast.BinOp(ra, node.op, rb)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for factor, rest in ((node.left, node.right), (node.right, node.left)):
            if isinstance(factor, ast.Constant) and type(factor.value) is int:
                a, r = _affine(rest)
                return tuple(x * factor.value for x in a), ast.BinOp(factor, ast.Mult(), r)
    raise ValueError('non-affine CTA/K address outside admitted rule')


def _ir_eval(e, env):
    if e['op'] == 'const':
        return e['value']
    if e['op'] == 'symbol':
        return env[e['symbol']]
    f = {'add': operator.add, 'mul': operator.mul, 'shift_right': operator.rshift,
         'bit_and': operator.and_, 'floordiv': operator.floordiv, 'mod': operator.mod}.get(e['op'])
    if f is None or len(e['args']) != 2:
        raise ValueError('unsupported IR address')
    return f(*(_ir_eval(x, env) for x in e['args']))


def audit_cache_sources(maca, ir, plan):
    from ..execution_ir.schema import encode
    digest = hashlib.sha256(json.dumps(encode(ir), sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if plan['schema'] != RULE or plan['source_ir_sha256'] != digest or not plan['original_only']:
        raise ValueError('plan/IR identity mismatch')
    if plan['numeric_cost_changes'] is not False:
        raise ValueError('cache source mapping cannot change numeric costs')
    if len(re.findall(r'\bif\s*\(', maca)) != 2 or maca.count('if (((bool)1 & (bool)1))') != 2:
        raise ValueError('unproved global predicates')
    for t in ('a', 'b', 'c'):
        if ('__restrict__ ' + t) not in maca:
            raise ValueError('missing distinct buffer contract')
    bounds = {v: int(n) for v, n in re.findall(r'for \(int (\w+) = 0; \1 < (\d+); \+\+\1\)', maca)}
    if bounds.get('kk') != plan['k_tiles'] or bounds.get('i_1') != 2 or bounds.get('i_2') != 2:
        raise ValueError('source vector/K domains changed')
    stage = ir.stages[0]
    if [v.value for v in stage.grid] != plan['grid'] or [v.value for v in stage.block] != plan['block']:
        raise ValueError('launch identity changed')
    if plan['block'] != [256, 1, 1] or plan['grid'][2] != 1:
        raise ValueError('unsupported launch domain')
    rows = []
    for ident, tensor, axes, vector, local, width in (
        ('load_matrix_a', 'a', ['by', 'k_loop'], 'uint4', 'i_1', 8),
        ('load_matrix_b', 'b', ['bx', 'k_loop'], 'uint4', None, 8),
        ('store_matrix', 'c', ['by', 'bx'], 'uint2', 'i_2', 4),
    ):
        s = plan['accesses'][ident]
        if s['tensor'] != tensor or s['work_axes'] != axes or s['access_id'] != ident:
            raise ValueError('wrong tensor or projection')
        tile = s['tile_shape']; shape = s['tensor_shape']
        if s['valid_shape'] != tile or s['element_bytes'] != 2. or s['transaction_bytes'] != math.prod(tile) * 2 or s['allocation_bytes'] != s['transaction_bytes']:
            raise ValueError('mask/transaction/allocation mismatch')
        b = next(b for b in ir.buffers if b.id == tensor)
        if [v.value for v in b.shape] != shape or [v.value for v in b.strides] != [shape[1], 1] or b.alias_of is not None:
            raise ValueError('tensor shape/stride/alias mismatch')
        expr = _raw_address(maca, tensor, vector)
        coefficients, residual = _affine(expr)
        tr, tc = tile
        expected = (0, tr * shape[1], tc) if tensor == 'a' else (tr * shape[1], 0, tc) if tensor == 'b' else (tc, tr * shape[1], 0)
        if coefficients != expected:
            raise ValueError('source CTA/K coefficients disagree with tile projection')
        node = next(n for n in ir.nodes if n.id == ident)
        address = encode(node.destination_address if tensor == 'c' else node.address)
        if s['address'] != address or address['mask']['op'] != 'const' or address['mask']['value'] is not True:
            raise ValueError('plan address/mask changed')
        offsets = []
        for tx in range(256):
            for i in range(bounds[local] if local else 1):
                env = {'tx': tx, 'i_1': i if local == 'i_1' else 0, 'i_2': i if local == 'i_2' else 0, 'bx': 0, 'by': 0, 'kk': 0}
                base = _eval(residual, env)
                # Check all corners after symbolic proof, independently of the plan's IR address.
                for bx, by, kk in ((0, 0, 0), (plan['grid'][0]-1, plan['grid'][1]-1, plan['k_tiles']-1)):
                    env.update(bx=bx, by=by, kk=kk)
                    if _ir_eval(address['byte_offset'], env) != 2 * _eval(expr, env):
                        raise ValueError('raw MACA and IR address disagree')
                offsets.extend(base + lane for lane in range(width))
        expected_offsets = {r * shape[1] + c for r in range(tr) for c in range(tc)}
        if len(offsets) != len(set(offsets)) or set(offsets) != expected_offsets:
            raise ValueError('thread/vector address coverage is not a dense bijection')
        if tensor == 'a' and (plan['grid'][1]*tr != shape[0] or plan['k_tiles']*tc != shape[1]):
            raise ValueError('A out-of-bounds or incomplete domain')
        if tensor == 'b' and (plan['grid'][0]*tr != shape[0] or plan['k_tiles']*tc != shape[1]):
            raise ValueError('B out-of-bounds or incomplete domain')
        if tensor == 'c' and (plan['grid'][1]*tr != shape[0] or plan['grid'][0]*tc != shape[1]):
            raise ValueError('C out-of-bounds or incomplete domain')
        rows.append({'op': ident, 'tensor': tensor, 'work_axes': axes,
                     'source_coefficients_bx_by_kk': coefficients,
                     'unique_elements_per_request': len(offsets), 'logical_bytes': len(offsets)*2,
                     'source_address': ast.unparse(expr), 'full_tile_bijection': True})
    if set(plan['accesses']) != {x['op'] for x in rows}:
        raise ValueError('extra or missing cache site')
    return {'status': 'pass', 'schema': RULE, 'source_sha256': hashlib.sha256(maca.encode()).hexdigest(),
            'source_ir_sha256': digest, 'accesses': rows,
            'dispatch_scope': 'source launch extents; official x-fast/lockstep static scheduling is a model assumption',
            'physical_cacheline_or_hardware_hit_certification': False}


def audit_cache_program(original, candidate, plan):
    from tilesight import program_to_snapshot
    old = json.loads(json.dumps(program_to_snapshot(original)))
    new = json.loads(json.dumps(program_to_snapshot(candidate)))
    old_sites = {s.path: s.op for s in original.op_sites()}
    new_sites = {s.path: s.op for s in candidate.op_sites()}
    if set(old_sites) != set(new_sites):
        raise ValueError('operation paths changed')
    from dataclasses import replace
    from tilesight.modeling.program.contract import Load, Store, Sequence, Loop
    seen = set()
    for path, op in new_sites.items():
        if isinstance(op, (Load, Store)) and 'global' in (op.source, op.destination):
            s = plan['accesses'][op.op_id]; a = op.access
            if a is None or a.tensor != s['tensor'] or list(a.index_map.work_axes) != s['work_axes'] or list(a.tile_shape) != s['tile_shape'] or list(a.effective_shape) != s['valid_shape'] or list(a.tensor_shape) != s['tensor_shape'] or a.element_bytes != s['element_bytes'] or a.executed_bytes != s['transaction_bytes'] or a.effective_allocation_bytes != s['allocation_bytes'] or a.access_id != s['access_id']:
                raise ValueError('Program TileAccess differs from audited plan')
            seen.add(op.op_id)
        elif getattr(op, 'access', None) != getattr(old_sites[path], 'access', None):
            raise ValueError('non-global access changed')
    if seen != set(plan['accesses']):
        raise ValueError('cache sites incomplete')
    def strip(node):
        if isinstance(node, (Load, Store)) and node.op_id in seen:
            original_bytes = next(op.bytes for op in old_sites.values() if op.op_id == node.op_id)
            return replace(node, access=None, bytes=original_bytes)
        if isinstance(node, Sequence):
            return replace(node, children=tuple(strip(c) for c in node.children))
        if isinstance(node, Loop):
            return replace(node, body=strip(node.body), prologue=strip(node.prologue), epilogue=strip(node.epilogue))
        return node
    launch = candidate.launches[0]; meta = dict(launch.metadata)
    if meta.pop('cache_channel', None) != RULE:
        raise ValueError('missing explicit cache opt-in')
    stripped = replace(candidate, launches=(replace(launch, body=strip(launch.body), metadata=meta),))
    if json.loads(json.dumps(program_to_snapshot(stripped))) != old:
        raise ValueError('non-cache Program semantics changed')
    return {'status': 'pass', 'sites': sorted(seen), 'whole_program_unchanged_after_removing_access_and_opt_in': True,
            'source_audit_required_separately': True, 'numeric_cost_changes': False}
