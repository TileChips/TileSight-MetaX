"""Evidence-derived dense, full-tile GEMM cache identities (no cost inputs).

This is an explicit opt-in plan. It does not alter the execution IR or remove
repeated requests. The separate source auditor must admit a plan before use.
"""
import hashlib
import json
import math
from ..execution_ir.schema import encode

RULE = 'c500.gemm.tile-cache/1'


def constant(expr):
    if expr.op != 'const' or type(expr.value) is not int or expr.value <= 0:
        raise ValueError('positive literal extent required')
    return expr.value


def make_cache_plan(ir):
    if len(ir.stages) != 1:
        raise ValueError('one core stage required')
    buffers = {b.id: b for b in ir.buffers}
    nodes = {n.id: n for n in ir.nodes}
    domains = {d.id: d for d in ir.domains}
    shapes = {}
    for name in ('a', 'b', 'c', 'a_shared_1', 'b_shared_1'):
        b = buffers[name]
        if b.alias_of is not None or b.storage_dtype != 'fp16':
            raise ValueError('distinct FP16 buffers required')
        shape = tuple(constant(x) for x in b.shape)
        if len(shape) != 2 or tuple(constant(x) for x in b.strides) != (shape[1], 1):
            raise ValueError('dense row-major two-dimensional storage required')
        shapes[name] = shape
    m, k = shapes['a']; n, kb = shapes['b']
    bm, bk = shapes['a_shared_1']; bn, bkb = shapes['b_shared_1']
    stage = ir.stages[0]
    grid = tuple(x.value for x in stage.grid)
    block = tuple(x.value for x in stage.block)
    kt = constant(domains[nodes['k_loop'].domain].extent)
    if (kb, bkb, shapes['c'], grid, block) != (k, bk, (m, n), (n // bn, m // bm, 1), (256, 1, 1)):
        raise ValueError('incompatible dense GEMM geometry')
    if m % bm or n % bn or k != kt * bk:
        raise ValueError('partial tiles and padding are outside this rule')
    entries = {}
    for ident, tensor, axes, tile in (
        ('load_matrix_a', 'a', ('by', 'k_loop'), (bm, bk)),
        ('load_matrix_b', 'b', ('bx', 'k_loop'), (bn, bk)),
        ('store_matrix', 'c', ('by', 'bx'), (bm, bn)),
    ):
        node = nodes[ident]
        addr = node.destination_address if tensor == 'c' else node.address
        if addr.buffer != tensor or addr.space != 'global' or addr.mask.op != 'const' or addr.mask.value is not True:
            raise ValueError('full unmasked global address required')
        if node.condition is not None:
            raise ValueError('conditional cache access unsupported')
        if not node.work or node.work.unit != 'bytes':
            raise ValueError('issued-byte evidence required')
        executions = constant(node.work.actual_executions)
        if node.work.incorporated_domains or executions != math.prod(constant(domains[d].extent) for d in node.work.domains):
            raise ValueError('issued domains not independently closed')
        if tensor != 'c' and nodes['k_loop'].domain not in node.work.domains:
            raise ValueError('missing K repetition in source work')
        # IR actual_executions includes the complete K domain. TileAccess is
        # owned by the Program Load *inside* k_loop, hence one K tile here.
        repetitions = kt if tensor != 'c' else 1
        if executions % repetitions:
            raise ValueError('fractional per-tile work')
        issued = executions // repetitions * constant(node.work.per_invocation)
        if issued != math.prod(tile) * 2:
            raise ValueError('issued vector bytes differ from dense tile')
        entries[ident] = {'tensor': tensor, 'work_axes': list(axes),
            'tile_shape': list(tile), 'valid_shape': list(tile),
            'tensor_shape': list(shapes[tensor]), 'element_bytes': 2.,
            'transaction_bytes': float(issued), 'allocation_bytes': float(issued),
            'access_id': ident, 'address': encode(addr),
            'sources': encode(node.sources)}
    return {'schema': RULE, 'case': ir.case_id,
        'source_ir_sha256': hashlib.sha256(json.dumps(encode(ir), sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'grid': list(grid), 'block': list(block), 'k_tiles': kt,
        'accesses': entries, 'original_only': True,
        'scope': 'tile-atomic identities, logical issued bytes; no physical line/set/coalescer certificate',
        'dispatch': 'official static waves, x-fast work coordinates, lockstep declared program order',
        'numeric_cost_changes': False}
