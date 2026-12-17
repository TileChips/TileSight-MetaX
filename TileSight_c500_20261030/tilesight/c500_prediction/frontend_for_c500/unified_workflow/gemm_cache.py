"""Opt-in consumption of source-audited GEMM TileAccess metadata.

No target data or front-end dependency. All other cost policies are retained.
"""
from dataclasses import replace
from tilesight.modeling.program.contract import Load, Store, TileAccess

RULE = 'c500.gemm.tile-cache/1'


def cache_configuration(program, arch, options, context):
    if len(program.launches) != 1 or dict(program.launches[0].metadata).get('cache_channel') != RULE:
        raise ValueError('unknown cache channel')
    expected = {'load_matrix_a': ('a', ('by', 'k_loop')),
                'load_matrix_b': ('b', ('bx', 'k_loop')),
                'store_matrix': ('c', ('by', 'bx'))}
    paths = set(); seen = set()
    for site in program.op_sites():
        op = site.op
        if not isinstance(op, (Load, Store)) or 'global' not in (op.source, op.destination):
            continue
        s = op.access
        if op.op_id not in expected or op.op_id in seen or not isinstance(s, TileAccess):
            raise ValueError('global cache access missing or ambiguous')
        tensor, axes = expected[op.op_id]
        if (s.tensor, s.index_map.work_axes) != (tensor, axes) or s.executed_bytes != s.payload_bytes or s.effective_allocation_bytes != s.executed_bytes or s.effective_shape != s.tile_shape:
            raise ValueError('cache identity or byte conservation mismatch')
        paths.add(site.path); seen.add(op.op_id)
    if seen != set(expected) or float(arch.l2_capacity) <= 0:
        raise ValueError('incomplete cache channel or architecture')
    assumptions = tuple((path, a) for path, a in context.traffic_assumptions if path not in paths)
    if len(context.traffic_assumptions) - len(assumptions) != 3:
        raise ValueError('expected three explicit global traffic overrides')
    return replace(options, cache='trace'), replace(context, traffic_assumptions=assumptions,
                        label=context.label + '+gemm_tile_cache_v1')
