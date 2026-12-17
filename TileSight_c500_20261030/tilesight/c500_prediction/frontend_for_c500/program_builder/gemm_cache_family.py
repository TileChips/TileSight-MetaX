"""Attach an admitted cache plan and emit a self-contained official example.

The builder consumes only the plan and the existing explicit Program export.
No archive, source resolver, measurement or timing input is accepted here.
"""
import ast
import inspect
from dataclasses import replace
from tilesight.modeling.program.contract import Load, Store, Sequence, Loop, TileAccess, Projection

RULE = 'c500.gemm.tile-cache/2'


def _attach_cache_accesses(program, specs):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Load, Store, Sequence, Loop, TileAccess, Projection
    if len(program.launches) != 1:
        raise ValueError('cache channel requires one launch')
    seen = set()

    def visit(node):
        if isinstance(node, (Load, Store)) and ('global' in (node.source, node.destination)):
            if node.op_id not in specs or node.op_id in seen or node.access is not None:
                raise ValueError('unregistered, repeated or pre-addressed global operation')
            s = specs[node.op_id]
            if float(node.bytes) != s['transaction_bytes'] or s['element_bytes'] not in (1.,2.,4.):
                raise ValueError('issued bytes or dtype changed')
            if tuple(s['valid_shape']) != tuple(s['tile_shape']):
                raise ValueError('partial tile outside admitted domain')
            seen.add(node.op_id)
            access = TileAccess(tensor=s['tensor'], index_map=Projection(tuple(s['work_axes'])),
                tile_shape=tuple(s['tile_shape']), element_bytes=s['element_bytes'],
                valid_shape=tuple(s['valid_shape']), tensor_shape=tuple(s['tensor_shape']),
                transaction_bytes=s['transaction_bytes'], allocation_bytes=s['allocation_bytes'],
                access_id=s['access_id'])
            # Official contract permits either bytes or TileAccess, never
            # both. The same issued bytes now live in access.executed_bytes.
            return replace(node, access=access, bytes=None)
        if isinstance(node, Sequence):
            return replace(node, children=tuple(visit(c) for c in node.children))
        if isinstance(node, Loop):
            return replace(node, body=visit(node.body), prologue=visit(node.prologue), epilogue=visit(node.epilogue))
        return node

    launch = program.launches[0]
    body = visit(launch.body)
    if seen != set(specs) or len(seen) not in (3,5):
        raise ValueError('registered complete global access sites required')
    metadata = dict(launch.metadata)
    if 'cache_channel' in metadata:
        raise ValueError('cache channel already set')
    metadata['cache_channel'] = 'c500.gemm.tile-cache/2'
    return replace(program, launches=(replace(launch, body=body, metadata=metadata),))


def export_cache_program(original_source, plan):
    if plan['schema'] != RULE or not plan['original_only']:
        raise ValueError('unsupported cache plan')
    specs = {k: {a: b for a, b in s.items() if a not in ('address', 'sources', 'enumeration_domains')}
             for k, s in plan['accesses'].items()}
    tree = ast.parse(original_source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_build']
    if len(functions) != 1:
        raise ValueError('one explicit _build required')
    returns = [n for n in ast.walk(functions[0]) if isinstance(n, ast.Return)]
    if len(returns) != 1:
        raise ValueError('one fixed build return required')
    ret = returns[0]
    if not isinstance(ret.value, ast.Call) or not isinstance(ret.value.func, ast.Name) or ret.value.func.id != '_finish':
        raise ValueError('unexpected builder return')
    ret.value = ast.Call(func=ast.Name(id='_attach_cache_accesses', ctx=ast.Load()),
                         args=[ret.value, ast.parse(repr(specs), mode='eval').body], keywords=[])
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + '\n\n' + inspect.getsource(_attach_cache_accesses) + '\n'
