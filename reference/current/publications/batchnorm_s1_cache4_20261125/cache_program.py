"""Bind the source-audited paired BatchNorm reads to TS tile identities."""
from dataclasses import replace


def attach_batchnorm_reads(program, accesses):
    from tilesight.modeling.program.contract import Load, Loop, Projection, Sequence, TileAccess

    pending = set(accesses)

    def visit(node):
        if isinstance(node, Sequence):
            return replace(node, children=tuple(visit(child) for child in node.children))
        if isinstance(node, Loop):
            return replace(node, prologue=visit(node.prologue), body=visit(node.body), epilogue=visit(node.epilogue))
        if isinstance(node, Load) and node.op_id in accesses:
            spec = accesses[node.op_id]
            assert node.source == 'global' and node.destination == 'register'
            assert node.access is None and node.bytes == spec['bytes']
            pending.remove(node.op_id)
            access = TileAccess(
                tensor=spec['tensor'], index_map=Projection(('bx', spec['loop_id'])),
                tile_shape=(1, spec['threads']), element_bytes=2,
                tensor_shape=(spec['ctas'], spec['tiles'] * spec['threads']),
                transaction_bytes=spec['bytes'], allocation_bytes=spec['bytes'], access_id=node.op_id,
            )
            return replace(node, bytes=None, access=access)
        return node

    launch, = program.launches
    updated = replace(program, launches=(replace(launch, body=visit(launch.body)),))
    assert not pending, pending
    return updated
