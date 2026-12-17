
from dataclasses import replace
import json
from tilesight import KernelBuilder
from tilesight.modeling.ops.schema import ElementwiseOpSpec, ScalarWorkSpec, TensorOperandSpec, TensorResultSpec, GemmOpSpec
from tilesight.modeling.program.contract import Load, Store, Sequence, Loop, Pipeline

def _scalar(kb, ident, reads, writes, shape, dtype, work, metadata, compute_dtype=None):
    # Spec operands describe a logical active view, not extra buffer traffic.
    target = (writes or reads)[0]
    operands = tuple(TensorOperandSpec(b.name, shape, b.dtype, access="affine",
                     index_map={"physical_shape": list(b.shape)}) for b in reads)
    operands = operands or (TensorOperandSpec(target.name, shape, target.dtype),)
    normalized = [item if len(item)==5 else (item[0],item[1],"cuda",item[2],item[3]) for item in work]
    spec = ElementwiseOpSpec(ident, operands, TensorResultSpec(target.name, shape, dtype),
        tuple(ScalarWorkSpec(cls, count, engine, dt, flops, 1.,
              attrs={"issue_unit": "cuda_instruction" if engine=="cuda" else "sfu_op", "policy": "c500.m2.fixed/1"})
              for cls, count, engine, dt, flops in normalized), compute_dtype=compute_dtype or dtype, attrs=metadata)
    return kb.compute(ident, spec, reads=reads, writes=writes)

def _move(kb, moves, ident, source, destination, source_space, destination_space, nbytes, metadata):
    # Public Builder records uses/dependencies; replace only the usage carrier
    # with the official Load/Store before contract validation or analysis.
    if source_space == destination_space == "register":
        from tilesight.modeling.ops.schema import DTypeSpec
        if source.dtype != destination.dtype: raise ValueError("same-space copy cannot hide conversion")
        return _scalar(kb, ident, (source,), (destination,), destination.shape, destination.dtype,
            (("identity", nbytes / DTypeSpec(source.dtype).storage_bytes, "fp32", 0.),), metadata)
    reads = () if source_space == "global" else (source,)
    writes = () if destination_space == "global" else (destination,)
    active = (writes or reads)[0]
    op = _scalar(kb, ident, reads, writes, active.shape, active.dtype,
                 (("identity", 1., "fp32", 0.),), metadata)
    cls = Load if source_space == "global" or destination_space == "register" else Store
    moves[op.op_id] = cls(op.op_id, source_space, destination_space, engine="ldst", bytes=nbytes,
        actor="compute", reads=tuple(b.name for b in reads), writes=tuple(b.name for b in writes), metadata=metadata)

def _finish(kb, moves):
    def normalize(node):
        if getattr(node, "op_id", None) in moves:
            return moves[node.op_id]
        if isinstance(node, Sequence):
            return replace(node, children=tuple(normalize(c) for c in node.children))
        if isinstance(node, Loop):
            return replace(node, body=normalize(node.body),
                           prologue=normalize(node.prologue), epilogue=normalize(node.epilogue))
        if isinstance(node, Pipeline):
            # No pipelined loops emitted in v1: serial ordering is explicit.
            raise ValueError("unexpected implicit Pipeline")
        return node
    p = kb.program()
    return replace(p, launches=tuple(replace(l, body=normalize(l.body)) for l in p.launches))

ORIGINAL_PARAMETERS = {'grid': (524288, 1, 1), 'block': (128, 1, 1), 'buffers': (('x', (268435456,), 'fp16'), ('y', (268435456,), 'fp16'), ('public_input', (16384, 16384), 'fp16'))}

def _build():
    kb = KernelBuilder('main_kernel', grid={'bx': 524288, 'by': 1, 'bz': 1}, threads=128, residency='auto', metadata={'policy': 'c500.m2.fixed/1', 'compiler_device_sha256': 'a821b0ae6ba2357a0139bbcda45a0722a2bb7298169b0e48a8406e448a65ee33', 'host_binding_sha256': '90a523e9d0075dba3085c7859e13450fe20f0b1ee649e263a6c23ae0603bb0c6', 'resource_scope': 'logical allocation approximation; direct resources kept in IR'})
    moves = {}
    b0 = kb.tensor('x', (268435456,), 'fp16')
    b1 = kb.tensor('y', (268435456,), 'fp16')
    b2 = kb.fragment('x_reg', (4,), 'fp16')
    b3 = kb.fragment('y_reg', (4,), 'fp16')
    b4 = kb.tensor('public_input', (16384, 16384), 'fp16')
    _move(kb, moves, 'copy_0', b0, b2, 'global', 'register', 1024.0, {'ir_node': 'copy_0', 'source_buffer': 'x', 'destination_buffer': 'x_reg', 'source_address': '{"$type": "Address", "buffer": "x", "byte_offset": {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "bx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 512}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "tx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 4}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 1}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 2}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, "indices": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "bx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 512}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "tx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 4}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}], "mask": {"$type": "Expr", "args": [], "buffer": null, "dtype": "bool", "op": "const", "symbol": null, "value": true}, "space": "global"}', 'destination_address': '{"$type": "Address", "buffer": "x_reg", "byte_offset": {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 1}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 2}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, "indices": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}], "mask": {"$type": "Expr", "args": [], "buffer": null, "dtype": "bool", "op": "const", "symbol": null, "value": true}, "space": "private"}', 'projection': 'issued logical bytes; no physical cacheline/bank proof'})
    _scalar(kb, 'scalar_value', (b2,), (b3,), (4,), 'fp16', (('native_neg', 512.0, 'cuda', 'fp32', 0.0),), {'ir_node': 'scalar_value', 'value_expression': '{"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "lane", "value": null}], "buffer": "x_reg", "dtype": "fp16", "op": "load", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "fp16", "op": "const", "symbol": null, "value": -1.0}], "buffer": null, "dtype": "fp16", "op": "mul", "symbol": null, "value": null}', 'pricing': 'native add/mul precision; otherwise FP32 capacity proxy', 'true_math_type': 'fp16', 'destination_address': '{"$type": "Address", "buffer": "y_reg", "byte_offset": {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "lane", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 1}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 2}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, "indices": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "lane", "value": null}], "mask": {"$type": "Expr", "args": [], "buffer": null, "dtype": "bool", "op": "const", "symbol": null, "value": true}, "space": "private"}', 'primitive_work': '[{"$type": "PrimitiveWork", "actual_count": {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 4}, "coverage": "one canonical value owner; no source-expression work added", "denominator": 4, "engine": "cuda", "execution_dtype": "fp16", "id": "native_value_0", "numerator": 4, "op_class": "native_neg", "path_policy": "loop-free native static lane count / logical output lanes", "pricing_dtype": "fp32", "semantic_flops_per_op": 0.0, "source_instructions": [{"$type": "SourceRef", "artifact_id": "llvm", "compile_instance": "compile_00/jit_00", "layer": "llvm", "locator": "192", "origin": "static_parse", "sha256": "1d79b29e3a2cde4c69b5632ee780d68b0b039f3f0f13e57e681a5d1de3caea55"}, {"$type": "SourceRef", "artifact_id": "llvm", "compile_instance": "compile_00/jit_00", "layer": "llvm", "locator": "196", "origin": "static_parse", "sha256": "1d79b29e3a2cde4c69b5632ee780d68b0b039f3f0f13e57e681a5d1de3caea55"}], "unit": "scalar_instruction_equivalent"}]'}, compute_dtype='fp16')
    _move(kb, moves, 'copy_1', b3, b1, 'register', 'global', 1024.0, {'ir_node': 'copy_1', 'source_buffer': 'y_reg', 'destination_buffer': 'y', 'source_address': '{"$type": "Address", "buffer": "y_reg", "byte_offset": {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 1}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 2}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, "indices": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}], "mask": {"$type": "Expr", "args": [], "buffer": null, "dtype": "bool", "op": "const", "symbol": null, "value": true}, "space": "private"}', 'destination_address': '{"$type": "Address", "buffer": "y", "byte_offset": {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 0}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "bx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 512}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "tx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 4}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 1}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 2}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, "indices": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "bx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 512}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}, {"$type": "Expr", "args": [{"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "symbol", "symbol": "tx", "value": null}, {"$type": "Expr", "args": [], "buffer": null, "dtype": "i64", "op": "const", "symbol": null, "value": 4}], "buffer": null, "dtype": "i64", "op": "mul", "symbol": null, "value": null}], "buffer": null, "dtype": "i64", "op": "add", "symbol": null, "value": null}], "mask": {"$type": "Expr", "args": [], "buffer": null, "dtype": "bool", "op": "const", "symbol": null, "value": true}, "space": "global"}', 'projection': 'issued logical bytes; no physical cacheline/bank proof'})
    return _finish(kb, moves)

def build_program():
    return _build()

def build_variant(**parameters):
    unknown = set(parameters) - set(ORIGINAL_PARAMETERS)
    if unknown or any(value != ORIGINAL_PARAMETERS[key] for key, value in parameters.items()):
        raise ValueError('outside original-only validated parameter domain')
    return _build()
