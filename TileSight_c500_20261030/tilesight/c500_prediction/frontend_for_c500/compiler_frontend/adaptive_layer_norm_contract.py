"""Closed source/compiler contract for the two observed adaptive-LN rows.

TIR retains a dead optional ``_dummy`` handle; the actual compiled device ABI
contains only scale, shift, x and y.  The original public arrays are contiguous
per-element views.  The S1 row pads 1152 values to 1280; S2 stages 4096 values.
"""
import ast
import json
from .contract_paths import CONTRACTS_DIR

from .norm_reduction_contract import need, c_tokens, native_graph
from .parsers.static import tir_model, maca_model, host_model, llvm_module


def source_template(rows, columns, dtype):
    padded = columns == 1152
    tile = 1280 if padded else 4096
    head = f'''@T.prim_func
def main(x_handle: T.handle, scale_handle: T.handle, shift_handle: T.handle, _dummy_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({rows}, {columns}), "{dtype}", strides=({columns}, 1))
    scale = T.match_buffer(scale_handle, ({rows}, {columns}), "{dtype}", strides=({columns}, 1))
    shift = T.match_buffer(shift_handle, ({rows}, {columns}), "{dtype}", strides=({columns}, 1))
    _dummy = T.match_buffer(_dummy_handle, (1,), "{dtype}", strides=(1,))
    y = T.match_buffer(y_handle, ({rows}, {columns}), "{dtype}", strides=({columns}, 1))
    for pid_m in T.thread_binding({rows}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
    body = [
        'T.reads()', 'T.writes()',
        f'shared_buf = T.sblock_alloc_buffer((1, {tile}), "{dtype}", scope="shared.dyn")',
        f'x_f32 = T.sblock_alloc_buffer((1, {tile}), scope="local.fragment")',
        'acc = T.sblock_alloc_buffer((1,), scope="local.fragment")',
        'mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")',
        'rstd = T.sblock_alloc_buffer((1,), scope="local.fragment")',
    ]
    if padded:
        body += [
            'for i in T.parallel(1):',
            '    for j in T.parallel(1280):',
            f'        shared_buf[i, j] = T.if_then_else(pid_m + i < {rows} and j < 1152, x[pid_m + i, j], T.{dtype}(0.0))',
            '        x_f32[i, j] = T.Cast("float32", shared_buf[i, j])',
        ]
    else:
        body += [
            f'x_local = T.sblock_alloc_buffer((1, 4096), "{dtype}", scope="local.fragment")',
            f'scale_local = T.sblock_alloc_buffer((1, 4096), "{dtype}", scope="local.fragment")',
            f'shift_local = T.sblock_alloc_buffer((1, 4096), "{dtype}", scope="local.fragment")',
            'T.copy(T.region(x[pid_m, 0], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))',
            'T.copy(T.region(shared_buf[0, 0], 1, 1, 4096), T.region(x_local[0, 0], 2, 1, 4096))',
            'for i in T.parallel(1):',
            '    for j in T.parallel(4096):',
            '        x_f32[i, j] = T.Cast("float32", x_local[i, j])',
        ]
    body += [
        f'T.reduce(T.region(x_f32[0, 0], 1, 1, {tile}), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))',
        'for i in T.parallel(1):',
        f'    mean_val[i] = acc[i] / T.float32({float(columns)!r})',
        'for i in T.parallel(1):',
        f'    for j in T.parallel({tile}):',
        '        x_f32[i, j] = (x_f32[i, j] - mean_val[i]) * (x_f32[i, j] - mean_val[i])',
        f'T.reduce(T.region(x_f32[0, 0], 1, 1, {tile}), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))',
        'for i in T.parallel(1):',
    ]
    if padded:
        body += [f'    rstd[i] = T.rsqrt((acc[i] - T.float32(128.0) * mean_val[i] * mean_val[i]) / T.float32({float(columns)!r}) + T.float32(1.0000000000000001e-05))']
        body += [
            'for i in T.parallel(1):',
            '    for j in T.parallel(1280):',
            f'        if pid_m + i < {rows} and j < 1152:',
            '            value: T.float32 = T.Cast("float32", scale[pid_m + i, j]) * (T.Cast("float32", shared_buf[i, j]) - mean_val[i]) * rstd[i] + T.Cast("float32", shift[pid_m + i, j])',
            f'            y[pid_m + i, j] = T.Cast("{dtype}", value)',
        ]
    else:
        body += [f'    rstd[i] = T.rsqrt(acc[i] / T.float32({float(columns)!r}) + T.float32(1.0000000000000001e-05))']
        body += [
            'T.copy(T.region(scale[pid_m, 0], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))',
            'T.copy(T.region(shared_buf[0, 0], 1, 1, 4096), T.region(scale_local[0, 0], 2, 1, 4096))',
            'T.copy(T.region(shift[pid_m, 0], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))',
            'T.copy(T.region(shared_buf[0, 0], 1, 1, 4096), T.region(shift_local[0, 0], 2, 1, 4096))',
            'for i in T.parallel(1):',
            '    for j in T.parallel(4096):',
            '        value: T.float32 = T.Cast("float32", scale_local[i, j]) * (T.Cast("float32", x_local[i, j]) - mean_val[i]) * rstd[i] + T.Cast("float32", shift_local[i, j])',
            f'        x_local[i, j] = T.Cast("{dtype}", value)',
            'T.copy(T.region(x_local[0, 0], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))',
            'T.copy(T.region(shared_buf[0, 0], 1, 1, 4096), T.region(y[pid_m, 0], 2, 1, 4096))',
        ]
    return head + ''.join(' ' * 24 + line + '\n' for line in body)


def validate_sources(bundle, reference_required=True):
    need(bundle.status == 'ready', 'hash-verified original adaptive layer-norm evidence required')
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    required = ('tir', 'compile_input', 'generated', 'host', 'llvm', 'binary', 'actual_config',
                'inputs', 'extraction', 'environment', 'tl_common_header', 'tl_reduce_header')
    need(all(k in by for k in required), 'required original compiler/host/header artifacts missing')
    t = tir_model(by['tir'].payload)
    need(set(k for k, v in t['buffers'].items() if v['scope'] == 'global') ==
         {'x', 'scale', 'shift', '_dummy', 'y'}, 'adaptive layer-norm public/core signature')
    rows, columns = t['buffers']['x']['shape']
    dtype = t['buffers']['x']['dtype']
    need(dtype in ('float16', 'bfloat16'), 'storage dtype outside original FP16/BF16 domain')
    need((rows, columns) in ((1024, 1152), (2048, 4096)), 'shape outside the two archived row implementations')
    tile = 1280 if columns == 1152 else 4096
    need(ast.dump(t['tree'], include_attributes=False) ==
         ast.dump(ast.parse(source_template(rows, columns, dtype)), include_attributes=False),
         'complete TIR math/control/address/temporary-buffer template conflict')
    # The fifth TIR formal is a dead optional placeholder: no executable TIR
    # expression reads it, and the actual compile ABI omits it entirely.
    dummy_reads = [n for n in ast.walk(t['tree']) if isinstance(n, ast.Name) and n.id == '_dummy' and isinstance(n.ctx, ast.Load)]
    need(not dummy_reads, 'TIR dummy buffer unexpectedly participates in computation')

    m = maca_model(by['compile_input'].payload)
    h = host_model(by['host'].payload, m['symbol'], m['parameters'])
    ll = llvm_module(by['llvm'].payload, m['symbol'])
    r = by['actual_config'].payload['resources']
    need(m['symbol'] == 'main_kernel' and m['parameters'] == ('scale', 'shift', 'x', 'y') and m['threads'] == 128,
         'actual device core ABI or thread count conflict')
    need(h['public_order'] == (('x', 0), ('scale', 1), ('shift', 2), ('_dummy', 3), ('y', 4)) and
         h['bindings'] == (('scale', 'scale', 0), ('shift', 'shift', 1), ('x', 'x', 2), ('y', 'y', 3)),
         'host/public/core ABI binding conflict; dead TIR dummy must not bind to device')
    need(t['grid'] == (rows, 1, 1) and t['block'] == (128, 1, 1) and
         tuple(r['grid_' + k] for k in 'xyz') == t['grid'] and
         tuple(r['block_' + k] for k in 'xyz') == t['block'], 'actual TIR/config launch mismatch')
    tile_bytes = tile * 2
    expected_shared = (3072 if columns == 1152 else 8704)
    need(r['dynamic_shared_memory_bytes'] == expected_shared, 'actual dynamic shared resource mismatch')
    from .shared_layout import validate_layout
    validate_layout(t,m,r,by['compile_input'].payload,{'shared_buf':0,'workspace':tile_bytes,'workspace_1':tile_bytes})
    need([v for _, v in h['launch_integers']] == [rows, 128, 1, 1, expected_shared],
         'host launch dimensions/resources disagree with actual configuration')
    expected_private = {
        'x_f32': ('float', tile // 128), 'acc': ('float', 1),
        'mean_val': ('float', 1), 'rstd': ('float', 1),
    }
    if columns == 1152:
        ctype = 'half_t' if dtype == 'float16' else 'bfloat16_t'
        expected_private.update({k: (ctype, 2) for k in
                                 ('scale_local_cast_1', 'shared_buf_local_cast_2', 'shift_local_cast_3', 'y_local_cast')})
    else:
        ctype = 'half_t' if dtype == 'float16' else 'bfloat16_t'
        expected_private.update({k: (ctype, 32) for k in ('x_local', 'scale_local', 'shift_local')})
    observed_private = {v['buffer']: (v['ctype'], v['elements']) for v in m['private_arrays']}
    need(observed_private == expected_private, 'actual per-thread C arrays differ from the registered source domain')
    input_tensors = by['inputs'].payload['tensors']
    need({v['name'] for v in input_tensors} == {'x', 'scale', 'shift'},
         'actual input metadata must exclude dead dummy and output')
    for tensor in input_tensors:
        need(tuple(tensor['shape']) == t['buffers'][tensor['name']]['shape'] and
             tuple(tensor['stride']) == t['buffers'][tensor['name']]['strides'] and
             tensor['dtype'] == dtype, 'public input shape/stride/type differs from TIR')
    need(by['compile_input'].receipt.sha256 == by['generated'].receipt.sha256,
         'generated MACA differs from actual compile_input; explicit alignment unavailable')
    need(by['environment'].payload.get('tilelang_version') == '0.1.13+maca.gitee99db66' and
         'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and
         len(ll['reachable']) == 1 and 'xcore1000' in by['llvm'].payload,
         'compiler/target/helper domain mismatch')
    native = None
    if reference_required:
        contract = CONTRACTS_DIR / (
            'adaptive_layer_norm_' + ('fp16' if dtype == 'float16' else 'bf16') + '_' + str(columns) + '.json')
        need(contract.is_file(), 'unregistered adaptive-LayerNorm source/native macro')
        reference = json.loads(contract.read_text())
        expected_hashes = reference['source_hashes']
        for role, expected_role in (('tir', 'tir'), ('compile_input', 'compile_input'),
                                    ('generated', 'generated'), ('host', 'host'), ('llvm', 'llvm')):
            need(by[role].receipt.sha256 == expected_hashes[expected_role],
                 role + ' does not match the pinned archived compiler contract')
        need(c_tokens(by['compile_input'].payload, m['symbol']) == reference['C_tokens'],
             'complete actual compile_input MACA math/control/address contract mismatch')
        need(native_graph(ll['reachable'][0]) == reference['native_graph'],
             'complete LLVM SSA/CFG/helper graph differs from the pinned compiler contract')
        native = reference
    return (by, t, m, h, ll, r), {
        'rows': rows, 'columns': columns, 'tile': tile, 'padding': tile - columns,
        'dtype': dtype, 'dynamic_shared': expected_shared, 'native_contract': native,
        'expected_barriers': 7 if columns == 1152 else 9,
    }
