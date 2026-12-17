"""Closed multi-source contracts for online logsumexp/softmax families.

The accepted domain is the archived C500 row kernel implementation, not an
operator-name dispatcher.  Contracts pin the real TIR, compile-input MACA,
generated MACA, LLVM graph, launch, headers and device binary identities.
"""
import ast
import json
import math
import re
from .contract_paths import CONTRACTS_DIR

from .additive_contract import c_tokens
from .norm_reduction_contract import need, native_graph
from .parsers.static import tir_model, maca_model, host_model, llvm_module
from .literal_native_demands import function as native_function
from .native_loop_domains import prove_loop_domains


def _function(tree, class_name, function_name):
    cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    if cls is None:
        raise ValueError('frozen wrapper class missing: ' + class_name)
    fn = next((n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function_name), None)
    if fn is None:
        raise ValueError('frozen wrapper method missing: ' + class_name + '.' + function_name)
    return fn


def _called_names(node):
    return {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
            for n in ast.walk(node) if isinstance(n, ast.Call)}


def public_views(by, tir, family):
    """Independently prove public row/output views from frozen Python as data."""
    operator = ast.parse(by['wrapper_operator_leaf'].payload)
    kernel = ast.parse(by['wrapper_kernel_actual'].payload)
    view_helper = ast.parse(by['wrapper_view_helper'].payload)
    axis_helper = ast.parse(by['wrapper_axis_helper'].payload)
    invocation = by['invocation'].payload
    invocation = json.loads(invocation) if isinstance(invocation, str) else invocation
    resolved = by['resolved'].payload
    resolved = json.loads(resolved) if isinstance(resolved, str) else resolved
    input_tensors = by['inputs'].payload['tensors']
    require = lambda ok, msg: need(ok, 'frozen public view: ' + msg)

    class_name = {'logsumexp': 'LogSumExpFwdOp', 'softmax': 'SoftmaxFwdOp',
                  'log_softmax': 'LogSoftmaxFwdOp'}[family]
    actual_op = next((n for n in ast.walk(operator) if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    require(actual_op is not None, 'operator family implementation class absent')
    constants = {n.targets[0].id: (ast.literal_eval(n.value) if isinstance(n.value, ast.Constant)
                                   else n.value.id if isinstance(n.value, ast.Name) else None)
                 for n in actual_op.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in {'_op_kind', '_kernel_cls'}}
    require(constants.get('_op_kind') == family, 'operator class does not declare the observed family')
    expected_kernel = 'LogSumExpKernel' if family == 'logsumexp' else 'SoftmaxKernel'
    require(constants.get('_kernel_cls') == expected_kernel, 'operator selects another kernel class')
    invocation_op = invocation.get('op', '')
    require(invocation_op.endswith('.' + class_name), 'archived invocation class differs from the frozen operator')
    constructor = invocation.get('constructor', {})
    require(constructor.get('dim') == -1, 'only the archived trailing-axis invocation is registered')
    keepdim = constructor.get('keepdim', False)
    require((family == 'logsumexp' and keepdim is False) or family != 'logsumexp',
            'logsumexp keepdim setting changes public output shape')

    tensors = {v['name']: v for v in input_tensors}
    require(set(tensors) == {'x'}, 'exactly one public input tensor is required')
    x = tensors['x']
    public_shape = tuple(x['shape'])
    require(len(public_shape) in (2, 3) and tuple(x.get('actual_shape', x['shape'])) == public_shape,
            'unsupported or inconsistent original input shape')
    public_stride = tuple(math.prod(public_shape[i + 1:]) for i in range(len(public_shape)))
    require(tuple(x['stride']) == public_stride and x['dtype'] == tir['buffers']['x']['dtype'],
            'public input is not contiguous with the recorded storage dtype')
    normalized_axis = len(public_shape) - 1  # frozen normalize_dim maps -1 modulo ndim
    require(public_shape[normalized_axis] == tir['buffers']['x']['shape'][1]
            and math.prod(public_shape[:normalized_axis]) == tir['buffers']['x']['shape'][0],
            'frozen trailing-axis row reshape does not produce the compiled (M,N) view')

    base = next(n for n in ast.walk(operator) if isinstance(n, ast.ClassDef) and n.name == '_SoftmaxBaseOp')
    eager = next((n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == '_eager_forward'), None)
    axes_method = next((n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == '_reduce_axes'), None)
    require(eager is not None and axes_method is not None, 'common operator forward/axis methods absent')
    eager_calls = _called_names(eager); axis_calls = _called_names(axes_method)
    require({'contiguous', 'prod', 'kernel_for'} <= eager_calls and 'normalize_dim' in axis_calls,
            'operator does not prove contiguous input, derived M/N and normalized axes')
    norm = next((n for n in ast.walk(axis_helper) if isinstance(n, ast.FunctionDef) and n.name == 'normalize_dim'), None)
    require(norm is not None and 'sorted' in _called_names(norm)
            and any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod)
                    and isinstance(n.right, ast.Name) and n.right.id == 'ndim' for n in ast.walk(norm)),
            'frozen negative-axis normalization semantics changed')
    row_fn = next((n for n in ast.walk(view_helper) if isinstance(n, ast.FunctionDef) and n.name == 'rows_for_axes'), None)
    require(row_fn is not None and {'_kept', 'prod', 'permute', 'contiguous', 'reshape'} <= _called_names(row_fn),
            'frozen public-to-core row transform is not the registered permute/contiguous/reshape')
    require(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'reshape'
                and len(n.args) == 2 and all(isinstance(a, ast.Name) for a in n.args)
                and tuple(a.id for a in n.args) == ('m', 'n') for n in ast.walk(row_fn)),
            'row view must use the source-derived M,N reshape arguments')

    kernel_class = expected_kernel
    forward = _function(kernel, kernel_class, 'forward')
    calls = _called_names(forward)
    restore = 'restore_reduced' if family == 'logsumexp' else 'restore_same_shape'
    require({'rows_for_axes', restore} <= calls, 'selected kernel wrapper does not reshape input and restore output')
    restore_fn = next((n for n in ast.walk(view_helper) if isinstance(n, ast.FunctionDef) and n.name == restore), None)
    require(restore_fn is not None and 'reshape' in _called_names(restore_fn), 'frozen output shape restoration helper missing')
    if family != 'logsumexp':
        require('permute' in _called_names(restore_fn) and 'contiguous' in _called_names(restore_fn),
                'same-shape result does not restore the public axis order/contiguity')

    expected_source = resolved[0]['source_sha256'] if len(resolved) == 1 else None
    require(expected_source == by['wrapper_kernel_actual'].receipt.sha256,
            'resolved JIT kernel identity does not match the selected frozen kernel source')
    hashes = by['source_hashes'].payload
    require(expected_source in hashes.values(), 'resolved kernel source has no frozen source-hash anchor')
    require(by['wrapper_operator_leaf'].receipt.sha256 in hashes.values()
            and by['wrapper_view_helper'].receipt.sha256 in hashes.values()
            and by['wrapper_axis_helper'].receipt.sha256 in hashes.values(),
            'operator/view/axis helper lacks frozen source-hash anchors')

    if family == 'logsumexp':
        axes = [i for i in range(len(public_shape)) if i != normalized_axis]
        output_shape = tuple(public_shape[i] for i in axes)
        require(tuple(tir['buffers']['y']['shape']) == (math.prod(output_shape),),
                'reduced core output does not flatten to the frozen public output dimensions')
    else:
        output_shape = public_shape
        require(tuple(tir['buffers']['y']['shape']) == tuple(tir['buffers']['x']['shape']),
                'same-shape core result dimensions differ from the input row view')
    return {'public_input_shape': public_shape, 'public_input_stride': public_stride,
            'core_input_shape': tuple(tir['buffers']['x']['shape']), 'normalized_axis': normalized_axis,
            'public_output_shape': output_shape, 'core_output_shape': tuple(tir['buffers']['y']['shape']),
            'kernel_class': expected_kernel,
            'source_ids': ('wrapper_operator_leaf', 'wrapper_kernel_actual', 'wrapper_view_helper', 'wrapper_axis_helper', 'invocation', 'resolved', 'source_hashes'),
            'proof': 'static frozen operator invocation, negative-axis normalization, contiguous rows_for_axes view and family-specific output restoration; archived Python was parsed only'}


def source_template(rows, columns, dtype, family):
    tiles = columns // 4096
    out_shape = f"({rows},)" if family == "logsumexp" else f"({rows}, {columns})"
    alloc = [
        f'shared_buf = T.sblock_alloc_buffer((1, 4096), "{dtype}", scope="shared.dyn")',
    ]
    if family == "logsumexp":
        alloc += [f'tile_local = T.sblock_alloc_buffer((1, 4096), "{dtype}", scope="local.fragment")']
    alloc += [
        'tile_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")',
        'row_max = T.sblock_alloc_buffer((1,), scope="local.fragment")',
        'row_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")',
        'prev_max = T.sblock_alloc_buffer((1,), scope="local.fragment")',
        'tile_max = T.sblock_alloc_buffer((1,), scope="local.fragment")',
        'tile_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")',
    ]
    if family == "softmax":
        alloc += ['inv_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")']
    elif family == "log_softmax":
        alloc += ['log_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")']
    if family == "logsumexp":
        alloc += [f'out_local = T.sblock_alloc_buffer((1,), "{dtype}", scope="local.fragment")']
    else:
        alloc += [f'p2_shared = T.sblock_alloc_buffer((1, 4096), "{dtype}", scope="shared.dyn")',
                  'p2_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")']

    body = ['T.reads()', 'T.writes()', *alloc,
            'T.fill(T.region(row_max[0], 2, 1), T.infinity("float32") * T.float32(-1.0))',
            'T.fill(T.region(row_sum[0], 2, 1), T.float32(0.0))',
            f'for t in range({tiles}):',
            f'    T.copy(T.region(x[bx, t * 4096], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))']
    if family == "logsumexp":
        body += ['    T.copy(T.region(shared_buf[0, 0], 1, 1, 4096), T.region(tile_local[0, 0], 2, 1, 4096))']
    source = 'tile_local' if family == "logsumexp" else 'shared_buf'
    body += [
        '    for i in range(1):',
        '        for j in T.parallel(4096):',
        f'            tile_f32[i, j] = T.Cast("float32", {source}[i, j])',
        '    T.fill(T.region(tile_max[0], 2, 1), T.infinity("float32") * T.float32(-1.0))',
        '    T.reduce(T.region(tile_f32[0, 0], 1, 1, 4096), T.region(tile_max[0], 2, 1), "max", 1, T.bool(False))',
        '    for i in T.parallel(1):',
        '        prev_max[i] = row_max[i]',
        '        row_max[i] = T.max(row_max[i], tile_max[i])',
        '    for i in range(1):',
        '        for j in T.parallel(4096):',
        '            tile_f32[i, j] = T.exp(tile_f32[i, j] - row_max[i])',
        '    T.reduce(T.region(tile_f32[0, 0], 1, 1, 4096), T.region(tile_sum[0], 2, 1), "sum", 1, T.bool(True))',
        '    for i in T.parallel(1):',
        '        row_sum[i] = row_sum[i] * T.exp(prev_max[i] - row_max[i]) + tile_sum[i]',
    ]
    if family == "logsumexp":
        body += [
            f'for i in T.parallel(1):',
            f'    out_local[i] = T.Cast("{dtype}", row_max[i] + T.log(row_sum[i]))',
            'T.copy(T.region(out_local[0], 1, 1), T.region(y[bx], 2, 1))',
        ]
    elif family == "softmax":
        body += [
            'for i in T.parallel(1):',
            '    inv_sum[i] = T.float32(1.0) / row_sum[i]',
            f'for t in range({tiles}):',
            '    T.copy(T.region(x[bx, t * 4096], 1, 1, 4096), T.region(p2_shared[0, 0], 2, 1, 4096))',
            '    for i in range(1):',
            '        for j in T.parallel(4096):',
            '            p2_f32[i, j] = T.exp(T.Cast("float32", p2_shared[i, j]) - row_max[i]) * inv_sum[i]',
            '    for i in range(1):',
            '        for j in T.parallel(4096):',
            f'            p2_shared[i, j] = T.Cast("{dtype}", p2_f32[i, j])',
            '    T.copy(T.region(p2_shared[0, 0], 1, 1, 4096), T.region(y[bx, t * 4096], 2, 1, 4096))',
        ]
    else:
        body += [
            'for i in T.parallel(1):',
            '    log_sum[i] = T.log(row_sum[i])',
            f'for t in range({tiles}):',
            '    T.copy(T.region(x[bx, t * 4096], 1, 1, 4096), T.region(p2_shared[0, 0], 2, 1, 4096))',
            '    for i in range(1):',
            '        for j in T.parallel(4096):',
            '            p2_f32[i, j] = T.Cast("float32", p2_shared[i, j]) - row_max[i] - log_sum[i]',
            '    for i in range(1):',
            '        for j in T.parallel(4096):',
            f'            p2_shared[i, j] = T.Cast("{dtype}", p2_f32[i, j])',
            '    T.copy(T.region(p2_shared[0, 0], 1, 1, 4096), T.region(y[bx, t * 4096], 2, 1, 4096))',
        ]
    body_text = '\n'.join((' ' * 24 + line if not line.startswith('    ') else ' ' * 24 + line).rstrip() for line in body)
    # The body list contains local indentation only. Nest the outer TIR domains
    # and sblock exactly as the parser sees them; comments are intentionally
    # omitted because AST equality ignores them.
    lines = [
        '@T.prim_func',
        'def main(x_handle: T.handle, y_handle: T.handle):',
        f'    x = T.match_buffer(x_handle, ({rows}, {columns}), "{dtype}", strides=({columns}, 1))',
        f'    y = T.match_buffer(y_handle, {out_shape}, "{dtype}", strides=' + (f'({columns}, 1))' if family != 'logsumexp' else '(1,))'),
        f'    for bx in T.thread_binding({rows}, thread="blockIdx.x"):',
        '        for tx in T.thread_binding(256, thread="threadIdx.x"):',
        '            for ty in T.thread_binding(1, thread="threadIdx.y"):',
        '                for tz in T.thread_binding(1, thread="threadIdx.z"):',
        '                    with T.sblock("tilelang_root"):',
    ]
    lines += ['                        ' + line if not line.startswith('    ') else '                        ' + line for line in body]
    return '\n'.join(lines) + '\n'


def validate_sources(bundle):
    need(bundle.status == 'ready', 'admitted original multi-source EvidenceBundle required')
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    required = ('tir', 'compile_input', 'generated', 'llvm', 'host', 'binary', 'actual_config',
                'inputs', 'environment', 'extraction', 'bitcode', 'tl_common_header', 'tl_reduce_header',
                'wrapper_operator_leaf', 'wrapper_kernel_actual', 'wrapper_view_helper',
                'wrapper_axis_helper', 'invocation', 'resolved', 'source_hashes')
    need(all(k in by for k in required), 'required TIR/MACA/LLVM/helper/host/launch evidence missing')
    need(by['compile_input'].receipt.sha256 == by['generated'].receipt.sha256,
         'actual compile_input differs from generated source; no registered lowering relation')
    t = tir_model(by['tir'].payload)
    globals_ = {k: v for k, v in t['buffers'].items() if v['scope'] == 'global'}
    need(set(globals_) == {'x', 'y'} and len(globals_) == 2, 'expected one actual x input and y output root')
    rows, columns = globals_['x']['shape']
    dt = globals_['x']['dtype']
    calls = [n for n in ast.walk(t['tree']) if isinstance(n, ast.Call)]
    attrs = [getattr(n.func, 'attr', None) for n in calls]
    reduction_ops = [ast.literal_eval(n.args[2]) for n in calls if getattr(n.func, 'attr', None) == 'reduce' and len(n.args) >= 3]
    yshape = globals_['y']['shape']
    if len(yshape) == 1 and attrs.count('log') == 1:
        family = 'logsumexp'
    elif len(yshape) == 2 and attrs.count('log') == 1:
        family = 'log_softmax'
    elif len(yshape) == 2 and attrs.count('log') == 0:
        family = 'softmax'
    else:
        raise ValueError('public output rank plus TIR log expression do not select a registered normalization family')
    need(columns in (4096, 102400) and rows == (1024 if columns == 4096 else 4), 'unsupported actual row/tile geometry')
    need(dt in ('float16', 'bfloat16') and globals_['y']['dtype'] == dt, 'storage dtype mismatch')
    need(tuple(reduction_ops) == ('max', 'sum') and attrs.count('exp') >= (2 if family == 'logsumexp' else 2),
         'expected actual online max, exp and sum reduction structure')
    expected = source_template(rows, columns, dt, family)
    need(ast.dump(t['tree'], include_attributes=False) == ast.dump(ast.parse(expected), include_attributes=False),
         'full TIR declarations, copy path, max/sum order, online carry or family epilogue differs')

    m = maca_model(by['compile_input'].payload)
    h = host_model(by['host'].payload, m['symbol'], m['parameters'])
    ll = llvm_module(by['llvm'].payload, m['symbol'])
    r = by['actual_config'].payload['resources']
    grid = tuple(r['grid_' + k] for k in 'xyz')
    block = tuple(r['block_' + k] for k in 'xyz')
    need(m['threads'] == 256 and t['grid'] == (rows, 1, 1) and t['block'] == (256, 1, 1)
         and grid == t['grid'] and block == t['block'], 'actual launch/TIR/MACA grid or thread domain conflict')
    need(h['bindings'] == (('x', 'x', 0), ('y', 'y', 1)) and h['public_order'] == (('x', 0), ('y', 1)),
         'actual host positions/public x/y binding mismatch')
    shmem = r['dynamic_shared_memory_bytes']
    need([v for _, v in h['launch_integers']] == [rows, 256, 1, 1, shmem], 'actual host launch/shared size mismatch')
    need(shmem == (8192 if columns == 4096 else 10240), 'dynamic shared allocation outside observed input/scratch layout')
    need(by['environment'].payload.get('tilelang_version') == '0.1.13+maca.gitee99db66'
         and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],
         'compiler environment outside the versioned source contract')
    need(len(ll['reachable']) == 1 and ll['reachable'][0]['symbol'] == m['symbol'],
         'selected core/reachable helper graph must be complete and unique')
    binding = public_views(by, t, family)
    need(tuple(binding['core_input_shape']) == tuple(globals_['x']['shape'])
         and binding['normalized_axis'] == len(binding['public_input_shape']) - 1,
         'public/core input shape alias is not proven by the frozen row transformation')

    native = ll['reachable'][0]['instructions']
    bars = [i for i in native if 'llvm.mxc.barrier' in i['callees']]
    calls_native = [i for i in native if set(i['callees']) & {'llvm.mxc.bsm.bpermute', 'llvm.mxc.update.shfl.i32'}]
    lanes = [i for i in native if set(i['callees']) & {'llvm.mxc.mbcnt.lo', 'llvm.mxc.mbcnt.hi'}]
    expected_bars = 10 if family == 'logsumexp' else 12
    need(len(bars) == expected_bars and len(calls_native) == 14 and len(lanes) == 8,
         'exact two 256-thread AllReduce helpers and output synchronization sites required')
    ctext = by['compile_input'].payload
    need(len(re.findall(r'AllReduce<\s*tl::MaxOp', ctext)) == 1
         and len(re.findall(r'AllReduce<\s*tl::SumOp', ctext)) == 1,
         'actual compiled source must contain one max and one sum helper with declared order')
    source_tiles = columns // 4096
    native_proof = prove_loop_domains(native_function(by, ll['reachable'][0]))
    expected_loops = () if source_tiles == 1 else tuple([source_tiles] * (1 if family == 'logsumexp' else 2))
    need(not native_proof.diagnostics and tuple(x.iterations_per_entry for x in native_proof.loops) == expected_loops,
         'native literal loop domains differ from actual source tile traversals')
    compile_tiles = tuple(x['extent'] for x in m['loops'] if x['variable'] in {'t', 't_1'})
    if source_tiles > 1:
        need(compile_tiles == tuple([source_tiles] * (1 if family == 'logsumexp' else 2)),
             'actual compile-input serial tile loops differ from TIR')
    else:
        need(not compile_tiles, 'single-tile source loop should be optimized away in compile-input MACA')

    contract_path = CONTRACTS_DIR / f'cooperative_{family}_{dt}_{columns}.json'
    need(contract_path.is_file(), 'source-qualified compiler contract is not registered')
    ref = json.loads(contract_path.read_text())
    need(ref['observed_family'] == family and ref['support_domain'] == {
        'columns': columns, 'input_dtype': dt, 'output_dtype': dt, 'rows': rows, 'threads': 256},
         'registered contract family/geometry differs from parsed compiler structure')
    need(ref['artifact_hashes'] == {k: by[k].receipt.sha256 for k in ref['artifact_hashes']},
         'archived source/native/binary/helper/metadata identity differs from complete compiler contract')
    need(c_tokens(ctext, m['symbol']) == ref['C_tokens'], 'complete compile-input MACA token/value/control/address conflict')
    need(native_graph(ll['reachable'][0]) == ref['native_graph'], 'complete typed LLVM SSA/CFG/memory/helper graph conflict')
    f = {'family': family, 'rows': rows, 'columns': columns, 'dtype': dt,
         'tiles': source_tiles, 'dynamic_shared': shmem, 'multi': source_tiles > 1,
         'output_loop': family != 'logsumexp', 'threads': 256, 'binding': binding}
    return (by, t, m, h, ll, r), f, {'barriers': bars, 'calls': calls_native, 'lanes': lanes,
                                     'loop_proof': native_proof}
