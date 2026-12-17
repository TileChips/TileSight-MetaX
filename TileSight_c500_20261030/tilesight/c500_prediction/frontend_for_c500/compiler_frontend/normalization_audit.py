"""Independent closed execution audit for the C500 normalization family.

The checker consumes raw frozen sources and the candidate IR, but never imports
the normalization assembler or ProgramBuilder.  The bounded witness uses
synthetic values only.
"""
from dataclasses import fields, is_dataclass
import math
import re

from .normalization_contract import validate_sources
from .parsers.maca_expressions import copy_accesses
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit, AuditLine


_SIZE = {'fp16': 2, 'bf16': 2, 'fp32': 4, 'i32': 4, 'i64': 8}
_STORAGE_DTYPE = {'float16': 'fp16', 'bfloat16': 'bf16'}
_EXCHANGES = {'llvm.mxc.bsm.bpermute', 'llvm.mxc.update.shfl.i32'}
_LANE_IDS = {'llvm.mxc.mbcnt.lo', 'llvm.mxc.mbcnt.hi'}
_C_ARRAY_DTYPES = {'float': 'fp32', 'half_t': 'fp16', 'bfloat16_t': 'bf16',
                   'int': 'i32', 'int32_t': 'i32'}


def _c(value, dtype='i64'):
    return Expr('const', dtype, value=value)


def _s(name, dtype='i64'):
    return Expr('symbol', dtype, symbol=name)


def _e(op, *args, dtype='i64'):
    return Expr(op, dtype, tuple(args))


def _compiler_private_arrays(payload):
    """Independently index local C array declarations and their source lines."""
    declaration = re.compile(
        r'^\s*(?:(?:static|const|volatile|__shared__)\s+)*'
        r'(?P<ctype>[A-Za-z_]\w*)\s+(?P<name>\w+)\s*'
        r'\[\s*(?P<count>\d+)\s*\](?:\s*=\s*[^;]+)?\s*;')
    arrays = {}
    for line, text in enumerate(payload.splitlines(), 1):
        match = declaration.match(text)
        if not match:
            continue
        ctype, ident, count = match['ctype'], match['name'], int(match['count'])
        if ctype not in _C_ARRAY_DTYPES:
            raise ValueError('unregistered compile-input private array type %s at line %d' % (ctype, line))
        if ident in arrays:
            raise ValueError('duplicate compile-input private array declaration: ' + ident)
        arrays[ident] = (ctype, count, line)
    return arrays


def _helper_ids(prefix):
    result = []
    for phase, xor in enumerate((128, 64)):
        result.extend((prefix + 'workspace_entry_' + str(phase),
                       prefix + 'workspace_store_' + str(phase),
                       prefix + 'workspace_ready_' + str(phase),
                       prefix + 'workspace_peer_load_' + str(phase),
                       prefix + 'shared_add_' + str(phase)))
    for k in range(7):
        result.append(prefix + 'exchange_' + str(k))
        if k != 3:
            result.append(prefix + 'lane_add_' + str(k))
    result.append(prefix + 'lane_identity_support')
    return result


def _expected_nodes(family):
    fixed = {
        'input_to_shared', 'input_copy_groups', 'initialize_tile_max',
        'initialize_tile_max_clear', 'private_max_fold', 'local_max_fold_loop',
        'before_max_collective', 'merge_tile_max', 'save_previous_row_max',
        'update_row_max', 'stabilized_tile_exp', 'stabilized_tile_exp_vector',
        'initialize_tile_sum', 'private_sum_fold', 'local_sum_fold_loop',
        'before_sum_collective', 'update_row_sum', 'source_tile_loop',
        'initialize_row_max', 'initialize_row_sum', 'thread_region',
    }
    if family == 'logsumexp':
        fixed |= {'shared_to_tile_local', 'tile_local_copy_groups', 'promote_tile',
                  'promote_tile_lanes', 'promote_tile_groups', 'logsumexp_output_value',
                  'logsumexp_output_store', 'logsumexp_thread0_store'}
    else:
        fixed |= {'shared_to_held', 'promote_tile', 'promote_tile_lanes',
                  'promote_tile_vectors', 'held_tile_copy_and_promote'}
        fixed |= ({'softmax_inverse_sum'} if family == 'softmax' else {'log_softmax_log_sum'})
        fixed |= {'output_shared_reuse', 'output_input_to_shared',
                  'output_input_copy_groups', 'output_shared_to_held',
                  'output_element_value', 'output_math_lanes', 'output_math_vectors',
                  'output_shared_read_and_math', 'output_storage_cast',
                  'output_cast_lanes_vector', 'output_cast_vectors_vector',
                  'output_held_to_shared', 'output_cast_groups_vector',
                  'output_shared_write_ready', 'output_shared_to_global',
                  'output_global_store_groups', 'output_tile_loop'}
    fixed |= set(_helper_ids('max_')) | set(_helper_ids('sum_'))
    return fixed


def _helper_order(prefix):
    out = []
    for phase in range(2):
        out.extend((prefix + 'workspace_entry_' + str(phase),
                    prefix + 'workspace_store_' + str(phase),
                    prefix + 'workspace_ready_' + str(phase),
                    prefix + 'workspace_peer_load_' + str(phase),
                    prefix + 'shared_add_' + str(phase)))
    for k in range(7):
        out.append(prefix + 'exchange_' + str(k))
        if k != 3:
            out.append(prefix + 'lane_add_' + str(k))
    out.append(prefix + 'lane_identity_support')
    return out


def _address_from_flat(buffers, ident, offset):
    b = buffers[ident]
    shape = tuple(x.value for x in b.shape)
    if len(shape) == 1:
        indices = (offset,)
    elif len(shape) == 2:
        indices = (_e('floordiv', offset, _c(shape[1])),
                   _e('mod', offset, _c(shape[1])))
    else:
        raise ValueError('normalization memory view rank outside closed domain: ' + ident)
    return Address(ident, indices, _e('mul', offset, _c(_SIZE[b.storage_dtype])),
                   _c(True, 'bool'), b.space)


def _address_from_indices(buffers, ident, indices):
    b = buffers[ident]
    shape = tuple(x.value for x in b.shape)
    strides = tuple(x.value for x in b.strides)
    offset = _c(0)
    for index, stride in zip(indices, strides):
        offset = _e('add', offset, _e('mul', index, _c(stride)))
    return Address(ident, tuple(indices), _e('mul', offset, _c(_SIZE[b.storage_dtype])),
                   _c(True, 'bool'), b.space)


def _exact_native(ir, ll, llvm_artifact):
    expected = []
    for fn in ll['reachable']:
        ins = tuple(NativeInstruction(i['id'], i['result'], i['opcode'], i['representation_type'],
                                      tuple(i['operands']), tuple(i['successors']), tuple(i['callees']),
                                      i['block'], i['text'],
                                      SourceRef(llvm_artifact.id, llvm_artifact.receipt.sha256, 'llvm',
                                                str(i['line']), 'compile_00/jit_00', 'static_parse'))
                    for i in fn['instructions'])
        expected.append(NativeFunction(fn['symbol'], tuple(fn['parameters']), tuple(fn['blocks']),
                                       ins, fn['symbol']))
    return tuple(ir.native_functions) == tuple(expected) and ir.excluded_functions == tuple(ll['excluded_functions'])


def _bounded_values(ir, family, columns, storage_dtype, tile_count):
    from .cpu_memory_audit import Execution, quantize
    active = min(columns, tile_count * 4096)
    def source(i):
        if i == active - 17:
            return 2.75
        return ((i * 13) % 101 - 50) / 32.0
    execution = Execution(ir, {'public_x': source},
                          limits={'source_tiles': tile_count, 'output_tiles': tile_count}).run()
    values = [quantize(source(i), storage_dtype) for i in range(active)]
    maximum = max(values)
    denom = sum(math.exp(float(v) - maximum) for v in values)
    if family == 'logsumexp':
        actual = execution.mem.read('y', (0,), {'tx': 0})
        expected = quantize(maximum + math.log(denom), storage_dtype)
        error = abs(actual - expected)
    else:
        actual = [execution.mem.read('y', (0, i), {'tx': 0}) for i in range(active)]
        if family == 'softmax':
            expected = [quantize(math.exp(float(v) - maximum) / denom, storage_dtype) for v in values]
        else:
            expected = [quantize((float(v) - maximum) - math.log(denom), storage_dtype) for v in values]
        error = max(abs(x - y) for x, y in zip(actual, expected))
    tolerance = 0.03 if storage_dtype == 'bf16' else 0.006
    expected_barriers = (10 + (2 if family != 'logsumexp' else 0)) * tile_count
    expected_exchanges = 14 * tile_count
    if error > tolerance or execution.barriers != expected_barriers or execution.exchanges != expected_exchanges:
        raise ValueError('bounded source-domain CPU witness mismatch: error=%r barriers=%r/%r exchanges=%r/%r' %
                         (error, execution.barriers, expected_barriers, execution.exchanges, expected_exchanges))
    if any(key[0] == 'public_x' for key in execution.mem.cells):
        raise ValueError('candidate modified the public input backing')
    if family == 'softmax':
        total = sum(actual)
        if abs(total - 1.0) > (0.03 if storage_dtype == 'bf16' else 0.006):
            raise ValueError('softmax bounded output does not normalize: ' + repr(total))
    return {'family': family, 'elements': active, 'full_columns': columns,
            'source_tiles_interpreted': tile_count, 'storage_dtype': storage_dtype,
            'max_abs_error': error, 'barrier_rounds': execution.barriers,
            'exchange_rounds': execution.exchanges,
            'scope': 'candidate IR CPU witness with synthetic finite input, including two tile carry; no deleted inputs, device ISA, FTZ or physical timing claim'}


def audit(bundle, ir, alignment=()):
    if 'm2.cooperative_normalization_native_values/1' in ir.rule_versions or any(n.primitive_work for n in ir.nodes):
        from .normalization_primitives_audit import audit as native_audit
        return native_audit(bundle, ir, alignment)
    artifacts = {a.role: a for a in bundle.artifacts}
    artifacts.update({a.id: a for a in bundle.artifacts})
    nodes = {n.id: n for n in ir.nodes}
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else 'unknown'

    def check(key, ok, detail, mapped=(), roles=('tir', 'compile_input', 'llvm')):
        refs = tuple(SourceRef(artifacts[k].id, artifacts[k].receipt.sha256, k,
                               'independent normalization audit/' + key,
                               'compile_00/jit_00', 'static_parse')
                     for k in roles if k in artifacts)
        mapped_ids=tuple(mapped) or (tuple(ir.stages[0].roots) if ir.stages else ())
        lines.append(AuditLine(key, refs, symbol, 'whole archived C500 normalization core',
                               'compiled execution fact', mapped_ids, None,
                               detail, 'mapped' if ok else 'conflict', '' if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic('NORMALIZATION_' + key.upper(), 'error', detail,
                                          tuple(mapped), 'blocks Program build/export/analyze'))

    try:
        validate_ir(ir)
        data, f, native = validate_sources(bundle)
        by, t, m, h, ll, config = data
        family, tiles, columns = f['family'], f['tiles'], f['columns']
        declared_arrays = _compiler_private_arrays(by['compile_input'].payload)
        buffers = {b.id: b for b in ir.buffers}
        expected_ids = _expected_nodes(family)
        check('closed_node_inventory', set(nodes) == expected_ids and
              ir.stages[0].roots == ('thread_region',),
              'exact source-family node inventory; no unaccounted Compute, memory node, loop or hidden branch',
              tuple(sorted(set(nodes) ^ expected_ids)))

        expected_order = ['input_copy_groups']
        expected_order += (['tile_local_copy_groups', 'promote_tile_groups']
                           if family == 'logsumexp' else ['held_tile_copy_and_promote'])
        expected_order += ['initialize_tile_max', 'initialize_tile_max_clear',
                           'local_max_fold_loop', 'before_max_collective']
        expected_order += _helper_order('max_')
        expected_order += ['merge_tile_max', 'save_previous_row_max', 'update_row_max',
                           'stabilized_tile_exp_vector', 'initialize_tile_sum',
                           'local_sum_fold_loop', 'before_sum_collective']
        expected_order += _helper_order('sum_')
        expected_order += ['update_row_sum']
        tree_ok = (tuple(nodes['source_tile_loop'].children) == tuple(expected_order)
                   and nodes['source_tile_loop'].kind == 'for'
                   and nodes['source_tile_loop'].domain == 'source_tiles'
                   and nodes['local_max_fold_loop'].children == ('private_max_fold',)
                   and nodes['local_sum_fold_loop'].children == ('private_sum_fold',))
        roots = tuple(nodes['thread_region'].children)
        if family == 'logsumexp':
            tree_ok &= roots == ('initialize_row_max', 'initialize_row_sum', 'source_tile_loop',
                                 'logsumexp_output_value', 'logsumexp_thread0_store')
            tree_ok &= nodes['logsumexp_thread0_store'].children == ('logsumexp_output_store',)
        else:
            post = 'softmax_inverse_sum' if family == 'softmax' else 'log_softmax_log_sum'
            tree_ok &= roots == ('initialize_row_max', 'initialize_row_sum', 'source_tile_loop',
                                 post, 'output_tile_loop')
            tree_ok &= tuple(nodes['output_tile_loop'].children) == (
                'output_shared_reuse', 'output_input_copy_groups', 'output_shared_read_and_math',
                'output_cast_groups_vector', 'output_shared_write_ready', 'output_global_store_groups')
            tree_ok &= nodes['output_shared_read_and_math'].children == (
                'output_shared_to_held', 'output_math_vectors')
            tree_ok &= nodes['output_math_vectors'].children == ('output_math_lanes',)
            tree_ok &= nodes['output_math_lanes'].children == ('output_element_value',)
            tree_ok &= nodes['output_cast_groups_vector'].children == (
                'output_cast_vectors_vector', 'output_held_to_shared')
            tree_ok &= nodes['output_cast_vectors_vector'].children == ('output_cast_lanes_vector',)
            tree_ok &= nodes['output_cast_lanes_vector'].children == ('output_storage_cast',)
        check('ordered_execution_tree', tree_ok,
              'source serial tile, local carry folds, max and sum collectives, online recurrence, and optional output tile loop retain source order',
              ('thread_region', 'source_tile_loop', 'local_max_fold_loop', 'local_sum_fold_loop',
               'output_tile_loop') if family != 'logsumexp' else
              ('thread_region', 'source_tile_loop', 'local_max_fold_loop', 'local_sum_fold_loop'))

        # Recompute buffer expectations from TIR, actual MACA private arrays,
        # and the independently validated public wrapper. Helper scratch names
        # are the two explicit expansions, not arbitrary candidate extras.
        expected_buffer_ids = set(t['buffers']) | {'public_x', 'public_y', 'workspace', 'workspace_1'}
        expected_buffer_ids |= {r['buffer'] for r in m['private_arrays']}
        expected_buffer_ids |= set(declared_arrays)
        for prefix in ('max_', 'sum_'):
            expected_buffer_ids |= {prefix + 'workspace_peer', prefix + 'lane_identity_token'}
            expected_buffer_ids |= {prefix + 'exchange_value_' + str(k) for k in range(7)}
        check('closed_buffer_inventory', set(buffers) == expected_buffer_ids,
              'every TIR/MACA private/shared/public view and both typed helper scratch expansions are present, with no extra backing',
              tuple(sorted(set(buffers) ^ expected_buffer_ids)))

        array_layout_ok = True
        array_layout_failures = []
        parser_arrays = {r['buffer']: (r['ctype'], r['elements']) for r in m['private_arrays']}
        for ident, (ctype, elements, line) in declared_arrays.items():
            b = buffers.get(ident)
            is_preexisting_tir_or_parser_view = ident in t['buffers'] or ident in parser_arrays
            ok = (b is not None and b.scope == 'root' and b.space == 'private'
                  and b.storage_dtype == _C_ARRAY_DTYPES[ctype]
                  and tuple(x.value for x in b.shape) == (elements,)
                  and b.alias_of is None and b.byte_offset is None
                  and (is_preexisting_tir_or_parser_view or b.identity == 'compiler_private')
                  and any(ref.layer == 'compile_input' and ref.locator == str(line)
                          and ref.sha256 == by['compile_input'].receipt.sha256 for ref in b.sources))
            if ident in parser_arrays:
                ok &= parser_arrays[ident] == (ctype, elements)
            if not ok:
                array_layout_failures.append(ident)
            array_layout_ok &= ok
        check('compiler_private_array_layout', array_layout_ok,
              'each actual C local array has exact element count, storage dtype, private space, no backing alias and a line/hash-bound source reference',
              tuple(sorted(array_layout_failures)), ('compile_input', 'tir'))

        binding = f['binding']
        alias_ok = (buffers['x'].alias_of == 'public_x' and buffers['x'].identity == 'kernel_view'
                    and tuple(v.value for v in buffers['public_x'].shape) == tuple(binding['public_input_shape'])
                    and buffers['y'].alias_of == 'public_y' and buffers['y'].identity == 'kernel_view'
                    and tuple(v.value for v in buffers['public_y'].shape) == tuple(binding['public_output_shape'])
                    and buffers['public_x'].alias_of is None and buffers['public_y'].alias_of is None
                    and buffers['public_x'].id != buffers['public_y'].id
                    and tuple(v.value for v in buffers['x'].shape) == tuple(binding['core_input_shape'])
                    and tuple(v.value for v in buffers['y'].shape) == tuple(binding['core_output_shape']))
        if family != 'logsumexp':
            alias_ok &= buffers['p2_shared'].alias_of == 'shared_buf'
        for wid in ('workspace', 'workspace_1'):
            record = next(v for v in m['shared'] if v['buffer'] == wid)
            b = buffers[wid]
            alias_ok &= (tuple(x.value for x in b.shape) == (256,) and b.storage_dtype == 'fp32'
                         and b.space == 'shared' and (b.byte_offset.value if b.byte_offset else None) == record['byte_offset']
                         and b.alias_of == ('shared_buf' if record['byte_offset'] == 0 else None))
        check('public_view_and_workspace_identity', alias_ok,
              'public x/y backing roots are distinct; compiler core views match frozen reshape/restore, and helper workspace shape/offset/alias agrees with MACA',
              ('input_to_shared', 'logsumexp_output_store') if family == 'logsumexp'
              else ('input_to_shared', 'output_shared_to_global'),
              ('inputs', 'wrapper_operator_leaf', 'wrapper_kernel_actual',
               'wrapper_view_helper', 'wrapper_axis_helper', 'tir', 'compile_input'))

        raw_shared = {x['buffer']: x for x in m['shared']}
        resource = {x.name: x.fact for x in ir.resources}
        check('actual_shared_resource', 'dynamic_shared_memory_bytes' in resource
              and resource['dynamic_shared_memory_bytes'].value == f['dynamic_shared']
              and resource['dynamic_shared_memory_bytes'].origin == 'direct_record'
              and all(buffers[k].byte_offset.value == raw_shared[k]['byte_offset']
                      for k in raw_shared if k in buffers),
              'dynamic shared bytes and each compiler shared offset are direct recorded values',
              ('input_to_shared', 'max_workspace_store_0', 'sum_workspace_store_0'))

        # Full compiler SSA/CFG and helper graph must remain byte-bound.
        native_ok = _exact_native(ir, ll, by['llvm'])
        check('full_native_graph', native_ok,
              'all reachable typed LLVM instructions, operands, CFG edges, source lines, hashes and exclusions match the selected kernel',
              ('max_exchange_0', 'sum_exchange_0'))

        # The TIR and MACA contract establishes family math independently;
        # here every candidate Math node is compared to a closed formula.
        def load(name, *idx, dtype=None):
            if not idx:
                idx = tuple(_c(0) for _ in buffers[name].shape)
            return Expr('load', dtype or buffers[name].storage_dtype, tuple(idx), buffer=name)
        formulas = {
            'initialize_tile_max': Expr('negative_infinity', 'fp32'),
            'initialize_tile_max_clear': Expr('negative_infinity', 'fp32'),
            'initialize_row_max': Expr('negative_infinity', 'fp32'),
            'initialize_row_sum': _c(0.0, 'fp32'),
            'initialize_tile_sum': _c(0.0, 'fp32'),
            'merge_tile_max': _e('max', load('tile_max'), load('tile_max_clear'), dtype='fp32'),
            'save_previous_row_max': load('row_max'),
            'update_row_max': _e('max', load('row_max'), load('tile_max'), dtype='fp32'),
            'stabilized_tile_exp': _e('exp', _e('sub', load('tile_f32', _s('exp_lane')),
                                                 load('row_max'), dtype='fp32'), dtype='fp32'),
            'update_row_sum': _e('add',
                _e('mul', load('row_sum'), _e('exp', _e('sub', load('prev_max'),
                                                         load('row_max'), dtype='fp32'), dtype='fp32'),
                   dtype='fp32'), load('tile_sum'), dtype='fp32'),
        }
        maxidx = _e('add', _e('mul', _e('bit_and', _s('rv'), _c(1)), _c(8)),
                    _e('shift_right', _s('rv'), _c(1)))
        sumidx = _e('add', _e('mul', _e('bit_and', _s('rv_1'), _c(1)), _c(8)),
                    _e('shift_right', _s('rv_1'), _c(1)))
        if family == 'logsumexp':
            promote_index = _e('add', _e('mul', _s('i_2'), _c(4)), _s('cast_lane'))
            formulas['promote_tile'] = _e(
                'cast', load('tile_local', promote_index), dtype='fp32')
        else:
            promote_index = _e('add', _e('mul', _s('vec'), _c(4)), _s('cast_lane'))
            formulas['promote_tile'] = _e(
                'cast', load('shared_buf_local_cast', promote_index), dtype='fp32')
        formulas['private_max_fold'] = _e('max', load('tile_max_clear'),
                                          load('tile_f32', maxidx), dtype='fp32')
        formulas['private_sum_fold'] = _e('add', load('tile_sum'),
                                          load('tile_f32', sumidx), dtype='fp32')
        if family == 'logsumexp':
            final = _e('add', load('row_max'),
                       _e('log', load('row_sum'), dtype='fp32'), dtype='fp32')
            formulas['logsumexp_output_value'] = _e('cast', final, dtype=buffers['out_local'].storage_dtype)
        elif family == 'softmax':
            formulas['softmax_inverse_sum'] = _e('div', _c(1.0, 'fp32'), load('row_sum'), dtype='fp32')
            invalue = _e('cast', load('p2_shared_local_cast_1',
                                     _e('add', _e('mul', _s('vec_1'), _c(4)), _s('output_lane'))),
                         dtype='fp32')
            formulas['output_element_value'] = _e('mul',
                _e('exp', _e('sub', invalue, load('row_max'), dtype='fp32'), dtype='fp32'),
                load('inv_sum'), dtype='fp32')
            outindex = _e('add', _e('mul', _s('i_5'), _c(8)),
                          _e('add', _e('mul', _s('vec_2'), _c(4)), _s('cast_output_lane')))
            formulas['output_storage_cast'] = _e('cast', load('p2_f32', outindex),
                                                 dtype=buffers['p2_shared_local_cast_2'].storage_dtype)
        else:
            formulas['log_softmax_log_sum'] = _e('log', load('row_sum'), dtype='fp32')
            invalue = _e('cast', load('p2_shared_local_cast_1',
                                     _e('add', _e('mul', _s('vec_1'), _c(4)), _s('output_lane'))),
                         dtype='fp32')
            formulas['output_element_value'] = _e('sub',
                _e('sub', invalue, load('row_max'), dtype='fp32'),
                load('log_sum'), dtype='fp32')
            outindex = _e('add', _e('mul', _s('i_5'), _c(8)),
                          _e('add', _e('mul', _s('vec_2'), _c(4)), _s('cast_output_lane')))
            formulas['output_storage_cast'] = _e('cast', load('p2_f32', outindex),
                                                 dtype=buffers['p2_shared_local_cast_2'].storage_dtype)
        if family == 'logsumexp':
            formulas['logsumexp_output_value'] = _e('cast', final,
                                                    dtype=buffers['out_local'].storage_dtype)

        for prefix, accumulator, peer, operation in (
            ('max_', 'tile_max_clear', 'max_workspace_peer', 'max'),
            ('sum_', 'tile_sum', 'sum_workspace_peer', 'add')):
            for k in range(2):
                formulas[prefix + 'shared_add_' + str(k)] = _e(
                    operation, load(accumulator), load(peer), dtype='fp32')
            for k in (0, 1, 2, 4, 5, 6):
                formulas[prefix + 'lane_add_' + str(k)] = _e(
                    operation, load(accumulator),
                    load(prefix + 'exchange_value_' + str(k)), dtype='fp32')
        math_nodes = {n.id: n for n in ir.nodes if n.kind == 'math'}
        math_ok = set(math_nodes) == set(formulas) and all(math_nodes[k].expression == v for k, v in formulas.items())
        check('all_math_operands_and_formula', math_ok,
              'every Compute expression, operand identity, reduction operation, online carry and output formula matches the independently authored typed specification',
              tuple(sorted(formulas)))

        # Every physical compiler copy is independently remapped from the
        # archived MACA access expression to typed IR addresses.
        copies = copy_accesses(by['compile_input'].payload)
        def raw_pair(src, dst):
            found = [x for x in copies if x['right'] and x['left']
                     and x['right']['buffer'] == src and x['left']['buffer'] == dst]
            if len(found) != 1:
                raise ValueError('compiler copy pair ambiguous/missing: ' + src + ' -> ' + dst)
            return found[0]
        physical_pairs = {
            'input_to_shared': ('x', 'shared_buf'),
        }
        if family == 'logsumexp':
            physical_pairs['shared_to_tile_local'] = ('shared_buf', 'tile_local')
        else:
            physical_pairs.update({
                'shared_to_held': ('shared_buf', 'shared_buf_local_cast'),
                'output_input_to_shared': ('x', 'p2_shared'),
                'output_shared_to_held': ('p2_shared', 'p2_shared_local_cast_1'),
                'output_held_to_shared': ('p2_shared_local_cast_2', 'p2_shared'),
                'output_shared_to_global': ('p2_shared', 'y'),
            })
        memory_ok = True
        for ident, (src, dst) in physical_pairs.items():
            raw = raw_pair(src, dst)
            n = nodes[ident]
            memory_ok &= (n.buffer_reads == (src,) and n.buffer_writes == (dst,)
                          and n.address == _address_from_flat(buffers, src, raw['right']['offset'])
                          and n.destination_address == _address_from_flat(buffers, dst, raw['left']['offset'])
                          and n.work.unit == 'bytes'
                          and n.work.per_invocation == _c(raw['right']['bytes'])
                          and n.work.source_sites == 1
                          and n.work.incorporated_domains == ()
                          and any(ref.layer == 'compile_input' and ref.locator == str(raw['line'])
                                  and ref.sha256 == by['compile_input'].receipt.sha256 for ref in n.sources))
        if family == 'logsumexp':
            memory_ok &= nodes['logsumexp_output_store'].address == _address_from_indices(
                buffers, 'out_local', (_c(0),))
            memory_ok &= nodes['logsumexp_output_store'].destination_address == _address_from_indices(
                buffers, 'y', (_s('bx'),))
        for prefix, acc, workspace, peer in (
            ('max_', 'tile_max_clear', 'workspace_1', 'max_workspace_peer'),
            ('sum_', 'tile_sum', 'workspace', 'sum_workspace_peer')):
            for k, xor in enumerate((128, 64)):
                store = nodes[prefix + 'workspace_store_' + str(k)]
                peerread = nodes[prefix + 'workspace_peer_load_' + str(k)]
                memory_ok &= (store.buffer_reads == (acc,) and store.buffer_writes == (workspace,)
                              and store.address == _address_from_indices(buffers, acc, (_c(0),))
                              and store.destination_address == _address_from_indices(buffers, workspace, (_s('tx'),))
                              and store.work.unit == 'bytes' and store.work.per_invocation == _c(4))
                peeridx = _e('bit_xor', _s('tx'), _c(xor))
                memory_ok &= (peerread.buffer_reads == (workspace,) and peerread.buffer_writes == (peer,)
                              and peerread.address == _address_from_indices(buffers, workspace, (peeridx,))
                              and peerread.destination_address == _address_from_indices(buffers, peer, (_c(0),))
                              and peerread.work.unit == 'bytes' and peerread.work.per_invocation == _c(4))
        check('all_physical_addresses_and_bytes', bool(memory_ok),
              'every global/shared/private copy address, actual space, byte extent and workspace peer address matches source expressions',
              tuple(physical_pairs) + tuple(prefix + 'workspace_store_' + str(k)
                                             for prefix in ('max_', 'sum_') for k in range(2)))

        domain = {d.id: d for d in ir.domains}
        expected_work_domains = {
            'input_to_shared': ('threads', 'global_copy_groups', 'source_tiles'),
            'promote_tile': (('threads', 'cast_groups', 'cast_lanes', 'source_tiles')
                             if family == 'logsumexp' else
                             ('threads', 'local_copy_groups', 'cast_vectors', 'cast_lanes', 'source_tiles')),
            'initialize_tile_max': ('threads', 'source_tiles'),
            'initialize_tile_max_clear': ('threads', 'source_tiles'),
            'private_max_fold': ('threads', 'local_max_fold', 'source_tiles'),
            'merge_tile_max': ('threads', 'source_tiles'),
            'save_previous_row_max': ('threads', 'source_tiles'),
            'update_row_max': ('threads', 'source_tiles'),
            'stabilized_tile_exp': ('threads', 'exp_lanes', 'source_tiles'),
            'initialize_tile_sum': ('threads', 'source_tiles'),
            'private_sum_fold': ('threads', 'local_sum_fold', 'source_tiles'),
            'update_row_sum': ('threads', 'source_tiles'),
            'initialize_row_max': ('threads',),
            'initialize_row_sum': ('threads',),
        }
        if family == 'logsumexp':
            expected_work_domains['shared_to_tile_local'] = ('threads', 'local_copy_groups', 'source_tiles')
            expected_work_domains['logsumexp_output_value'] = ('threads',)
            expected_work_domains['logsumexp_output_store'] = ()
        else:
            expected_work_domains['shared_to_held'] = ('threads', 'local_copy_groups', 'source_tiles')
            expected_work_domains['softmax_inverse_sum' if family == 'softmax'
                                  else 'log_softmax_log_sum'] = ('threads',)
            expected_work_domains.update({
                'output_input_to_shared': ('threads', 'output_copy_groups', 'output_tiles'),
                'output_shared_to_held': ('threads', 'output_local_groups', 'output_tiles'),
                'output_element_value': ('threads', 'output_local_groups', 'output_vectors',
                                         'output_lanes', 'output_tiles'),
                'output_storage_cast': ('threads', 'output_cast_groups', 'output_cast_vectors',
                                        'output_cast_lanes', 'output_tiles'),
                'output_held_to_shared': ('threads', 'output_cast_groups', 'output_tiles'),
                'output_shared_to_global': ('threads', 'output_store_groups', 'output_tiles'),
            })
        for prefix in ('max_', 'sum_'):
            for k in range(2):
                expected_work_domains[prefix + 'workspace_store_' + str(k)] = ('threads', 'source_tiles')
                expected_work_domains[prefix + 'workspace_peer_load_' + str(k)] = ('threads', 'source_tiles')
                expected_work_domains[prefix + 'shared_add_' + str(k)] = ('threads', 'source_tiles')
            for k in (0, 1, 2, 4, 5, 6):
                expected_work_domains[prefix + 'lane_add_' + str(k)] = ('threads', 'source_tiles')
            expected_work_domains[prefix + 'lane_identity_support'] = ('threads', 'source_tiles')
        work_ok = True
        bad_work = []
        for n in ir.nodes:
            if n.work is None:
                continue
            if n.id in {'before_max_collective', 'before_sum_collective',
                         'max_workspace_entry_0', 'max_workspace_ready_0',
                         'max_workspace_entry_1', 'max_workspace_ready_1',
                         'sum_workspace_entry_0', 'sum_workspace_ready_0',
                         'sum_workspace_entry_1', 'sum_workspace_ready_1'}:
                expected_work_domains[n.id] = ('source_tiles',)
            if n.id in {'output_shared_reuse', 'output_shared_write_ready'}:
                expected_work_domains[n.id] = ('output_tiles',)
            if n.id.startswith(('max_exchange_', 'sum_exchange_')):
                expected_work_domains[n.id] = ('source_tiles',)
            want_domains = expected_work_domains.get(n.id)
            product = math.prod(domain[d].extent.value for d in n.work.domains) if n.work.domains else 1
            work_ok &= (want_domains is not None and n.work.domains == want_domains
                        and n.work.source_sites == 1
                        and n.work.incorporated_domains == ()
                        and n.work.actual_executions == _c(product)
                        and isinstance(n.work.billed_amount, Unknown)
                        and isinstance(n.work.conversion_rule, Unknown)
                        and n.work.billing_unit == 'unbound')
            if not (want_domains is not None and n.work.domains == want_domains
                    and n.work.source_sites == 1 and n.work.incorporated_domains == ()
                    and n.work.actual_executions == _c(product)
                    and isinstance(n.work.billed_amount, Unknown)
                    and isinstance(n.work.conversion_rule, Unknown)
                    and n.work.billing_unit == 'unbound'):
                bad_work.append((n.id, n.work.unit, n.work.domains, want_domains,
                                 n.work.source_sites, n.work.actual_executions, product))
        work_ids = {n.id for n in ir.nodes if n.work}
        extra_work = sorted(set(expected_work_domains) - work_ids)
        missing_work = sorted(work_ids - set(expected_work_domains))
        work_ok &= not extra_work and not missing_work
        check('work_units_and_domains', bool(work_ok),
              'every source site, per-invocation amount, dynamic serial/vector/thread factor and unknown billing amount has the family-specific unit and one-owner domain; mismatches=' + repr(bad_work) + '; extra_expected=' + repr(extra_work) + '; missing_expected=' + repr(missing_work),
              tuple(sorted(expected_work_domains)))

        expected_threads = 256
        sync_ok = True
        barrier_nodes = [n for n in ir.nodes if n.sync and n.sync.kind == 'barrier']
        for n in barrier_nodes:
            want_domain = 'output_tiles' if n.id in {'output_shared_reuse', 'output_shared_write_ready'} else 'source_tiles'
            sync_ok &= (n.sync.scope == 'cta' and n.sync.participants == ('threads',)
                        and n.work is not None and n.work.unit == 'barrier_rounds'
                        and n.work.per_invocation == _c(1)
                        and n.work.domains == (want_domain,)
                        and not n.work.incorporated_domains)
        expected_barriers = (10 + (2 if family != 'logsumexp' else 0)) * tiles
        dynamic_barriers = sum(n.work.actual_executions.value for n in barrier_nodes)
        sync_ok &= len(barrier_nodes) == (10 if family == 'logsumexp' else 12)
        sync_ok &= dynamic_barriers == expected_barriers
        expected_exchanges = 14
        exchange_nodes = [n for n in ir.nodes if n.exchange is not None]
        sync_ok &= len(exchange_nodes) == expected_exchanges
        for n in exchange_nodes:
            expected_domain = ('source_tiles',)
            sync_ok &= (n.work.unit == 'exchange_rounds' and n.work.domains == expected_domain
                        and n.sync.scope == 'native64' and n.sync.participants == ('threads',)
                        and n.exchange.group_width == 64 and n.exchange.bound_ctrl is False)
        sync_ok &= sum(n.work.actual_executions.value for n in exchange_nodes) == 14 * tiles
        # The work domain must never count CTA participants for a collective.
        sync_ok &= all('threads' not in n.work.domains and not n.work.incorporated_domains
                       for n in barrier_nodes + exchange_nodes)
        check('collective_round_accounting', bool(sync_ok),
              'CTA barrier rounds and native exchange rounds count serial invocation only; participant threads are not multiplied into synchronization work',
              tuple(n.id for n in barrier_nodes + exchange_nodes))

        # Associate each source call and barrier with its exact native site.
        native_exchange_sites = [i for fn in ll['reachable'] for i in fn['instructions']
                                 if set(i['callees']) & _EXCHANGES]
        native_barrier_sites = [i for fn in ll['reachable'] for i in fn['instructions']
                                if 'llvm.mxc.barrier' in i['callees']]
        native_lane_sites = [i for fn in ll['reachable'] for i in fn['instructions']
                             if set(i['callees']) & _LANE_IDS]
        site_ok = len(native_exchange_sites) == 14 and len(native_barrier_sites) == len(barrier_nodes)
        for prefix, group in (('max_', native_exchange_sites[:7]),
                              ('sum_', native_exchange_sites[7:])):
            for k, instruction in enumerate(group):
                node = nodes[prefix + 'exchange_' + str(k)]
                locators = tuple(ref.locator for ref in node.sources
                                 if ref.layer == 'llvm' and ref.artifact_id == by['llvm'].id)
                site_ok &= locators == (str(instruction['line']),)
        associated_barriers = []
        for node in barrier_nodes:
            associated_barriers.extend(ref.locator for ref in node.sources
                                       if ref.layer == 'llvm' and ref.artifact_id == by['llvm'].id)
        site_ok &= sorted(associated_barriers) == sorted(str(i['line']) for i in native_barrier_sites)
        for prefix, group in (('max_', native_lane_sites[:4]), ('sum_', native_lane_sites[4:8])):
            node = nodes[prefix + 'lane_identity_support']
            ids = tuple(i['id'] for i in group if set(i['callees']) & _LANE_IDS)
            site_ok &= node.native_support is not None and node.native_support.instruction_ids == ids
        check('native_sites_associated_once', bool(site_ok),
              'each Max/Sum exchange and barrier site is linked once to the correct IR collective/source scope',
              tuple(n.id for n in exchange_nodes + barrier_nodes))

        # Verify every dynamic site group and all domain factors.
        domain = {d.id: d for d in ir.domains}
        domain_ok = (domain.get('source_tiles') is not None
                     and domain['source_tiles'].kind == 'serial'
                     and domain['source_tiles'].extent == _c(tiles)
                     and domain['source_tiles'].iterator == 't')
        if family != 'logsumexp':
            domain_ok &= (domain.get('output_tiles') is not None
                          and domain['output_tiles'].kind == 'serial'
                          and domain['output_tiles'].extent == _c(tiles)
                          and domain['output_tiles'].iterator == 't_1')
        domain_ok &= len([d for d in ir.domains if d.dimension == 'threadIdx.x']) == 1
        domain_ok &= all(d.kind == 'serial' for d in (domain['local_max_fold'], domain['local_sum_fold']))
        domain_ok &= all(domain[k].extent == _c(16) for k in ('local_max_fold', 'local_sum_fold', 'exp_lanes'))
        domain_ok &= (ir.stages[0].block[0].value == expected_threads and
                      ir.stages[0].grid[0].value == f['rows'])
        check('serial_parallel_vector_domains', bool(domain_ok),
              '256 participants, 16 private serial fold steps, 16 scalar lane values and source/output tile loops remain separate factors',
              ('source_tile_loop', 'local_max_fold_loop', 'local_sum_fold_loop') +
              (('output_tile_loop',) if family != 'logsumexp' else ()))

        dependency_ok = {(d.id, d.kind, d.source, d.target, d.loop, d.distance)
                         for d in ir.dependencies} == {
            ('private_max_carry', 'carry', 'private_max_fold', 'private_max_fold', 'local_max_fold_loop', 1),
            ('private_sum_carry', 'carry', 'private_sum_fold', 'private_sum_fold', 'local_sum_fold_loop', 1),
            ('online_max_tile_carry', 'carry', 'update_row_max', 'update_row_max', 'source_tile_loop', 1),
            ('online_sum_tile_carry', 'carry', 'update_row_sum', 'update_row_sum', 'source_tile_loop', 1),
        }
        check('ordered_carry_dependencies', dependency_ok,
              'private serial folds and cross-tile online maximum/sum recurrences have explicit loop-scoped carries',
              ('private_max_fold', 'private_sum_fold', 'update_row_max', 'update_row_sum'))

        # Hash identity is checked recursively, including lower-layer evidence.
        def refs(value):
            if isinstance(value, SourceRef):
                yield value
            elif is_dataclass(value):
                for fld in fields(value):
                    yield from refs(getattr(value, fld.name))
            elif isinstance(value, (tuple, list)):
                for child in value:
                    yield from refs(child)
        trusted = {a.id: a.receipt.sha256 for a in bundle.artifacts}
        hash_ok = all(trusted.get(ref.artifact_id) == ref.sha256 for ref in refs(ir))
        check('source_hash_associations', hash_ok,
              'every IR source reference retains the exact admitted artifact hash')

        if not diagnostics:
            witness = _bounded_values(ir, family, columns, _STORAGE_DTYPE[f['dtype']], min(tiles, 2))
            check('cpu_values_and_collectives', True,
                  'actual candidate IR matches an independent stable reference and the source-derived barrier/exchange count: ' + str(witness),
                  ('source_tile_loop', 'update_row_max', 'update_row_sum',
                   'output_tile_loop') if family != 'logsumexp' else
                  ('source_tile_loop', 'update_row_max', 'update_row_sum'))
        else:
            check('cpu_values_and_collectives', False,
                  'not run because a structural/compiler fact already conflicts',
                  ('source_tile_loop',))
    except Exception as ex:
        refs = tuple(SourceRef(artifacts[k].id, artifacts[k].receipt.sha256, k,
                               'independent normalization audit exception',
                               'compile_00/jit_00', 'static_parse')
                     for k in ('tir', 'compile_input', 'llvm') if k in artifacts)
        lines.append(AuditLine('audit_exception', refs, symbol, 'whole archived core',
                               'audit execution', tuple(nodes), None,
                               type(ex).__name__ + ': ' + str(ex), 'conflict',
                               'independent audit could not establish complete semantic coverage'))
        diagnostics.append(Diagnostic('NORMALIZATION_AUDIT_EXCEPTION', 'error',
                                      type(ex).__name__ + ': ' + str(ex),
                                      tuple(nodes), 'blocks Program build/export/analyze'))
    return EvidenceAudit('ts-c500.evidence-audit/2',
                         'failed' if diagnostics else 'pass',
                         'independent-cooperative-normalization/1',
                         'source contract and raw evidence are independently checked against a closed IR inventory, exact typed formulas, buffer/address/collective/domain/carry spec and bounded CPU values; no assembler or ProgramBuilder',
                         tuple(lines), tuple(diagnostics),
                         'All fields cover admitted original logsumexp/softmax/log_softmax inputs. Bounded witness uses synthetic values and two source tiles for long rows; it is not the deleted original input, device final-ISA/FTZ proof, or physical-cost certification.')
