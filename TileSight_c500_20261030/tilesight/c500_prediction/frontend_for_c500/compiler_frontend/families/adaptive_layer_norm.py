"""Compiler-evidence AdaptiveLayerNorm: padded S1 and staged S2 rows."""
from dataclasses import replace

from .compiled import Assembly, DT, c, e, s
from .qualified_helper import emit as emit_helper
from .native_group import close
from .receipts import scalar_catalog
from ..adaptive_layer_norm_contract import validate_sources
from ..two_pass_native_facts import describe
from ..literal_native_demands import demands_literal
from ..parsers.static import UnsupportedSyntax
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE = 'm2.adaptive_layer_norm/1'


def _cost(a, parts, key, lanes, branches):
    primitive = demands_literal(a.by, a.ll, parts[key], lanes, branches)[0]
    node = a.nodes[-1]
    a.nodes[-1] = replace(node, primitive_work=primitive,
                          types=replace(node.types,
                                        execution_work=';'.join(sorted({v.execution_dtype for v in primitive})),
                                        program_pricing='fp32'))
    return node.id


def _set_executions(a, ident, executions):
    pos = next(i for i, node in enumerate(a.nodes) if node.id == ident)
    node = a.nodes[pos]
    a.nodes[pos] = replace(node, work=replace(node.work, actual_executions=c(executions)))


def _collective(a, roots, native, number, tile):
    prefix = 'p' + str(number) + '_'
    parts = native['parts']
    branches = native['conditional_branches']
    scope = a.scope(prefix + 'fold_scope', 'root', 'loop')
    iterator = prefix + 'rv'
    domain = prefix + 'private_fold'
    width = tile // 128
    a.sym(iterator, 'i64', scope, 'loop')
    a.domain(domain, scope, 'serial', iterator, width, 'source_private_value_order',
             'true serial per-thread FP32 recurrence; retained independently of native cost')
    if tile == 1280:
        index = e('add', e('mul', e('mod', s(iterator), c(5)), c(2)),
                  e('floordiv', s(iterator), c(5)))
    else:
        index = e('add', e('mul', e('bit_and', s(iterator), c(3)), c(8)),
                  e('shift_right', s(iterator), c(2)))
    init = a.math(prefix + 'initialize_accumulator', c(0., 'fp32'), (), ('acc',), domains=('threads',))
    add = a.math(prefix + 'private_add',
                 e('add', a.load('acc'), a.load('x_f32', (index,)), dtype='fp32'),
                 ('acc', 'x_f32'), ('acc',), domains=('threads', domain), scope=scope,
                 role='source ordered FP32 accumulator update, one true carried step per RV')
    loop = a.node(prefix + 'private_loop', 'for', scope, children=(add,), domain=domain)
    a.deps.append(Dependency(prefix + 'accumulator_carry', 'carry', add, add, None, loop, 1,
                             a.source_all()))
    primitive = demands_literal(a.by, a.ll, parts['private' + str(number)], 1, branches)[0]
    roots.append(init)
    roots.append(close(a, prefix + 'native_fold', (add,), (loop,), primitive))


def assemble(a, facts, native):
    rows, columns, tile, pad = facts['rows'], facts['columns'], facts['tile'], facts['padding']
    dt = DT[facts['dtype']]
    dtype = facts['dtype']
    branches = native['conditional_branches']
    parts = native['parts']
    roots = []

    # The TIR _dummy formal is a dead optional placeholder. It is deliberately
    # absent from the actual device binding and from the executable buffer set;
    # its source identity is retained as a proved optimization relation below.
    a.buffers[:] = [buffer for buffer in a.buffers if buffer.id != '_dummy']
    if tile == 1280:
        for ident, shape, storage in (
            ('padding_zero', (2,), dt),
            ('shared_buf_local_cast_2', (2,), dt),
            ('scale_local_cast_1', (2,), dt),
            ('shift_local_cast_3', (2,), dt),
            ('y_local_cast', (2,), dt),
        ):
            a.buffer(ident, shape, storage, 'private', 'compiler_private')
    a.buffer('workspace_1', (128,), 'fp32', 'shared')
    a.buffer('workspace', (128,), 'fp32', 'shared')
    for ident in ('workspace_1', 'workspace'):
        buf = a.buf(ident)
        a.buffers[a.buffers.index(buf)] = replace(
            buf, byte_offset=c(tile * 2 if ident == 'workspace_1' else 0),
            alias_of='workspace_1' if ident == 'workspace' else None,
            lifetime='same 128-float collective scratch; sequential helper use')

    a.sym('input_i', 'i64', 'root', 'lane')
    if tile == 1280:
        a.domain('input_tiles', 'root', 'vector', 'input_i', 5,
                 'unrolled_half2_input_tiles', 'five source uint1 vector groups per thread')
        a.sym('input_lane', 'i64', 'root', 'lane')
        a.domain('input_lanes', 'root', 'vector', 'input_lane', 2,
                 'half2_scalar_lanes', 'two FP16/BF16 elements per uint1 transfer')
        a.sym('active_input_vector', 'i64', 'root', 'lane')
        a.domain('active_input_vectors', 'root', 'vector', 'active_input_vector', 576,
                 'predicate_summed_active_transfer_vectors', '576 actual global half2 vectors across all 128 threads')
        a.sym('padding_input_vector', 'i64', 'root', 'lane')
        a.domain('padding_input_vectors', 'root', 'vector', 'padding_input_vector', 64,
                 'predicate_summed_zero_transfer_vectors', '64 actual typed-zero half2 vectors across all threads')
        a.sym('padding_lane', 'i64', 'root', 'lane')
        a.domain('padding_lanes', 'root', 'vector', 'padding_lane', 2,
                 'packed_half2_zero_lanes', 'one source half_t zero is broadcast to both uint1 half lanes')
        zero = a.math('initialize_padding_zero', c(0., dt), (), ('padding_zero',),
                      domains=('input_tiles',), dest_indices=(s('padding_lane'),),
                      role='one typed scalar zero is represented in both packed half2 lanes')
        zero_pack = a.node('padding_zero_half2_pack', 'vector', children=(zero,), domain='padding_lanes')
        col = e('add', e('mul', s('input_i'), c(256)), e('mul', s('tx'), c(2)))
        group = e('add', e('mul', s('input_i'), c(2)), e('shift_right', s('tx'), c(6)))
        active = e('lt', group, c(9), dtype='bool')
        load = a.move('load_active_x_half2', 'x', 'shared_buf', 4,
                      ('active_input_vectors',), source_indices=(s('bx'), col),
                      dest_indices=(c(0), col), role='manifest-backed masked global x -> shared half2')
        at = next(i for i, node in enumerate(a.nodes) if node.id == load)
        a.nodes[at] = replace(a.nodes[at], address=replace(a.nodes[at].address, mask=active))
        _set_executions(a, load, 576)
        zero_store = a.move('write_padded_zero_half2', 'padding_zero', 'shared_buf', 4,
                            ('padding_input_vectors',), source_indices=(c(0),),
                            dest_indices=(c(0), col), role='typed zero half2 for complement of exact valid-input guard')
        at = next(i for i, node in enumerate(a.nodes) if node.id == zero_store)
        a.nodes[at] = replace(a.nodes[at], destination_address=replace(
            a.nodes[at].destination_address, mask=e('not', active, dtype='bool')))
        _set_executions(a, zero_store, 64)
        valid_guard = a.node('input_valid_guard', 'if', children=(load,), condition=active)
        pad_guard = a.node('input_padding_guard', 'if', children=(zero_store,),
                           condition=e('not', active, dtype='bool'))
        roots.append(a.node('input_copy_iterations', 'vector',
                            children=(zero_pack, valid_guard, pad_guard), domain='input_tiles'))
        cast_col = e('add', e('mul', s('input_i'), c(256)), e('mul', s('tx'), c(2)))
        cast = a.math('cast_padded_tile_to_fp32',
                      e('cast', a.load('shared_buf', (c(0), cast_col)), dtype='fp32'),
                      ('shared_buf',), ('x_f32',), domains=('threads', 'input_tiles', 'input_lanes'),
                      dest_indices=(e('add', e('mul', s('input_i'), c(2)), s('input_lane')) ,),
                      role='all 1280 padded tile values cast to FP32, including explicit zero padding')
        _cost(a, parts, 'input1', tile // 128, branches)
        cast_lanes_node = a.node('cast_input_lanes', 'vector', children=(cast,), domain='input_lanes')
        roots.append(a.node('cast_input_tiles', 'vector', children=(cast_lanes_node,), domain='input_tiles'))
    else:
        a.domain('input_tiles', 'root', 'vector', 'input_i', 4,
                 'unrolled_uint4_input_tiles', 'four 8-half uint4 groups per thread')
        a.sym('input_transfer', 'i64', 'root', 'lane')
        a.domain('input_transfer_groups', 'root', 'vector', 'input_transfer', 512,
                 'aggregate_uint4_transfer_groups', 'four groups x128 threads; each transaction is 16 bytes')
        col = e('add', e('mul', s('input_i'), c(1024)), e('mul', s('tx'), c(8)))
        load = a.move('copy_x_to_shared', 'x', 'shared_buf', 16,
                      ('input_transfer_groups',), source_indices=(s('bx'), col),
                      dest_indices=(c(0), col), role='actual uint4 public x staging copy')
        _set_executions(a, load, 512)
        roots.append(a.node('input_global_to_shared', 'vector', children=(load,), domain='input_tiles'))
        local = a.move('copy_shared_to_x_local', 'shared_buf', 'x_local', 16,
                       ('input_transfer_groups',), source_indices=(c(0), col),
                       dest_indices=(e('mul', s('input_i'), c(8)),),
                       role='actual uint4 shared to per-thread x_local staging')
        _set_executions(a, local, 512)
        roots.append(a.node('input_shared_to_local', 'vector', children=(local,), domain='input_tiles'))
        a.sym('cast_i', 'i64', 'root', 'lane')
        a.sym('cast_lane', 'i64', 'root', 'lane')
        a.domain('cast_groups', 'root', 'vector', 'cast_i', 8,
                 'float4_cast_groups', 'eight four-value groups per thread')
        a.domain('cast_lanes', 'root', 'vector', 'cast_lane', 4,
                 'float4_cast_lanes', 'four scalar storage values per source float4')
        idx = e('add', e('mul', s('cast_i'), c(4)), s('cast_lane'))
        cast = a.math('cast_input_to_fp32',
                      e('cast', a.load('x_local', (idx,)), dtype='fp32'),
                      ('x_local',), ('x_f32',), domains=('threads', 'cast_groups', 'cast_lanes'),
                      dest_indices=(idx,), role='all 4096 storage elements promoted to FP32')
        _cost(a, parts, 'input1', tile // 128, branches)
        cast_lanes_node = a.node('cast_input_lanes', 'vector', children=(cast,), domain='cast_lanes')
        roots.append(a.node('cast_input_groups', 'vector', children=(cast_lanes_node,), domain='cast_groups'))

    _collective(a, roots, native, 1, tile)
    roots.append(a.sync('first_reduction_ready', native['barriers'][0]['line']))
    # Sync is ordered after the private fold and before the helper's entry barriers.
    first_helper = emit_helper(a, prefix='p1_', accumulator='acc', workspace='workspace_1',
        barriers=native['barriers'][1:3], calls=native['calls'][0], lane_sites=native['lanes'][0],
        threads=128)
    roots.extend(first_helper)

    mean = a.math('compute_mean', e('div', a.load('acc'), c(float(columns), 'fp32'), dtype='fp32'),
                   ('acc',), ('mean_val',), domains=('threads',),
                   role='actual valid element count; padding excluded from mean')
    _cost(a, parts, 'mean', 1, branches)
    roots.append(mean)
    a.sym('square_i', 'i64', 'root', 'lane')
    a.domain('square_values', 'root', 'vector', 'square_i', tile // 128,
             'all_centered_tile_values', 'each thread squares every padded or valid tile element')
    square_expr = e('sub', a.load('x_f32', (s('square_i'),)), a.load('mean_val'), dtype='fp32')
    square = a.math('centered_square', e('mul', square_expr, square_expr, dtype='fp32'),
                    ('x_f32', 'mean_val'), ('x_f32',), domains=('threads', 'square_values'),
                    dest_indices=(s('square_i'),), role='all tile values squared about the true valid-value mean')
    _cost(a, parts, 'squares', tile // 128, branches)
    roots.append(a.node('square_all_tile_values', 'vector', children=(square,), domain='square_values'))

    # Reset the thread accumulator before the second serial fold. The same
    # source loop/carried dependency remains explicit and independently owned.
    _collective(a, roots, native, 2, tile)
    roots.append(a.sync('second_reduction_ready', native['barriers'][3]['line']))
    second_helper = emit_helper(a, prefix='p2_', accumulator='acc', workspace='workspace',
        barriers=native['barriers'][4:6], calls=native['calls'][1], lane_sites=native['lanes'][1],
        threads=128)
    roots.extend(second_helper)

    if pad:
        corrected = e('sub', a.load('acc'), e('mul', e('mul', c(float(pad), 'fp32'),
                            a.load('mean_val'), dtype='fp32'), a.load('mean_val'), dtype='fp32'), dtype='fp32')
        variance = e('div', corrected, c(float(columns), 'fp32'), dtype='fp32')
    else:
        variance = e('div', a.load('acc'), c(float(columns), 'fp32'), dtype='fp32')
    rstd = a.math('compute_rstd', e('rsqrt', e('add', variance, c(1.e-5, 'fp32'), dtype='fp32'), dtype='fp32'),
                  ('acc', 'mean_val') if pad else ('acc',), ('rstd',), domains=('threads',),
                  role='source variance correction for padded zeros, valid denominator, epsilon, public rsqrt')
    _cost(a, parts, 'rstd', 1, branches)
    roots.append(rstd)

    if tile == 1280:
        roots.append(a.sync('output_ready', native['barriers'][6]['line']))
        a.sym('output_i', 'i64', 'root', 'lane')
        a.sym('output_lane', 'i64', 'root', 'lane')
        a.domain('output_tiles', 'root', 'vector', 'output_i', 5,
                 'unrolled_half2_output_tiles', 'five source uint1 output groups per thread')
        a.domain('output_lanes', 'root', 'vector', 'output_lane', 2,
                 'half2_scalar_output_lanes', 'two scalar affine values per source uint1')
        a.sym('active_output_vector', 'i64', 'root', 'lane')
        a.domain('active_output_vectors', 'root', 'vector', 'active_output_vector', 576,
                 'predicate_summed_active_output_vectors', '576 actual half2 output vectors across all threads')
        a.sym('active_output_element', 'i64', 'root', 'lane')
        a.domain('active_output_elements', 'root', 'vector', 'active_output_element', columns,
                 'predicate_summed_active_output_scalars', 'exactly 1152 values pass the source output guard')
        col = e('add', e('mul', s('output_i'), c(256)), e('mul', s('tx'), c(2)))
        group = e('add', e('mul', s('output_i'), c(2)), e('shift_right', s('tx'), c(6)))
        active = e('lt', group, c(9), dtype='bool')
        # The compiler's vector branch covers the same two half values. Its
        # per-element IR masks retain the original TIR predicate as well.
        for ident, src, dst in (
            ('read_shared_output', 'shared_buf', 'shared_buf_local_cast_2'),
            ('load_scale', 'scale', 'scale_local_cast_1'),
            ('load_shift', 'shift', 'shift_local_cast_3'),
        ):
            move = a.move(ident, src, dst, 4, ('active_output_vectors',),
                          source_indices=(c(0), col) if src == 'shared_buf' else (s('bx'), col),
                          dest_indices=(c(0),), role='actual guarded per-element output affine input vector')
            at = next(i for i, node in enumerate(a.nodes) if node.id == move)
            a.nodes[at] = replace(a.nodes[at], address=replace(a.nodes[at].address, mask=active))
            _set_executions(a, move, 576)
        scale = e('cast', a.load('scale_local_cast_1', (s('output_lane'),)), dtype='fp32')
        value = e('cast', a.load('shared_buf_local_cast_2', (s('output_lane'),)), dtype='fp32')
        centered = e('sub', value, a.load('mean_val'), dtype='fp32')
        shift = e('cast', a.load('shift_local_cast_3', (s('output_lane'),)), dtype='fp32')
        affine = e('add', e('mul', e('mul', scale, centered, dtype='fp32'),
                            a.load('rstd'), dtype='fp32'), shift, dtype='fp32')
        output = a.math('output_affine_value', e('cast', affine, dtype=dt),
                        ('scale_local_cast_1', 'shared_buf_local_cast_2', 'mean_val', 'rstd',
                         'shift_local_cast_3'), ('y_local_cast',),
                        domains=('active_output_elements',),
                        dest_indices=(s('output_lane'),),
                        role='same-position scale/shift; FP32 normalization and storage cast')
        _cost(a, parts, 'output', columns // 128, branches)
        _set_executions(a, output, columns)
        store = a.move('store_output', 'y_local_cast', 'y', 4,
                       ('active_output_vectors',), source_indices=(c(0),),
                       dest_indices=(s('bx'), col), role='guarded half2 public output store')
        at = next(i for i, node in enumerate(a.nodes) if node.id == store)
        a.nodes[at] = replace(a.nodes[at], destination_address=replace(
            a.nodes[at].destination_address, mask=active))
        _set_executions(a, store, 576)
        output_guard = a.node('output_active_guard', 'if', children=(
            'read_shared_output', 'load_scale', 'load_shift',
            a.node('output_lane_values', 'vector', children=(output,), domain='output_lanes'), store),
            condition=active)
        roots.append(a.node('output_tiles_region', 'vector', children=(output_guard,), domain='output_tiles'))
    else:
        roots.append(a.sync('scale_copy_ready', native['barriers'][6]['line']))
        a.sym('output_tile', 'i64', 'root', 'lane')
        a.domain('affine_copy_tiles', 'root', 'vector', 'output_tile', 4,
                 'unrolled_uint4_affine_copy_tiles', 'four uint4 groups per thread for scale and shift staging')
        a.sym('affine_transfer', 'i64', 'root', 'lane')
        a.domain('affine_transfer_groups', 'root', 'vector', 'affine_transfer', 512,
                 'aggregate_uint4_affine_transfer_groups', 'four groups x128 threads; each transaction is 16 bytes')
        col = e('add', e('mul', s('output_tile'), c(1024)), e('mul', s('tx'), c(8)))
        for name, public, local in (('scale', 'scale', 'scale_local'), ('shift', 'shift', 'shift_local')):
            to_shared = a.move('copy_' + name + '_to_shared', public, 'shared_buf', 16,
                               ('affine_transfer_groups',), source_indices=(s('bx'), col),
                               dest_indices=(c(0), col), role='actual uint4 public affine staging')
            _set_executions(a, to_shared, 512)
            roots.append(a.node(name + '_global_to_shared', 'vector', children=(to_shared,), domain='affine_copy_tiles'))
            to_local = a.move('copy_shared_to_' + name + '_local', 'shared_buf', local, 16,
                              ('affine_transfer_groups',), source_indices=(c(0), col),
                              dest_indices=(e('mul', s('output_tile'), c(8)),),
                              role='actual uint4 shared to per-thread affine local staging')
            _set_executions(a, to_local, 512)
            roots.append(a.node(name + '_shared_to_local', 'vector', children=(to_local,), domain='affine_copy_tiles'))
            if name == 'scale':
                roots.append(a.sync('shift_copy_ready', native['barriers'][7]['line']))
        a.sym('affine_i', 'i64', 'root', 'lane')
        a.sym('affine_lane', 'i64', 'root', 'lane')
        a.domain('affine_groups', 'root', 'vector', 'affine_i', 8,
                 'float4_affine_groups', 'eight four-element affine groups per thread')
        a.domain('affine_lanes', 'root', 'vector', 'affine_lane', 4,
                 'float4_affine_lanes', 'four scalar affine values per group')
        idx = e('add', e('mul', s('affine_i'), c(4)), s('affine_lane'))
        scale = e('cast', a.load('scale_local', (idx,)), dtype='fp32')
        x = e('cast', a.load('x_local', (idx,)), dtype='fp32')
        shift = e('cast', a.load('shift_local', (idx,)), dtype='fp32')
        centered = e('sub', x, a.load('mean_val'), dtype='fp32')
        affine = e('add', e('mul', e('mul', scale, centered, dtype='fp32'),
                            a.load('rstd'), dtype='fp32'), shift, dtype='fp32')
        output = a.math('output_affine_value', e('cast', affine, dtype=dt),
                        ('scale_local', 'x_local', 'mean_val', 'rstd', 'shift_local'),
                        ('x_local',), domains=('threads', 'affine_groups', 'affine_lanes'),
                        dest_indices=(idx,), role='same-position scale/shift; FP32 normalization and storage cast in-place')
        _cost(a, parts, 'output', columns // 128, branches)
        output_lanes = a.node('output_affine_lanes', 'vector', children=(output,), domain='affine_lanes')
        roots.append(a.node('output_affine_groups', 'vector', children=(output_lanes,), domain='affine_groups'))
        roots.append(a.sync('output_affine_ready', native['barriers'][8]['line']))
        out_col = e('add', e('mul', s('output_tile'), c(1024)), e('mul', s('tx'), c(8)))
        to_shared = a.move('copy_output_to_shared', 'x_local', 'shared_buf', 16,
                           ('threads', 'affine_copy_tiles'), source_indices=(e('mul', s('output_tile'), c(8)),),
                           dest_indices=(c(0), out_col), role='actual uint4 transformed x_local -> shared output staging')
        _set_executions(a, to_shared, 512)
        roots.append(a.node('output_local_to_shared', 'vector', children=(to_shared,), domain='affine_copy_tiles'))
        store = a.move('store_output', 'shared_buf', 'y', 16,
                       ('affine_transfer_groups',), source_indices=(c(0), out_col),
                       dest_indices=(s('bx'), out_col), role='actual uint4 shared -> public y store')
        _set_executions(a, store, 512)
        roots.append(a.node('output_shared_to_global', 'vector', children=(store,), domain='affine_copy_tiles'))

    thread = a.node('thread_region', 'parallel', children=tuple(roots), domain='threads')
    a.links.extend((
        Alignment('adaptive_layer_norm_dead_optional_dummy', 'proved_optimization',
                  a.src('tir', 'unused _dummy match_buffer') + a.src('host', 'optional _dummy FFI placeholder') +
                  a.src('compile_input', 'main_kernel(scale,shift,x,y)') + a.src('llvm', 'main_kernel arguments'),
                  (), 'TIR _dummy is a dead declaration, is absent from actual public inputs and compiled device ABI, and is not represented as a core buffer/binding.'),
        Alignment('adaptive_layer_norm_row_guard', 'proved_optimization',
                  a.src('tir', 'pid_m + i < rows') + a.src('actual_config', '/resources/grid_x') +
                  a.src('compile_input', 'row bound eliminated under exact grid'),
                  (), f'TIR row guard pid_m+i<{rows} is true for the only i=0 row in each CTA because actual grid_x={rows}; LLVM/C retains only the column guard.'),
        *(((Alignment('adaptive_layer_norm_packed_zero', 'source_projection',
                      a.src('tir', 'T.float16(0.0)') + a.src('compile_input', 'half_t broadcast_var = half_t(0x0p+0f); __pack_half2(broadcast_var, broadcast_var)') + a.src('llvm', 'packed uint1 zero arm'),
                      ('initialize_padding_zero', 'padding_zero_half2_pack', 'write_padded_zero_half2'),
                      'One typed scalar zero is represented by two equal FP16 logical lanes for the observed 32-bit half2 transfer; this lane projection adds no math work.') ,) if pad else ())),
        Alignment('adaptive_layer_norm_two_pass_native_cost', 'source_projection', a.source_all(),
                  tuple(node.id for node in a.nodes if node.kind in ('sync', 'macro')),
                  f'Two ordered source FP32 recurrences of {tile // 128} steps per thread, each actual 128-participant AllReduce helper with 14 exchange calls; {facts["expected_barriers"]} CTA barrier rounds. Unique native LLVM work groups are an explicit fixed-cost projection and do not replace the numeric IR dependencies.'),
        Alignment('adaptive_layer_norm_padded_value_domain' if pad else 'adaptive_layer_norm_full_tile_domain',
                  'multi_source_normalization', a.source_all(), tuple(node.id for node in a.nodes),
                  f'Valid per-element row is {columns}; physical tile is {tile}; mean/variance divide by {columns}; {pad} zero-padded centered-square values are removed by the explicit correction.'),
    ))
    ir = a.finish((thread,), 'adaptive_layer_norm')
    return ir


def extract(bundle):
    try:
        data, facts = validate_sources(bundle, reference_required=True)
        by, t, m, h, ll, resources = data
        native = describe(ll, m['parameters'], facts['tile'],
                          expected_barriers=facts['expected_barriers'],
                          mean_denominator=facts['columns'],
                          output_window_barriers=(7, 8) if facts['tile'] == 4096 else None)
        expected_branches = 10 if facts['columns'] == 1152 else 0
        if len(native['conditional_branches']) != expected_branches:
            raise ValueError('adaptive LayerNorm conditional control inventory differs from registered input/output guards')
        assembly = Assembly(bundle, data)
        ir = assemble(assembly, facts, native)
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as error:
        raise UnsupportedSyntax(str(error)) from error
    ir = replace(ir, schema='ts-c500.execution-ir/1.3',
                 frontend_version='compiled-adaptive-layer-norm/1', rule_versions=(RULE,))
    validate_ir(ir)
    dt = DT[facts['dtype']]
    receipt = scalar_catalog(assembly, name='adaptive_layer_norm',
        signature=f'adaptive-layer-norm:{dt}:{facts["rows"]}x{facts["columns"]}:tile{facts["tile"]}',
        dtype=dt, features=('two_pass_fp32_mean_variance', 'per_element_affine',
            '128_thread_allreduce', f'{facts["padding"]}_padded_values',
            f'{facts["expected_barriers"]}_cta_barriers', 'dead_optional_tir_dummy_excluded'),
        math=f'FP32 mean and centered-square variance over {facts["columns"]} valid values, epsilon rsqrt, per-element scale/shift',
        memory=f'actual {facts["tile"]} half tile, source-width-dependent public staging and ordered output copy',
        sync=f'two 128-thread AllReduce helpers, 14 exchange sites, {facts["expected_barriers"]} CTA barrier rounds',
        count=f'{facts["tile"] // 128} true serial carry steps per thread/pass; source/vector/active domains separated',
        limits=('only archived 1024x1152 and 2048x4096 FP16/BF16 original configurations',
                'the deleted original tensor path is not reconstructed; masked padding and TIR-only dummy are explicit',
                'native collective and instruction-equivalent costs are fixed proxies, not physical timing or final ISA'))
    return ir, receipt
