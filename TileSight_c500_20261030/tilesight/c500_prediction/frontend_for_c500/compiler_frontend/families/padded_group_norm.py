"""Padded 6272-value GroupNorm row family with an 8192-value native tile."""
from dataclasses import replace
import math
import re
from .compiled import Assembly, c, s, e, DT, need
from .qualified_helper import emit as emit_helper
from .native_group import close
from .receipts import scalar_catalog
from ..padded_group_norm_contract import validate_sources
from ..two_pass_native_facts import describe
from ..row_norm_binding import proof as binding_proof
from ..literal_native_demands import demands_literal
from ..production_rules import CatalogReceipt, IntrinsicReceipt, COMPILER, TARGET, TYPE_RE
from ..rules import Rule, RuleRegistry, SupportDomain, StructuralFeatures
from ..parsers.static import split_args, UnsupportedSyntax
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE = 'm2.padded_group_norm/1'
VALID = 6272
TILE = 8192
THREADS = 128
CHANNELS = 256


def _cost(a, parts, key, lanes, branches):
    work = demands_literal(a.by, a.ll, parts[key], lanes, branches)[0]
    node = a.nodes[-1]
    a.nodes[-1] = replace(node, primitive_work=work,
        types=replace(node.types,
            execution_work=';'.join(sorted({v.execution_dtype for v in work})),
            program_pricing='fp32'))
    return node.id


def _branch_sources(a, native):
    ids = native['conditional_branches']
    return tuple(a.src('llvm', next(i['line'] for i in a.ll['reachable'][0]['instructions']
                                    if i['id'] == ident))[0] for ident in ids)


def assemble(a, f, native, binding):
    dt = DT[f['dtype']]
    parts = native['parts']
    branches = native['conditional_branches']
    roots = []
    source_view_refs = (a.src('inputs', 'actual original NCHW x, weight, bias shapes/strides/dtypes') +
                        tuple(v for role in binding['source_ids']
                              for v in a.src(role, 'frozen forward row reshape and ordered public/core binding')))

    # The archived public tensors are NCHW; the selected core sees one contiguous
    # (128, 6272) row view. These are separate roots with zero-offset aliases.
    pubx = a.buffer('public_x', binding['public_shape'], dt, 'global', 'public_input', source_view_refs)
    puby = a.buffer('public_y', binding['public_shape'], dt, 'global', 'public_output', source_view_refs)
    for ident, parent in (('x', pubx.id), ('y', puby.id)):
        old = a.buf(ident)
        a.buffers[a.buffers.index(old)] = replace(old, identity='kernel_view', alias_of=parent,
            byte_offset=c(0), lifetime='contiguous zero-offset row view, proved by frozen wrapper')

    # Preserve source absolute shared offsets. The logical 8192-half tile
    # occupies offset 0..16383. The two helper names reuse offset 16384 for a
    # 128-float scratch in non-overlapping lifetimes. Only the helper names
    # alias one another; grouping the tile with them would make the official
    # Builder incorrectly treat simultaneously live regions as one slot.
    a.buffer('workspace_1', (128,), 'fp32', 'shared')
    a.buffer('workspace', (128,), 'fp32', 'shared')
    for ident in ('workspace_1', 'workspace'):
        b = a.buf(ident)
        a.buffers[a.buffers.index(b)] = replace(b,
            byte_offset=c(16384) if ident == 'workspace_1' else c(0),
            alias_of='workspace_1' if ident == 'workspace' else None,
            lifetime='same 128-float native reduction scratch; reused after first collective completes')

    # Explicit source coordinates and active counts. The compiler unrolls 16
    # groups of four half values on each thread. The exact predicates stay on
    # the memory addresses; aggregate domains sum the actual active groups.
    a.sym('input_i', 'i64', 'root', 'lane')
    a.sym('input_lane', 'i64', 'root', 'lane')
    a.sym('active_input_i', 'i64', 'root', 'lane')
    a.sym('pad_input_i', 'i64', 'root', 'lane')
    a.sym('input_value_lane', 'i64', 'root', 'lane')
    a.sym('padding_zero_lane', 'i64', 'root', 'lane')
    a.domain('input_unroll', 'root', 'vector', 'input_i', 16,
             'source_unrolled_i', 'compile_input #pragma-unrolled i in [0,16)')
    a.domain('input_lanes', 'root', 'vector', 'input_lane', 4,
             'uint2_half_lanes', 'four half values in each actual 8-byte source vector')
    a.domain('valid_input_groups_per_i', 'root', 'vector', 'active_input_i', 98,
             'aggregate_active_source_groups', '1568 valid groups over 16 unrolled i values; aggregate 98 per i')
    a.domain('pad_input_groups_per_i', 'root', 'vector', 'pad_input_i', 30,
             'aggregate_zero_pad_groups', '480 padding groups over 16 unrolled i values; aggregate 30 per i')
    a.domain('input_value_lanes', 'root', 'vector', 'input_value_lane', 4,
             'four_source_values_per_copy', 'all values, including padded zeros, convert to FP32')
    a.domain('padding_zero_lanes', 'root', 'vector', 'padding_zero_lane', 4,
             'four_typed_half_zero_values', 'the false branch packs four typed zero values per uint2')
    a.sym('tile_value', 'i64', 'root', 'lane')
    a.domain('padded_tile_values', 'root', 'vector', 'tile_value', TILE,
             'actual_padded_serial_reduction_values', '8192 values=128 threads x64 private RV values')
    a.scope('p1_fold_scope', 'root', 'loop')
    a.scope('p2_fold_scope', 'root', 'loop')
    a.sym('rv1', 'i64', 'p1_fold_scope', 'loop')
    a.domain('p1_fold', 'p1_fold_scope', 'serial', 'rv1', 64,
             'source_private_rv_order', 'actual serial FP32 accumulator dependency per thread')
    a.sym('rv2', 'i64', 'p2_fold_scope', 'loop')
    a.domain('p2_fold', 'p2_fold_scope', 'serial', 'rv2', 64,
             'source_private_rv_order', 'actual serial FP32 accumulator dependency per thread')
    a.sym('square_lane', 'i64', 'root', 'lane')
    a.domain('square_lanes', 'root', 'vector', 'square_lane', 64,
             'private_centered_square_values', 'all 64 values per thread, padded values remain zero before centering')
    a.sym('output_i', 'i64', 'root', 'lane')
    a.sym('output_part', 'i64', 'root', 'lane')
    a.sym('output_lane', 'i64', 'root', 'lane')
    a.sym('active_output_i', 'i64', 'root', 'lane')
    a.sym('active_output_lane', 'i64', 'root', 'lane')
    a.domain('output_tiles', 'root', 'vector', 'output_i', 8,
             'source_output_tile_groups', 'source i_2 in [0,8), each advances 1024 half values')
    a.domain('output_parts', 'root', 'vector', 'output_part', 2,
             'source_vec_parts', 'two four-value vectors per eight-half output group')
    a.domain('output_lanes', 'root', 'vector', 'output_lane', 4,
             'source_vec_lanes', 'four scalar values in each native float4 subvector')
    a.domain('active_output_groups_per_i', 'root', 'vector', 'active_output_i', 98,
             'aggregate_active_output_vectors', '784 active uint4 vectors over eight output tiles; 98 aggregate per tile')
    a.domain('active_output_values', 'root', 'vector', 'active_output_lane', VALID,
             'exact_active_output_scalars', 'exact sum of output predicate over 8 tiles, 128 threads and 8 values')

    # Padding is an actual source branch. The register zero value is an explicit
    # source constant and the complementary masks partition all 2048 vectors.
    zero = a.buffer('padding_zero', (4,), dt, 'private', 'compiler_private',
                    a.src('tir', 'T.if_then_else false arm: typed zero') + a.src('compile_input', 'broadcast_var=half_t(0)'))
    zero_init = a.math('initialize_padding_zero', c(0, dt), (), (zero.id,),
           domains=('padding_zero_lanes',), dest_indices=(s('padding_zero_lane'),),
           role='source false arm typed storage zero')
    roots.append(a.node('initialize_padding_zero_lanes', 'vector', children=(zero_init,),
                         domain='padding_zero_lanes'))
    group_index = e('add', e('mul', s('input_i'), c(4)), e('shift_right', s('tx'), c(5)))
    valid_input = e('lt', group_index, c(49), dtype='bool')
    input_col = e('add', e('mul', s('input_i'), c(512)), e('mul', s('tx'), c(4)))
    load = a.move('load_valid_input_vector', 'x', 'shared_buf', 8,
        ('input_unroll', 'valid_input_groups_per_i'),
        source_indices=(s('bx'), input_col), dest_indices=(c(0), input_col),
        role='C++ guarded global x -> shared uint2, 1568 active vector groups')
    k = next(i for i, n in enumerate(a.nodes) if n.id == load)
    a.nodes[k] = replace(a.nodes[k], address=replace(a.nodes[k].address, mask=valid_input),
        work=replace(a.nodes[k].work, incorporated_domains=('threads',), actual_executions=c(1568)))
    pad = a.move('write_zero_padding_vector', zero.id, 'shared_buf', 8,
        ('input_unroll', 'pad_input_groups_per_i'),
        source_indices=(c(0),), dest_indices=(c(0), input_col),
        role='C++ conditional false arm packs four typed zeros into shared uint2')
    k = next(i for i, n in enumerate(a.nodes) if n.id == pad)
    a.nodes[k] = replace(a.nodes[k], destination_address=replace(a.nodes[k].destination_address,
            mask=e('not', valid_input, dtype='bool')),
        work=replace(a.nodes[k].work, incorporated_domains=('threads',), actual_executions=c(480)))
    roots.append(a.node('input_guarded_copy_vectors', 'vector',
                         children=(load, pad), domain='input_unroll'))

    # Native compile_input loads each four-half vector from shared and converts
    # it into x_f32[64] per thread before the two serial RV folds.
    held = a.buffer('shared_buf_local_cast_1', (8,), dt, 'private')
    a.sym('copy_i', 'i64', 'root', 'lane')
    a.domain('copy_groups', 'root', 'vector', 'copy_i', 16,
             'shared_to_private_float4_groups', '16 shared uint2 loads per thread')
    copy_col = e('add', e('mul', s('copy_i'), c(512)), e('mul', s('tx'), c(4)))
    read_input = a.move('read_shared_input_vector', 'shared_buf', held.id, 8,
        ('threads', 'copy_groups'), source_indices=(c(0), copy_col), dest_indices=(c(0),),
        role='actual 16 shared uint2 reads per thread')
    cast_idx = e('add', e('mul', s('copy_i'), c(4)), s('input_value_lane'))
    cast = a.math('cast_input_to_fp32', e('cast', a.load(held.id, (s('input_value_lane'),)), dtype='fp32'),
        (held.id,), ('x_f32',), domains=('threads', 'copy_groups', 'input_value_lanes'),
        dest_indices=(cast_idx,), role='source half/bfloat16 -> FP32 staging for all 8192 values')
    _cost(a, parts, 'input1', 64, branches)
    cast_lanes = a.node('cast_input_lanes', 'vector', children=(cast,), domain='input_value_lanes')
    roots.append(a.node('cast_input_groups', 'vector', children=(read_input, cast_lanes),
                         domain='copy_groups'))

    # First sum: RV layout ((rv & 15)*4 + rv>>4), with an explicit serial
    # carry. The native cost macro is placed after, and cannot erase, value IR.
    roots.append(a.math('initialize_sum', c(0., 'fp32'), (), ('acc',), domains=('threads',)))
    p1_index = e('add', e('mul', e('bit_and', s('rv1'), c(15)), c(4)), e('shift_right', s('rv1'), c(4)))
    p1_add = a.math('p1_private_add', e('add', a.load('acc'), a.load('x_f32', (p1_index,)), dtype='fp32'),
        ('acc', 'x_f32'), ('acc',), domains=('threads', 'p1_fold'), scope='p1_fold_scope',
        role='one true FP32 recurrence update per serial RV, per participating thread')
    p1_loop = a.node('p1_private_loop', 'for', 'p1_fold_scope', children=(p1_add,), domain='p1_fold')
    a.deps.append(Dependency('p1_accumulator_carry', 'carry', p1_add, p1_add, None, p1_loop, 1, a.source_all()))
    p1_native = demands_literal(a.by, a.ll, parts['private1'], 1, branches)[0]
    roots.append(close(a, 'p1_native_fold', (p1_add,), (p1_loop,), p1_native))
    roots.append(a.sync('input_reduction_ready', native['barriers'][0]['line']))
    roots.extend(emit_helper(a, prefix='p1_', accumulator='acc', workspace='workspace_1',
        barriers=native['barriers'][1:3], calls=native['calls'][0], lane_sites=native['lanes'][0], threads=128))

    mean = a.math('compute_mean', e('div', a.load('acc'), c(6272., 'fp32'), dtype='fp32'),
        ('acc',), ('mean_val',), domains=('threads',), role='actual valid-value denominator 6272')
    _cost(a, parts, 'mean', 1, branches)
    roots.append(mean)

    # TIR/C square every padded lane about the computed mean. The second
    # reduction includes 1920 zero-pad contributions; correction is explicit.
    square_value = e('sub', a.load('x_f32', (s('square_lane'),)), a.load('mean_val'), dtype='fp32')
    square = a.math('centered_square', e('mul', square_value, square_value, dtype='fp32'),
        ('x_f32', 'mean_val'), ('x_f32',), domains=('threads', 'square_lanes'),
        dest_indices=(s('square_lane'),), role='all 8192 centered-square lanes; padded values contribute mean^2')
    _cost(a, parts, 'squares', 64, branches)
    roots.append(a.node('square_padded_tile', 'vector', children=(square,), domain='square_lanes'))
    roots.append(a.math('initialize_second_sum', c(0., 'fp32'), (), ('acc',), domains=('threads',)))
    p2_index = e('add', e('mul', e('bit_and', s('rv2'), c(15)), c(4)), e('shift_right', s('rv2'), c(4)))
    p2_add = a.math('p2_private_add', e('add', a.load('acc'), a.load('x_f32', (p2_index,)), dtype='fp32'),
        ('acc', 'x_f32'), ('acc',), domains=('threads', 'p2_fold'), scope='p2_fold_scope',
        role='second true FP32 recurrence over centered squares')
    p2_loop = a.node('p2_private_loop', 'for', 'p2_fold_scope', children=(p2_add,), domain='p2_fold')
    a.deps.append(Dependency('p2_accumulator_carry', 'carry', p2_add, p2_add, None, p2_loop, 1, a.source_all()))
    p2_native = demands_literal(a.by, a.ll, parts['private2'], 1, branches)[0]
    roots.append(close(a, 'p2_native_fold', (p2_add,), (p2_loop,), p2_native))
    roots.append(a.sync('second_reduction_ready', native['barriers'][3]['line']))
    roots.extend(emit_helper(a, prefix='p2_', accumulator='acc', workspace='workspace',
        barriers=native['barriers'][4:6], calls=native['calls'][1], lane_sites=native['lanes'][1], threads=128))
    correction = e('mul', e('mul', c(1920., 'fp32'), a.load('mean_val'), dtype='fp32'),
                   a.load('mean_val'), dtype='fp32')
    variance = e('div', e('sub', a.load('acc'), correction, dtype='fp32'), c(6272., 'fp32'), dtype='fp32')
    rstd_expr = e('rsqrt', e('add', variance, c(1.e-5, 'fp32'), dtype='fp32'), dtype='fp32')
    rstd = a.math('compute_rstd', rstd_expr, ('acc', 'mean_val'), ('rstd',), domains=('threads',),
        role='subtract exactly 1920 padded centered-square values before dividing by 6272')
    _cost(a, parts, 'rstd', 1, branches)
    roots.append(rstd)
    roots.append(a.sync('output_reduction_ready', native['barriers'][6]['line']))

    # Eight source output tiles, exact guard (i2*8 + tx/16) < 49, two vec4
    # pieces, channel=(blockIdx.x&31)*8 + j//784, and eight same-channel
    # weight/bias scalar reads per output vector.
    local_shared = held
    weight_local = a.buffer('weight_local_cast_2', (8,), dt, 'private')
    bias_local = a.buffer('bias_local_cast_3', (8,), dt, 'private')
    y_local = a.buffer('y_local_cast', (8,), dt, 'private')
    output_group = e('add', e('mul', s('output_i'), c(8)), e('shift_right', s('tx'), c(4)))
    output_active = e('lt', output_group, c(49), dtype='bool')
    col = e('add', e('mul', s('output_i'), c(1024)), e('mul', s('tx'), c(8)))
    roots.append(a.node('output_tile_vector', 'vector', children=(
        a.node('output_group_active', 'if', children=(), condition=output_active),), domain='output_tiles'))
    # Populate the if's children after emitting exact traffic/value nodes.
    output_local_index = e('add', e('mul', s('output_part'), c(4)), s('output_lane'))
    output_global_index = e('add', col, output_local_index)
    read_shared = a.move('output_shared_vector_load', 'shared_buf', local_shared.id, 2,
        ('active_output_values',), source_indices=(c(0), output_global_index),
        dest_indices=(output_local_index,), role='one half shared read per active output scalar')
    pos = next(i for i, n in enumerate(a.nodes) if n.id == read_shared)
    a.nodes[pos] = replace(a.nodes[pos], address=replace(a.nodes[pos].address, mask=output_active),
        work=replace(a.nodes[pos].work, incorporated_domains=('threads','output_tiles','output_parts','output_lanes'),
                     actual_executions=c(VALID)))
    channel = e('add', e('mul', e('bit_and', s('bx'), c(31)), c(8)),
                e('floordiv', output_global_index, c(784)))
    load_weight = a.move('output_weight_scalar_load', 'weight', weight_local.id, 2,
        ('active_output_values',), source_indices=(channel,), dest_indices=(output_local_index,),
        role='TIR channel identity from j//784, eight scalar source reads retained')
    pos = next(i for i, n in enumerate(a.nodes) if n.id == load_weight)
    a.nodes[pos] = replace(a.nodes[pos], address=replace(a.nodes[pos].address, mask=output_active),
        work=replace(a.nodes[pos].work, incorporated_domains=('threads','output_tiles','output_parts','output_lanes'),
                     actual_executions=c(VALID)))
    load_bias = a.move('output_bias_scalar_load', 'bias', bias_local.id, 2,
        ('active_output_values',), source_indices=(channel,), dest_indices=(output_local_index,),
        role='TIR affine bias at the same exactly proved channel index')
    pos = next(i for i, n in enumerate(a.nodes) if n.id == load_bias)
    a.nodes[pos] = replace(a.nodes[pos], address=replace(a.nodes[pos].address, mask=output_active),
        work=replace(a.nodes[pos].work, incorporated_domains=('threads','output_tiles','output_parts','output_lanes'),
                     actual_executions=c(VALID)))
    cast_x = e('cast', a.load(local_shared.id, (output_local_index,)), dtype='fp32')
    normalized = e('mul', e('sub', cast_x, a.load('mean_val'), dtype='fp32'), a.load('rstd'), dtype='fp32')
    affine = e('add', e('mul', normalized,
        e('cast', a.load(weight_local.id, (output_local_index,)), dtype='fp32'), dtype='fp32'),
        e('cast', a.load(bias_local.id, (output_local_index,)), dtype='fp32'), dtype='fp32')
    out = a.math('output_affine_value', e('cast', affine, dtype=dt),
        (local_shared.id, 'mean_val', 'rstd', weight_local.id, bias_local.id), (y_local.id,),
        domains=('active_output_values',), dest_indices=(output_local_index,),
        role='FP32 normalize, same-channel affine, source storage cast')
    pos = next(i for i, n in enumerate(a.nodes) if n.id == out)
    a.nodes[pos] = replace(a.nodes[pos], work=replace(a.nodes[pos].work,
        incorporated_domains=('threads','output_tiles','output_parts','output_lanes'), actual_executions=c(VALID)))
    _cost(a, parts, 'output', 49, branches)
    store = a.move('store_output_vector', y_local.id, 'y', 16,
        ('active_output_groups_per_i', 'output_tiles'), source_indices=(c(0),),
        dest_indices=(s('bx'), col), role='one guarded uint4 store per active eight-half vector')
    pos = next(i for i, n in enumerate(a.nodes) if n.id == store)
    a.nodes[pos] = replace(a.nodes[pos], destination_address=replace(a.nodes[pos].destination_address,
        mask=output_active), work=replace(a.nodes[pos].work,
        incorporated_domains=('threads',), actual_executions=c(784)))
    # A single guard node owns all output operations, making the nonexpressible
    # official branch explicit in the Program projection and preserving its IR
    # condition and exact aggregate active count.
    output_lanes_node = a.node('output_scalar_lanes', 'vector',
        children=(read_shared, load_weight, load_bias, out), domain='output_lanes')
    output_parts_node = a.node('output_vec_parts', 'vector',
        children=(output_lanes_node,), domain='output_parts')
    active_idx = next(i for i, n in enumerate(a.nodes) if n.id == 'output_group_active')
    active = a.nodes[active_idx]
    a.nodes[active_idx] = replace(active, children=(output_parts_node, store))
    root_id = next(n.id for n in a.nodes if n.id == 'output_tile_vector')
    root_pos = next(i for i, n in enumerate(a.nodes) if n.id == root_id)
    a.nodes[root_pos] = replace(a.nodes[root_pos], children=('output_group_active',))
    roots[-1] = root_id
    thread = a.node('thread_region', 'parallel', children=tuple(roots), domain='threads')
    a.links.extend((
        Alignment('padded_groupnorm_public_row_views', 'proved_optimization', source_view_refs,
            ('load_valid_input_vector','store_output_vector'),
            'Frozen operator contiguous NCHW input/output; selected GroupNorm wrapper maps x.reshape(-1,6272) and return y.reshape(original_shape); public roots stay distinct from zero-offset core aliases.'),
        Alignment('padded_groupnorm_guard_and_zero_partition', 'multi_source_normalization',
            a.source_all()+_branch_sources(a,native),
            ('load_valid_input_vector','write_zero_padding_vector','read_shared_input_vector','cast_input_to_fp32'),
            'Exact source condition (i*4+threadIdx.x/32)<49 partitions 2048 uint2 copy groups into 1568 global-valid vectors and 480 typed-zero vectors; all 8192 padded values convert before the serial carry.'),
        Alignment('padded_groupnorm_valid_denominator_correction', 'multi_source_normalization',
            a.source_all(), ('compute_mean','centered_square','compute_rstd'),
            'mean=allreduce(sum(x_pad))/6272; square all8192 (including 1920 centered zeros); rstd=rsqrt((sumSquares-1920*mean*mean)/6272+eps). Operation order follows MACA/LLVM.'),
        Alignment('padded_groupnorm_output_mask_channel', 'multi_source_normalization',
            a.source_all()+_branch_sources(a,native),
            ('output_group_active','output_shared_vector_load','output_weight_scalar_load','output_bias_scalar_load','output_affine_value','store_output_vector'),
            'Exact output guard (i2*8+threadIdx.x/16)<49 sums to 784 active uint4 vectors/6272 values; channel=(blockIdx.x&31)*8+j//784; each eight-value group shares the same registered channel.'),
        Alignment('padded_groupnorm_collective_cost_projection', 'source_projection',
            a.source_all(), tuple(n.id for n in a.nodes if n.kind=='sync'),
            'Two distinct native AllReduce helper expansions, 14 exchanges, 7 CTA barrier rounds. Cost-only native groups cover each FP32 RV fold once; actual source loops/carries remain in IR. Branch native work uses a pinned full reachable-block envelope and is not a measured path.'),
    ))
    return a.finish((thread,), 'padded_group_norm')


def extract(bundle):
    try:
        data, f = validate_sources(bundle, reference_required=True)
        by, t, m, h, ll, r = data
        binding = binding_proof(by, t, False)
        native = describe(ll, m['parameters'], TILE, expected_barriers=7, mean_denominator=VALID)
        # The anchored specialization has 15 reachable data-dependent branch
        # sites: eight unrolled input copies and seven output tiles. The exact C
        # and native graphs are already pinned by the versioned macro contract.
        if len(native['conditional_branches']) != 15:
            raise ValueError('padded GroupNorm branch inventory is not eight input + seven output guards')
        assembly = Assembly(bundle, data)
        ir = assemble(assembly, f, native, binding)
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as ex:
        raise UnsupportedSyntax(str(ex)) from ex
    ir = replace(ir, schema='ts-c500.execution-ir/1.3',
                 frontend_version='compiled-padded-group-norm/1', rule_versions=(RULE,))
    dt = DT[f['dtype']]
    features = ('padded_6272_of_8192', 'exact_zero_padding_guard', 'two128thread_allreduce_helpers',
                'true_private64_value_carries', '1920_square_correction', 'group_channel_j_over_784',
                'frozen_public_nchw_row_views', 'seven_cta_barriers', 'complete_C_and_LLVM_macro')
    signature = 'padded-group-norm:'+dt+':128x6272:tile8192:channels256'
    validate_ir(ir)
    receipt=scalar_catalog(assembly,name='padded_group_norm',signature=signature,dtype=dt,
        features=features,
        math='FP32 mean/centered square with 1920 padded correction; actual group-channel affine',
        memory='NCHW public/core aliases; exact 6272 global values; 8192 shared tile and 256-channel affine views',
        sync='two128thread helper expansions; 14 exchanges and 7 CTA rounds',
        count='64 serial FP32 carry steps per thread per pass; active padding and output domains retained',
        limits=('only archived 128x6272,8192 tile,256 channels FP16/BF16 original shapes',
                'source guard and native branch envelope do not claim the deleted input path',
                'native cost and physical shared/global transaction efficiency remain proxies'))
    return ir,receipt
