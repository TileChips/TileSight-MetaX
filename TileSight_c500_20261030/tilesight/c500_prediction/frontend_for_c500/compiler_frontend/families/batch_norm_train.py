"""BatchNorm training forward for the exact archived 128-thread source domain."""
from dataclasses import replace
import re

from .compiled import Assembly, c, e, s, DT, SIZE
from .qualified_helper import emit as emit_helper
from ..batch_norm_train_contract import validate_sources
from ..batch_norm_train_native import describe
from ..closed_sqrt import match_helpers
from ..parsers.value_work import demands
from ..production_rules import Rule, RuleRegistry, SupportDomain, TARGET, COMPILER, CatalogReceipt
from ..rules import StructuralFeatures as Features
from ..parsers.static import UnsupportedSyntax
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE = 'm2.batch_norm_training_forward/1'
EPS = 1.0000000000000001e-05
MOMENTUM = 0.10000000149011612


def _sqrt_ownership(data):
    by, _t, _m, _h, ll, _r = data
    fn = ll['reachable'][0]
    kindofs = [x for x in fn['instructions'] if 'llvm.mxc.kindof.f32.i32' in x['callees']]
    if len(kindofs) != 2:
        raise UnsupportedSyntax('two retained public sqrtf classification wrappers are required')
    selectors = []
    for call in kindofs:
        found = [x for x in fn['instructions'] if x['opcode'] == 'select' and
                 len(x['operands']) == 3 and x['operands'][0] == call['result']]
        if len(found) != 1:
            raise UnsupportedSyntax('each sqrtf classification must control one select')
        if found[0]['operands'][1] != call['operands'][0]:
            raise UnsupportedSyntax('sqrtf kindof true arm must preserve the exact typed helper argument')
        consumers = [x for x in fn['instructions'] if found[0]['result'] in x['operands']]
        if len(consumers) != 1 or consumers[0]['opcode'] != 'fdiv':
            raise UnsupportedSyntax('each sqrtf wrapper select must feed one fdiv')
        selectors.append((call, found[0], consumers[0]))
    if selectors[0][1]['operands'][1:] != selectors[1][1]['operands'][1:]:
        raise UnsupportedSyntax('two sqrtf use sites do not share identical typed select arms')

    # Remove either one classification wrapper and prove the remaining complete
    # public helper DAG. Their covered sets overlap exactly at the shared core.
    matches = []
    for call, select, _div in selectors:
        filtered = dict(fn, instructions=[x for x in fn['instructions']
            if x['result'] not in {call['result'], select['result']}])
        found = match_helpers(filtered)
        if len(found) != 1:
            raise UnsupportedSyntax('shared public sqrtf helper DAG is missing or ambiguous')
        matches.append(set(found[0]['covered_ssa']))
    shared = matches[0] & matches[1]
    if not shared or any(x['result'] not in shared for x in fn['instructions']
                         if 'llvm.sqrt.f32' in x['callees']):
        raise UnsupportedSyntax('sqrtf core is not one shared, closed value subgraph')
    core = {x['result'] for x in fn['instructions'] if x['result'] in shared}
    # Disjoint wrappers are retained as separate explicit IR macro nodes.
    wrapper_ids = []
    for call, select, _div in selectors:
        wrapper_ids.append((call['id'], select['id']))
    part = dict(fn, instructions=[x for x in fn['instructions'] if x['result'] in core])
    if not part['instructions']:
        raise UnsupportedSyntax('empty shared sqrtf core')
    works, _ = demands(by, {**ll, 'reachable': [part]}, lanes=1)
    return tuple(works), tuple(selectors), tuple(wrapper_ids), shared


def _native_ref(a, ident, role='llvm'):
    return a.src(role, ident)


def _assemble(a, f, native, sqrt_facts):
    channels, count, tiles = f['channels'], f['count'], f['tiles']
    dt = DT[f['dtype']]
    calls, lane_sites, barriers = native['calls'], native['lane_sites'], native['barriers']
    sqrt_work, sqrt_uses, wrapper_ids, shared_sqrt = sqrt_facts

    # x_shared exists in the complete TIR syntax but has no use in TIR, actual
    # MACA or LLVM. It is a dead allocation eliminated before the measured core.
    dead = a.buf('x_shared')
    a.buffers.remove(dead)
    a.links.append(Alignment('dead_source_shared_input_allocation', 'eliminated',
        a.src('tir', 'x_shared allocation with no load/store use') +
        a.src('compile_input', 'no x_shared reference; collective workspace only') +
        a.src('llvm', 'no shared input staging address in reachable core'), (),
        'The exact closed source template declares x_shared but never reads or writes it; actual compiler shared allocation is 512 bytes and consists only of the AllReduce workspace.'))

    # The two source workspace names are the same 512-byte CTA allocation,
    # reused only after the explicit inter-helper barrier.
    a.buffer('workspace', (128,), 'fp32', 'shared', 'workspace', a.src('compile_input', 'workspace byte_offset=0'))
    a.buffer('workspace_1', (128,), 'fp32', 'shared', 'workspace', a.src('compile_input', 'workspace_1 byte_offset=0'))
    w1 = a.buf('workspace_1')
    a.buffers[a.buffers.index(w1)] = replace(w1, alias_of='workspace', byte_offset=c(0),
        lifetime='same 512-byte dynamic-shared root; source sum/square helpers are separated by the compiler-reused-workspace CTA barrier')
    w0 = a.buf('workspace')
    a.buffers[a.buffers.index(w0)] = replace(w0, shape=(c(128),), strides=(c(1),), byte_offset=c(0),
        lifetime='512-byte FP32 collective scratch root, reused sequentially by both source AllReduce helpers')
    # Assembly's default duplicate-offset rule is intentionally disabled here:
    # the explicit shared alias above already records the root and lifetime.
    a.offsets = {}

    for name, shape, dtype, role in (
        ('input_fp16', (1,), dt, 'one loaded storage value'),
        ('input_fp32', (1,), 'fp32', 'one promoted input value'),
        ('square_term', (1,), 'fp32', 'one input square'),
        ('mean_value', (1,), 'fp32', 'per-channel mean'),
        ('mean_square', (1,), 'fp32', 'mean squared'),
        ('variance_value', (1,), 'fp32', 'population variance'),
        ('epsilon_value', (1,), 'fp32', 'variance plus epsilon'),
        ('sqrt_value', (1,), 'fp32', 'one shared complete public sqrtf correction DAG'),
        ('sqrt_selected_stats', (1,), 'fp32', 'first retained kindof/select use site'),
        ('sqrt_selected_output', (1,), 'fp32', 'second retained kindof/select use site'),
        ('rstd_stats', (1,), 'fp32', 'statistics output reciprocal'),
        ('rstd_output', (1,), 'fp32', 'output-path reciprocal'),
        ('unbiased_variance', (1,), 'fp32', 'N/(N-1) running-stat update value'),
        ('running_mean_old', (1,), 'fp32', 'thread-zero old running mean'),
        ('running_var_old', (1,), 'fp32', 'thread-zero old running variance'),
        ('running_mean_new', (1,), 'fp32', 'thread-zero updated running mean'),
        ('running_var_new', (1,), 'fp32', 'thread-zero updated running variance'),
        ('weight_scalar', (1,), 'fp32', 'loop-invariant per-channel scale input'),
        ('bias_scalar', (1,), 'fp32', 'loop-invariant per-channel shift input'),
        ('centered_value', (1,), 'fp32', 'one centered output input'),
        ('scaled_value', (1,), 'fp32', 'weight times centered input'),
        ('normalized_value', (1,), 'fp32', 'scale times input reciprocal'),
        ('output_fp32', (1,), 'fp32', 'one pre-codec output'),
        ('output_storage', (1,), dt, 'one output storage value')):
        a.buffer(name, shape, dtype, 'private', 'workspace', a.source_all() + a.src('compile_input', role))

    a.sym('k_reduce', 'i64', 'root', 'loop')
    a.domain('reduce_tiles', 'root', 'serial', 'k_reduce', tiles,
             'source_l_tile', str(tiles) + ' ordered per-thread input samples with two independent FP32 recurrences')
    total = e('add', e('mul', s('k_reduce'), c(128)), s('tx'))
    address = e('add', e('add', e('mul', e('floordiv', total, c(1024)), c(channels * 1024)),
                         e('mul', s('bx'), c(1024))), e('mod', total, c(1024)))
    init_sum = a.math('initialize_input_sum', c(0.0, 'fp32'), (), ('xsum_frag',), domains=('threads',),
                      role='TIR zero fill of this thread’s FP32 input sum recurrence')
    init_square = a.math('initialize_input_square_sum', c(0.0, 'fp32'), (), ('xsq_frag',), domains=('threads',),
                         role='TIR zero fill of this thread’s FP32 squared-input recurrence')
    load = a.move('load_reduction_input', 'x', 'input_fp16', SIZE[dt], ('threads', 'reduce_tiles'),
                  source_indices=(address,), dest_indices=(c(0),), role='one original storage input per thread/tile')
    cast = a.math('promote_reduction_input', e('cast', a.load('input_fp16'), dtype='fp32'),
                  ('input_fp16',), ('input_fp32',), domains=('threads', 'reduce_tiles'),
                  dest_indices=(c(0),), role='TIR/MACA input storage-to-FP32 promotion')
    add_sum = a.math('accumulate_input_sum', e('add', a.load('xsum_frag'), a.load('input_fp32'), dtype='fp32'),
                     ('xsum_frag', 'input_fp32'), ('xsum_frag',), domains=('threads', 'reduce_tiles'),
                     dest_indices=(c(0),), role='ordered per-thread sum recurrence; carry crosses all 64 source tiles')
    square = a.math('square_reduction_input', e('mul', a.load('input_fp32'), a.load('input_fp32'), dtype='fp32'),
                    ('input_fp32',), ('square_term',), domains=('threads', 'reduce_tiles'),
                    dest_indices=(c(0),), role='one FP32 x*x value per source sample')
    add_square = a.math('accumulate_input_square_sum', e('add', a.load('xsq_frag'), a.load('square_term'), dtype='fp32'),
                        ('xsq_frag', 'square_term'), ('xsq_frag',), domains=('threads', 'reduce_tiles'),
                        dest_indices=(c(0),), role='ordered per-thread squared-input recurrence; carry crosses all 64 source tiles')
    reduction_body = (load, cast, add_sum, square, add_square)
    reduction_loop = a.node('input_reduction_tile_loop', 'for', 'root', children=reduction_body, domain='reduce_tiles',
                            semantic_role='TIR l_tile=64; actual MACA serial tile and LLVM 8/32-site unroll remain mapped to the same source loop')
    a.deps.append(Dependency('input_sum_tile_carry', 'carry', add_sum, add_sum, None, reduction_loop, 1, a.source_all()))
    a.deps.append(Dependency('input_square_tile_carry', 'carry', add_square, add_square, None, reduction_loop, 1, a.source_all()))

    init_sum_result = a.math('initialize_sum_result', c(0.0, 'fp32'), (), ('sum_result',), domains=('threads',))
    fold_sum = a.math('fold_thread_sum', e('add', a.load('sum_result'), a.load('xsum_frag'), dtype='fp32'),
                      ('sum_result', 'xsum_frag'), ('sum_result',), domains=('threads',),
                      role='T.reduce local input, then first 128-thread AllReduce')
    sum_helper = emit_helper(a, prefix='sum_', accumulator='sum_result', workspace='workspace_1',
        barriers=barriers[:2], calls=calls[0], lane_sites=lane_sites[0], threads=128)

    workspace_barrier = a.sync('collective_workspace_reuse', barriers[2]['line'], (), 'root')
    init_square_result = a.math('initialize_square_result', c(0.0, 'fp32'), (), ('sq_result',), domains=('threads',))
    fold_square = a.math('fold_thread_square_sum', e('add', a.load('sq_result'), a.load('xsq_frag'), dtype='fp32'),
                         ('sq_result', 'xsq_frag'), ('sq_result',), domains=('threads',),
                         role='T.reduce local squared input, then second 128-thread AllReduce')
    square_helper = emit_helper(a, prefix='square_', accumulator='sq_result', workspace='workspace',
        barriers=barriers[3:5], calls=calls[1], lane_sites=lane_sites[1], threads=128)

    mean = a.math('compute_batch_mean', e('div', a.load('sum_result'), c(float(count), 'fp32'), dtype='fp32'),
                  ('sum_result',), ('mean_value',), domains=('threads',), dest_indices=(c(0),),
                  role='TIR FP32 division by N*H*W; real source count is read from input shape')
    mean_sq = a.math('compute_mean_square', e('mul', a.load('mean_value'), a.load('mean_value'), dtype='fp32'),
                     ('mean_value',), ('mean_square',), domains=('threads',), dest_indices=(c(0),))
    avg_sq = a.math('compute_mean_input_square', e('div', a.load('sq_result'), c(float(count), 'fp32'), dtype='fp32'),
                    ('sq_result',), ('variance_value',), domains=('threads',), dest_indices=(c(0),))
    variance = a.math('compute_population_variance', e('sub', a.load('variance_value'), a.load('mean_square'), dtype='fp32'),
                      ('variance_value', 'mean_square'), ('variance_value',), domains=('threads',), dest_indices=(c(0),),
                      role='one-pass E[x^2]-E[x]^2, not centered two-pass variance')
    eps = a.math('add_variance_epsilon', e('add', a.load('variance_value'), c(EPS, 'fp32'), dtype='fp32'),
                 ('variance_value',), ('epsilon_value',), domains=('threads',), dest_indices=(c(0),))
    sqrt_core = a.math('shared_sqrtf_core', e('sqrt', a.load('epsilon_value'), dtype='fp32'),
                       ('epsilon_value',), ('sqrt_value',), domains=('threads',), dest_indices=(c(0),),
                       role='single shared closed MACA 3.5.3 sqrtf value DAG; two call-site classification wrappers are retained separately')
    # Exactly one shared arithmetic/helper core is priced. The two caller
    # kindof/select wrappers are distinct native source sites and receive
    # separately represented positive support proxies.
    i = next(i for i, n in enumerate(a.nodes) if n.id == sqrt_core)
    a.nodes[i] = replace(a.nodes[i], primitive_work=sqrt_work)

    def wrapper(index, ident, output):
        call, select, division = sqrt_uses[index]
        input_symbol = a.sym('native_' + call['operands'][0], 'fp32', 'root', 'native_ssa')
        cond = a.sym('kindof608_' + call['id'], 'bool', 'root', 'native_predicate')
        expression = e('select', cond, input_symbol, a.load('sqrt_value'), dtype='fp32')
        work = a.work(2, 'scalar_evaluations', ('threads',))
        node = a.node(ident, 'macro', 'root', sources=a.src('tir', 'T.sqrt consumer') +
                      a.src('compile_input', 'sqrtf call-site wrapper') +
                      a.src('llvm', call['line']) + a.src('llvm', select['line']),
                      expression=expression, buffer_reads=('epsilon_value', 'sqrt_value'),
                      buffer_writes=(output,), destination_address=a.addr(output, (c(0),)),
                      types=MathTypes('fp32', 'fp32', 'exact closed public sqrtf classification/select wrapper',
                                      'fp32', 'fp32', 'one qualified use-site wrapper'), work=work,
                      native_support=NativeSupport('closed_public_sqrtf_use_wrapper', (call['id'], select['id']), 2,
                         'one source helper use per CTA participant',
                         'maca3.5.3.20.public_sqrtf.closed/1',
                         ('kindof/select condition preserved as typed expression',)),
                      semantic_role='exact public sqrtf kindof/select wrapper; kindof608 has no standalone semantics')
        return node, division

    class_stats, div_stats = wrapper(0, 'sqrtf_stats_classification', 'sqrt_selected_stats')
    class_output, div_output = wrapper(1, 'sqrtf_output_classification', 'sqrt_selected_output')
    rstd_stats = a.math('compute_statistics_rstd', e('div', c(1.0, 'fp32'), a.load('sqrt_selected_stats'), dtype='fp32'),
                        ('sqrt_selected_stats',), ('rstd_stats',), domains=('threads',), dest_indices=(c(0),),
                        role='actual rstd_out quotient, separate from output-path quotient')
    store_mean = a.move('store_batch_mean', 'mean_value', 'mean_out', 4, ('threads',),
                        source_indices=(c(0),), dest_indices=(s('bx'),), role='source stores the channel output from every CTA participant')
    store_rstd = a.move('store_batch_rstd', 'rstd_stats', 'rstd_out', 4, ('threads',),
                        source_indices=(c(0),), dest_indices=(s('bx'),), role='source stores rstd_out from every CTA participant')

    unbiased = a.math('compute_unbiased_running_variance',
        e('div', e('mul', a.load('variance_value'), c(float(count), 'fp32'), dtype='fp32'),
          c(float(count - 1), 'fp32'), dtype='fp32'), ('variance_value',), ('unbiased_variance',),
        domains=('threads',), dest_indices=(c(0),), role='running-stat variance uses N/(N-1), distinct from population variance output')
    old_mean_load = a.move('load_running_mean_old', 'running_mean', 'running_mean_old', 4,
                           ('threads',), source_indices=(s('bx'),), dest_indices=(c(0),))
    old_var_load = a.move('load_running_var_old', 'running_var', 'running_var_old', 4,
                          ('threads',), source_indices=(s('bx'),), dest_indices=(c(0),))
    mom = c(MOMENTUM, 'fp32'); retained = c(1.0 - MOMENTUM, 'fp32')
    updated_mean = a.math('update_running_mean', e('add',
        e('mul', retained, a.load('running_mean_old'), dtype='fp32'),
        e('mul', mom, a.load('mean_value'), dtype='fp32'), dtype='fp32'),
        ('running_mean_old', 'mean_value'), ('running_mean_new',), domains=('threads',), dest_indices=(c(0),),
        role='thread-zero momentum update from actual FP32 source constants')
    updated_var = a.math('update_running_variance', e('add',
        e('mul', retained, a.load('running_var_old'), dtype='fp32'),
        e('mul', mom, a.load('unbiased_variance'), dtype='fp32'), dtype='fp32'),
        ('running_var_old', 'unbiased_variance'), ('running_var_new',), domains=('threads',), dest_indices=(c(0),),
        role='thread-zero momentum update uses unbiased N-1 variance')
    store_running_mean = a.move('store_running_mean_new', 'running_mean_new', 'running_mean', 4,
                               ('threads',), source_indices=(c(0),), dest_indices=(s('bx'),))
    store_running_var = a.move('store_running_variance_new', 'running_var_new', 'running_var', 4,
                              ('threads',), source_indices=(c(0),), dest_indices=(s('bx'),))
    running_update = a.node('thread_zero_running_stat_update', 'if', 'root',
        children=(old_mean_load, old_var_load, updated_mean, updated_var, store_running_mean, store_running_var),
        condition=e('eq', s('tx'), c(0), dtype='bool'), semantic_role='only threadIdx.x==0 updates public running statistics')

    # LLVM hoists the channel scalar reads once to the post-collective block;
    # the source TIR references them inside each output tile.
    load_weight = a.move('load_output_weight_once', 'weight', 'weight_scalar', 4, ('threads',),
                          source_indices=(s('bx'),), dest_indices=(c(0),))
    load_bias = a.move('load_output_bias_once', 'bias', 'bias_scalar', 4, ('threads',),
                        source_indices=(s('bx'),), dest_indices=(c(0),))
    rstd_output = a.math('compute_output_rstd', e('div', c(1.0, 'fp32'), a.load('sqrt_selected_output'), dtype='fp32'),
                         ('sqrt_selected_output',), ('rstd_output',), domains=('threads',), dest_indices=(c(0),),
                         role='second actual source use-site quotient; not CSE-merged with rstd_out')

    a.sym('k_output', 'i64', 'root', 'loop')
    a.domain('output_tiles', 'root', 'serial', 'k_output', tiles,
             'source_l_tile_1', str(tiles) + ' ordered output tiles; distinct from reduction loop and participants')
    out_total = e('add', e('mul', s('k_output'), c(128)), s('tx'))
    out_address = e('add', e('add', e('mul', e('floordiv', out_total, c(1024)), c(channels * 1024)),
                              e('mul', s('bx'), c(1024))), e('mod', out_total, c(1024)))
    load_output = a.move('load_output_input', 'x', 'input_fp16', SIZE[dt], ('threads', 'output_tiles'),
                         source_indices=(out_address,), dest_indices=(c(0),))
    cast_output_input = a.math('promote_output_input', e('cast', a.load('input_fp16'), dtype='fp32'),
                               ('input_fp16',), ('input_fp32',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    center = a.math('center_output_input', e('sub', a.load('input_fp32'), a.load('mean_value'), dtype='fp32'),
                    ('input_fp32', 'mean_value'), ('centered_value',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    scale_value = a.math('scale_centered_output', e('mul', a.load('weight_scalar'), a.load('centered_value'), dtype='fp32'),
                         ('weight_scalar', 'centered_value'), ('scaled_value',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    normalize = a.math('apply_output_rstd', e('mul', a.load('scaled_value'), a.load('rstd_output'), dtype='fp32'),
                       ('scaled_value', 'rstd_output'), ('normalized_value',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    affine = a.math('add_output_bias', e('add', a.load('normalized_value'), a.load('bias_scalar'), dtype='fp32'),
                    ('normalized_value', 'bias_scalar'), ('output_fp32',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    codec = a.math('round_output_storage', e('cast', a.load('output_fp32'), dtype=dt),
                   ('output_fp32',), ('output_storage',), domains=('threads', 'output_tiles'), dest_indices=(c(0),),
                   role='one actual FP32-to-input-storage conversion per output element')
    store_output = a.move('store_training_output', 'output_storage', 'y', SIZE[dt], ('threads', 'output_tiles'),
                          source_indices=(c(0),), dest_indices=(out_address,), role='one output element per active thread per tile')
    output_loop = a.node('output_tile_loop', 'for', 'root', children=(load_output, cast_output_input, center,
        scale_value, normalize, affine, codec, store_output), domain='output_tiles',
        semantic_role='TIR output tile loop and MACA loop retained; output scalar is not replicated into a vector width')

    roots = (init_sum, init_square, reduction_loop, init_sum_result, fold_sum, *sum_helper,
             workspace_barrier, init_square_result, fold_square, *square_helper,
             mean, mean_sq, avg_sq, variance, eps, sqrt_core, class_stats, rstd_stats,
             store_mean, store_rstd, unbiased, running_update, load_weight, load_bias,
             class_output, rstd_output, output_loop)
    root = a.node('thread_region', 'parallel', children=tuple(roots), domain='threads')

    a.links.extend((
        Alignment('batch_norm_training_public_views', 'host_bound',
            a.src('inputs', '/tensors/x') + a.src('wrapper_operator_leaf', 'BatchNormFwdOp training call') +
            a.src('wrapper_kernel_leaf', 'BatchNormFwdTrainKernel.forward returned y/mean_out/rstd_out') +
            a.src('host', 'packed arguments 0..7'),
            ('load_reduction_input', 'store_training_output', 'store_batch_mean', 'store_batch_rstd'),
            'The public contiguous NCHW x view and y.reshape(x.shape) are exact aliases; mean_out/rstd_out are distinct FP32 channel outputs; host binding order is checked against TIR and actual launch.'),
        Alignment('batch_norm_one_pass_population_variance', 'multi_source_normalization',
            a.src('tir', 'sum(x), sum(x*x), E[x*x]-E[x]^2') + a.src('compile_input', 'two per-thread recurrences and two AllReduce helpers') +
            a.src('llvm', 'two disjoint reduction inputs and helper graphs'),
            ('accumulate_input_sum', 'accumulate_input_square_sum', 'compute_batch_mean', 'compute_population_variance'),
            'This is one-pass population variance E[x^2]-E[x]^2; no centered-square pass is inferred or charged.'),
        Alignment('batch_norm_collective_workspace_reuse', 'lowered',
            a.src('tir', 'two T.reduce calls') + a.src('compile_input', 'workspace_1/workspace share byte_offset=0; __syncthreads before second helper') +
            a.src('llvm', 'two 128-thread exchange graphs and five CTA barriers'),
            tuple(n.id for n in a.nodes if n.kind == 'sync' or n.id.startswith(('sum_exchange_', 'square_exchange_'))),
            'Each AllReduce has two shared-memory barrier rounds and seven lane exchanges; one extra source barrier separates reuse. CTA rounds are counted once, not multiplied by 128 participants.'),
        Alignment('batch_norm_unroll_source_loop_mapping', 'proved_optimization',
            a.src('tir', 'both source l_tile loops extent 64; j=T.parallel(128)') +
            a.src('compile_input', 'two ordered C loops extent 64') +
            a.src('llvm', 'complete loop CFG and exact 8/32-site input/output unroll'),
            ('input_reduction_tile_loop', 'output_tile_loop'),
            'The LLVM 8/32-site unroll lowers the source loop; IR iteration count remains '+str(tiles)+'. Thread participant extent 128 and serial tile extent are separate.'),
        Alignment('batch_norm_sqrtf_shared_core_two_uses', 'multi_source_normalization',
            a.src('tir', 'T.sqrt(var+eps) with rstd variable and output expression') +
            a.src('compile_input', 'rstd_out and output each contain 1/sqrtf(var+eps)') +
            a.source_all() + a.src('llvm', sqrt_uses[0][0]['line']) + a.src('llvm', sqrt_uses[0][1]['line']) +
            a.src('llvm', sqrt_uses[1][0]['line']) + a.src('llvm', sqrt_uses[1][1]['line']),
            ('shared_sqrtf_core', 'sqrtf_stats_classification', 'sqrtf_output_classification', 'compute_statistics_rstd', 'compute_output_rstd'),
            'The closed SDK sqrtf arithmetic DAG is shared and priced once; two distinct kindof608/select wrappers and their fdiv consumers remain separate. No standalone meaning is assigned to kindof608.'),
        Alignment('batch_norm_channel_parameters_hoisted', 'proved_optimization',
            a.src('tir', 'weight[bx] and bias[bx] inside source output tile') +
            a.src('compile_input', 'weight/bias scalar use inside output loop') +
            a.src('llvm', 'loop-invariant weight/bias loads in joined block before output backedge'),
            ('load_output_weight_once', 'load_output_bias_once', 'output_tile_loop'),
            'The compiler-hoisted channel scalar loads are represented once per CTA; output math is still repeated over 64 serial tiles.'),
    ))

    ir = a.finish((root,), 'batch_norm_training_forward')
    ir = replace(ir, schema='ts-c500.execution-ir/1.3', frontend_version='compiled-batch-norm-training-forward/1', rule_versions=(RULE,))
    validate_ir(ir)
    return ir


def extract(bundle):
    try:
        data, f = validate_sources(bundle)
        native = describe(data[4])
        sqrt_facts = _sqrt_ownership(data)
        a = Assembly(bundle, data)
        ir = _assemble(a, f, native, sqrt_facts)
    except UnsupportedSyntax:
        raise
    except (ValueError, KeyError, StopIteration, TypeError, IndexError, AttributeError) as ex:
        raise UnsupportedSyntax('BatchNorm training forward adapter: ' + type(ex).__name__ + ': ' + str(ex)) from ex
    by = {x.role: x for x in bundle.artifacts}
    dt = DT[f['dtype']]
    features = ('closed_training_wrapper_binding', 'one_pass_mean_and_square', 'population_variance',
                'two_128_thread_allreduce', 'one_workspace_reuse_barrier', str(f['tiles']) + '_serial_tiles',
                'thread_zero_running_stats', 'shared_sqrtf_two_use_sites')
    signature = 'batch-norm-training-forward:' + dt + ':C' + str(f['channels']) + ':T128:tiles' + str(f['tiles'])
    refs = a.source_all() + a.src('wrapper_operator_leaf', 'training wrapper') + a.src('wrapper_kernel_leaf', 'training kernel wrapper')
    family_rule = Rule('m2.batch_norm_training_forward', '1', 'family',
        SupportDomain(TARGET, (COMPILER,), (signature,), (dt,), ('CTA', 'threadIdx.x', 'serial-input-tile', 'serial-output-tile'), features),
        (dt, 'fp32-parameters'), ('fp32', dt),
        'FP32 per-thread sum and sum-of-squares; two 128-thread sums; population variance E[x^2]-E[x]^2; exact public sqrtf correction; output cast once',
        'contiguous NCHW input/output aliases; distinct FP32 mean/rstd outputs; in-place running-stat roots; shared AllReduce workspace alias retained',
        'two ordered seven-exchange AllReduce helpers; one source workspace-reuse barrier; every CTA barrier is one round, never participant-scaled',
        '128 participants, 64 serial reduction tiles and 64 serial output tiles are separate; two FP32 per-thread carries are explicit',
        'native collective/exact closed sqrtf work is owned once; generic scalar capacity remains fixed M2 policy; no target latency or original input',
        refs, 'implemented')
    registry = RuleRegistry(); registry.register(family_rule)
    matched = registry.match(Features(TARGET, COMPILER, signature, dt, 'CTA', features, refs), 'family')
    receipt = CatalogReceipt('ts-c500.production-rules/3', matched, 'batch_norm_training_forward', features,
        (family_rule,), (), (), ('full real TIR/MACA/LLVM/host/config contract required',
        'all original LLVM instructions remain attached to the IR; helper and wrapper ownership are explicit',
        'one-pass variance is not replaced by centered variance',
        'bounded synthetic CPU witness is independent of archived inputs and target latency'))
    return ir, receipt
