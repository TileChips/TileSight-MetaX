"""Closed 128-thread BatchNorm backward family for original C500 archives."""
from dataclasses import replace

from .compiled import Assembly, c, e, s, DT, SIZE
from .qualified_helper import emit as emit_helper
from ..batch_norm_backward_contract import validate_sources
from ..batch_norm_train_native import describe as describe_collectives
from ..production_rules import Rule, RuleRegistry, SupportDomain, TARGET, COMPILER, CatalogReceipt
from ..rules import StructuralFeatures
from ..parsers.static import UnsupportedSyntax
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE = 'm2.batch_norm_training_backward/1'


def _assemble(a, f, native):
    channels, length, tiles = f['channels'], f['length'], f['tiles']
    dt = DT[f['dtype']]

    # These two allocations are present in the source template but have no
    # read/write in TIR and disappear from both compile input and LLVM.
    for name in ('go_shared', 'x_shared'):
        buf = a.buf(name)
        a.buffers.remove(buf)
    a.links.append(Alignment('unused_tir_shared_staging', 'proved_optimization',
        a.src('tir', 'go_shared/x_shared allocations with no load or store') +
        a.src('compile_input', 'no source pointer use; only AllReduce scratch is addressed') +
        a.src('llvm', 'no shared input staging GEP in reachable core'), (),
        'The two declared input staging arrays are dead source allocations. The actual 512-byte dynamic shared allocation is the AllReduce workspace only.'))

    # Each collective names a different source pointer but the compiler reuses
    # the same 512-byte CTA allocation after an explicit barrier.
    a.buffer('workspace', (128,), 'fp32', 'shared', 'workspace', a.src('compile_input', 'workspace offset 0'))
    a.buffer('workspace_1', (128,), 'fp32', 'shared', 'workspace', a.src('compile_input', 'workspace_1 offset 0'))
    w1 = a.buf('workspace_1')
    a.buffers[a.buffers.index(w1)] = replace(w1, alias_of='workspace', byte_offset=c(0),
        lifetime='same 512-byte CTA allocation; first sum helper completes before second helper reuses it')
    w0 = a.buf('workspace')
    a.buffers[a.buffers.index(w0)] = replace(w0, byte_offset=c(0),
        lifetime='512-byte FP32 AllReduce scratch root, shared by two ordered helper calls')
    # Alias is declared explicitly above; prevent generic same-offset inference.
    a.offsets = {}

    for name, dtype, role in (
        ('grad_out_storage', dt, 'one loaded grad_out storage scalar'),
        ('x_storage', dt, 'one loaded x storage scalar'),
        ('grad_out_fp32', 'fp32', 'FP32-promoted grad_out'),
        ('x_fp32', 'fp32', 'FP32-promoted x'),
        ('x_centered', 'fp32', 'x minus saved mean'),
        ('x_hat_reduce', 'fp32', 'normalized x for grad_weight reduction'),
        ('do_product', 'fp32', 'one grad_out*x_hat product'),
        ('output_x_centered', 'fp32', 'output pass x minus saved mean'),
        ('output_x_hat', 'fp32', 'output pass normalized x'),
        ('scaled_grad_out', 'fp32', 'L times promoted grad_out'),
        ('weighted_x_hat', 'fp32', 'x_hat times grad_weight reduction'),
        ('output_grad_bias_subtracted', 'fp32', 'L*dy minus grad_bias'),
        ('grad_x_unscaled', 'fp32', 'L*dy-grad_bias-x_hat*grad_weight'),
        ('grad_x_fp32', 'fp32', 'pre-storage input-gradient value'),
        ('grad_x_storage', dt, 'rounded input-gradient storage value'),
        ('weight_value', 'fp32', 'per-channel weight input'),
        ('mean_value', 'fp32', 'per-channel saved mean input'),
        ('rstd_value', 'fp32', 'per-channel saved reciprocal standard deviation'),
        ('weight_rstd', 'fp32', 'FP32 weight times saved rstd'),
        ('weight_rstd_over_length', 'fp32', 'FP32 channel scale divided by reduction length')):
        a.buffer(name, (1,), dtype, 'private', 'workspace',
                 a.source_all() + a.src('compile_input', role))

    a.sym('k_reduce', 'i64', 'root', 'loop')
    a.domain('reduce_tiles', 'root', 'serial', 'k_reduce', tiles,
             'TIR/MACA l_tile', str(tiles) + ' ordered reduction tiles; independent of the 128 active threads')
    a.sym('k_output', 'i64', 'root', 'loop')
    a.domain('output_tiles', 'root', 'serial', 'k_output', tiles,
             'TIR/MACA l_tile_1', str(tiles) + ' ordered output tiles; independent of the 128 active threads')
    a.move('load_channel_mean', 'mean', 'mean_value', 4, ('threads',),
           source_indices=(s('bx'),), dest_indices=(c(0),), role='per-channel FP32 saved mean')
    a.move('load_channel_rstd', 'rstd', 'rstd_value', 4, ('threads',),
           source_indices=(s('bx'),), dest_indices=(c(0),), role='per-channel FP32 saved reciprocal standard deviation')
    a.move('load_channel_weight', 'weight', 'weight_value', 4, ('threads',),
           source_indices=(s('bx'),), dest_indices=(c(0),), role='per-channel FP32 scale')

    a.math('initialize_grad_bias_recurrence', c(0.0, 'fp32'), (), ('do_frag',),
           domains=('threads',), role='TIR clear of per-thread FP32 grad_bias accumulator')
    a.math('initialize_grad_weight_recurrence', c(0.0, 'fp32'), (), ('do_xhat_frag',),
           domains=('threads',), role='TIR clear of per-thread FP32 grad_weight accumulator')
    linear = e('add', e('mul', s('k_reduce'), c(128)), s('tx'))
    reduce_index = (s('bx'), linear)
    load_do = a.move('load_reduction_grad_out', 'grad_out', 'grad_out_storage', SIZE[dt],
        ('threads', 'reduce_tiles'), source_indices=reduce_index, dest_indices=(c(0),),
        role='one grad_out storage read per thread per serial tile')
    cast_do = a.math('promote_reduction_grad_out', e('cast', a.load('grad_out_storage'), dtype='fp32'),
        ('grad_out_storage',), ('grad_out_fp32',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),),
        role='input storage to FP32 conversion for backward accumulation')
    load_x = a.move('load_reduction_x', 'x', 'x_storage', SIZE[dt],
        ('threads', 'reduce_tiles'), source_indices=reduce_index, dest_indices=(c(0),),
        role='one x storage read per thread per serial tile')
    cast_x = a.math('promote_reduction_x', e('cast', a.load('x_storage'), dtype='fp32'),
        ('x_storage',), ('x_fp32',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),))
    center = a.math('center_reduction_x', e('sub', a.load('x_fp32'), a.load('mean_value'), dtype='fp32'),
        ('x_fp32', 'mean_value'), ('x_centered',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),))
    xhat = a.math('normalize_reduction_x', e('mul', a.load('x_centered'), a.load('rstd_value'), dtype='fp32'),
        ('x_centered', 'rstd_value'), ('x_hat_reduce',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),),
        role='x_hat=(float(x)-mean)*rstd in FP32')
    accumulate_do = a.math('accumulate_grad_bias', e('add', a.load('do_frag'), a.load('grad_out_fp32'), dtype='fp32'),
        ('do_frag', 'grad_out_fp32'), ('do_frag',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),),
        role='ordered per-thread sum recurrence, carried across every source l_tile')
    product = a.math('multiply_grad_out_xhat', e('mul', a.load('grad_out_fp32'), a.load('x_hat_reduce'), dtype='fp32'),
        ('grad_out_fp32', 'x_hat_reduce'), ('do_product',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),))
    accumulate_weight = a.math('accumulate_grad_weight', e('add', a.load('do_xhat_frag'), a.load('do_product'), dtype='fp32'),
        ('do_xhat_frag', 'do_product'), ('do_xhat_frag',), domains=('threads', 'reduce_tiles'), dest_indices=(c(0),),
        role='ordered per-thread sum grad_out*x_hat recurrence across every source l_tile')
    reduce_loop = a.node('reduction_tile_loop', 'for', children=(load_do, cast_do, load_x, cast_x,
        center, xhat, accumulate_do, product, accumulate_weight), domain='reduce_tiles',
        semantic_role='first pass: two serial FP32 accumulators, tile carry retained; l_tile count and thread participation remain separate')
    a.deps.extend((Dependency('grad_bias_tile_carry', 'carry', accumulate_do, accumulate_do, None, reduce_loop, 1, a.source_all()),
                   Dependency('grad_weight_tile_carry', 'carry', accumulate_weight, accumulate_weight, None, reduce_loop, 1, a.source_all())))

    init_sum = a.math('initialize_sum_do', c(0.0, 'fp32'), (), ('sum_do',), domains=('threads',))
    fold_sum = a.math('fold_thread_grad_bias', e('add', a.load('sum_do'), a.load('do_frag'), dtype='fp32'),
        ('sum_do', 'do_frag'), ('sum_do',), domains=('threads',), role='T.reduce_sum local fragment before first AllReduce')
    sum_helper = emit_helper(a, prefix='grad_bias_', accumulator='sum_do', workspace='workspace_1',
        barriers=native['barriers'][:2], calls=native['calls'][0], lane_sites=native['lane_sites'][0], threads=128)
    reuse_barrier = a.sync('collective_workspace_reuse', native['barriers'][2]['line'], (), 'root')
    init_weight = a.math('initialize_sum_do_xhat', c(0.0, 'fp32'), (), ('sum_do_xhat',), domains=('threads',))
    fold_weight = a.math('fold_thread_grad_weight', e('add', a.load('sum_do_xhat'), a.load('do_xhat_frag'), dtype='fp32'),
        ('sum_do_xhat', 'do_xhat_frag'), ('sum_do_xhat',), domains=('threads',), role='T.reduce_sum local fragment before second AllReduce')
    weight_helper = emit_helper(a, prefix='grad_weight_', accumulator='sum_do_xhat', workspace='workspace',
        barriers=native['barriers'][3:5], calls=native['calls'][1], lane_sites=native['lane_sites'][1], threads=128)

    store_bias = a.move('store_grad_bias', 'sum_do', 'grad_bias', 4, ('threads',),
        source_indices=(c(0),), dest_indices=(s('bx'),),
        role='source has one identical channel store from every participating thread')
    store_weight = a.move('store_grad_weight', 'sum_do_xhat', 'grad_weight', 4, ('threads',),
        source_indices=(c(0),), dest_indices=(s('bx'),),
        role='source has one identical channel store from every participating thread')

    weighted = a.math('multiply_weight_rstd', e('mul', a.load('weight_value'), a.load('rstd_value'), dtype='fp32'),
        ('weight_value', 'rstd_value'), ('weight_rstd',), domains=('threads',), dest_indices=(c(0),))
    factor = a.math('divide_weight_rstd_by_length', e('div', a.load('weight_rstd'), c(float(length), 'fp32'), dtype='fp32'),
        ('weight_rstd',), ('weight_rstd_over_length',), domains=('threads',), dest_indices=(c(0),),
        role='source FP32 (weight*rstd)/L; LLVM reciprocal multiply is recorded as a proved lowering')

    out_linear = e('add', e('mul', s('k_output'), c(128)), s('tx'))
    out_index = (s('bx'), out_linear)
    out_go = a.move('load_output_grad_out', 'grad_out', 'grad_out_storage', SIZE[dt],
        ('threads', 'output_tiles'), source_indices=out_index, dest_indices=(c(0),),
        role='second global grad_out read; input shared staging is not used by the compiled path')
    out_go_cast = a.math('promote_output_grad_out', e('cast', a.load('grad_out_storage'), dtype='fp32'),
        ('grad_out_storage',), ('grad_out_fp32',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    out_x = a.move('load_output_x', 'x', 'x_storage', SIZE[dt],
        ('threads', 'output_tiles'), source_indices=out_index, dest_indices=(c(0),),
        role='second global x read; source has two serial passes')
    out_x_cast = a.math('promote_output_x', e('cast', a.load('x_storage'), dtype='fp32'),
        ('x_storage',), ('x_fp32',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    out_center = a.math('center_output_x', e('sub', a.load('x_fp32'), a.load('mean_value'), dtype='fp32'),
        ('x_fp32', 'mean_value'), ('output_x_centered',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    out_hat = a.math('normalize_output_x', e('mul', a.load('output_x_centered'), a.load('rstd_value'), dtype='fp32'),
        ('output_x_centered', 'rstd_value'), ('output_x_hat',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    scaled = a.math('scale_output_grad_out', e('mul', c(float(length), 'fp32'), a.load('grad_out_fp32'), dtype='fp32'),
        ('grad_out_fp32',), ('scaled_grad_out',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    weighted_xhat = a.math('multiply_output_xhat_grad_weight', e('mul', a.load('output_x_hat'), a.load('sum_do_xhat'), dtype='fp32'),
        ('output_x_hat', 'sum_do_xhat'), ('weighted_x_hat',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    before_weight = a.math('subtract_output_grad_bias', e('sub', a.load('scaled_grad_out'), a.load('sum_do'), dtype='fp32'),
        ('scaled_grad_out', 'sum_do'), ('output_grad_bias_subtracted',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    subtract_weight = a.math('subtract_output_grad_weight', e('sub', a.load('output_grad_bias_subtracted'), a.load('weighted_x_hat'), dtype='fp32'),
        ('output_grad_bias_subtracted', 'weighted_x_hat'), ('grad_x_unscaled',), domains=('threads', 'output_tiles'), dest_indices=(c(0),),
        role='left-associated FP32 L*dy - sum_do - x_hat*sum_do_xhat')
    scale_final = a.math('scale_output_gradient', e('mul', a.load('weight_rstd_over_length'), a.load('grad_x_unscaled'), dtype='fp32'),
        ('weight_rstd_over_length', 'grad_x_unscaled'), ('grad_x_fp32',), domains=('threads', 'output_tiles'), dest_indices=(c(0),))
    round_store = a.math('round_grad_x_storage', e('cast', a.load('grad_x_fp32'), dtype=dt),
        ('grad_x_fp32',), ('grad_x_storage',), domains=('threads', 'output_tiles'), dest_indices=(c(0),),
        role='one FP32-to-FP16/BF16 storage conversion per result')
    store_x = a.move('store_grad_x_core', 'grad_x_storage', 'grad_x', SIZE[dt],
        ('threads', 'output_tiles'), source_indices=(c(0),), dest_indices=out_index,
        role='one channel-major core output per active thread/tile before wrapper restoration')
    output_loop = a.node('output_tile_loop', 'for', children=(out_go, out_go_cast, out_x, out_x_cast,
        out_center, out_hat, scaled, before_weight, weighted_xhat, subtract_weight, scale_final,
        round_store, store_x), domain='output_tiles',
        semantic_role='second source pass rereads both global inputs; 32/64 serial tiles and 128 threads are separate domains')

    roots = (a.nodes[0].id,) if False else (
        'load_channel_mean', 'load_channel_rstd', 'load_channel_weight',
        'initialize_grad_bias_recurrence', 'initialize_grad_weight_recurrence', reduce_loop,
        init_sum, fold_sum, *sum_helper, reuse_barrier, init_weight, fold_weight, *weight_helper,
        store_bias, store_weight, weighted, factor, output_loop)
    root = a.node('thread_region', 'parallel', children=tuple(roots), domain='threads')

    gx = a.buf('grad_x')
    gx_i = a.buffers.index(gx)
    a.buffers[gx_i] = replace(gx, identity='wrapper_materialized_public_output',
        lifetime='kernel CxL output is permuted/restored and materialized to public NCHW by the frozen wrapper',
        sources=gx.sources + a.src('wrapper_kernel_leaf', 'BatchNormBwdKernel._from_channel_major'))
    a.links.extend((
        Alignment('batch_norm_backward_public_input_views', 'wrapper_materialized',
            a.src('inputs', '/tensors/dy,/tensors/x,/tensors/weight,/tensors/saved_mean,/tensors/saved_rstd') +
            a.src('wrapper_operator_leaf', 'BatchNormBwdOp._resolve_spec/_eager_forward') +
            a.src('wrapper_kernel_leaf', '_to_channel_major and kernel call') + a.src('host', 'packed core bindings'),
            ('load_reduction_grad_out','load_reduction_x','load_channel_mean','load_channel_rstd','load_channel_weight'),
            'dy and x are wrapper-materialized from contiguous public NCHW to contiguous core CxL; weight/mean/rstd remain direct channel vectors. No wrapper copy is charged to core kernel work.'),
        Alignment('batch_norm_backward_public_output_views', 'wrapper_materialized',
            a.src('wrapper_kernel_leaf', 'grad_x returned through _from_channel_major; grad_weight/grad_bias returned directly') +
            a.src('host', 'grad_weight/grad_bias packed outputs') + a.src('tir', 'grad_x CxL output'),
            ('store_grad_x_core','store_grad_weight','store_grad_bias'),
            'Core grad_x is materialized back to NCHW after the measured kernel; grad_weight and grad_bias are direct FP32 channel outputs.'),
        Alignment('batch_norm_backward_two_pass_collectives', 'lowered',
            a.src('tir', 'two per-thread recurrences and two T.reduce_sum calls') +
            a.src('compile_input', 'two ordered AllReduce<SumOp,128> calls with one source reuse barrier') +
            a.src('llvm', 'two seven-exchange helper graphs and five CTA barriers'),
            tuple(n.id for n in a.nodes if n.kind == 'sync' or n.id.startswith(('grad_bias_exchange_','grad_weight_exchange_'))),
            'Each AllReduce contributes its seven registered exchange sites and actual CTA rounds; the middle workspace-reuse barrier is a single CTA round, never multiplied by 128.'),
        Alignment('batch_norm_backward_source_loop_mapping', 'proved_optimization',
            a.src('tir', 'two source l_tile loops with 64 or 32 serial tiles and parallel j=128') +
            a.src('compile_input', 'two ordered MACA loops and threadIdx.x address') +
            a.src('llvm', 'L8192 loop CFGs with recurrence PHIs; L4096 reduction loop expands to an ordered add chain'),
            ('reduction_tile_loop','output_tile_loop','accumulate_grad_bias','accumulate_grad_weight'),
            'The serial reduction and output tile counts are represented separately from the 128 participating threads. LLVM fully expands the 32-tile reduction at L4096 and retains its ordered sum chain; expansion does not change source count.'),
        Alignment('batch_norm_backward_fp32_accumulation', 'multi_source_normalization',
            a.src('tir', 'FP32 fragment recurrence and FP32 input/output formulas') +
            a.src('compile_input', 'half_t/bfloat16 storage promoted to float and cast at grad_x store') +
            a.src('llvm', 'typed conversion calls, float arithmetic and storage conversion'),
            ('promote_reduction_grad_out','promote_reduction_x','accumulate_grad_bias','accumulate_grad_weight','round_grad_x_storage'),
            'Storage dtype, FP32 mathematical accumulation, LLVM representation and downstream Program pricing are separate fields; no target-latency-derived rule is used.'),
    ))

    ir = a.finish((root,), 'batch_norm_training_backward')
    ir = replace(ir, schema='ts-c500.execution-ir/1.3', frontend_version='compiled-batch-norm-training-backward/1', rule_versions=(RULE,))
    validate_ir(ir)
    return ir


def extract(bundle):
    try:
        data, f = validate_sources(bundle)
        native = describe_collectives(data[4])
        a = Assembly(bundle, data)
        ir = _assemble(a, f, native)
    except UnsupportedSyntax:
        raise
    except (ValueError, KeyError, StopIteration, TypeError, IndexError, AttributeError) as ex:
        raise UnsupportedSyntax('BatchNorm training backward adapter: ' + type(ex).__name__ + ': ' + str(ex)) from ex
    a = Assembly(bundle, data)
    dt = DT[f['dtype']]
    features = ('closed_backward_wrapper_binding','channel_major_materialized_inputs','two_fp32_reduction_carries',
        'two_128_thread_allreduces','single_workspace_reuse_barrier',str(f['tiles'])+'_serial_tiles',
        'fp32_statistics_and_storage_rounding')
    signature = 'batch-norm-training-backward:'+dt+':C'+str(f['channels'])+':L'+str(f['length'])+':T128:two-pass'
    refs = a.source_all()+a.src('wrapper_operator_leaf','BatchNormBwdOp wrapper')+a.src('wrapper_kernel_leaf','BatchNormBwdKernel wrapper')
    family_rule = Rule('m2.batch_norm_training_backward','1','family',
        SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('CTA','threadIdx.x','serial-reduction-tile','serial-output-tile'),features),
        (dt,'fp32-channel-parameters'),('fp32',dt),
        'Two FP32 per-thread sums: sum(dy) and sum(dy*((float(x)-mean)*rstd)); then FP32 dx formula and one storage cast',
        'Two global input reads per element in separate passes; channel parameter loads; FP32 channel outputs; core grad_x materializes to public NCHW in wrapper',
        'Two ordered 128-thread AllReduce helpers with one source workspace-reuse CTA barrier; five native barrier rounds retained once per CTA',
        'Serial tile count '+str(f['tiles'])+' and 128 participants are distinct; two recurrence carries cross all reduction tiles; output pass has its own serial domain',
        'Registered helper exchange semantics and fixed M2 costs; source division lowering may use reciprocal multiply; no target latency or original inputs used',
        refs,'implemented')
    registry=RuleRegistry();registry.register(family_rule)
    matched=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'CTA',features,refs),'family')
    receipt=CatalogReceipt('ts-c500.production-rules/3',matched,'batch_norm_training_backward',features,
        (family_rule,),(),(),('closed exact source/template and public wrapper required',
        'source tile carries, actual helper sites, and CTA barriers have one owner',
        'wrapper NCHW materialization is not charged as kernel traffic',
        'original input values and early data-dependent paths are not used'))
    return ir,receipt
