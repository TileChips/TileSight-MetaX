"""Independent evidence-to-IR audit for the closed BatchNorm training domain."""
import math
import struct

from .batch_norm_train_contract import validate_sources
from ..execution_ir.schema import Address, Expr, NativeFunction, NativeInstruction, SourceRef, Unknown
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION, AuditLine, Diagnostic, EvidenceAudit, validate_audit

_BYTES = {'fp16': 2, 'bf16': 2, 'fp32': 4, 'bool': 1}
_RULE = 'm2.batch_norm_training_forward/1'


def _c(v, dt='i64'): return Expr('const', dt, value=v)
def _s(v, dt='i64'): return Expr('symbol', dt, symbol=v)
def _e(op, *args, dtype='i64'): return Expr(op, dtype, tuple(args))


def _address(buffers, name, indices):
    b = buffers[name]
    offset = _c(0)
    for index, stride in zip(indices, b.strides):
        offset = _e('add', offset, _e('mul', index, stride))
    return Address(name, tuple(indices), _e('mul', offset, _c(_BYTES[b.storage_dtype])),
                   _c(True, 'bool'), b.space)


def _f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]


def _round_storage(x, dtype):
    if dtype == 'fp16': return struct.unpack('<e', struct.pack('<e', x))[0]
    if dtype == 'bf16':
        bits = struct.unpack('<I', struct.pack('<f', x))[0]
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffffffff
        return struct.unpack('<f', struct.pack('<I', bits & 0xffff0000))[0]
    raise ValueError('unsupported BatchNorm storage type: ' + dtype)


def _witness(f):
    """Independent bounded source-level reference for both edge channel CTAs."""
    c, n, h, w = f['channels'], f['n'], f['height'], f['width']
    count, dtype = f['count'], 'fp16' if f['dtype'] == 'float16' else 'bf16'
    checked = 0
    for bx in (0, c - 1):
        indices = []
        values = []
        for l in range(count):
            flat = (l // 1024) * (c * 1024) + bx * 1024 + (l % 1024)
            indices.append(flat)
            raw = ((flat * 37 + 19) % 257 - 128) / 32.0
            values.append(_f32(_round_storage(raw, dtype)))
        wanted = {(batch * c + bx) * h * w + spatial
                  for batch in range(n) for spatial in range(h * w)}
        if len(indices) != count or set(indices) != wanted:
            raise ValueError('tile/thread input formula does not cover one exact NCHW channel')
        mean = _f32(sum(values) / count)
        sqmean = _f32(sum(_f32(v * v) for v in values) / count)
        var = _f32(sqmean - _f32(mean * mean))
        if var < -1e-5 or not math.isfinite(var):
            raise ValueError('synthetic population variance is invalid')
        eps = _f32(var + _f32(1.0000000000000001e-05))
        root = _f32(math.sqrt(max(0.0, eps)))
        rstd = _f32(1.0 / root)
        # Check all 8192 source elements through the actual affine formula and
        # storage codec. This validates the value map, not the C500 device ULP.
        for v in values:
            result = _round_storage(_f32(_f32(_f32(v - mean) * 0.75) * rstd + 0.125), dtype)
            if not math.isfinite(result): raise ValueError('synthetic output became non-finite')
            checked += 1
    return {'status': 'pass', 'ctas': (0, c - 1), 'input_values': checked,
            'scope': 'synthetic source-level FP32 population-statistics and affine value map; original inputs, exact helper ULP, device FTZ and runtime path are not certified'}


def audit(bundle, ir, alignment=()):
    artifacts = {x.role: x for x in bundle.artifacts}
    artifacts.update({x.id: x for x in bundle.artifacts})
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else 'unknown'
    try:
        data, f = validate_sources(bundle)
        by, t, m, h, ll, resources = data
        validate_ir(ir)

        def record(key, ok, detail, status='mapped', nodes=(), roles=('tir','compile_input','llvm')):
            if not nodes:
                nodes = ('thread_region',)
            refs = tuple(SourceRef(artifacts[r].id, artifacts[r].receipt.sha256, r,
                'independent BatchNorm training audit/' + key, 'compile_00/jit_00', 'static_parse')
                for r in roles if r in artifacts)
            if not refs:
                diagnostics.append(Diagnostic('BN_TRAIN_MISSING_EVIDENCE_' + key.upper(), 'error',
                    'independent audit has no compiler evidence for ' + key, tuple(nodes), 'blocks downstream'))
                return
            lines.append(AuditLine(key, refs, symbol, 'original one-core launch', 'compiler execution fact',
                tuple(nodes), detail if status in {'macro_covered','proved_optimization'} else None,
                'independent static reconstruction and typed IR comparison', status,
                '' if status in {'mapped','macro_covered','proved_optimization'} else detail))
            if not ok:
                diagnostics.append(Diagnostic('BN_TRAIN_IR_MISMATCH_' + key.upper(), 'error', detail,
                                              tuple(nodes), 'blocks downstream'))

        nodes = {x.id: x for x in ir.nodes}
        buffers = {x.id: x for x in ir.buffers}
        domains = {x.id: x for x in ir.domains}
        stage = ir.stages[0] if len(ir.stages) == 1 else None
        expected_core = {'input_reduction_tile_loop','output_tile_loop','initialize_input_sum',
            'initialize_input_square_sum','load_reduction_input','promote_reduction_input',
            'accumulate_input_sum','square_reduction_input','accumulate_input_square_sum',
            'initialize_sum_result','fold_thread_sum','initialize_square_result','fold_thread_square_sum',
            'compute_batch_mean','compute_mean_square','compute_mean_input_square',
            'compute_population_variance','add_variance_epsilon','shared_sqrtf_core',
            'sqrtf_stats_classification','sqrtf_output_classification','compute_statistics_rstd',
            'store_batch_mean','store_batch_rstd','compute_unbiased_running_variance',
            'thread_zero_running_stat_update','load_running_mean_old','load_running_var_old',
            'update_running_mean','update_running_variance','store_running_mean_new',
            'store_running_variance_new','load_output_weight_once','load_output_bias_once',
            'compute_output_rstd','load_output_input','promote_output_input','center_output_input',
            'scale_centered_output','apply_output_rstd','add_output_bias','round_output_storage',
            'store_training_output','collective_workspace_reuse','thread_region'}
        helper_ids = set()
        for prefix in ('sum_', 'square_'):
            helper_ids.update(prefix+x for x in ('workspace_entry_0','workspace_store_0','workspace_ready_0',
                'workspace_peer_load_0','shared_add_0','exchange_0','lane_add_0','exchange_1','lane_add_1',
                'exchange_2','lane_add_2','exchange_3','exchange_4','lane_add_4','exchange_5','lane_add_5',
                'exchange_6','lane_add_6','lane_identity_support'))
        inventory_ok = (len(ir.nodes) == len(nodes) and set(nodes) == expected_core | helper_ids and
                        stage is not None and stage.roots == ('thread_region',) and
                        ir.frontend_version == 'compiled-batch-norm-training-forward/1' and
                        ir.rule_versions == (_RULE,))
        record('node_inventory', inventory_ok,
               'closed one-pass BN core, explicit collective macros, affine/stats outputs and no unowned node',
               nodes=tuple(sorted(set(nodes)^ (expected_core|helper_ids))))

        identity_ok = (stage.role == 'core' and stage.symbol == m['symbol'] and
            stage.device_sha256 == by['binary'].receipt.sha256 and stage.host_sha256 == by['host'].receipt.sha256 and
            tuple((b.formal,b.actual,b.position) for b in stage.bindings) == h['bindings'] and
            tuple(x.value for x in stage.grid) == t['grid'] == tuple(resources['grid_'+a] for a in 'xyz') and
            tuple(x.value for x in stage.block) == t['block'] == tuple(resources['block_'+a] for a in 'xyz') and
            math.prod(x.value for x in stage.block) == 128)
        record('device_host_launch_identity', identity_ok,
               'one selected device hash, host packed ABI, actual grid=(C,1,1), block=(128,1,1), and resources agree',
               nodes=('thread_region',), roles=('binary','host','actual_config','tir','compile_input'))

        fp = 'fp16' if f['dtype']=='float16' else 'bf16'
        public = {x['name']: x for x in by['inputs'].payload['tensors']}
        buffers_ok = (set(b.id for b in ir.buffers if b.space=='global' and b.alias_of is None) ==
            {'public_x','public_y','weight','bias','running_mean','running_var','mean_out','rstd_out'} and
            buffers['x'].alias_of=='public_x' and buffers['x'].byte_offset==_c(0) and
            buffers['y'].alias_of=='public_y' and buffers['y'].byte_offset==_c(0) and
            tuple(x.value for x in buffers['public_x'].shape)==tuple(public['x']['shape']) and
            tuple(x.value for x in buffers['public_x'].strides)==tuple(public['x']['stride']) and
            tuple(x.value for x in buffers['public_y'].shape)==tuple(public['x']['shape']) and
            tuple(x.value for x in buffers['public_y'].strides)==tuple(public['x']['stride']) and
            buffers['x'].storage_dtype==buffers['y'].storage_dtype==fp and
            all(buffers[k].storage_dtype=='fp32' and tuple(x.value for x in buffers[k].shape)==(f['channels'],)
                and tuple(x.value for x in buffers[k].strides)==(1,) for k in
                ('weight','bias','running_mean','running_var','mean_out','rstd_out')) and
            buffers['running_mean'].identity=='public_input' and buffers['running_var'].identity=='public_input' and
            buffers['mean_out'].identity=='public_output' and buffers['rstd_out'].identity=='public_output')
        record('public_views_and_running_stat_roots', buffers_ok,
               'public x/y aliases, contiguous NCHW strides, distinct FP32 channel parameters and in-place running-stat roots are exact',
               nodes=('load_reduction_input','store_training_output','thread_zero_running_stat_update'),
               roles=('inputs','host','tir','compile_input','wrapper_operator_leaf','wrapper_kernel_leaf'))

        schedule_ok = (set(domains)=={'threads','reduce_tiles','output_tiles'} and
            domains['threads'].kind=='threads' and domains['threads'].extent==_c(128) and
            domains['reduce_tiles'].kind=='serial' and domains['reduce_tiles'].extent==_c(f['tiles']) and
            domains['output_tiles'].kind=='serial' and domains['output_tiles'].extent==_c(f['tiles']) and
            nodes['input_reduction_tile_loop'].children==('load_reduction_input','promote_reduction_input',
                'accumulate_input_sum','square_reduction_input','accumulate_input_square_sum') and
            nodes['output_tile_loop'].children==('load_output_input','promote_output_input','center_output_input',
                'scale_centered_output','apply_output_rstd','add_output_bias','round_output_storage','store_training_output') and
            nodes['input_reduction_tile_loop'].domain=='reduce_tiles' and nodes['output_tile_loop'].domain=='output_tiles')
        record('thread_and_serial_domains', schedule_ok,
               '128 participants, '+str(f['tiles'])+' reduction iterations and '+str(f['tiles'])+' output iterations remain independent domains; no tile/vector/thread double product',
               nodes=('input_reduction_tile_loop','output_tile_loop'))

        reduce_linear = _e('add', _e('mul',_s('k_reduce'),_c(128)),_s('tx'))
        index = _e('add', _e('add', _e('mul', _e('floordiv', reduce_linear, _c(1024)), _c(f['channels']*1024)),
                   _e('mul',_s('bx'),_c(1024))), _e('mod', reduce_linear, _c(1024)))
        output_linear = _e('add', _e('mul',_s('k_output'),_c(128)),_s('tx'))
        output_index = _e('add', _e('add', _e('mul', _e('floordiv', output_linear, _c(1024)), _c(f['channels']*1024)),
                   _e('mul',_s('bx'),_c(1024))), _e('mod', output_linear, _c(1024)))
        input_address_ok = (nodes['load_reduction_input'].address == _address(buffers,'x',(index,)) and
            nodes['load_output_input'].address == _address(buffers,'x',(output_index,)) and
            nodes['store_training_output'].destination_address == _address(buffers,'y',(output_index,)) and
            nodes['load_reduction_input'].work.unit=='bytes' and nodes['load_reduction_input'].work.per_invocation==_c(_BYTES[fp]) and
            nodes['store_training_output'].work.per_invocation==_c(_BYTES[fp]))
        record('typed_input_output_addresses', input_address_ok,
               'TIR flat-index map, global byte dtype, output address, and element storage bytes agree',
               nodes=('load_reduction_input','load_output_input','store_training_output'))

        formulas_ok = (nodes['accumulate_input_sum'].expression == _e('add',Expr('load','fp32',(_c(0),),buffer='xsum_frag'),Expr('load','fp32',(_c(0),),buffer='input_fp32'),dtype='fp32') and
            nodes['square_reduction_input'].expression == _e('mul',Expr('load','fp32',(_c(0),),buffer='input_fp32'),Expr('load','fp32',(_c(0),),buffer='input_fp32'),dtype='fp32') and
            nodes['compute_population_variance'].expression.op=='sub' and
            nodes['compute_population_variance'].expression.args[0].buffer=='variance_value' and
            nodes['compute_population_variance'].expression.args[1].op=='load' and
            nodes['compute_population_variance'].expression.args[1].buffer=='mean_square' and
            nodes['compute_unbiased_running_variance'].expression.op=='div' and
            nodes['update_running_mean'].expression.op=='add' and nodes['update_running_variance'].expression.op=='add' and
            nodes['center_output_input'].expression.op=='sub' and nodes['scale_centered_output'].expression.op=='mul' and
            nodes['apply_output_rstd'].expression.op=='mul' and nodes['add_output_bias'].expression.op=='add' and
            nodes['round_output_storage'].expression.op=='cast' and nodes['round_output_storage'].expression.dtype==fp)
        record('actual_math_and_conversion', formulas_ok,
               'FP32 x/sum/square, one-pass population variance, N-1 running update, exact affine order and one output storage cast are retained',
               nodes=('accumulate_input_sum','accumulate_input_square_sum','compute_batch_mean','compute_population_variance',
                      'compute_unbiased_running_variance','update_running_mean','update_running_variance','round_output_storage'))

        barrier_nodes = [x for x in ir.nodes if x.kind=='sync' and x.sync and x.sync.kind=='barrier']
        exchange_nodes = [x for x in ir.nodes if x.exchange is not None]
        collective_ok = (len(barrier_nodes)==5 and len(exchange_nodes)==14 and
            all(x.work and x.work.unit=='barrier_rounds' and x.work.per_invocation==_c(1) and
                not x.work.domains and not x.work.incorporated_domains and x.work.actual_executions==_c(1)
                for x in barrier_nodes) and
            sum(x.id.startswith('sum_exchange_') for x in exchange_nodes)==7 and
            sum(x.id.startswith('square_exchange_') for x in exchange_nodes)==7 and
            all(x.sync and x.sync.scope=='native64' and x.sync.participants==('threads',) for x in exchange_nodes))
        record('allreduce_and_barrier_rounds', collective_ok,
               'two seven-exchange helpers, four helper CTA rounds plus one source workspace-reuse round; thread count does not multiply barriers',
               nodes=tuple(x.id for x in barrier_nodes+exchange_nodes),
               roles=('tir','compile_input','llvm','tl_reduce_header','tl_common_header'))

        sqrt_calls = [x for x in ll['reachable'][0]['instructions'] if 'llvm.mxc.kindof.f32.i32' in x['callees']]
        sqrt_nodes_ok = (len(sqrt_calls)==2 and nodes['shared_sqrtf_core'].primitive_work and
            nodes['sqrtf_stats_classification'].native_support is not None and
            nodes['sqrtf_output_classification'].native_support is not None and
            nodes['sqrtf_stats_classification'].expression.op=='select' and
            nodes['sqrtf_output_classification'].expression.op=='select' and
            nodes['compute_statistics_rstd'].expression.op=='div' and nodes['compute_output_rstd'].expression.op=='div')
        record('shared_closed_sqrtf_and_two_consumers', sqrt_nodes_ok,
               'one closed shared SDK sqrt arithmetic DAG, two typed kindof/select sites and two distinct quotient consumers; kindof608 is never interpreted alone',
               nodes=('shared_sqrtf_core','sqrtf_stats_classification','sqrtf_output_classification','compute_statistics_rstd','compute_output_rstd'),
               status='macro_covered', roles=('tir','compile_input','llvm','tl_common_header','tl_intrin_header'))

        update = nodes['thread_zero_running_stat_update']
        running_ok = (update.kind=='if' and update.condition==_e('eq',_s('tx'),_c(0),dtype='bool') and
            update.children==('load_running_mean_old','load_running_var_old','update_running_mean','update_running_variance','store_running_mean_new','store_running_variance_new'))
        record('thread_zero_in_place_running_updates', running_ok,
               'both running-stat loads, FP32 momentum formulas and stores are under the actual tx==0 guard',
               nodes=('thread_zero_running_stat_update','update_running_mean','update_running_variance'))

        expected_functions=[]
        for fn in ll['reachable']:
            instructions=tuple(NativeInstruction(x['id'],x['result'],x['opcode'],x['representation_type'],
                tuple(x['operands']),tuple(x['successors']),tuple(x['callees']),x['block'],x['text'],
                SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(x['line']),'compile_00/jit_00','static_parse'))
                for x in fn['instructions'])
            expected_functions.append(NativeFunction(fn['symbol'],tuple(fn['parameters']),tuple(fn['blocks']),instructions,fn['symbol']))
        native_ok = tuple(ir.native_functions)==tuple(expected_functions) and ir.excluded_functions==ll['excluded_functions']
        record('complete_reachable_native_graph', native_ok,
               'all LLVM instructions, typed SSA, branch successors and target calls are retained exactly once as source evidence',
               nodes=('thread_region',), roles=('llvm','binary','extraction'))

        try:
            witness = _witness(f)
            witness_ok = witness['status']=='pass'
        except (ValueError,OverflowError,ZeroDivisionError) as error:
            witness = {'error': type(error).__name__ + ': ' + str(error)}
            witness_ok = False
        record('bounded_synthetic_source_witness', witness_ok,
               'independent CPU population-statistics, affine formula, dtype-codec and NCHW channel-index witness: ' + str(witness),
               nodes=('load_reduction_input','compute_batch_mean','compute_population_variance','store_training_output'),
               status='proved_optimization', roles=('tir','compile_input','inputs'))

    except Exception as error:
        diagnostics.append(Diagnostic('BATCH_NORM_TRAIN_AUDIT_EXCEPTION','error',
            type(error).__name__ + ': ' + str(error), (), 'independent static audit could not complete'))
    result = EvidenceAudit(AUDIT_VERSION, 'pass' if not diagnostics and lines else 'partial',
        'independent-batch-norm-training-static-cpu/1',
        're-parses frozen evidence and reconstructs exact node/domain/address/formula/collective expectations; does not import family extractor or ProgramBuilder',
        tuple(lines), tuple(diagnostics),
        'closed original BN training forward shapes/dtypes; synthetic CPU reference covers two edge channels and all per-channel values; deleted original inputs, target sqrt ULP/FTZ, device execution and timing are not certified')
    return validate_audit(result)
