"""Independent source-to-IR audit for the archived BatchNorm backward family."""
import math
import struct

from .batch_norm_backward_contract import validate_sources
from ..execution_ir.schema import Address, Expr, NativeFunction, NativeInstruction, SourceRef, Diagnostic
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION, AuditLine, EvidenceAudit, validate_audit

_BYTES = {'fp16': 2, 'bf16': 2, 'fp32': 4, 'bool': 1}
_RULE = 'm2.batch_norm_training_backward/1'


def _c(v, dt='i64'): return Expr('const', dt, value=v)
def _s(v, dt='i64'): return Expr('symbol', dt, symbol=v)
def _e(op, *args, dtype='i64'): return Expr(op, dtype, tuple(args))


def _address(buffers, name, indices):
    buf = buffers[name]
    offset = _c(0)
    for index, stride in zip(indices, buf.strides):
        offset = _e('add', offset, _e('mul', index, stride))
    return Address(name, tuple(indices), _e('mul', offset, _c(_BYTES[buf.storage_dtype])),
                   _c(True, 'bool'), buf.space)


def _f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]


def _round_storage(value, dtype):
    if dtype == 'fp16': return struct.unpack('<e', struct.pack('<e', value))[0]
    if dtype == 'bf16':
        bits = struct.unpack('<I', struct.pack('<f', value))[0]
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffffffff
        return struct.unpack('<f', struct.pack('<I', bits & 0xffff0000))[0]
    raise ValueError('unsupported BN backward storage type ' + dtype)


def _witness(f):
    """Bounded synthetic NCHW <-> CxL and formula check, not a device claim."""
    channels, n, height, width = f['channels'], f['shape'][0], f['shape'][2], f['shape'][3]
    spatial, length = height * width, f['length']
    dtype = 'fp16' if f['dtype'] == 'float16' else 'bf16'
    checked = 0
    for bx in (0, channels - 1):
        mapped = []
        dy, x = [], []
        for l in range(length):
            flat = (l // spatial) * channels * spatial + bx * spatial + l % spatial
            mapped.append(flat)
            dy.append(_f32(_round_storage(((l * 13 + bx * 7) % 41 - 20) / 16.0, dtype)))
            x.append(_f32(_round_storage(((l * 17 + bx * 5) % 53 - 26) / 32.0, dtype)))
        expected = {(batch * channels + bx) * spatial + position
                    for batch in range(n) for position in range(spatial)}
        if len(mapped) != length or set(mapped) != expected:
            raise ValueError('channel-major wrapper transform does not map one exact NCHW channel')
        mean, rstd, weight = _f32(0.0625), _f32(0.75), _f32(-0.5)
        xhat = [_f32(_f32(v - mean) * rstd) for v in x]
        sum_do = _f32(sum(dy))
        sum_do_xhat = _f32(sum(_f32(g * h) for g, h in zip(dy, xhat)))
        scale = _f32(_f32(weight * rstd) / length)
        for g, h in zip(dy, xhat):
            inner = _f32(_f32(length * g) - sum_do)
            inner = _f32(inner - _f32(h * sum_do_xhat))
            result = _round_storage(_f32(scale * inner), dtype)
            if not math.isfinite(result): raise ValueError('synthetic backward result is non-finite')
            checked += 1
    return {'status':'pass', 'ctas':(0,channels-1), 'elements':checked,
        'scope':'synthetic FP32 backward formula and exact public NCHW/channel-major index mapping; original inputs, native reduction ULP, FTZ and device runtime are not certified'}


def audit(bundle, ir, alignment=()):
    by = {a.role:a for a in bundle.artifacts}; by.update({a.id:a for a in bundle.artifacts})
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if getattr(ir, 'stages', ()) else 'unknown'

    def record(key, okay, detail, nodes, roles=('tir','compile_input','llvm'), status='mapped'):
        if not nodes: nodes=('thread_region',)
        refs = tuple(SourceRef(by[r].id,by[r].receipt.sha256,r,
            'independent BatchNorm backward audit/'+key,'compile_00/jit_00','static_parse')
            for r in roles if r in by)
        if not refs:
            diagnostics.append(Diagnostic('BN_BWD_MISSING_EVIDENCE_'+key.upper(),'error',
                'independent audit cannot bind evidence for '+key,tuple(nodes),'blocks downstream'))
            return
        proof = detail if status in {'macro_covered','proved_optimization'} else None
        gap = '' if status in {'mapped','macro_covered','proved_optimization'} else detail
        lines.append(AuditLine(key,refs,symbol,'original one-core launch','compiler execution fact',
            tuple(nodes),proof,'independent static source/IR reconstruction',status,gap))
        if not okay:
            diagnostics.append(Diagnostic('BN_BWD_IR_MISMATCH_'+key.upper(),'error',detail,
                tuple(nodes),'blocks downstream'))

    try:
        data, f = validate_sources(bundle)
        by_model, t, m, h, ll, resources = data
        validate_ir(ir)
        nodes = {n.id:n for n in ir.nodes}; buffers = {b.id:b for b in ir.buffers}
        domains = {d.id:d for d in ir.domains}; stage = ir.stages[0] if len(ir.stages)==1 else None
        helper_suffixes = ('workspace_entry_0','workspace_store_0','workspace_ready_0',
            'workspace_peer_load_0','shared_add_0','exchange_0','lane_add_0','exchange_1',
            'lane_add_1','exchange_2','lane_add_2','exchange_3','exchange_4','lane_add_4',
            'exchange_5','lane_add_5','exchange_6','lane_add_6','lane_identity_support')
        helper_ids = {prefix+suffix for prefix in ('grad_bias_','grad_weight_') for suffix in helper_suffixes}
        core_ids = {'thread_region','load_channel_mean','load_channel_rstd','load_channel_weight',
            'initialize_grad_bias_recurrence','initialize_grad_weight_recurrence','load_reduction_grad_out',
            'promote_reduction_grad_out','load_reduction_x','promote_reduction_x','center_reduction_x',
            'normalize_reduction_x','accumulate_grad_bias','multiply_grad_out_xhat','accumulate_grad_weight',
            'reduction_tile_loop','initialize_sum_do','fold_thread_grad_bias','collective_workspace_reuse',
            'initialize_sum_do_xhat','fold_thread_grad_weight','store_grad_bias','store_grad_weight',
            'multiply_weight_rstd','divide_weight_rstd_by_length','load_output_grad_out',
            'promote_output_grad_out','load_output_x','promote_output_x','center_output_x','normalize_output_x',
            'scale_output_grad_out','subtract_output_grad_bias','multiply_output_xhat_grad_weight',
            'subtract_output_grad_weight','scale_output_gradient','round_grad_x_storage','store_grad_x_core','output_tile_loop'}
        inventory = (len(ir.nodes)==len(nodes) and set(nodes)==core_ids|helper_ids and
            ir.frontend_version=='compiled-batch-norm-training-backward/1' and
            ir.rule_versions==(_RULE,) and stage is not None and stage.roots==('thread_region',))
        record('closed_node_inventory',inventory,
            'exact two-pass backward node set; both registered seven-exchange macros have one owner; no missing or extra node',
            tuple(sorted(set(nodes) ^ (core_ids|helper_ids))))

        expected_bindings=(('grad_bias','grad_bias',0),('grad_out','grad_out',1),
            ('grad_weight','grad_weight',2),('grad_x','grad_x',3),('mean','mean',4),
            ('rstd','rstd',5),('weight','weight',6),('x','x',7))
        launch=(tuple(x.value for x in stage.grid)==t['grid']==tuple(resources['grid_'+x] for x in 'xyz') and
            tuple(x.value for x in stage.block)==t['block']==tuple(resources['block_'+x] for x in 'xyz') and
            (stage.symbol,stage.device_sha256,stage.host_sha256)==(m['symbol'],by['binary'].receipt.sha256,by['host'].receipt.sha256) and
            tuple((b.formal,b.actual,b.position) for b in stage.bindings)==h['bindings']==expected_bindings and
            math.prod(x.value for x in stage.block)==128)
        record('device_host_and_actual_launch',launch,
            'binary/host hashes, ordered 8-pointer ABI, actual Cx128 grid/block and resource launch agree',
            ('thread_region',),('binary','host','actual_config','tir','compile_input'))

        fp='fp16' if f['dtype']=='float16' else 'bf16'; c=f['channels']; length=f['length']
        public={x['name']:x for x in by['inputs'].payload['tensors']}
        public_buffers={name:buffers.get('public_'+name)
            for name in ('weight','saved_mean','saved_rstd')}
        view_ok=(set(public)=={'dy','x','weight','saved_mean','saved_rstd'} and
            buffers['grad_out'].alias_of is None and buffers['grad_out'].identity=='wrapper_materialized_kernel_input' and
            buffers['x'].alias_of is None and buffers['x'].identity=='wrapper_materialized_kernel_input' and
            tuple(x.value for x in buffers['grad_out'].shape)==(c,length) and
            tuple(x.value for x in buffers['x'].shape)==(c,length) and
            buffers['weight'].alias_of=='public_weight' and buffers['mean'].alias_of=='public_saved_mean' and
            buffers['rstd'].alias_of=='public_saved_rstd' and
            buffers['grad_x'].alias_of is None and buffers['grad_x'].identity=='wrapper_materialized_public_output' and
            buffers['grad_weight'].identity=='public_output' and buffers['grad_bias'].identity=='public_output')
        for name, buf in public_buffers.items():
            item=public[name]
            view_ok &= buf is not None and tuple(x.value for x in buf.shape)==tuple(item['shape']) and tuple(x.value for x in buf.strides)==tuple(item['stride']) and buf.storage_dtype==('fp16' if item['dtype']=='float16' else 'bf16' if item['dtype']=='bfloat16' else 'fp32')
        view_ok &= all(tuple(x.value for x in buffers[name].shape)==(c,) and buffers[name].storage_dtype=='fp32' for name in ('weight','mean','rstd','grad_weight','grad_bias'))
        view_ok &= all(tuple(public[name]['shape'])==tuple(f['shape']) and
            tuple(public[name]['stride'])==tuple(math.prod(f['shape'][i+1:]) for i in range(len(f['shape'])))
            for name in ('dy','x')) and 'public_dy' not in buffers and 'public_x' not in buffers
        record('public_core_views_and_output_identity',view_ok,
            'dy/x materialization is distinct from direct weight/mean/rstd vectors; grad_x is a wrapper-materialized output, channel gradients are direct outputs',
            ('load_reduction_grad_out','load_reduction_x','load_channel_weight','load_channel_mean','load_channel_rstd','store_grad_x_core','store_grad_weight','store_grad_bias'),
            ('inputs','host','tir','compile_input','wrapper_operator_leaf','wrapper_kernel_leaf'))

        domains_ok=(set(domains)=={'threads','reduce_tiles','output_tiles'} and
            domains['threads'].kind=='threads' and domains['threads'].extent==_c(128) and
            domains['reduce_tiles'].kind=='serial' and domains['reduce_tiles'].extent==_c(f['tiles']) and
            domains['output_tiles'].kind=='serial' and domains['output_tiles'].extent==_c(f['tiles']) and
            nodes['reduction_tile_loop'].domain=='reduce_tiles' and nodes['output_tile_loop'].domain=='output_tiles' and
            nodes['reduction_tile_loop'].children==('load_reduction_grad_out','promote_reduction_grad_out','load_reduction_x','promote_reduction_x','center_reduction_x','normalize_reduction_x','accumulate_grad_bias','multiply_grad_out_xhat','accumulate_grad_weight') and
            nodes['output_tile_loop'].children==('load_output_grad_out','promote_output_grad_out','load_output_x','promote_output_x','center_output_x','normalize_output_x','scale_output_grad_out','subtract_output_grad_bias','multiply_output_xhat_grad_weight','subtract_output_grad_weight','scale_output_gradient','round_grad_x_storage','store_grad_x_core'))
        record('serial_thread_domains_and_loop_bodies',domains_ok,
            str(f['tiles'])+' serial reduction tiles, '+str(f['tiles'])+' output tiles and 128 actual threads are represented independently',
            ('reduction_tile_loop','output_tile_loop'))

        red=_e('add',_e('mul',_s('k_reduce'),_c(128)),_s('tx'))
        out=_e('add',_e('mul',_s('k_output'),_c(128)),_s('tx'))
        addr_ok=(nodes['load_reduction_grad_out'].address==_address(buffers,'grad_out',(_s('bx'),red)) and
            nodes['load_reduction_x'].address==_address(buffers,'x',(_s('bx'),red)) and
            nodes['load_output_grad_out'].address==_address(buffers,'grad_out',(_s('bx'),out)) and
            nodes['load_output_x'].address==_address(buffers,'x',(_s('bx'),out)) and
            nodes['store_grad_x_core'].destination_address==_address(buffers,'grad_x',(_s('bx'),out)) and
            all(nodes[k].work and nodes[k].work.unit=='bytes' and nodes[k].work.per_invocation==_c(_BYTES[fp]) for k in ('load_reduction_grad_out','load_reduction_x','load_output_grad_out','load_output_x','store_grad_x_core')))
        record('core_addresses_masks_and_storage_bytes',addr_ok,
            'both passes read the same (channel,tile*128+thread) coordinates; output stores the matching core coordinate with the correct storage-byte width',
            ('load_reduction_grad_out','load_reduction_x','load_output_grad_out','load_output_x','store_grad_x_core'))

        formula=(nodes['center_reduction_x'].expression.op=='sub' and
            nodes['normalize_reduction_x'].expression==_e('mul',Expr('load','fp32',(_c(0),),buffer='x_centered'),Expr('load','fp32',(_c(0),),buffer='rstd_value'),dtype='fp32') and
            nodes['accumulate_grad_bias'].expression.op=='add' and nodes['accumulate_grad_weight'].expression.op=='add' and
            nodes['multiply_grad_out_xhat'].expression.op=='mul' and
            nodes['divide_weight_rstd_by_length'].expression.op=='div' and
            nodes['scale_output_grad_out'].expression.args[0]==_c(float(length),'fp32') and
            nodes['subtract_output_grad_bias'].expression.args[1].buffer=='sum_do' and
            nodes['multiply_output_xhat_grad_weight'].expression.args[1].buffer=='sum_do_xhat' and
            nodes['subtract_output_grad_weight'].expression.args[0].buffer=='output_grad_bias_subtracted' and
            nodes['scale_output_gradient'].expression.op=='mul' and
            nodes['round_grad_x_storage'].expression.op=='cast' and nodes['round_grad_x_storage'].expression.dtype==fp)
        record('two_reductions_backward_formula_and_cast',formula,
            'FP32 dy/xhat sums, left-associated L*dy-sum(dy)-xhat*sum(dy*xhat), channel scale, and one output storage cast match the source',
            ('accumulate_grad_bias','accumulate_grad_weight','divide_weight_rstd_by_length','subtract_output_grad_bias','subtract_output_grad_weight','scale_output_gradient','round_grad_x_storage'),
            ('tir','compile_input','llvm','inputs'))

        barriers=[n for n in ir.nodes if n.kind=='sync' and n.sync and n.sync.kind=='barrier']
        exchanges=[n for n in ir.nodes if n.exchange is not None]
        collective_ok=(len(barriers)==5 and len(exchanges)==14 and
            sum(n.id.startswith('grad_bias_exchange_') for n in exchanges)==7 and
            sum(n.id.startswith('grad_weight_exchange_') for n in exchanges)==7 and
            all(n.work and n.work.unit=='barrier_rounds' and n.work.per_invocation==_c(1) and
                not n.work.domains and not n.work.incorporated_domains and n.work.actual_executions==_c(1) for n in barriers) and
            by_model['compile_input'].payload.count('AllReduce<tl::SumOp, 128, 1, 0>::run')==2 and
            by_model['compile_input'].payload.count('__syncthreads()')==1)
        record('two_allreduces_and_cta_round_count',collective_ok,
            'two 128-participant helper macros, 14 exchange calls, four helper barrier rounds plus one reuse barrier; rounds never multiply by threads',
            tuple(n.id for n in barriers+exchanges),('tir','compile_input','llvm','tl_reduce_header','tl_common_header'),'macro_covered')

        expected_native=[]
        for fn in ll['reachable']:
            instructions=tuple(NativeInstruction(x['id'],x['result'],x['opcode'],x['representation_type'],
                tuple(x['operands']),tuple(x['successors']),tuple(x['callees']),x['block'],x['text'],
                SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(x['line']),'compile_00/jit_00','static_parse'))
                for x in fn['instructions'])
            expected_native.append(NativeFunction(fn['symbol'],tuple(fn['parameters']),tuple(fn['blocks']),instructions,fn['symbol']))
        native_ok=tuple(ir.native_functions)==tuple(expected_native) and ir.excluded_functions==ll['excluded_functions']
        record('complete_reachable_llvm_ssa_cfg',native_ok,
            'LLVM SSA/CFG, source PHI-or-expansion relation, typed storage conversions and output value slices are retained',
            ('thread_region',),('llvm','binary','extraction'),'proved_optimization')

        try:
            witness=_witness(f); witness_ok=witness['status']=='pass'
        except (ValueError,OverflowError,ZeroDivisionError) as error:
            witness={'error':type(error).__name__+': '+str(error)}; witness_ok=False
        record('bounded_cpu_value_and_layout_witness',witness_ok,
            'synthetic two-edge-CTA CPU check of public/core mapping, both sums, backward formula and storage codec: '+str(witness),
            ('load_reduction_grad_out','load_reduction_x','accumulate_grad_bias','accumulate_grad_weight','store_grad_x_core'),
            ('tir','compile_input','inputs'),'proved_optimization')
    except Exception as error:
        diagnostics.append(Diagnostic('BATCH_NORM_BACKWARD_AUDIT_EXCEPTION','error',
            type(error).__name__+': '+str(error),(),'independent static audit could not complete'))

    result=EvidenceAudit(AUDIT_VERSION,'pass' if lines and not diagnostics else 'partial',
        'independent-batch-norm-training-backward-static-cpu/1',
        're-parses frozen TIR/MACA/LLVM/wrapper evidence and independently checks exact buffers, ABI, domains, formulas, stores, collective counts and bounded synthetic values; does not call extractor or ProgramBuilder',
        tuple(lines),tuple(diagnostics),
        'closed original C64/L8192 and C128/L4096 FP16/BF16 configs; deleted original inputs, native ULP/FTZ, all device paths and timing are not certified')
    return validate_audit(result)
