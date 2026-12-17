"""Independent evidence-to-IR audit for the closed archived BN inference domain.

This checker derives expected structure from the selected static evidence and
does not import or call the BatchNorm extractor or ProgramBuilder.
"""
import math
import struct

from .batch_norm_infer_contract import validate_sources
from .parsers.value_work import demands
from ..execution_ir.schema import (Address, Expr, NativeFunction, NativeInstruction,
                                  SourceRef, Unknown)
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine, Diagnostic,
                                          EvidenceAudit, validate_audit)

_SIZE = {'fp16': 2, 'bf16': 2, 'fp32': 4, 'bool': 1}


def _c(value, dtype='i64'):
    return Expr('const', dtype, value=value)


def _s(name, dtype='i64'):
    return Expr('symbol', dtype, symbol=name)


def _e(op, *args, dtype='i64'):
    return Expr(op, dtype, tuple(args))


def _addr(buffers, ident, indices):
    b = buffers[ident]
    offset = _c(0)
    for index, stride in zip(indices, b.strides):
        offset = _e('add', offset, _e('mul', index, stride))
    return Address(ident, tuple(indices), _e('mul', offset, _c(_SIZE[b.storage_dtype])),
                   _c(True, 'bool'), b.space)


def _f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def _quantize(value, dtype):
    if dtype == 'fp16':
        return struct.unpack('<e', struct.pack('<e', value))[0]
    if dtype == 'bf16':
        raw = struct.unpack('<I', struct.pack('<f', value))[0]
        raw = (raw + 0x7fff + ((raw >> 16) & 1)) & 0xffffffff
        return struct.unpack('<f', struct.pack('<I', raw & 0xffff0000))[0]
    return value


def _bounded_cpu_witness(ir, channels, dtype):
    from .cpu_memory_audit import Execution

    elements = 524288
    epsilon = 1.0000000000000001e-05
    def x_value(i):
        return ((i * 37 + 19) % 257 - 128) / 32.0
    def weight(i):
        return ((i * 11 + 5) % 31 - 15) / 16.0 + 0.75
    def bias(i):
        return ((i * 7 + 3) % 23 - 11) / 32.0
    def mean(i):
        return ((i * 5 + 1) % 19 - 9) / 16.0
    def variance(i):
        return ((i * 13 + 2) % 29 + 2) / 8.0

    factories = {'public_x': x_value, 'weight': weight, 'bias': bias,
                 'running_mean': mean, 'running_var': variance}
    samples = 0
    barrier_rounds = 0
    for bx in (0, ir.stages[0].grid[0].value - 1):
        execution = Execution(ir, factories).run(bx=bx)
        barrier_rounds += execution.barriers
        if execution.barriers != 1:
            raise ValueError('one CTA barrier must rendezvous exactly once before the tile loop')
        expected_indices = set(range(bx * 2048, (bx + 1) * 2048))
        observed = {key[2] // _SIZE[dtype]: value for key, value in execution.mem.cells.items()
                    if key[0] == 'public_y'}
        if set(observed) != expected_indices:
            raise ValueError('output address set is not the exact 2048 contiguous elements for CTA ' + str(bx))
        for index, actual in observed.items():
            channel = (index // 1024) % channels
            root = _f32(math.sqrt(_f32(variance(channel) + epsilon)))
            scale = _f32(weight(channel) / root)
            shift = _f32(bias(channel) - _f32(mean(channel) * _f32(weight(channel) / root)))
            expected = _quantize(_f32(_f32(x_value(index) * scale) + shift), dtype)
            if actual != expected:
                raise ValueError('bounded affine output mismatch at ' + str(index) +
                                 ': ' + repr((actual, expected)))
            samples += 1
        if any(key[0] in {'public_x', 'weight', 'bias', 'running_mean', 'running_var'}
               for key in execution.mem.cells):
            raise ValueError('input backing was modified by the candidate IR')
    if samples != 4096 or barrier_rounds != 2:
        raise ValueError('bounded CPU witness did not cover both edge CTAs')
    return {'status': 'pass', 'sampled_output_values': samples, 'cta_edge_ids': (0, 255),
            'barrier_rounds': barrier_rounds,
            'scope': 'two original-grid edge CTAs, all 256 threads, both true source tiles, synthetic FP32 parameters and input; not device ISA/FTZ or original deleted-input evidence'}


def audit(bundle, ir, alignment=()):
    artifacts = {a.role: a for a in bundle.artifacts}
    artifacts.update({a.id: a for a in bundle.artifacts})
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else 'unknown'

    def check(key, ok, detail, mapped=(), roles=('tir', 'compile_input', 'llvm')):
        if ok and not mapped:
            mapped = ir.stages[0].roots if ir.stages else ('thread_region',)
        refs = tuple(SourceRef(artifacts[r].id, artifacts[r].receipt.sha256, r,
                               'independent BatchNorm audit/' + key,
                               'compile_00/jit_00', 'static_parse')
                     for r in roles if r in artifacts)
        if not refs:
            diagnostics.append(Diagnostic('BATCH_NORM_MISSING_EVIDENCE_' + key.upper(), 'error',
                                          'no source artifacts for independent check', tuple(mapped),
                                          'blocks build/export/analyze'))
            return
        lines.append(AuditLine(key, refs, symbol, 'one archived BatchNorm inference core',
                               'compiled execution fact', tuple(mapped), None,
                               detail, 'mapped' if ok else 'conflict', '' if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic('BATCH_NORM_' + key.upper(), 'error', detail,
                                          tuple(mapped), 'blocks build/export/analyze'))

    try:
        validate_ir(ir)
        data, f = validate_sources(bundle, reference_required=True)
        by, t, m, h, ll, resources = data
        channels, elements, dtype = f['channels'], f['elements'], f['dtype']
        expected_frontend = 'compiled-batch-norm-inference/1'
        check('closed_source_and_compiler_contract',
              bundle.status == 'ready' and ir.frontend_version == expected_frontend and
              ir.rule_versions == ('m2.batch_norm_inference/1',) and
              ir.schema == 'ts-c500.execution-ir/1.3',
              'pinned original TIR, actual and generated MACA, LLVM graph, wrapper, host/configuration, and source hash contract',
              tuple(n.id for n in ir.nodes),
              ('tir', 'compile_input', 'generated', 'llvm', 'host', 'actual_config', 'inputs',
               'wrapper_operator_leaf', 'wrapper_kernel_leaf', 'binary'))

        nodes = {n.id: n for n in ir.nodes}
        expected_ids = {
            'evaluate_channel_guard', 'channel_init_loop', 'active_channel_setup',
            'load_weight_channel', 'load_running_variance', 'compute_shared_scale',
            'store_shared_scale', 'load_bias_channel', 'load_running_mean',
            'compute_shared_shift', 'store_shared_shift', 'shared_parameters_ready',
            'tile_loop', 'full_tile_guard', 'load_input_vector', 'load_tile_scale',
            'load_tile_shift', 'output_value_loop', 'apply_affine_value',
            'store_output_vector', 'thread_region'}
        inventory_ok = (set(nodes) == expected_ids and len(ir.nodes) == len(expected_ids) and
                        not ir.dependencies and not ir.coverage and len(ir.stages) == 1 and
                        ir.stages[0].roots == ('thread_region',))
        check('node_inventory_and_roots', inventory_ok,
              'closed 21-node source/control/memory/math inventory; no unowned compute, branch, loop, or dependency',
              tuple(sorted(set(nodes) ^ expected_ids)), ('tir', 'compile_input', 'llvm'))

        required_tree = {
            'thread_region': ('evaluate_channel_guard', 'channel_init_loop',
                              'shared_parameters_ready', 'tile_loop'),
            'channel_init_loop': ('active_channel_setup',),
            'active_channel_setup': ('load_weight_channel', 'load_running_variance',
                                     'compute_shared_scale', 'store_shared_scale',
                                     'load_bias_channel', 'load_running_mean',
                                     'compute_shared_shift', 'store_shared_shift'),
            'tile_loop': ('full_tile_guard',),
            'full_tile_guard': ('load_input_vector', 'load_tile_scale', 'load_tile_shift',
                                'output_value_loop', 'store_output_vector'),
            'output_value_loop': ('apply_affine_value',)}
        tree_ok = all(nodes.get(k) is not None and nodes[k].children == v
                      for k, v in required_tree.items())
        tree_ok &= (nodes['thread_region'].kind == 'parallel' and
                    nodes['channel_init_loop'].kind == 'for' and
                    nodes['tile_loop'].kind == 'for' and
                    nodes['full_tile_guard'].kind == 'if' and
                    nodes['active_channel_setup'].kind == 'if' and
                    nodes['output_value_loop'].kind == 'for')
        check('control_order_and_scope', tree_ok,
              'thread predicate, guarded channel setup, one pre-tile barrier, serial k=2, serial i=4 and full-tile guard remain nested in source order',
              tuple(nodes), ('tir', 'compile_input', 'llvm'))

        stage = ir.stages[0]
        expected_bindings = (('bias', 'bias', 0), ('running_mean', 'running_mean', 1),
                             ('running_var', 'running_var', 2), ('weight', 'weight', 3),
                             ('x', 'x', 4), ('y', 'y', 5))
        identity_ok = (stage.role == 'core' and stage.symbol == m['symbol'] and
                       stage.device_sha256 == by['binary'].receipt.sha256 and
                       stage.host_sha256 == by['host'].receipt.sha256 and
                       tuple((b.formal, b.actual, b.position) for b in stage.bindings) == expected_bindings == h['bindings'] and
                       tuple(x.value for x in stage.grid) == tuple(resources['grid_'+a] for a in 'xyz') == t['grid'] and
                       tuple(x.value for x in stage.block) == tuple(resources['block_'+a] for a in 'xyz') == t['block'] and
                       math.prod(x.value for x in stage.block) == m['threads'] == 256)
        check('device_host_launch_identity', identity_ok,
              'separate device binary and host hashes, six packed pointers, and actual grid/block agree with TIR/MACA/resources',
              ('thread_region', 'channel_init_loop', 'tile_loop'),
              ('binary', 'host', 'actual_config', 'tir', 'compile_input'))

        buffers = {b.id: b for b in ir.buffers}
        public = {v['name']: v for v in by['inputs'].payload['tensors']}
        shape = tuple(public['x']['shape']); strides = tuple(public['x']['stride'])
        fp = 'fp16' if dtype == 'float16' else 'bf16'
        global_roots = {b.id for b in ir.buffers if b.space == 'global' and b.alias_of is None}
        views_ok = (global_roots == {'public_x', 'public_y', 'weight', 'bias', 'running_mean', 'running_var'} and
                    set(buffers) == {'x', 'weight', 'bias', 'running_mean', 'running_var', 'y',
                                     'scale', 'shift', 'v', 'o', 'public_x', 'public_y',
                                     'weight_channel', 'variance_channel', 'bias_channel', 'mean_channel',
                                     'scale_register', 'shift_register', 'tile_scale', 'tile_shift',
                                     'channel_guard_value'} and
                    tuple(x.value for x in buffers['public_x'].shape) == shape and
                    tuple(x.value for x in buffers['public_x'].strides) == strides and
                    buffers['public_x'].identity == 'public_input' and
                    buffers['public_y'].identity == 'public_output' and
                    tuple(x.value for x in buffers['public_y'].shape) == shape and
                    tuple(x.value for x in buffers['public_y'].strides) == strides and
                    buffers['x'].alias_of == 'public_x' and buffers['y'].alias_of == 'public_y' and
                    buffers['x'].byte_offset == _c(0) and buffers['y'].byte_offset == _c(0) and
                    buffers['x'].storage_dtype == buffers['y'].storage_dtype == fp and
                    all(buffers[k].space == 'global' and buffers[k].storage_dtype == 'fp32' and
                        tuple(x.value for x in buffers[k].shape) == (channels,) and
                        tuple(x.value for x in buffers[k].strides) == (1,)
                        for k in ('weight', 'bias', 'running_mean', 'running_var')))
        check('public_shape_stride_alias_and_abi', views_ok,
              'public NCHW x/y roots, contiguous strides, flat core aliases at offset zero, and four distinct FP32 parameter roots match frozen metadata/host ABI',
              ('load_input_vector', 'store_output_vector', 'load_weight_channel',
               'load_bias_channel', 'load_running_mean', 'load_running_variance'),
              ('inputs', 'host', 'tir', 'wrapper_operator_leaf', 'wrapper_kernel_leaf'))

        resource_ok = (buffers['scale'].space == buffers['shift'].space == 'shared' and
                       buffers['scale'].storage_dtype == buffers['shift'].storage_dtype == 'fp32' and
                       tuple(x.value for x in buffers['scale'].shape) ==
                       tuple(x.value for x in buffers['shift'].shape) == (channels,) and
                       buffers['scale'].byte_offset == _c(0) and
                       buffers['shift'].byte_offset == _c(channels * 4) and
                       resources['dynamic_shared_memory_bytes'] == channels * 8 and
                       all(buffers[k].space == 'private' and buffers[k].storage_dtype == 'fp32' and
                           tuple(x.value for x in buffers[k].shape) == (1,)
                           for k in ('weight_channel', 'variance_channel', 'bias_channel',
                                     'mean_channel', 'scale_register', 'shift_register',
                                     'tile_scale', 'tile_shift')) and
                       buffers['channel_guard_value'].space == 'private' and
                       buffers['channel_guard_value'].storage_dtype == 'bool' and
                       tuple(x.value for x in buffers['v'].shape) == (4,) and
                       tuple(x.value for x in buffers['o'].shape) == (4,) and
                       buffers['v'].storage_dtype == buffers['o'].storage_dtype == fp)
        check('shared_and_private_resources', resource_ok,
              'scale/shift shared arrays are C FP32 values at disjoint byte offsets 0/C*4 within exact dynamic-shared extent; vector and scalar temporaries retain actual dtype/space',
              ('store_shared_scale', 'store_shared_shift', 'load_tile_scale', 'load_tile_shift'),
              ('tir', 'compile_input', 'actual_config'))

        domains = {d.id: d for d in ir.domains}
        domains_ok = (set(domains) == {'threads', 'channel_lanes', 'channel_init', 'tile_k', 'output_values'} and
                      domains['threads'].kind == 'threads' and domains['threads'].extent == _c(256) and
                      domains['threads'].iterator == 'tx' and
                      domains['channel_lanes'].kind == 'vector' and domains['channel_lanes'].extent == _c(channels) and
                      domains['channel_init'].kind == 'serial' and domains['channel_init'].extent == _c(1) and
                      domains['channel_init'].iterator == 'c' and
                      domains['tile_k'].kind == 'serial' and domains['tile_k'].extent == _c(2) and
                      domains['tile_k'].iterator == 'k' and
                      domains['output_values'].kind == 'serial' and domains['output_values'].extent == _c(4) and
                      domains['output_values'].iterator == 'i' and
                      nodes['thread_region'].domain == 'threads' and
                      nodes['channel_init_loop'].domain == 'channel_init' and
                      nodes['tile_loop'].domain == 'tile_k' and
                      nodes['output_value_loop'].domain == 'output_values')
        check('thread_active_serial_domains', domains_ok,
              '256 participants, C active channel lanes, serial channel-loop extent 1, two serial tiles and four scalar outputs per tile are separate domains',
              ('evaluate_channel_guard', 'active_channel_setup', 'tile_loop', 'output_value_loop'),
              ('tir', 'compile_input', 'actual_config'))

        ch = _e('add', _e('mul', _s('c'), _c(256)), _s('tx'))
        base = _e('add', _e('mul', _s('bx'), _c(2048)),
                  _e('mul', _e('add', _e('mul', _s('k'), _c(256)), _s('tx')),
                     _c(4)))
        channel = _e('mod', _e('floordiv', base, _c(1024)), _c(channels))
        guard_math = nodes['evaluate_channel_guard']
        active = nodes['active_channel_setup']
        affine = nodes['apply_affine_value']
        expr_ok = (guard_math.expression == _e('lt', _s('tx'), _c(channels), dtype='bool') and
                   active.condition == Expr('load', 'bool', (_c(0),), buffer='channel_guard_value') and
                   active.buffer_reads == ('channel_guard_value',) and
                   nodes['full_tile_guard'].condition == _e('le', _e('add', base, _c(4)), _c(elements), dtype='bool') and
                   affine.buffer_reads == ('v', 'tile_scale', 'tile_shift') and
                   affine.buffer_writes == ('o',) and affine.expression ==
                   _e('cast', _e('add',
                       _e('mul', _e('cast', Expr('load', fp, (_s('i'),), buffer='v'), dtype='fp32'),
                          Expr('load', 'fp32', (_c(0),), buffer='tile_scale'), dtype='fp32'),
                       Expr('load', 'fp32', (_c(0),), buffer='tile_shift'), dtype='fp32'), dtype=fp) and
                   affine.types is not None and affine.types.mathematical == 'fp32' and affine.types.storage == fp)
        check('predicate_math_and_storage_conversion', expr_ok,
              'channel predicate is a retained value dependency; FP32 affine formula and one explicit output storage conversion are typed independently',
              ('evaluate_channel_guard', 'active_channel_setup', 'compute_shared_scale',
               'compute_shared_shift', 'apply_affine_value'),
              ('tir', 'compile_input', 'llvm'))

        moves = {
            'load_weight_channel': ('weight', 'weight_channel', (ch,), (_c(0),), 4, ('channel_lanes',)),
            'load_running_variance': ('running_var', 'variance_channel', (ch,), (_c(0),), 4, ('channel_lanes',)),
            'store_shared_scale': ('scale_register', 'scale', (_c(0),), (ch,), 4, ('channel_lanes',)),
            'load_bias_channel': ('bias', 'bias_channel', (ch,), (_c(0),), 4, ('channel_lanes',)),
            'load_running_mean': ('running_mean', 'mean_channel', (ch,), (_c(0),), 4, ('channel_lanes',)),
            'store_shared_shift': ('shift_register', 'shift', (_c(0),), (ch,), 4, ('channel_lanes',)),
            'load_input_vector': ('x', 'v', (base,), (_c(0),), 8, ('threads', 'tile_k')),
            'load_tile_scale': ('scale', 'tile_scale', (channel,), (_c(0),), 4, ('threads', 'tile_k')),
            'load_tile_shift': ('shift', 'tile_shift', (channel,), (_c(0),), 4, ('threads', 'tile_k')),
            'store_output_vector': ('o', 'y', (_c(0),), (base,), 8, ('threads', 'tile_k'))}
        address_ok = True
        for ident, (source, dest, source_idx, dest_idx, byte_count, count_domains) in moves.items():
            node = nodes[ident]
            address_ok &= (node.kind in {'read', 'write'} and node.buffer_reads == (source,) and
                           node.buffer_writes == (dest,) and node.address == _addr(buffers, source, source_idx) and
                           node.destination_address == _addr(buffers, dest, dest_idx) and
                           node.work is not None and node.work.unit == 'bytes' and
                           node.work.per_invocation == _c(byte_count) and node.work.domains == count_domains and
                           not node.work.incorporated_domains and isinstance(node.work.billed_amount, Unknown))
        address_ok &= nodes['apply_affine_value'].destination_address == _addr(buffers, 'o', (_s('i'),))
        check('typed_addresses_masks_and_issued_bytes', address_ok,
              'independently reconstructed typed source/destination indices, address spaces, masks, and per-thread vector/shared scalar byte work',
              tuple(moves) + ('apply_affine_value',), ('tir', 'compile_input', 'llvm'))

        barrier_sites = [i for fn in ll['reachable'] for i in fn['instructions']
                         if 'llvm.mxc.barrier' in i['callees']]
        sync = nodes['shared_parameters_ready']
        sync_ok = (len(barrier_sites) == 1 and sync.kind == 'sync' and sync.sync is not None and
                   sync.sync.kind == 'barrier' and sync.sync.scope == 'cta' and
                   sync.sync.participants == ('threads',) and sync.work is not None and
                   sync.work.unit == 'barrier_rounds' and sync.work.per_invocation == _c(1) and
                   not sync.work.domains and not sync.work.incorporated_domains and
                   sync.work.actual_executions == _c(1) and
                   not any(n.kind == 'sync' and n.id != sync.id for n in ir.nodes))
        check('collective_barrier_rounds', sync_ok,
              'one LLVM CTA barrier maps to one IR CTA round before k=2; participation is not multiplied into rounds',
              ('shared_parameters_ready', 'channel_init_loop', 'tile_loop'), ('compile_input', 'llvm'))

        expected_functions = []
        for fn in ll['reachable']:
            instructions = tuple(NativeInstruction(i['id'], i['result'], i['opcode'],
                i['representation_type'], tuple(i['operands']), tuple(i['successors']),
                tuple(i['callees']), i['block'], i['text'],
                SourceRef(by['llvm'].id, by['llvm'].receipt.sha256, 'llvm', str(i['line']),
                          'compile_00/jit_00', 'static_parse')) for i in fn['instructions'])
            expected_functions.append(NativeFunction(fn['symbol'], tuple(fn['parameters']),
                tuple(fn['blocks']), instructions, fn['symbol']))
        native_ok = tuple(ir.native_functions) == tuple(expected_functions) and \
                    ir.excluded_functions == ll['excluded_functions']
        owners = []
        denom_ok = True
        for node_id, denominator in (('evaluate_channel_guard', 1), ('compute_shared_scale', 1),
                                     ('compute_shared_shift', 1), ('apply_affine_value', 8)):
            for work in nodes[node_id].primitive_work:
                denom_ok &= work.denominator == denominator and work.numerator > 0 and \
                            work.source_instructions and work.engine in {'cuda', 'sfu'} and \
                            work.unit in {'scalar_instruction_equivalent', 'sfu_instruction_equivalent'}
                owners.extend((ref.layer, ref.locator, work.id) for ref in work.source_instructions)
        expected_demands, _ = demands(by, ll, lanes=1)
        expected_lines = sorted(ref.locator for work in expected_demands for ref in work.source_instructions)
        owned_lines = sorted(locator for layer, locator, _owner in owners if layer == 'llvm')
        native_ok &= len(owned_lines) == len(set(owned_lines)) and owned_lines == expected_lines
        check('complete_native_value_ownership', native_ok and denom_ok,
              'complete reachable LLVM SSA/CFG is retained once; each value instruction has one phase owner and output native sites normalize by exactly two tiles times four scalar outputs',
              ('evaluate_channel_guard', 'compute_shared_scale', 'compute_shared_shift', 'apply_affine_value'),
              ('compile_input', 'llvm'))

        # The full launch arithmetic is checked symbolically from archived grid,
        # block and serial extents. The bounded interpreter then exercises both
        # ends of that true grid with every participant and the barrier.
        layout_ok = (math.prod(t['grid']) * math.prod(t['block']) > 0 and
                     t['grid'] == (256, 1, 1) and t['block'] == (256, 1, 1) and
                     2048 * (t['grid'][0] - 1) + 2 * 1024 == elements and
                     all((bx * 2048 + (k * 256 + tx) * 4) % 4 == 0 and
                         bx * 2048 + (k * 256 + tx) * 4 + 4 <= elements
                         for bx in (0, t['grid'][0] - 1) for k in (0, 1)
                         for tx in (0, 1, 127, 255)))
        check('full_tile_address_coverage', layout_ok,
              'source tile address formula and recorded launch cover exactly 256 contiguous 2048-value CTA intervals; TIR tail branch is unreachable for all original participants',
              ('full_tile_guard', 'load_input_vector', 'store_output_vector'),
              ('tir', 'compile_input', 'actual_config'))

        try:
            witness = _bounded_cpu_witness(ir, channels, fp)
            witness_ok = witness['status'] == 'pass'
        except (ValueError, KeyError, IndexError, OverflowError, ZeroDivisionError) as error:
            witness = {'error': type(error).__name__ + ': ' + str(error)}
            witness_ok = False
        check('bounded_cpu_memory_and_value_witness', witness_ok,
              'independent synthetic FP32-parameter affine reference, full per-CTA memory paths, both edge CTAs and collective schedule: ' + str(witness),
              ('load_input_vector', 'load_tile_scale', 'load_tile_shift', 'apply_affine_value',
               'store_output_vector', 'shared_parameters_ready'),
              ('tir', 'compile_input', 'llvm', 'inputs'))

    except Exception as error:
        diagnostics.append(Diagnostic('BATCH_NORM_AUDIT_EXCEPTION', 'error',
                                      type(error).__name__ + ': ' + str(error), (),
                                      'independent evidence audit could not complete; blocks downstream stages'))

    result = EvidenceAudit(AUDIT_VERSION, 'pass' if not diagnostics else 'partial',
        'independent-batch-norm-static-cpu/1',
        'does not import/call family extractor or ProgramBuilder; frozen source templates plus independent IR structure/value/memory checks',
        tuple(lines), tuple(diagnostics),
        'original four shapes/dtypes only; full source/native graph and execution domains statically checked; two edge CTAs bounded CPU witness; deleted original input path and device final-ISA/FTZ/timing are not certified')
    return validate_audit(result)
