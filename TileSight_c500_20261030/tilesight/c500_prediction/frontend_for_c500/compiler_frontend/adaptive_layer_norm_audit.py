"""Independent source -> ExecutionIR audit for the registered AdaLN rows."""
from dataclasses import fields, is_dataclass
import math

from .adaptive_layer_norm_contract import validate_sources
from .two_pass_native_facts import describe
from .native_partition_audit import check_partitions
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit, AuditLine, validate_audit

AUDITOR = 'independent-adaptive-layer-norm/1'


def C(value, dtype='i64'):
    return Expr('const', dtype, value=value)


def S(name, dtype='i64'):
    return Expr('symbol', dtype, symbol=name)


def E(op, *args, dtype='i64'):
    return Expr(op, dtype, tuple(args))


def L(name, indices=(), dtype='fp32'):
    return Expr('load', dtype, tuple(indices) if indices else (C(0),), buffer=name)


def refs_in(value):
    if isinstance(value, SourceRef):
        yield value
    elif is_dataclass(value):
        for field in fields(value):
            yield from refs_in(getattr(value, field.name))
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from refs_in(child)


def _cpu_witness(ir, facts):
    rows, columns, tile, pad = facts['rows'], facts['columns'], facts['tile'], facts['padding']
    dtype = 'fp16' if facts['dtype'] == 'float16' else 'bf16'
    tolerance = 0.0015 if dtype == 'fp16' else 0.025
    results = []
    for row in (0, rows - 1):
        def xf(index):
            r, col = divmod(index, columns)
            return (((col * 3 + r * 7) % 29) - 14) / 8.0
        def sf(index):
            return (((index * 5) % 17) - 8) / 16.0
        def shf(index):
            return (((index * 7) % 13) - 6) / 32.0

        execution = Execution(ir, {'x': xf, 'scale': sf, 'shift': shf}).run(bx=row)
        xs = [quantize(xf(row * columns + col), dtype) for col in range(columns)]
        mean = quantize(math.fsum(float(v) for v in xs) / columns, 'fp32')
        square_sum = math.fsum((float(v) - mean) ** 2 for v in xs) + pad * mean * mean
        variance = quantize((square_sum - pad * mean * mean) / columns, 'fp32')
        rstd = quantize(1.0 / math.sqrt(quantize(variance + 1.0e-5, 'fp32')), 'fp32')
        max_abs = 0.0
        for col, value in enumerate(xs):
            index = row * columns + col
            scale = quantize(sf(index), dtype)
            shift = quantize(shf(index), dtype)
            centered = quantize(float(value) - mean, 'fp32')
            scaled = quantize(float(scale) * centered, 'fp32')
            normalized = quantize(scaled * rstd, 'fp32')
            expected = quantize(normalized + float(shift), dtype)
            observed = execution.mem.read('y', (row, col), {'tx': 0, 'bx': row})
            delta = abs(float(observed) - float(expected))
            max_abs = max(max_abs, delta)
            if delta > tolerance:
                raise ValueError(f'candidate affine output differs from dense CPU reference at {(row, col)}: {observed} vs {expected}')
        barriers = facts['expected_barriers']
        if execution.barriers != barriers or execution.exchanges != 14:
            raise ValueError(f'candidate lost collective rounds: barriers={execution.barriers}, exchanges={execution.exchanges}')
        outputs = sum(key[0] == 'y' for key in execution.mem.cells)
        if outputs != columns:
            raise ValueError(f'candidate output coverage {outputs}, expected {columns}')
        if any(key[0] in {'x', 'scale', 'shift'} for key in execution.mem.cells):
            raise ValueError('candidate writes through a public input')
        results.append({'cta': row, 'outputs': outputs, 'barriers': barriers,
                        'exchange_calls': 14, 'max_abs_vs_dense': max_abs})
    return results


def audit(bundle, ir, alignment=()):
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    nodes = {node.id: node for node in ir.nodes}
    lines, diagnostics = [], []

    def check(name, ok, detail, roles=('tir', 'compile_input', 'llvm'), ids=None,
              status=None, relation=None):
        ok = bool(ok)
        selected = tuple(ids) if ids is not None else tuple(nodes)
        source_refs = tuple(SourceRef(by[role].id, by[role].receipt.sha256, role,
                                      'raw admitted artifact', 'selected core', 'independent audit')
                            for role in roles if role in by)
        if not source_refs and bundle.artifacts:
            artifact = bundle.artifacts[0]
            source_refs = (SourceRef(artifact.id, artifact.receipt.sha256, artifact.role,
                                     'audit failure context', 'selected core', 'independent audit'),)
        lines.append(AuditLine(name, source_refs, ir.stages[0].symbol if ir.stages else '?',
                               detail, 'compiled execution fact', selected, relation,
                               'independent raw evidence and typed-IR semantic specification',
                               'mapped' if ok else 'conflict', '' if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic('ADAPTIVE_LAYER_NORM_' + name.upper(), 'error', detail,
                                          selected, 'blocks build/freeze/analyze'))
        return ok

    try:
        validate_ir(ir)
        raw, facts = validate_sources(bundle, reference_required=True)
        artifact, tir, maca, host, llvm, resources = raw
        tile, columns, rows, pad = facts['tile'], facts['columns'], facts['rows'], facts['padding']
        dtype = 'fp16' if facts['dtype'] == 'float16' else 'bf16'
        native = describe(llvm, maca['parameters'], tile,
                          expected_barriers=facts['expected_barriers'], mean_denominator=columns,
                          output_window_barriers=(7, 8) if tile == 4096 else None)
        stage = ir.stages[0] if len(ir.stages) == 1 else None

        check('family_identity', ir.schema == 'ts-c500.execution-ir/1.3' and
              ir.frontend_version == 'compiled-adaptive-layer-norm/1' and
              ir.rule_versions == ('m2.adaptive_layer_norm/1',) and
              ir.fixture_kind == 'compiler_extraction' and ir.case_id == bundle.identity.case_id,
              'versioned real compiler-extraction route and selected case provenance',
              roles=('tir', 'compile_input', 'llvm', 'manifest'))

        expected_bindings = (('scale', 'scale', 'public_input'), ('shift', 'shift', 'public_input'),
                             ('x', 'x', 'public_input'), ('y', 'y', 'public_output'))
        check('launch_and_device_abi', stage is not None and stage.role == 'core' and
              stage.symbol == maca['symbol'] and stage.device_sha256 == artifact['binary'].receipt.sha256 and
              stage.host_sha256 == artifact['host'].receipt.sha256 and
              tuple(v.value for v in stage.grid) == tir['grid'] == (rows, 1, 1) and
              tuple(v.value for v in stage.block) == tir['block'] == (128, 1, 1) and
              tuple((v.formal, v.actual, v.identity) for v in stage.bindings) == expected_bindings and
              tuple((v.formal, v.actual, v.position) for v in stage.bindings) == host['bindings'],
              'actual compile symbol, binary/host identity, launch and public/core argument order',
              roles=('actual_config', 'host', 'binary', 'inputs', 'tir'))

        actual_native = [(fn.symbol, fn.parameters, fn.blocks,
                          [(ins.id, ins.result, ins.opcode, ins.representation_type, ins.operands,
                            ins.successors, ins.callees, ins.block, ins.expression_syntax,
                            ins.source.locator) for ins in fn.instructions])
                         for fn in ir.native_functions]
        expected_native = [(fn['symbol'], fn['parameters'], tuple(fn['blocks']),
                            [(ins['id'], ins['result'], ins['opcode'], ins['representation_type'],
                              ins['operands'], ins['successors'], ins['callees'], ins['block'],
                              ins['text'], str(ins['line'])) for ins in fn['instructions']])
                           for fn in llvm['reachable']]
        check('complete_native_graph', actual_native == expected_native and
              ir.excluded_functions == llvm['excluded_functions'],
              'all selected LLVM SSA, CFG, memory, synchronization, helper calls and exclusions retained',
              roles=('llvm', 'binary', 'compile_input'))

        hashes = {item.id: item.receipt.sha256 for item in bundle.artifacts}
        all_source_refs = tuple(refs_in(ir))
        check('source_hashes', bool(all_source_refs) and
              all(hashes.get(ref.artifact_id) == ref.sha256 for ref in all_source_refs),
              'each IR source field resolves to the actual selected artifact hash', roles=tuple(by))

        buffers = {buf.id: buf for buf in ir.buffers}
        public_ok = set(buffers) >= {'x', 'scale', 'shift', 'y', 'shared_buf', 'x_f32', 'acc', 'mean_val', 'rstd', 'workspace_1', 'workspace'} and '_dummy' not in buffers
        if public_ok:
            public_ok = all(tuple(v.value for v in buffers[name].shape) == (rows, columns) and
                            tuple(v.value for v in buffers[name].strides) == (columns, 1) and
                            buffers[name].storage_dtype == dtype and buffers[name].space == 'global' and
                            buffers[name].identity == 'public_input' and buffers[name].alias_of is None
                            for name in ('x', 'scale', 'shift'))
            public_ok = public_ok and tuple(v.value for v in buffers['y'].shape) == (rows, columns) and \
                tuple(v.value for v in buffers['y'].strides) == (columns, 1) and \
                buffers['y'].storage_dtype == dtype and buffers['y'].space == 'global' and \
                buffers['y'].identity == 'public_output' and buffers['y'].alias_of is None
            public_ok = public_ok and tuple(v.value for v in buffers['shared_buf'].shape) == (1, tile) and \
                buffers['shared_buf'].space == 'shared' and buffers['shared_buf'].byte_offset.value == 0
            public_ok = public_ok and buffers['workspace'].space == buffers['workspace_1'].space == 'shared' and \
                buffers['workspace_1'].byte_offset.value == tile * 2 and \
                buffers['workspace'].alias_of == 'workspace_1' and buffers['workspace'].byte_offset.value == 0
            public_ok = public_ok and tuple(v.value for v in buffers['x_f32'].shape) == (tile // 128,) and \
                buffers['x_f32'].storage_dtype == 'fp32' and buffers['x_f32'].space == 'private'
            if tile == 4096:
                public_ok = public_ok and all(name in buffers and buffers[name].space == 'private' and
                    tuple(v.value for v in buffers[name].shape) == (32,) for name in ('x_local', 'scale_local', 'shift_local'))
        check('buffer_identity_geometry_alias', public_ok,
              'public input/output identities, no output-input alias, exact row views, source tile and workspace offsets',
              roles=('tir', 'inputs', 'actual_config', 'compile_input'))

        def address_is(node_id, which, buffer, space, indices, mask=C(True, 'bool')):
            node = nodes.get(node_id)
            address = getattr(node, which, None) if node is not None else None
            return address is not None and address.buffer == buffer and address.space == space and \
                address.indices == tuple(indices) and address.mask == mask

        address_space_ok = all(
            getattr(node, which) is None or
            (getattr(node, which).buffer in buffers and
             getattr(node, which).space == buffers[getattr(node, which).buffer].space)
            for node in ir.nodes for which in ('address', 'destination_address'))
        col = E('add', E('mul', S('input_i'), C(256)), E('mul', S('tx'), C(2)))
        input_group = E('add', E('mul', S('input_i'), C(2)), E('shift_right', S('tx'), C(6)))
        active_input = E('lt', input_group, C(9), dtype='bool')
        if tile == 1280:
            address_ok = address_space_ok and \
                address_is('load_active_x_half2', 'address', 'x', 'global', (S('bx'), col), active_input) and \
                address_is('load_active_x_half2', 'destination_address', 'shared_buf', 'shared', (C(0), col)) and \
                address_is('write_padded_zero_half2', 'address', 'padding_zero', 'private', (C(0),)) and \
                address_is('write_padded_zero_half2', 'destination_address', 'shared_buf', 'shared',
                           (C(0), col), E('not', active_input, dtype='bool'))
            output_col = E('add', E('mul', S('output_i'), C(256)), E('mul', S('tx'), C(2)))
            output_group = E('add', E('mul', S('output_i'), C(2)), E('shift_right', S('tx'), C(6)))
            active_output = E('lt', output_group, C(9), dtype='bool')
            for node_id, source in (('load_scale', 'scale'), ('load_shift', 'shift')):
                address_ok = address_ok and address_is(node_id, 'address', source, 'global',
                    (S('bx'), output_col), active_output)
            address_ok = address_ok and address_is('read_shared_output', 'address', 'shared_buf', 'shared',
                (C(0), output_col), active_output) and \
                address_is('store_output', 'destination_address', 'y', 'global', (S('bx'), output_col), active_output)
            packed_domain = next((d for d in ir.domains if d.id == 'padding_lanes'), None)
            packed_buffer = buffers.get('padding_zero')
            packed_nodes = {'initialize_padding_zero', 'padding_zero_half2_pack', 'write_padded_zero_half2'}
            packed_alignment = next((a for a in ir.alignments if a.id == 'adaptive_layer_norm_packed_zero'), None)
            address_ok = address_ok and packed_domain is not None and packed_domain.extent.value == 2 and \
                packed_buffer is not None and tuple(v.value for v in packed_buffer.shape) == (2,) and \
                packed_alignment is not None and set(packed_alignment.nodes) == packed_nodes
        else:
            input_col = E('add', E('mul', S('input_i'), C(1024)), E('mul', S('tx'), C(8)))
            address_ok = address_space_ok and \
                address_is('copy_x_to_shared', 'address', 'x', 'global', (S('bx'), input_col)) and \
                address_is('copy_x_to_shared', 'destination_address', 'shared_buf', 'shared', (C(0), input_col)) and \
                address_is('copy_shared_to_x_local', 'address', 'shared_buf', 'shared', (C(0), input_col)) and \
                address_is('copy_shared_to_x_local', 'destination_address', 'x_local',
                           'private', (E('mul', S('input_i'), C(8)),))
            affine_col = E('add', E('mul', S('output_tile'), C(1024)), E('mul', S('tx'), C(8)))
            for public, local in (('scale', 'scale_local'), ('shift', 'shift_local')):
                address_ok = address_ok and address_is('copy_' + public + '_to_shared', 'address',
                    public, 'global', (S('bx'), affine_col)) and \
                    address_is('copy_' + public + '_to_shared', 'destination_address',
                    'shared_buf', 'shared', (C(0), affine_col)) and \
                    address_is('copy_shared_to_' + local, 'address', 'shared_buf', 'shared',
                    (C(0), affine_col)) and \
                    address_is('copy_shared_to_' + local, 'destination_address', local, 'private',
                    (E('mul', S('output_tile'), C(8)),))
            affine_index = E('add', E('mul', S('affine_i'), C(4)), S('affine_lane'))
            output_col = E('add', E('mul', S('output_tile'), C(1024)), E('mul', S('tx'), C(8)))
            address_ok = address_ok and address_is('output_affine_value', 'destination_address',
                'x_local', 'private', (affine_index,)) and \
                address_is('copy_output_to_shared', 'address', 'x_local', 'private',
                    (E('mul', S('output_tile'), C(8)),)) and \
                address_is('copy_output_to_shared', 'destination_address', 'shared_buf', 'shared',
                    (C(0), output_col)) and \
                address_is('store_output', 'address', 'shared_buf', 'shared', (C(0), output_col)) and \
                address_is('store_output', 'destination_address', 'y', 'global', (S('bx'), output_col))
        check('addresses_masks_and_public_ownership', address_ok,
              'every source/destination address uses its declared memory space; exact row, tile, private staging, output coordinates and complementary padded/active masks are preserved',
              roles=('tir', 'compile_input', 'generated', 'llvm', 'host', 'actual_config'),
              ids=tuple(n.id for n in ir.nodes if n.address or n.destination_address))

        prior_owned = native.get('output_prior_owned', {})
        prior_owned_ok = (tile == 1280 and not prior_owned) or (
            tile == 4096 and set(prior_owned) == {'rstd'} and
            set(prior_owned['rstd']) <= {ins['id'] for ins in native['parts']['rstd']} and
            not (set(prior_owned['rstd']) & {ins['id'] for ins in native['parts']['output']}))
        check('native_output_unique_ownership', prior_owned_ok,
              'compiler-inlined common rsqrt work remains in its first owner and is excluded from output work billing',
              roles=('compile_input', 'llvm'), ids=('compute_rstd', 'output_affine_value'))

        expected_names = {'compute_mean', 'centered_square', 'compute_rstd',
                          'p1_private_add', 'p1_private_loop', 'p1_native_fold',
                          'p2_private_add', 'p2_private_loop', 'p2_native_fold', 'output_affine_value'}
        if tile == 1280:
            expected_names |= {'load_active_x_half2', 'write_padded_zero_half2',
                               'first_reduction_ready', 'output_ready', 'load_scale', 'load_shift', 'store_output'}
        else:
            expected_names |= {'copy_x_to_shared', 'copy_shared_to_x_local', 'scale_copy_ready',
                               'shift_copy_ready', 'output_affine_ready', 'copy_output_to_shared', 'store_output'}
        check('required_execution_nodes', expected_names <= set(nodes),
              'IR contains both true serial recurrences, numeric moments, active memory paths and output codec',
              ids=tuple(sorted(expected_names)))

        # Independently specified numeric formula: population variance over
        # valid values, with explicit correction for the S1 zero padded tail.
        mean = nodes.get('compute_mean')
        expected_mean = E('div', L('acc'), C(float(columns), 'fp32'), dtype='fp32')
        check('mean_denominator', mean is not None and mean.expression == expected_mean and
              mean.buffer_reads == ('acc',) and mean.buffer_writes == ('mean_val',),
              f'mean uses exactly the {columns} valid values, excluding padded tile elements', ids=('compute_mean',))
        rstd = nodes.get('compute_rstd')
        if pad:
            correction = E('mul', E('mul', C(float(pad), 'fp32'), L('mean_val'), dtype='fp32'),
                            L('mean_val'), dtype='fp32')
            variance = E('div', E('sub', L('acc'), correction, dtype='fp32'),
                         C(float(columns), 'fp32'), dtype='fp32')
            expected_rstd = E('rsqrt', E('add', variance, C(1.e-5, 'fp32'), dtype='fp32'), dtype='fp32')
        else:
            variance = E('div', L('acc'), C(float(columns), 'fp32'), dtype='fp32')
            expected_rstd = E('rsqrt', E('add', variance, C(1.e-5, 'fp32'), dtype='fp32'), dtype='fp32')
        check('variance_correction_and_epsilon', rstd is not None and rstd.expression == expected_rstd and
              rstd.buffer_writes == ('rstd',),
              f'variance follows the actual {pad}-zero correction, denominator, epsilon and rsqrt',
              ids=('centered_square', 'compute_rstd'))

        carry_ok = True
        dependencies = {(d.id, d.kind, d.source, d.target, d.loop, d.distance) for d in ir.dependencies}
        for number in (1, 2):
            domain = next((d for d in ir.domains if d.id == f'p{number}_private_fold'), None)
            node = nodes.get(f'p{number}_private_add')
            expected_index = (E('add', E('mul', E('mod', S(f'p{number}_rv'), C(5)), C(2)),
                                E('floordiv', S(f'p{number}_rv'), C(5))) if tile == 1280 else
                             E('add', E('mul', E('bit_and', S(f'p{number}_rv'), C(3)), C(8)),
                                E('shift_right', S(f'p{number}_rv'), C(2))))
            expected_add = E('add', L('acc'), L('x_f32', (expected_index,)), dtype='fp32')
            carry_ok = carry_ok and domain is not None and domain.kind == 'serial' and \
                domain.extent.value == tile // 128 and node is not None and node.scope == f'p{number}_fold_scope' and \
                node.expression == expected_add and node.buffer_writes == ('acc',) and \
                  (f'p{number}_accumulator_carry', 'carry', node.id, node.id,
                 f'p{number}_private_loop', 1) in dependencies
        check('serial_carries', carry_ok,
              f'both {tile // 128}-step/thread FP32 recurrences, private index maps and loop-carried dependencies are explicit',
              ids=('p1_private_add', 'p1_private_loop', 'p2_private_add', 'p2_private_loop'))

        # Exact selected launch/resource scope, barrier count and helper call
        # coverage. Threads affect exchange participants, never barrier rounds.
        actual_barriers = [n for n in ir.nodes if n.kind == 'sync' and n.sync and n.sync.kind == 'barrier']
        expected_barrier_lines = {str(v['line']) for v in native['barriers']}
        observed_barrier_lines = {ref.locator for node in actual_barriers for ref in node.sources if ref.layer == 'llvm'}
        exchanges = [n for n in ir.nodes if n.kind == 'sync' and n.exchange is not None]
        check('synchronization_rounds', len(actual_barriers) == facts['expected_barriers'] and
              observed_barrier_lines == expected_barrier_lines and len(exchanges) == 14,
              f'{facts["expected_barriers"]} CTA rounds and exactly 14 native exchange calls; no participants multiplier',
              ids=tuple(n.id for n in actual_barriers + exchanges))

        # Exact cost partition is independently re-derived from the raw LLVM
        # macro graph; every primitive instruction has one owner only.
        owners = {}
        cost_lanes = tile // 128
        cast_owner = 'cast_padded_tile_to_fp32' if tile == 1280 else 'cast_input_to_fp32'
        owners[cast_owner] = (native['parts']['input1'], cost_lanes)
        owners['p1_native_fold'] = (native['parts']['private1'], 1)
        owners['centered_square'] = (native['parts']['squares'], cost_lanes)
        owners['p2_native_fold'] = (native['parts']['private2'], 1)
        owners['compute_mean'] = (native['parts']['mean'], 1)
        owners['compute_rstd'] = (native['parts']['rstd'], 1)
        owners['output_affine_value'] = (native['parts']['output'], columns // 128)
        partition_results = check_partitions(by, llvm, ir, owners,
            lambda key, ok, message: check('native_partition_' + key, ok, message,
                                           roles=('compile_input', 'llvm'), ids=(key,)),
            native['conditional_branches'])
        check('native_cost_partition', len(partition_results) == len(owners),
              'all native value work is uniquely assigned to cast, both folds, squares, moments and affine output',
              roles=('compile_input', 'llvm'), ids=tuple(owners))

        expected_output_buffer = 'y_local_cast' if tile == 1280 else 'x_local'
        output = nodes.get('output_affine_value')
        source_value = 'shared_buf_local_cast_2' if tile == 1280 else 'x_local'
        scale_value = 'scale_local_cast_1' if tile == 1280 else 'scale_local'
        shift_value = 'shift_local_cast_3' if tile == 1280 else 'shift_local'
        lane = S('output_lane') if tile == 1280 else S('affine_lane')
        index = (lane,) if tile == 1280 else (E('add', E('mul', S('affine_i'), C(4)), lane),)
        scale = E('cast', L(scale_value, index, dtype), dtype='fp32')
        value = E('cast', L(source_value, index, dtype), dtype='fp32')
        centered = E('sub', value, L('mean_val'), dtype='fp32')
        shift = E('cast', L(shift_value, index, dtype), dtype='fp32')
        expected_output = E('cast', E('add', E('mul', E('mul', scale, centered, dtype='fp32'),
                                         L('rstd'), dtype='fp32'), shift, dtype='fp32'), dtype=dtype)
        check('per_element_affine', output is not None and output.expression == expected_output and
              output.buffer_writes == (expected_output_buffer,),
              'same-position scale and shift are promoted, normalized in FP32, and cast to actual storage dtype',
              ids=('output_affine_value',))

        actual_resources = {r.name: r.fact.value for r in ir.resources}
        check('actual_dynamic_shared', actual_resources.get('dynamic_shared_memory_bytes') == facts['dynamic_shared'],
              'actual MCPTI dynamic shared byte count retained independently of logical views',
              roles=('actual_config',), ids=('thread_region',))

        if not diagnostics:
            witness = _cpu_witness(ir, facts)
            check('bounded_cpu_values', bool(witness), str(witness),
                  roles=('inputs', 'tir', 'compile_input'), ids=tuple(nodes))
    except Exception as error:
        check('independent_review', False, type(error).__name__ + ': ' + str(error),
              roles=tuple(by), ids=tuple(nodes))

    result = EvidenceAudit('ts-c500.audit/1.0', 'partial' if diagnostics else 'pass', AUDITOR,
        'independent authored family specification, native work partition, typed IR checks and bounded CPU execution; does not call the assembler or Builder',
        tuple(lines), tuple(diagnostics),
        'original 1024x1152/2048x4096 FP16/BF16 rows; full public row arithmetic and actual thread collective structure; synthetic data only, no original input/device ULP/final ISA/physical service-curve proof')
    return validate_audit(result)
