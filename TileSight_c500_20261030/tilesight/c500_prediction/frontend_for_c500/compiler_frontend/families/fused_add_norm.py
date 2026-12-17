"""Closed fused residual-add RMS/LayerNorm source adapters.

Family selection uses the compiled public buffer signature and typed structure;
versioned contract hashes pin the real archived TIR, C, LLVM, host and config.
"""
import ast
import hashlib
import json
import math
from dataclasses import replace
from ..contract_paths import CONTRACTS_DIR

from .compiled import Assembly, DT, c, e, need, s
from .native_group import close
from .qualified_helper import emit as emit_helper
from .two_pass_layer_norm import attach as attach_native
from ..additive_contract import c_tokens
from ..norm_reduction_contract import native_graph
from ..parsers.static import UnsupportedSyntax, host_model, llvm_module, maca_model, tir_model
from ..production_rules import CatalogReceipt, COMPILER, IntrinsicReceipt, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ..two_pass_native_facts import describe as describe_two_pass
from ..literal_native_demands import demands_literal
from .receipts import scalar_catalog
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE_RMS = 'm2.fused_add_rms_norm/1'
RULE_LAYER = 'm2.fused_add_layer_norm/1'
CONTRACT_ROOT = CONTRACTS_DIR
PUBLIC_RMS = {'x', 'residual', 'weight', 'y', 'residual_out'}
PUBLIC_LAYER = PUBLIC_RMS | {'bias'}


def _json_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _hash_source_contract(bundle, by, t, maca, ll, family, dtype, columns):
    path = CONTRACT_ROOT / (family + '_' + ('fp16' if dtype == 'float16' else 'bf16') + '_' + str(columns) + '.json')
    need(path.is_file(), 'no archived compiler contract for this structural domain')
    ref = json.loads(path.read_text())
    need(ref.get('schema') == 'ts-c500.fused-add-norm-native-contract/1' and
         ref.get('nature') == 'static_contract_from_real_archived_compiler_evidence' and
         ref.get('algorithm_family') == family and ref.get('storage_dtype') == dtype and
         ref.get('columns') == columns, 'native contract version/type/shape mismatch')
    for key, digest in ref['artifact_sha256'].items():
        need(key in by and by[key].receipt.sha256 == digest, 'archived compiler identity differs for ' + key)
    need(hashlib.sha256(ast.dump(t['tree'], include_attributes=False).encode()).hexdigest() ==
         ref['tir_ast_sha256'], 'complete TIR AST differs from the archived contract')
    need(hashlib.sha256(json.dumps(c_tokens(by['compile_input'].payload, maca['symbol']),
                                   sort_keys=True, separators=(',', ':'),
                                   ensure_ascii=True).encode()).hexdigest() ==
         ref['compile_input_token_sha256'], 'actual compile_input token graph differs')
    need(_json_sha(native_graph(ll['reachable'][0])) == ref['llvm_reachable_graph_sha256'],
         'complete reachable LLVM graph differs')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_sources(bundle):
    """Return facts only after hash-linked source, ABI, dtype and launch checks."""
    need(bundle.status == 'ready', 'hash-verified ready compiler evidence required')
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    required = ('tir', 'compile_input', 'generated', 'llvm', 'host', 'binary', 'bitcode',
                'actual_config', 'inputs', 'environment', 'extraction', 'compile_records',
                'jit_records', 'tl_common_header', 'tl_reduce_header')
    need(all(k in by for k in required), 'complete TIR/C/LLVM/host/config/helper bundle required')
    t = tir_model(by['tir'].payload)
    public = {k for k, v in t['buffers'].items() if v['scope'] == 'global'}
    family = ('fused_add_rms_norm' if public == PUBLIC_RMS else
              'fused_add_layer_norm' if public == PUBLIC_LAYER else None)
    need(family is not None, 'public buffer signature outside fused residual normalization')
    rows, columns = t['buffers']['x']['shape']
    dtype = t['buffers']['x']['dtype']
    need(rows == 2048 and columns in (4096, 8192) and dtype in ('float16', 'bfloat16'),
         'only original 2048x4096/8192 FP16/BF16 compiler domains')
    maca = maca_model(by['compile_input'].payload)
    host = host_model(by['host'].payload, maca['symbol'], maca['parameters'])
    ll = llvm_module(by['llvm'].payload, maca['symbol'])
    r = by['actual_config'].payload['resources']
    need(by['compile_input'].receipt.sha256 == by['generated'].receipt.sha256,
         'generated MACA is not the actual compile_input')
    need(maca['symbol'] == 'main_kernel' and maca['threads'] == 128 and
         t['grid'] == (rows, 1, 1) and t['block'] == (128, 1, 1) and
         tuple(r['grid_' + k] for k in 'xyz') == t['grid'] and
         tuple(r['block_' + k] for k in 'xyz') == t['block'],
         'TIR/MACA/actual launch conflict')
    if family == 'fused_add_rms_norm':
        need(maca['parameters'] == ('residual', 'residual_out', 'weight', 'x', 'y') and
             host['public_order'] == (('x', 0), ('residual', 1), ('weight', 2), ('y', 3), ('residual_out', 4)) and
             host['bindings'] == (('residual', 'residual', 0), ('residual_out', 'residual_out', 1),
                                  ('weight', 'weight', 2), ('x', 'x', 3), ('y', 'y', 4)),
             'RMS public/host/device ABI conflict')
        shared = {'rrms': 0, 'summed': 16, 'warp_sums': 16 + columns * 2}
        need(r['dynamic_shared_memory_bytes'] == columns * 2 + 32, 'RMS direct shared resource differs')
        from ..shared_layout import validate_layout
        validate_layout(t,maca,r,by['compile_input'].payload,shared)
        ctype = 'half_t' if dtype == 'float16' else 'bfloat16_t'
        private = {'acc': ('float', 1), 'a': (ctype, 8), 'b': (ctype, 8)}
        input_names = {'x', 'residual', 'weight'}
    else:
        need(maca['parameters'] == ('bias', 'residual', 'residual_out', 'weight', 'x', 'y') and
             host['public_order'] == (('x', 0), ('residual', 1), ('weight', 2), ('bias', 3),
                                      ('y', 4), ('residual_out', 5)) and
             host['bindings'] == (('bias', 'bias', 0), ('residual', 'residual', 1),
                                  ('residual_out', 'residual_out', 2), ('weight', 'weight', 3),
                                  ('x', 'x', 4), ('y', 'y', 5)),
             'LayerNorm public/host/device ABI conflict')
        need(r['dynamic_shared_memory_bytes'] == 512, 'LayerNorm dynamic shared resource differs')
        from ..shared_layout import validate_layout
        validate_layout(t,maca,r,by['compile_input'].payload,{'workspace':0,'workspace_1':0})
        width = columns // 128
        ctype = 'half_t' if dtype == 'float16' else 'bfloat16_t'
        private = {'x_local': (ctype, width), 'r_local': (ctype, width),
                   'add_f32': ('float', width), 'acc': ('float', 1),
                   'mean_val': ('float', 1), 'rstd': ('float', 1),
                   'weight_local_cast_1': (ctype, 8), 'bias_local_cast_2': (ctype, 8),
                   'y_local_cast': (ctype, 8)}
        input_names = {'x', 'residual', 'weight', 'bias'}
    need({v['buffer']: (v['ctype'], v['elements']) for v in maca['private_arrays']} == private,
         'actual C private-array types/counts differ from the source domain')
    need([v for _, v in host['launch_integers']] ==
         [rows, 128, 1, 1, r['dynamic_shared_memory_bytes']],
         'host launch/resource arguments differ')
    need(by['environment'].payload.get('tilelang_version') == '0.1.13+maca.gitee99db66' and
         'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and
         len(ll['reachable']) == 1 and 'xcore1000' in by['llvm'].payload,
         'compiler/target/helper source domain differs')
    tensors = by['inputs'].payload['tensors']
    need({v['name'] for v in tensors} == input_names, 'input metadata public buffer set differs')
    for tensor in tensors:
        actual = t['buffers'][tensor['name']]
        need(tuple(tensor['shape']) == actual['shape'] and tuple(tensor['stride']) == actual['strides'] and
             tensor['dtype'] == dtype, 'input metadata shape/stride/dtype differs from TIR')
    contract_sha = _hash_source_contract(bundle, by, t, maca, ll, family, dtype, columns)
    facts = {'family': family, 'rows': rows, 'columns': columns, 'dtype': dtype,
             'width': columns // 128, 'groups': columns // 1024,
             'steps': columns // 1024, 'dynamic_shared': r['dynamic_shared_memory_bytes'],
             'contract_sha256': contract_sha}
    if family == 'fused_add_layer_norm':
        facts['native'] = describe_two_pass(ll, maca['parameters'], columns,
                                            expected_barriers=5,
                                            unique_work_ownership=True)
        need(len(facts['native']['calls'][0]) == 7 and len(facts['native']['calls'][1]) == 7 and
             len(facts['native']['barriers']) == 5,
             'LayerNorm needs two complete 128-thread AllReduce helpers and five barriers')
    else:
        native = [i for fn in ll['reachable'] for i in fn['instructions']]
        facts['barriers'] = [i for i in native if 'llvm.mxc.barrier' in i['callees']]
        facts['exchanges'] = [i for i in native if 'llvm.mxc.bsm.bpermute' in i['callees']]
        need(len(facts['barriers']) == 2 and len(facts['exchanges']) == 5,
             'RMS requires five bpermute rounds and two CTA barriers')
    return (by, t, maca, host, ll, r), facts


def _attach(a, native, key, divisor=1):
    from ..literal_native_demands import demands_literal
    values = demands_literal(a.by, a.ll, native['parts'][key], divisor,
                             native['conditional_branches'])[0]
    node = a.nodes[-1]
    a.nodes[-1] = replace(node, primitive_work=values,
                          types=replace(node.types,
                                        execution_work=';'.join(sorted({v.execution_dtype for v in values})),
                                        program_pricing='fp32'))
    return node.id


def _conditional_branches(a):
    from ..literal_native_demands import function
    from ..native_loop_domains import prove_loop_domains
    proof = prove_loop_domains(function(a.by, a.ll['reachable'][0]))
    need(not proof.diagnostics, 'native literal loop proof required for branch cost policy')
    latches = {loop.latch for loop in proof.loops}
    return tuple(i['id'] for fn in a.ll['reachable'] for i in fn['instructions']
                 if i['opcode'] == 'br' and len(i['successors']) > 1 and i['block'] not in latches)


def _assemble_rms(a, f):
    N, steps, dt = f['columns'], f['steps'], DT[f['dtype']]
    native = [i for fn in a.ll['reachable'] for i in fn['instructions']]
    barriers = [i for i in native if 'llvm.mxc.barrier' in i['callees']]
    shuffles = [i for i in native if 'llvm.mxc.bsm.bpermute' in i['callees']]
    need(len(barriers) == 2 and len(shuffles) == 5, 'RMS exact native collective inventory')
    need(len(a.ll['reachable']) == 1, 'RMS helper closure must be complete')
    by_line = {i['line']: i for i in native}
    root = []
    # The actual shared pointer layout leaves the compiler-recorded 12-byte
    # gap after the 4-byte rrms scalar so the FP16/BF16 tile starts at byte 16.
    # Keep that direct layout fact visible to official allocation accounting.
    a.buffer('shared_alignment_gap', (3,), 'fp32', 'shared')
    gap = a.buf('shared_alignment_gap')
    a.buffers[a.buffers.index(gap)] = replace(gap, byte_offset=c(4),
        lifetime='source-proven 12-byte alignment gap between rrms and residual shared tile')
    a.sym('step', 'i64', 'root', 'loop')
    a.domain('steps', 'root', 'serial', 'step', steps, 'source_step', 'ordered 1024-element per-thread tiles')
    step_scope = a.scope('step_scope', 'root', 'loop')
    elem_scope = a.scope('element_scope', step_scope, 'loop')
    a.sym('i_inner', 'i64', elem_scope, 'loop')
    a.domain('element_inner', elem_scope, 'serial', 'i_inner', 8, 'source_element', 'eight dependent storage-add/square steps per thread and tile')
    # The official MACA loop has one eight-step loop inside each 1024-value
    # group. TIR exposes the eight source-value loop directly.
    base = e('mul', e('add', e('mul', s('step'), c(128)), s('tx')), c(8))
    col = e('add', base, s('i_inner'))
    a.buffer('v_tmp', (1,), 'fp32', 'private')
    initialize_acc = a.math('initialize_square_accumulator', c(0.0, 'fp32'), (), ('acc',),
                            domains=('threads',), role='source zero before ordered per-thread square accumulation')
    root.append(initialize_acc)
    load_x = a.move('load_x_tile', 'x', 'a', 16, ('threads', 'steps'), 'step_scope',
                    source_indices=(s('bx'), base), dest_indices=(c(0),), role='actual uint4 x load')
    load_r = a.move('load_residual_tile', 'residual', 'b', 16, ('threads', 'steps'), 'step_scope',
                    source_indices=(s('bx'), base), dest_indices=(c(0),), role='actual uint4 residual load')
    add = a.math('storage_residual_add', e('add', a.load('a', (s('i_inner'),)),
                 a.load('b', (s('i_inner'),)), dtype=dt), ('a', 'b'), ('b',),
                 domains=('threads', 'element_inner'), scope='element_scope',
                 dest_indices=(s('i_inner'),), role='TIR storage-dtype residual add')
    promote = a.math('promote_residual', e('cast', a.load('b', (s('i_inner'),)), dtype='fp32'),
                     ('b',), ('v_tmp',), domains=('threads', 'element_inner'),
                     scope='element_scope', role='explicit storage-to-FP32 conversion before square')
    square_add = a.math('square_sum_update', e('add', a.load('acc'),
                          e('mul', a.load('v_tmp'), a.load('v_tmp'), dtype='fp32'), dtype='fp32'),
                        ('acc', 'v_tmp'), ('acc',), domains=('threads', 'element_inner'),
                        scope='element_scope', role='ordered FP32 square and carried accumulation')
    shared_store = a.move('store_residual_shared', 'b', 'summed', 16,
                          ('threads', 'steps'), 'step_scope', source_indices=(c(0),),
                          dest_indices=(base,), role='actual per-step residual result shared staging')
    a.node('element_update', 'sequence', 'element_scope', children=(add, promote, square_add))
    inner_loop = a.node('element_loop', 'for', 'element_scope', children=('element_update',), domain='element_inner')
    a.deps.append(Dependency('rms_acc_carry', 'carry', square_add, square_add, None,
                             inner_loop, 1, a.source_all()))
    root.append(a.node('input_tile_phase', 'sequence', children=(load_x, load_r, inner_loop, shared_store)))
    root[-1] = a.node('input_tile_loop', 'for', children=(root[-1],), domain='steps')

    # Five XOR rounds are real 32-lane warp reductions. CTA-wide barriers are
    # separate rounds; participant count never multiplies a barrier round.
    for k, instruction in enumerate(shuffles):
        temp = 'shuffle_value_' + str(k)
        a.buffer(temp, (1,), 'fp32', 'private')
        exchange = ExchangeOperation('bpermute', 'acc', 'acc', 32, 1 << k, 31, 31,
                                     False, e('bit_xor', e('mod', s('tx'), c(32)), c(1 << k)))
        a.node('warp_shuffle_' + str(k), 'sync', sources=a.src('llvm', instruction['line']),
               buffer_reads=('acc',), buffer_writes=(temp,),
               work=a.work(1, 'exchange_rounds', ()),
               sync=SyncSpec('shuffle', 'warp32', ('threads',), 'register exchange'),
               exchange=replace(exchange, source_buffer='acc', old_buffer='acc'),
               semantic_role='actual ordered xor shuffle round ' + str(1 << k))
        update = a.math('shuffle_accumulate_' + str(k), e('add', a.load('acc'), a.load(temp), dtype='fp32'),
                        ('acc', temp), ('acc',), domains=('threads',),
                        role='source acc plus actual XOR partner')
        root.extend(('warp_shuffle_' + str(k), update))

    a.sym('warp_leader', 'i64', 'root', 'warp')
    a.domain('warp_leaders', 'root', 'parallel_group', 'warp_leader', 4, 'warp_leader', 'four active lanes where tx%32==0')
    leader = e('eq', e('mod', s('tx'), c(32)), c(0), dtype='bool')
    warp_store = a.move('write_warp_sum', 'acc', 'warp_sums', 4,
                        ('warp_leaders',), source_indices=(c(0),),
                        dest_indices=(e('floordiv', s('tx'), c(32)),),
                        role='only warp leader stores one FP32 partial')
    current = next(n for n in a.nodes if n.id == warp_store)
    a.nodes[a.nodes.index(current)] = replace(
        current,
        address=replace(current.address,
                        mask=leader),
        destination_address=replace(current.destination_address,
                                    mask=leader))
    root.append(a.node('warp_leader_store', 'if', children=(warp_store,), condition=leader))
    root.append(a.sync('warp_sums_ready', barriers[0]['line']))
    leader0 = e('eq', s('tx'), c(0), dtype='bool')
    a.buffer('warp_value', (1,), 'fp32', 'private')
    fold_scope = a.scope('warp_fold_scope', 'root', 'loop')
    a.sym('w_inner', 'i64', fold_scope, 'loop')
    a.domain('warp_fold', fold_scope, 'serial', 'w_inner', 4, 'source_warp_fold', 'exact four shared warp partials')
    a.sym('thread_zero', 'i64', 'root', 'leader')
    a.domain('thread_zero_only', 'root', 'parallel_group', 'thread_zero', 1, 'threadIdx.x==0', 'single CTA leader lane')
    zero = a.math('reset_warp_acc', c(0., 'fp32'), (), ('acc',), domains=('thread_zero_only',),
                  scope='root', role='thread-zero accumulator reset')
    fold = a.move('read_warp_partial', 'warp_sums', 'warp_value', 4,
                  ('thread_zero_only', 'warp_fold'), 'warp_fold_scope',
                  source_indices=(s('w_inner'),), dest_indices=(c(0),), role='four shared warp partial reads')
    fold_add = a.math('fold_warp_sum', e('add', a.load('acc'), a.load('warp_value'), dtype='fp32'),
                      ('acc', 'warp_value'), ('acc',), domains=('thread_zero_only', 'warp_fold'),
                      scope='warp_fold_scope', role='ordered four-warp FP32 accumulation')
    a.deps.append(Dependency('warp_acc_carry', 'carry', fold_add, fold_add, None,
                             'warp_fold_loop', 1, a.source_all()))
    fold_loop = a.node('warp_fold_loop', 'for', 'warp_fold_scope', children=(fold, fold_add), domain='warp_fold')
    rrms_expr = e('rsqrt', e('add', e('mul', a.load('acc'), c(1.0 / N, 'fp32'), dtype='fp32'),
                             c(1.0e-6, 'fp32'), dtype='fp32'), dtype='fp32')
    rrms = a.math('compute_rrms', rrms_expr, ('acc',), ('rrms',), domains=('thread_zero_only',),
                  role='actual sum/N + 1e-6 followed by public rsqrt')
    from ..closed_rsqrt import match_helpers
    matches = match_helpers(a.ll['reachable'][0])
    need(len(matches) == 1, 'one closed public rsqrt helper required')
    branches = _conditional_branches(a)
    rrms_work = demands_literal(a.by, a.ll,
                               [i for i in native if i['result'] in set(matches[0]['covered_ssa'])], 1,
                               branches)[0]
    a.nodes[-1] = replace(a.nodes[-1], primitive_work=rrms_work,
                          types=replace(a.nodes[-1].types,
                                        execution_work=';'.join(sorted({v.execution_dtype for v in rrms_work})),
                                        program_pricing='fp32'))
    root.append(a.node('warp_zero_finalize', 'if', children=(zero, fold_loop, rrms), condition=leader0))
    root.append(a.sync('rrms_ready', barriers[1]['line']))

    a.sym('out_step', 'i64', 'root', 'loop')
    a.domain('output_steps', 'root', 'serial', 'out_step', steps, 'source_output_tile', 'ordered per-thread output tiles')
    out_scope = a.scope('out_scope', 'root', 'loop')
    a.sym('out_i', 'i64', out_scope, 'loop')
    a.domain('output_elements', out_scope, 'serial', 'out_i', 8, 'source_output_element', 'eight output elements per thread and tile')
    a.buffer('scale_tmp', (1,), 'fp32', 'private')
    out_col = e('add', e('mul', e('add', e('mul', s('out_step'), c(128)), s('tx')), c(8)), s('out_i'))
    read_sum = a.move('load_sum_for_output', 'summed', 'a', 16, ('threads', 'output_steps'),
                      'out_scope', source_indices=(e('add', e('mul', s('out_step'), c(1024)), e('mul', s('tx'), c(8))),),
                      dest_indices=(c(0),), role='actual shared result vector read')
    weight_base = e('add', e('mul', s('out_step'), c(1024)), e('mul', s('tx'), c(8)))
    read_weight = a.move('load_weight_tile', 'weight', 'b', 16, ('threads', 'output_steps'),
                         'out_scope', source_indices=(weight_base,), dest_indices=(c(0),),
                         role='actual FP16/BF16 weight vector load')
    scale_load = a.move('load_rrms_scale', 'rrms', 'scale_tmp', 4, ('threads',), 'out_scope',
                        source_indices=(c(0),), dest_indices=(c(0),), role='shared scalar rrms broadcast')
    out_expr = e('cast', e('mul', e('mul', e('cast', a.load('a', (s('out_i'),)), dtype='fp32'),
                                    a.load('scale_tmp'), dtype='fp32'),
                                e('cast', a.load('b', (s('out_i'),)), dtype='fp32'), dtype='fp32'), dtype=dt)
    out_math = a.math('normalized_output', out_expr, ('a', 'scale_tmp', 'b'), ('b',),
                      domains=('threads', 'output_elements'), scope='out_scope',
                      dest_indices=(s('out_i'),), role='FP32 x*scale*weight then storage cast')
    residual_store = a.move('store_residual_out', 'a', 'residual_out', 16,
                            ('threads', 'output_steps'), 'out_scope', source_indices=(c(0),),
                            dest_indices=(s('bx'), e('add', e('mul', s('out_step'), c(1024)), e('mul', s('tx'), c(8)))),
                            role='actual storage-rounded residual output')
    y_store = a.move('store_normalized_y', 'b', 'y', 16,
                     ('threads', 'output_steps'), 'out_scope', source_indices=(c(0),),
                     dest_indices=(s('bx'), e('add', e('mul', s('out_step'), c(1024)), e('mul', s('tx'), c(8)))),
                     role='actual normalized storage output')
    output_body = a.node('output_element_body', 'sequence', 'out_scope', children=(out_math,))
    output_loop = a.node('output_element_loop', 'for', 'out_scope', children=(output_body,), domain='output_elements')
    output_tile = a.node('output_tile_body', 'sequence', 'out_scope',
                         children=(read_sum, read_weight, scale_load, residual_store, output_loop, y_store))
    root.append(a.node('output_tile_loop', 'for', children=(output_tile,), domain='output_steps'))
    return a.finish((a.node('thread_region', 'parallel', children=tuple(root), domain='threads'),), 'fused_add_rms_norm')


def _assemble_layer(a, f, native):
    N, W, groups, dt = f['columns'], f['width'], f['groups'], DT[f['dtype']]
    bars = native['barriers']; parts = native['parts']; roots = []
    need(len(bars) == 5, 'fused LayerNorm exact five CTA barriers')
    # Exact physical aliasing is source-backed: both helper scratch views start
    # at byte 0 and have disjoint lifetimes. The official builder sees one alias.
    for key in ('workspace_1', 'workspace'):
        a.buffer(key, (128,), 'fp32', 'shared')
        buf = a.buf(key)
        a.buffers[a.buffers.index(buf)] = replace(buf, byte_offset=c(0),
            alias_of='workspace_1' if key == 'workspace' else None,
            lifetime='sequential AllReduce scratch; both actual pointers byte offset zero')
    for key in ('weight_local_cast_1', 'bias_local_cast_2', 'y_local_cast'):
        a.buffer(key, (8,), dt, 'private')
    a.sym('g', 'i64', 'root', 'lane')
    a.domain('input_groups', 'root', 'vector', 'g', groups, 'source_group', 'four/eight actual uint4 groups per thread')
    src_col = e('add', e('mul', s('g'), c(1024)), e('mul', s('tx'), c(8)))
    load_x = a.move('load_x_private', 'x', 'x_local', 16, ('threads', 'input_groups'),
                    source_indices=(s('bx'), src_col), dest_indices=(e('mul', s('g'), c(8)),),
                    role='actual x uint4 per-thread load')
    load_r = a.move('load_residual_private', 'residual', 'r_local', 16, ('threads', 'input_groups'),
                    source_indices=(s('bx'), src_col), dest_indices=(e('mul', s('g'), c(8)),),
                    role='actual residual uint4 per-thread load')
    roots.append(a.node('input_load_group', 'vector', children=(load_x, load_r), domain='input_groups'))

    a.sym('j', 'i64', 'root', 'lane')
    a.domain('columns_per_thread', 'root', 'vector', 'j', W, 'logical_column', 'N/128 scalar elements per participating thread')
    j = s('j')
    add_expr = e('add', e('cast', a.load('x_local', (j,)), dtype='fp32'),
                  e('cast', a.load('r_local', (j,)), dtype='fp32'), dtype='fp32')
    add = a.math('fp32_residual_add', add_expr, ('x_local', 'r_local'), ('add_f32',),
                 domains=('threads', 'columns_per_thread'), dest_indices=(j,),
                 role='independent FP32 x+r statistic path; no storage rounding')
    residual_group = close(a, 'native_fp32_residual_add', (add,), (add,),
                           demands_literal(a.by, a.ll, parts['input1'], W,
                                           native['conditional_branches'])[0],
                           domains=('threads', 'columns_per_thread'))
    roots.append(a.node('input_residual_math_vector', 'vector', children=(residual_group,),
                        domain='columns_per_thread'))
    rounded = a.math('rounded_residual_value', e('cast', a.load('add_f32', (j,)), dtype=dt),
                     ('add_f32',), ('x_local',), domains=('threads', 'columns_per_thread'),
                     dest_indices=(j,), role='distinct storage-rounded value for residual_out and affine output')
    roots.append(a.node('round_residual_vector', 'vector', children=(rounded,), domain='columns_per_thread'))

    # First serial private reduction over the source's permuted 32/64-value
    # lane order, with its real scalar carry retained.
    for number, source in ((1, 'add_f32'), (2, 'add_f32')):
        prefix = 'p' + str(number) + '_'; scope = a.scope(prefix + 'fold_scope', 'root', 'loop')
        iterator = prefix + 'rv'; domain = prefix + 'private_fold'
        a.sym(iterator, 'i64', scope, 'loop'); a.domain(domain, scope, 'serial', iterator, W,
                 'source_private_fold', 'true ordered FP32 accumulator recurrence')
        if number == 2:
            v = e('sub', a.load('add_f32', (s('j'),)), a.load('mean_val'), dtype='fp32')
            square = a.math('centered_square', e('mul', v, v, dtype='fp32'),
                            ('add_f32', 'mean_val'), ('add_f32',), domains=('threads', 'columns_per_thread'),
                            dest_indices=(s('j'),), role='source centered square about FP32 mean')
            square_group = close(a, 'native_centered_square', (square,), (square,),
                                 demands_literal(a.by, a.ll, parts['squares'], W,
                                                 native['conditional_branches'])[0],
                                 domains=('threads', 'columns_per_thread'))
            roots.append(a.node('centered_square_vector', 'vector', children=(square_group,),
                                domain='columns_per_thread'))
        init = a.math(prefix + 'initialize', c(0., 'fp32'), (), ('acc',), domains=('threads',),
                      role='actual zero initialization before each fold')
        idx = e('add', e('mul', e('bit_and', s(iterator), c(groups - 1)), c(8)),
                e('shift_right', s(iterator), c(int(math.log2(groups)))))
        add_id = prefix + 'carry_add'
        update = a.math(add_id, e('add', a.load('acc'), a.load(source, (idx,)), dtype='fp32'),
                        ('acc', source), ('acc',), domains=('threads', domain), scope=scope,
                        role='one FP32 serial update for each actual private column')
        loop = a.node(prefix + 'private_loop', 'for', scope, children=(update,), domain=domain)
        a.deps.append(Dependency(prefix + 'accumulator_carry', 'carry', update, update, None, loop, 1, a.source_all()))
        expanded = (update,)
        if number == 1:
            roots.append(init)
            group = close(a, prefix + 'native_fold', expanded, (loop,),
                          demands_literal(a.by, a.ll, parts['private1'], 1,
                                          native['conditional_branches'])[0])
            roots.append(group)
            # Native first-input and first private carry work are separately
            # owned; no native instruction is added by a second source layer.
            helper = emit_helper(a, prefix='p1_', accumulator='acc', workspace='workspace_1',
                                 barriers=bars[:2], calls=native['calls'][0], lane_sites=native['lanes'][0], threads=128)
            roots.extend(helper)
            mean = a.math('compute_mean', e('div', a.load('acc'), c(float(N), 'fp32'), dtype='fp32'),
                          ('acc',), ('mean_val',), domains=('threads',), role='actual FP32 sum/N')
            _attach(a, native, 'mean', 1); roots.append(mean)
        else:
            roots.append(init)
            group = close(a, prefix + 'native_fold', expanded, (loop,),
                          demands_literal(a.by, a.ll, parts['private2'], 1,
                                          native['conditional_branches'])[0])
            roots.append(group)
            roots.append(a.sync('second_private_ready', bars[2]['line']))
            helper = emit_helper(a, prefix='p2_', accumulator='acc', workspace='workspace',
                                 barriers=bars[3:5], calls=native['calls'][1], lane_sites=native['lanes'][1], threads=128)
            roots.extend(helper)
            rstd = a.math('compute_rstd', e('rsqrt', e('add', e('div', a.load('acc'), c(float(N), 'fp32'), dtype='fp32'),
                                                      c(1.e-5, 'fp32'), dtype='fp32'), dtype='fp32'),
                          ('acc',), ('rstd',), domains=('threads',), role='actual population variance/N + epsilon + rsqrt')
            _attach(a, native, 'rstd', 1); roots.append(rstd)

    # The exact compiler reports five static barriers: first collective entry,
    # first helper rounds, inter-pass, and second helper rounds. Their CTA
    # work is recorded as rounds with no participant multiplier.
    a.sym('out_g', 'i64', 'root', 'lane')
    a.domain('output_groups', 'root', 'vector', 'out_g', groups, 'source_group', 'output uint4 groups per thread')
    a.sym('out_j', 'i64', 'root', 'lane')
    a.domain('output_lanes', 'root', 'vector', 'out_j', 8, 'uint4_lanes', 'eight scalar storage values per uint4 output')
    outcol = e('add', e('mul', s('out_g'), c(1024)), e('mul', s('tx'), c(8)))
    load_w = a.move('load_weight', 'weight', 'weight_local_cast_1', 16, ('threads', 'output_groups'),
                    source_indices=(outcol,), dest_indices=(c(0),), role='actual weight uint4 load')
    load_b = a.move('load_bias', 'bias', 'bias_local_cast_2', 16, ('threads', 'output_groups'),
                    source_indices=(outcol,), dest_indices=(c(0),), role='actual bias uint4 load')
    centered = e('sub', e('cast', a.load('x_local', (e('add', e('mul', s('out_g'), c(8)), s('out_j')),)), dtype='fp32'),
                 a.load('mean_val'), dtype='fp32')
    out_expr = e('cast', e('add', e('mul', e('mul', centered, a.load('rstd'), dtype='fp32'),
                                   e('cast', a.load('weight_local_cast_1', (s('out_j'),)), dtype='fp32'), dtype='fp32'),
                               e('cast', a.load('bias_local_cast_2', (s('out_j'),)), dtype='fp32'), dtype='fp32'), dtype=dt)
    out = a.math('affine_output', out_expr,
                 ('x_local', 'mean_val', 'rstd', 'weight_local_cast_1', 'bias_local_cast_2'),
                 ('y_local_cast',), domains=('threads', 'output_groups', 'output_lanes'),
                 dest_indices=(s('out_j'),), role='storage-rounded x+r, centered FP32 affine, then storage cast')
    _attach(a, native, 'output', W)
    store_y = a.move('store_y', 'y_local_cast', 'y', 16, ('threads', 'output_groups'),
                     dest_indices=(s('bx'), outcol), role='actual output uint4 store')
    store_r = a.move('store_residual_out', 'x_local', 'residual_out', 16,
                     ('threads', 'output_groups'), source_indices=(e('mul', s('out_g'), c(8)),),
                     dest_indices=(s('bx'), outcol),
                     role='separate storage-rounded residual output')
    output_lanes = a.node('output_lane_vector', 'vector', children=(out,), domain='output_lanes')
    output_vector = a.node('output_group_body', 'sequence', children=(load_w, load_b, output_lanes, store_y, store_r))
    roots.append(a.node('output_group_vector', 'vector', children=(output_vector,), domain='output_groups'))
    a.links.append(Alignment('fused_add_layer_norm_native_ownership', 'expanded', a.source_all(),
        tuple(n.id for n in a.nodes),
        'Two serial private carries, two actual 128-thread AllReduce helpers, 5 source barriers, FP32 statistic path, separately rounded residual/affine input, and unique native SSA phase ownership.'))
    return a.finish((a.node('thread_region', 'parallel', children=tuple(roots), domain='threads'),), 'fused_add_layer_norm')


def extract(bundle):
    try:
        data, f = validate_sources(bundle)
        by, t, maca, host, ll, resources = data
        a = Assembly(bundle, data)
        if f['family'] == 'fused_add_rms_norm':
            ir = _assemble_rms(a, f)
            version, rule = 'compiled-fused-add-rms-norm/1', RULE_RMS
            features = ('closed_compiler_source', 'storage_residual_add', 'fp32_square_sum',
                        'four_warp_shared_fold', 'five_xor_shuffle_rounds', 'two_cta_barriers',
                        'independent_residual_output')
        else:
            native = describe_two_pass(ll, maca['parameters'], f['columns'], expected_barriers=5,
                                       unique_work_ownership=True)
            ir = _assemble_layer(a, f, native)
            version, rule = 'compiled-fused-add-layer-norm/1', RULE_LAYER
            features = ('closed_compiler_source', 'fp32_statistic_sum', 'storage_rounded_output_input',
                        'two_serial_carries', 'two_128_thread_allreduces', 'five_cta_barriers',
                        'unique_native_phase_ownership', 'separate_residual_output')
        ir = replace(ir, schema='ts-c500.execution-ir/1.3', frontend_version=version, rule_versions=(rule,))
        signature = f['family'] + ':' + DT[f['dtype']] + ':' + str(f['columns'])
        refs = a.source_all()
        math_text = ('storage FP16/BF16 residual add, FP32 squared sum, 1/N + 1e-6, rsqrt, then storage output' if f['family'] == 'fused_add_rms_norm'
                     else 'FP32 x+r for mean/variance; independently rounded storage x+r for residual_out/affine; FP32 centered square and affine')
        receipt = scalar_catalog(a, name=f['family'], signature=signature, dtype=DT[f['dtype']],
                                 features=features, math=math_text,
                                 memory='actual public x/residual/weight[/bias]/y/residual_out ABI, private arrays, shared offsets and helper scratch aliases',
                                 sync='actual five 32-lane xor rounds plus two RMS CTA barriers, or two 128-thread allreduces and five LayerNorm CTA barriers',
                                 count='source serial steps, private carry, thread participation and vector lanes are distinct; native helpers are represented once',
                                 limits=('original 2048x4096/8192 FP16/BF16 compiler domains only',
                                         'fixed positive throughput proxies; no target latency input',
                                         'bounded CPU semantic witnesses do not certify device ULP/FTZ/final ISA'))
        validate_ir(ir)
        return ir, receipt
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as error:
        from ..parsers.static import UnsupportedSyntax
        raise UnsupportedSyntax(str(error)) from error
