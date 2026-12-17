"""Source-closed logsumexp/softmax/log_softmax extraction for C500.

The route consumes a frozen multi-layer contract, preserves online row carry,
and models the optional second output traversal as a separate serial domain.
It never reads latency or prediction artifacts.
"""
from dataclasses import replace
import re

from .compiled import Assembly, c, s, e, DT, SIZE, need
from .refinements import physical_move
from .qualified_helper import emit as emit_helper
from ..normalization_contract import validate_sources
from ..parsers.maca_expressions import copy_accesses
from ..parsers.static import split_args, UnsupportedSyntax
from ..production_rules import CatalogReceipt, IntrinsicReceipt, COMPILER, TARGET, TYPE_RE
from ..rules import Rule, RuleRegistry, SupportDomain, StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE = 'm2.cooperative_normalization/1'
_COLLECTIVES = {'llvm.mxc.bsm.bpermute', 'llvm.mxc.update.shfl.i32'}
_LANE_IDS = {'llvm.mxc.mbcnt.lo', 'llvm.mxc.mbcnt.hi'}


def _copy(rows, source, destination):
    matches = [v for v in rows if v['right'] and v['left']
               and v['right']['buffer'] == source and v['left']['buffer'] == destination]
    need(len(matches) == 1, 'unique actual copy site required: %s -> %s' % (source, destination))
    return matches[0]


def _root_public_views(a, f):
    binding = f['binding']
    dtype = DT[f['dtype']]
    in_src = (a.src('inputs', '/tensors/x') +
              a.src('wrapper_operator_leaf', 'public forward and input shape') +
              a.src('wrapper_view_helper', 'rows_for_axes contiguous flatten'))
    out_src = (a.src('wrapper_kernel_actual', 'family output restoration') +
               a.src('wrapper_view_helper', 'restore_reduced/restore_same_shape') +
               a.src('tir', 'compiled public y dimensions'))
    a.buffer('public_x', binding['public_input_shape'], dtype, 'global', 'public_input', in_src)
    a.buffer('public_y', binding['public_output_shape'], dtype, 'global', 'public_output', out_src)
    for ident, root, label in (('x', 'public_x', 'public input contiguous row view'),
                               ('y', 'public_y', 'public output contiguous row view')):
        old = a.buf(ident)
        i = a.buffers.index(old)
        a.buffers[i] = replace(old, alias_of=root, byte_offset=c(0), identity='kernel_view',
                               lifetime=label + '; offsets retained through frozen wrapper transforms',
                               sources=old.sources + (a.src('wrapper_view_helper', label)))


def _private_compiler_arrays(a):
    types = {'float': 'fp32', 'half_t': 'fp16', 'bfloat16_t': 'bf16',
             'int': 'i32', 'int32_t': 'i32'}
    arrays = {record['buffer']: (record['ctype'], record['elements'], record['line'])
              for record in a.m['private_arrays']}
    # The shared parser intentionally supports only its older common C types.
    # Independently read each one-dimensional local array declaration from the
    # actual compile-input translation unit.  This captures BF16 staging while
    # making an unregistered declared type or disagreement with the parser a
    # hard stop rather than silently omitting source storage.
    declaration = re.compile(
        r'^\s*(?:(?:static|const|volatile|__shared__)\s+)*'
        r'(?P<ctype>[A-Za-z_]\w*)\s+(?P<name>\w+)\s*'
        r'\[\s*(?P<count>\d+)\s*\](?:\s*=\s*[^;]+)?\s*;', re.M)
    for line, text in enumerate(a.by['compile_input'].payload.splitlines(), 1):
        match = declaration.match(text)
        if not match:
            continue
        ctype, ident, count = match['ctype'], match['name'], int(match['count'])
        need(ctype in types, 'unregistered compiler private array type ' + ctype)
        observed = (ctype, count, line)
        if ident in arrays:
            need(arrays[ident][:2] == observed[:2],
                 'MACA parser and compile-input array declaration disagree: ' + ident)
        else:
            arrays[ident] = observed
    for ident, (ctype, elements, line) in arrays.items():
        need(ctype in types, 'unregistered compiler private array type ' + ctype)
        sources = a.src('compile_input', line)
        old = next((b for b in a.buffers if b.id == ident), None)
        if old is None:
            a.buffer(ident, (elements,), types[ctype], 'private',
                     'compiler_private', sources)
            new = a.buf(ident)
        else:
            # A declared local C vector is a per-thread private view even when
            # the matching TIR allocation began as a whole-tile fragment.
            new = replace(old, shape=(c(elements),), strides=(c(1),),
                          storage_dtype=types[ctype], space='private',
                          lifetime='thread-private logical array, not physical register allocation',
                          sources=old.sources + tuple(ref for ref in sources if ref not in old.sources))
            a.buffers[a.buffers.index(old)] = new
        tir = a.t['buffers'].get(ident)
        resource_id = ('TIR_logical_shape_' if tir is not None else 'MACA_private_shape_') + ident
        if not any(resource.name == resource_id for resource in a.resources):
            a.resources.append(Resource(resource_id, 'per_CTA' if tir is not None else 'per_thread',
                                        'logical_cta_aggregate' if tir is not None else 'logical_private',
                                        Fact('static_parse', str(tuple(tir['shape']) if tir is not None else (elements,)),
                                             'shape', a.src('tir',tir['line']) if tir is not None else sources), False))


def _workspace(a, ident):
    need(ident in a.offsets, 'actual shared workspace offset missing: ' + ident)
    offset = a.offsets[ident]['byte_offset']
    old = a.buf(ident) if any(b.id == ident for b in a.buffers) else None
    if old is None:
        old = a.buffer(ident, (256,), 'fp32', 'shared', 'workspace',
                       a.src('compile_input', a.offsets[ident]['line']))
    alias = 'shared_buf' if offset == a.offsets['shared_buf']['byte_offset'] else None
    new = replace(old, shape=(c(256),), strides=(c(1),), space='shared',
                  byte_offset=c(offset), alias_of=alias, identity='workspace',
                  lifetime='compiler shared offset %d; alias is limited to the recorded lifetime' % offset,
                  sources=old.sources + a.src('compile_input', a.offsets[ident]['line']))
    a.buffers[a.buffers.index(old)] = new


def _at_scope(a, ids, scope, repeated_domain):
    extents = {d.id: d.extent.value for d in a.domains if isinstance(d.extent, Expr)}
    for i, node in enumerate(a.nodes):
        if node.id not in ids:
            continue
        work = node.work
        if work and repeated_domain not in work.domains:
            domains = work.domains + (repeated_domain,)
            executions = c(__import__('math').prod(extents[d] for d in domains))
            work = replace(work, domains=domains, actual_executions=executions)
        a.nodes[i] = replace(node, scope=scope, work=work)


def _helper(a, *, prefix, accumulator, workspace, barriers, calls, lanes,
            scope, tile_domain, operator):
    ids = emit_helper(a, prefix=prefix, accumulator=accumulator, workspace=workspace,
                      barriers=barriers, calls=calls, lane_sites=lanes,
                      threads=256, operator=operator, leader=False)
    need(bool(ids), 'qualified reduction helper emitted no typed nodes')
    _at_scope(a, set(ids), scope, tile_domain)
    return tuple(ids)


def _native_intrinsics(a):
    declarations = {}
    for line in a.by['llvm'].payload.splitlines():
        m = re.match(r'declare (.*?)@([\w.$]+)\((.*)\)', line)
        if not m:
            continue
        returns = re.findall(TYPE_RE, m.group(1))
        args = split_args(m.group(3)) if m.group(3).strip() else []
        declarations[m.group(2)] = (returns[-1], tuple(re.match(TYPE_RE, x).group(0) for x in args))
    calls = {}
    for fn in a.ll['reachable']:
        for inst in fn['instructions']:
            for symbol in inst['callees']:
                calls.setdefault(symbol, []).append(inst)
    result = []
    for symbol, sites in sorted(calls.items()):
        need(symbol in declarations, 'intrinsic declaration missing for ' + symbol)
        ret, args = declarations[symbol]
        if symbol == 'llvm.mxc.barrier':
            semantic, effect, basis, coverage = ('CTA rendezvous', 'shared release/acquire fence',
                'one dynamic barrier round; never lanes', 'one IR sync node per source collective')
        elif symbol in _COLLECTIVES:
            semantic, effect, basis, coverage = ('typed native64 value exchange', 'register routing; no CTA rendezvous',
                'one exchange round per dynamic call', 'expanded typed ExchangeOperation; no second helper charge')
        elif symbol in _LANE_IDS:
            semantic, effect, basis, coverage = ('physical lane identity', 'read-only execution coordinate',
                'retained target support site per active lane', 'support proxy separated from scalar math')
        elif 'block.id' in symbol or 'thread.id' in symbol:
            semantic, effect, basis, coverage = ('launch coordinate', 'read-only address/control identity',
                'coordinate source sites', 'address expression only')
        elif 'exp' in symbol:
            semantic, effect, basis, coverage = ('FP32 exponential in archived math dialect', 'scalar value operation',
                'typed scalar evaluation domain', 'expanded into IR exp nodes')
        elif 'log' in symbol:
            semantic, effect, basis, coverage = ('FP32 natural logarithm in archived math dialect', 'scalar value operation',
                'typed scalar evaluation domain', 'expanded into IR log nodes')
        elif 'max' in symbol:
            semantic, effect, basis, coverage = ('FP32 max primitive with archived operand semantics', 'scalar value operation',
                'typed scalar reduction domain', 'expanded into IR max nodes')
        else:
            semantic, effect, basis, coverage = ('pinned by complete LLVM graph contract',
                'no unregistered effects admitted', 'native instruction source count',
                'full graph retained; no extra semantic charge')
        refs = tuple(a.src('llvm', x['line'])[0] for x in sites)
        result.append(IntrinsicReceipt(symbol, ret, args, tuple(x['id'] for x in sites),
                                       semantic, effect, basis, coverage, refs))
    return tuple(result)


def assemble(a, f, native):
    family, tiles, dt = f['family'], f['tiles'], DT[f['dtype']]
    columns = f['columns']
    _root_public_views(a, f)
    _private_compiler_arrays(a)
    if any(b.id == 'p2_shared' for b in a.buffers):
        p = a.buf('p2_shared')
        a.buffers[a.buffers.index(p)] = replace(
            p, alias_of='shared_buf', byte_offset=c(0),
            lifetime='actual second-pass shared overlay at compiler offset 0')
    _workspace(a, 'workspace')
    _workspace(a, 'workspace_1')

    native_instructions = [i for fn in a.ll['reachable'] for i in fn['instructions']]
    barriers = [i for i in native_instructions if 'llvm.mxc.barrier' in i['callees']]
    exchanges = [i for i in native_instructions if set(i['callees']) & _COLLECTIVES]
    lane_sites = [i for i in native_instructions if set(i['callees']) & _LANE_IDS]
    need(len(barriers) == (10 if family == 'logsumexp' else 12)
         and len(exchanges) == 14 and len(lane_sites) == 8,
         'native max/sum helper and output barrier site counts')
    max_calls, sum_calls = exchanges[:7], exchanges[7:]
    max_lanes, sum_lanes = lane_sites[:4], lane_sites[4:]
    rows_access = copy_accesses(a.by['compile_input'].payload)
    input_copy = _copy(rows_access, 'x', 'shared_buf')

    stats_scope = a.scope('source_tile_scope', 'root', 'loop')
    a.sym('t', 'i64', stats_scope, 'loop')
    tile_domain = a.domain('source_tiles', stats_scope, 'serial', 't', f['tiles'],
                           'source_tile_loop', 'source ordered online row-state recurrence')
    a.sym('i', 'i64', stats_scope, 'lane')
    a.domain('global_copy_groups', stats_scope, 'vector', 'i', 2, 'uint4_input_groups',
             'two actual 16-byte global-to-shared copies per thread and source tile')
    move = physical_move(a, 'input_to_shared', 'x', 'shared_buf',
                         input_copy['right']['offset'], input_copy['left']['offset'],
                         input_copy['right']['bytes'],
                         ('threads', 'global_copy_groups', tile_domain), stats_scope, input_copy['line'])
    body = [a.node('input_copy_groups', 'vector', stats_scope,
                   children=(move,), domain='global_copy_groups')]

    if family == 'logsumexp':
        local_copy = _copy(rows_access, 'shared_buf', 'tile_local')
        a.sym('i_1', 'i64', stats_scope, 'lane')
        a.domain('local_copy_groups', stats_scope, 'vector', 'i_1', 2,
                 'uint4_shared_to_private_groups', 'actual shared-to-private 16-byte groups')
        held = physical_move(a, 'shared_to_tile_local', 'shared_buf', 'tile_local',
                             local_copy['right']['offset'], local_copy['left']['offset'],
                             local_copy['right']['bytes'],
                             ('threads', 'local_copy_groups', tile_domain), stats_scope, local_copy['line'])
        body.append(a.node('tile_local_copy_groups', 'vector', stats_scope,
                           children=(held,), domain='local_copy_groups'))
        a.sym('i_2', 'i64', stats_scope, 'lane')
        a.sym('cast_lane', 'i64', stats_scope, 'lane')
        a.domain('cast_groups', stats_scope, 'vector', 'i_2', 4,
                 'four_fp16_conversion_groups', 'compiler vector groups cover 16 values per thread')
        a.domain('cast_lanes', stats_scope, 'vector', 'cast_lane', 4,
                 'four_fp16_conversion_lanes', 'scalar conversions within each vector group')
        idx = e('add', e('mul', s('i_2'), c(4)), s('cast_lane'))
        cast = a.math('promote_tile', e('cast', a.load('tile_local', (idx,)), dtype='fp32'),
                      ('tile_local',), ('tile_f32',),
                      domains=('threads', 'cast_groups', 'cast_lanes', tile_domain),
                      scope=stats_scope, dest_indices=(idx,), role='actual storage-to-FP32 conversion')
        body.append(a.node('promote_tile_groups', 'vector', stats_scope,
                           children=(a.node('promote_tile_lanes', 'vector', stats_scope,
                                            children=(cast,), domain='cast_lanes'),),
                           domain='cast_groups'))
    else:
        local_copy = _copy(rows_access, 'shared_buf', 'shared_buf_local_cast')
        a.sym('i_1', 'i64', stats_scope, 'lane')
        a.domain('local_copy_groups', stats_scope, 'vector', 'i_1', 2,
                 'uint4_shared_to_private_groups', 'two shared-to-private 16-byte groups per thread')
        held = physical_move(a, 'shared_to_held', 'shared_buf', 'shared_buf_local_cast',
                             local_copy['right']['offset'], local_copy['left']['offset'],
                             local_copy['right']['bytes'],
                             ('threads', 'local_copy_groups', tile_domain), stats_scope, local_copy['line'])
        a.sym('vec', 'i64', stats_scope, 'lane')
        a.sym('cast_lane', 'i64', stats_scope, 'lane')
        a.domain('cast_vectors', stats_scope, 'vector', 'vec', 2,
                 'two_half4_cast_vectors', 'two four-value conversion vectors per staged group')
        a.domain('cast_lanes', stats_scope, 'vector', 'cast_lane', 4,
                 'four_scalar_conversion_lanes', 'four FP32 promotions per source vector')
        local_idx = e('add', e('mul', s('vec'), c(4)), s('cast_lane'))
        cast_idx = e('add', e('mul', s('i_1'), c(8)), local_idx)
        cast = a.math('promote_tile', e('cast', a.load('shared_buf_local_cast', (local_idx,)), dtype='fp32'),
                      ('shared_buf_local_cast',), ('tile_f32',),
                      domains=('threads', 'local_copy_groups', 'cast_vectors', 'cast_lanes', tile_domain),
                      scope=stats_scope, dest_indices=(cast_idx,),
                      role='actual two-stage shared tile vector and FP32 conversion')
        vector = a.node('promote_tile_vectors', 'vector', stats_scope,
                        children=(a.node('promote_tile_lanes', 'vector', stats_scope,
                                         children=(cast,), domain='cast_lanes'),),
                        domain='cast_vectors')
        body.append(a.node('held_tile_copy_and_promote', 'vector', stats_scope,
                           children=(held, vector), domain='local_copy_groups'))

    init_tile_max = a.math('initialize_tile_max', Expr('negative_infinity', 'fp32'), (), ('tile_max',),
                           domains=('threads', tile_domain), scope=stats_scope, dest_indices=(c(0),),
                           role='per-source-tile negative-infinity seed')
    init_tile_max_clear = a.math('initialize_tile_max_clear', Expr('negative_infinity', 'fp32'), (),
                                 ('tile_max_clear',), domains=('threads', tile_domain),
                                 scope=stats_scope, dest_indices=(c(0),),
                                 role='per-participant FP32 max fold identity')
    fold_scope = a.scope('local_max_fold_scope', stats_scope, 'loop')
    a.sym('rv', 'i64', fold_scope, 'loop')
    a.domain('local_max_fold', fold_scope, 'serial', 'rv', 16,
             'ordered_private_max_fold', 'actual compiler private 16-value max carry')
    fold_index = e('add', e('mul', e('bit_and', s('rv'), c(1)), c(8)),
                    e('shift_right', s('rv'), c(1)))
    local_max = a.math('private_max_fold',
                       e('max', a.load('tile_max_clear'), a.load('tile_f32', (fold_index,)), dtype='fp32'),
                       ('tile_max_clear', 'tile_f32'), ('tile_max_clear',),
                       domains=('threads', 'local_max_fold', tile_domain), scope=fold_scope,
                       dest_indices=(c(0),), role='source RV order and private dependency')
    max_loop = a.node('local_max_fold_loop', 'for', fold_scope,
                      children=(local_max,), domain='local_max_fold')
    body.extend((init_tile_max, init_tile_max_clear, max_loop,
                 a.sync('before_max_collective', barriers[0]['line'],
                                  (tile_domain,), stats_scope)))
    a.deps.append(Dependency('private_max_carry', 'carry', local_max, local_max,
                             None, max_loop, 1, a.source_all()))
    body.extend(_helper(a, prefix='max_', accumulator='tile_max_clear', workspace='workspace_1',
                        barriers=barriers[1:5], calls=max_calls, lanes=max_lanes,
                        scope=stats_scope, tile_domain=tile_domain, operator='max'))
    body.append(a.math('merge_tile_max', e('max', a.load('tile_max'), a.load('tile_max_clear'), dtype='fp32'),
                       ('tile_max', 'tile_max_clear'), ('tile_max',),
                       domains=('threads', tile_domain), scope=stats_scope, dest_indices=(c(0),),
                       role='actual compiled max helper result merge'))
    body.append(a.math('save_previous_row_max', a.load('row_max'), ('row_max',), ('prev_max',),
                       domains=('threads', tile_domain), scope=stats_scope, dest_indices=(c(0),),
                       role='online stable logsumexp previous maximum'))
    update_max = a.math('update_row_max', e('max', a.load('row_max'), a.load('tile_max'), dtype='fp32'),
                        ('row_max', 'tile_max'), ('row_max',), domains=('threads', tile_domain),
                        scope=stats_scope, dest_indices=(c(0),), role='source serial online maximum carry')
    body.append(update_max)

    a.sym('exp_lane', 'i64', stats_scope, 'lane')
    a.domain('exp_lanes', stats_scope, 'vector', 'exp_lane', 16,
             'per_thread_tile_values', 'one exponent per staged scalar before local sum')
    delta = e('sub', a.load('tile_f32', (s('exp_lane'),)), a.load('row_max'), dtype='fp32')
    exps = a.math('stabilized_tile_exp', e('exp', delta, dtype='fp32'),
                  ('tile_f32', 'row_max'), ('tile_f32',),
                  domains=('threads', 'exp_lanes', tile_domain), scope=stats_scope,
                  dest_indices=(s('exp_lane'),), role='actual exp(tile_value - updated_row_max)')
    body.append(a.node('stabilized_tile_exp_vector', 'vector', stats_scope,
                       children=(exps,), domain='exp_lanes'))
    init_tile_sum = a.math('initialize_tile_sum', c(0.0, 'fp32'), (), ('tile_sum',),
                           domains=('threads', tile_domain), scope=stats_scope, dest_indices=(c(0),),
                           role='per-source-tile FP32 sum identity')
    sum_scope = a.scope('local_sum_fold_scope', stats_scope, 'loop')
    a.sym('rv_1', 'i64', sum_scope, 'loop')
    a.domain('local_sum_fold', sum_scope, 'serial', 'rv_1', 16,
             'ordered_private_sum_fold', 'actual compiler private 16-value sum carry')
    sum_index = e('add', e('mul', e('bit_and', s('rv_1'), c(1)), c(8)),
                  e('shift_right', s('rv_1'), c(1)))
    local_sum = a.math('private_sum_fold',
                       e('add', a.load('tile_sum'), a.load('tile_f32', (sum_index,)), dtype='fp32'),
                       ('tile_sum', 'tile_f32'), ('tile_sum',),
                       domains=('threads', 'local_sum_fold', tile_domain), scope=sum_scope,
                       dest_indices=(c(0),), role='source RV order and private dependency')
    sum_loop = a.node('local_sum_fold_loop', 'for', sum_scope,
                      children=(local_sum,), domain='local_sum_fold')
    body.extend((init_tile_sum, sum_loop))
    a.deps.append(Dependency('private_sum_carry', 'carry', local_sum, local_sum,
                             None, sum_loop, 1, a.source_all()))
    body.append(a.sync('before_sum_collective', barriers[5]['line'],
                       (tile_domain,), stats_scope))
    body.extend(_helper(a, prefix='sum_', accumulator='tile_sum', workspace='workspace',
                        barriers=barriers[6:10], calls=sum_calls, lanes=sum_lanes,
                        scope=stats_scope, tile_domain=tile_domain, operator='add'))
    old_scale = e('exp', e('sub', a.load('prev_max'), a.load('row_max'), dtype='fp32'), dtype='fp32')
    update_sum = a.math('update_row_sum',
                        e('add', e('mul', a.load('row_sum'), old_scale, dtype='fp32'),
                          a.load('tile_sum'), dtype='fp32'),
                        ('row_sum', 'prev_max', 'row_max', 'tile_sum'), ('row_sum',),
                        domains=('threads', tile_domain), scope=stats_scope,
                        dest_indices=(c(0),), role='online rescaled sum carry')
    body.append(update_sum)
    stats_loop = a.node('source_tile_loop', 'for', stats_scope,
                        children=tuple(body), domain=tile_domain)
    init_max = a.math('initialize_row_max', Expr('negative_infinity', 'fp32'), (), ('row_max',),
                      domains=('threads',), dest_indices=(c(0),), role='source row maximum identity')
    init_sum = a.math('initialize_row_sum', c(0.0, 'fp32'), (), ('row_sum',),
                      domains=('threads',), dest_indices=(c(0),), role='source row sum identity')
    roots = [init_max, init_sum, stats_loop]
    a.deps.extend((Dependency('online_max_tile_carry', 'carry', update_max, update_max,
                              None, stats_loop, 1, a.source_all()),
                   Dependency('online_sum_tile_carry', 'carry', update_sum, update_sum,
                              None, stats_loop, 1, a.source_all())))

    if family == 'logsumexp':
        final = e('add', a.load('row_max'), e('log', a.load('row_sum'), dtype='fp32'), dtype='fp32')
        output = a.math('logsumexp_output_value', e('cast', final, dtype=dt),
                        ('row_max', 'row_sum'), ('out_local',), domains=('threads',),
                        dest_indices=(c(0),), role='row_max + log(row_sum), cast to public storage')
        store = a.move('logsumexp_output_store', 'out_local', 'y', SIZE[dt], (),
                       dest_indices=(s('bx'),), role='one scalar output per row')
        roots.extend((output, a.node('logsumexp_thread0_store', 'if', children=(store,),
                                     condition=e('eq', s('tx'), c(0), dtype='bool'),
                                     semantic_role='only tx0 publishes the row scalar')))
    else:
        if family == 'softmax':
            post = a.math('softmax_inverse_sum', e('div', c(1.0, 'fp32'), a.load('row_sum'), dtype='fp32'),
                          ('row_sum',), ('inv_sum',), domains=('threads',), dest_indices=(c(0),),
                          role='source FP32 reciprocal of online sum')
        else:
            post = a.math('log_softmax_log_sum', e('log', a.load('row_sum'), dtype='fp32'),
                          ('row_sum',), ('log_sum',), domains=('threads',), dest_indices=(c(0),),
                          role='source FP32 natural logarithm of online sum')
        roots.append(post)
        output_scope = a.scope('output_tile_scope', 'root', 'loop')
        a.sym('t_1', 'i64', output_scope, 'loop')
        output_domain = a.domain('output_tiles', output_scope, 'serial', 't_1', tiles,
                                 'output_tile_loop', 'actual second traversal of the source row')
        a.sym('i_3', 'i64', output_scope, 'lane')
        a.domain('output_copy_groups', output_scope, 'vector', 'i_3', 2,
                 'output_uint4_input_groups', 'two actual 16-byte row rereads per thread/output tile')
        out_load = _copy(rows_access, 'x', 'p2_shared')
        output_body = [a.sync('output_shared_reuse', barriers[10]['line'],
                              (output_domain,), output_scope)]
        reread = physical_move(a, 'output_input_to_shared', 'x', 'p2_shared',
                               out_load['right']['offset'], out_load['left']['offset'],
                               out_load['right']['bytes'],
                               ('threads', 'output_copy_groups', output_domain), output_scope, out_load['line'])
        output_body.append(a.node('output_input_copy_groups', 'vector', output_scope,
                                  children=(reread,), domain='output_copy_groups'))

        held_name = 'p2_shared_local_cast_1'
        read_held = _copy(rows_access, 'p2_shared', held_name)
        a.sym('i_4', 'i64', output_scope, 'lane')
        a.domain('output_local_groups', output_scope, 'vector', 'i_4', 2,
                 'output_shared_read_groups', 'two 16-byte shared-to-private reads')
        read_move = physical_move(a, 'output_shared_to_held', 'p2_shared', held_name,
                                  read_held['right']['offset'], read_held['left']['offset'],
                                  read_held['right']['bytes'],
                                  ('threads', 'output_local_groups', output_domain), output_scope, read_held['line'])
        a.sym('vec_1', 'i64', output_scope, 'lane')
        a.sym('output_lane', 'i64', output_scope, 'lane')
        a.domain('output_vectors', output_scope, 'vector', 'vec_1', 2,
                 'output_half4_math_vectors', 'two four-value FP32 math vectors per staged group')
        a.domain('output_lanes', output_scope, 'vector', 'output_lane', 4,
                 'output_math_lanes', 'one scalar math result per source element')
        local_index = e('add', e('mul', s('vec_1'), c(4)), s('output_lane'))
        linear = e('add', e('mul', s('i_4'), c(8)), local_index)
        input_value = e('cast', a.load(held_name, (local_index,)), dtype='fp32')
        if family == 'softmax':
            output_expr = e('mul', e('exp', e('sub', input_value, a.load('row_max'), dtype='fp32'), dtype='fp32'),
                            a.load('inv_sum'), dtype='fp32')
            math_reads = (held_name, 'row_max', 'inv_sum')
        else:
            output_expr = e('sub', e('sub', input_value, a.load('row_max'), dtype='fp32'),
                            a.load('log_sum'), dtype='fp32')
            math_reads = (held_name, 'row_max', 'log_sum')
        compute = a.math('output_element_value', output_expr, math_reads, ('p2_f32',),
                         domains=('threads', 'output_local_groups', 'output_vectors',
                                  'output_lanes', output_domain), scope=output_scope,
                         dest_indices=(linear,), role='actual second-pass ' + family + ' element formula')
        math_vector = a.node('output_math_vectors', 'vector', output_scope,
                             children=(a.node('output_math_lanes', 'vector', output_scope,
                                              children=(compute,), domain='output_lanes'),),
                             domain='output_vectors')
        output_body.append(a.node('output_shared_read_and_math', 'vector', output_scope,
                                  children=(read_move, math_vector), domain='output_local_groups'))

        a.sym('i_5', 'i64', output_scope, 'lane')
        a.domain('output_cast_groups', output_scope, 'vector', 'i_5', 2,
                 'output_half4_cast_groups', 'two output storage-cast groups')
        a.sym('vec_2', 'i64', output_scope, 'lane')
        a.sym('cast_output_lane', 'i64', output_scope, 'lane')
        a.domain('output_cast_vectors', output_scope, 'vector', 'vec_2', 2,
                 'output_cast_half4_vectors', 'two four-value output conversion vectors')
        a.domain('output_cast_lanes', output_scope, 'vector', 'cast_output_lane', 4,
                 'output_cast_lanes', 'one storage conversion per output scalar')
        out_index = e('add', e('mul', s('i_5'), c(8)),
                      e('add', e('mul', s('vec_2'), c(4)), s('cast_output_lane')))
        cast_to_storage = a.math('output_storage_cast',
                                 e('cast', a.load('p2_f32', (out_index,)), dtype=dt),
                                 ('p2_f32',), ('p2_shared_local_cast_2',),
                                 domains=('threads', 'output_cast_groups', 'output_cast_vectors',
                                          'output_cast_lanes', output_domain), scope=output_scope,
                                 dest_indices=(e('add', e('mul', s('vec_2'), c(4)),
                                                 s('cast_output_lane')),),
                                 role='actual FP32 to output storage cast')
        cast_vector = a.node('output_cast_vectors_vector', 'vector', output_scope,
                             children=(a.node('output_cast_lanes_vector', 'vector', output_scope,
                                              children=(cast_to_storage,), domain='output_cast_lanes'),),
                             domain='output_cast_vectors')
        out_write = _copy(rows_access, 'p2_shared_local_cast_2', 'p2_shared')
        write_move = physical_move(a, 'output_held_to_shared', 'p2_shared_local_cast_2', 'p2_shared',
                                   out_write['right']['offset'], out_write['left']['offset'],
                                   out_write['right']['bytes'],
                                   ('threads', 'output_cast_groups', output_domain), output_scope,
                                   out_write['line'])
        # The archived compiler declares this 8-value private array inside
        # i_5 and immediately publishes it to the matching shared group.
        output_body.append(a.node('output_cast_groups_vector', 'vector', output_scope,
                                  children=(cast_vector, write_move), domain='output_cast_groups'))
        output_body.append(a.sync('output_shared_write_ready', barriers[11]['line'],
                                  (output_domain,), output_scope))

        final_copy = _copy(rows_access, 'p2_shared', 'y')
        a.sym('i_6', 'i64', output_scope, 'lane')
        a.domain('output_store_groups', output_scope, 'vector', 'i_6', 2,
                 'output_global_store_groups', 'two actual 16-byte shared-to-global stores per thread')
        output_store = physical_move(a, 'output_shared_to_global', 'p2_shared', 'y',
                                     final_copy['right']['offset'], final_copy['left']['offset'],
                                     final_copy['right']['bytes'],
                                     ('threads', 'output_store_groups', output_domain), output_scope,
                                     final_copy['line'])
        output_body.append(a.node('output_global_store_groups', 'vector', output_scope,
                                  children=(output_store,), domain='output_store_groups'))
        roots.append(a.node('output_tile_loop', 'for', output_scope,
                            children=tuple(output_body), domain=output_domain))

    source_refs = (a.source_all() + a.src('inputs', '/tensors/x') +
                   a.src('wrapper_view_helper', 'public row view'))
    a.links.append(Alignment('public_core_flatten_restore', 'proved_wrapper_view', source_refs,
                             ('input_to_shared', 'output_shared_to_global') if family != 'logsumexp'
                             else ('input_to_shared', 'logsumexp_output_store'),
                             'Frozen invocation, trailing-axis normalization, contiguous rows_for_axes and family output restoration prove the public/core flatten aliases; x and y have distinct public backing identities.'))
    a.links.append(Alignment('online_reduction_and_native_helpers', 'multi_source_normalization',
                             a.source_all(), tuple(n.id for n in a.nodes),
                             'TIR max/exp/sum order and online row carries, actual MACA private folds/helper calls, and complete LLVM SSA/CFG site groups are pinned by the independent source contract. Source and output tile loops each own native work once; barrier rounds are serial-domain counts, never multiplied by CTA participants.'))
    root = a.node('thread_region', 'parallel', children=tuple(roots), domain='threads')
    return a.finish((root,), 'cooperative_normalization')


def extract(bundle):
    try:
        data, f, native = validate_sources(bundle)
        by, t, m, h, ll, r = data
        a = Assembly(bundle, data)
        ir = assemble(a, f, native)
        ir = replace(ir, schema='ts-c500.execution-ir/1.3',
                     frontend_version='compiled-cooperative-normalization/1', rule_versions=(RULE,))
        from ..normalization_primitives import refine
        ir = refine(ir, by, ll, f)
        validate_ir(ir)
    except UnsupportedSyntax:
        raise
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as ex:
        raise UnsupportedSyntax(type(ex).__name__ + ': ' + str(ex)) from ex
    dt, family = DT[f['dtype']], f['family']
    features = ('closed_TIR_MACA_LLVM_contract', 'public_core_contiguous_view',
                'online_max_exp_sum', 'source_tile_carry', 'two_256_thread_collectives',
                'barrier_rounds_exclude_participants',
                'separate_output_tile_pass' if family != 'logsumexp' else 'single_scalar_row_output',
                'full_native_cfg_retained')
    signature = 'cooperative-normalization:' + family + ':' + dt + ':' + str(f['columns'])
    refs = a.source_all() + a.src('inputs', '/tensors/x') + a.src('wrapper_view_helper', 'public row view')
    semantics = {
        'logsumexp': 'online FP32 stable row maximum and rescaled exponential sum; output max + log(sum)',
        'softmax': 'same online stable row statistics, then a second input traversal exp(x-max)/sum',
        'log_softmax': 'same online stable row statistics, then a second input traversal (x-max)-log(sum)'
    }[family]
    rule = Rule('m2.cooperative_normalization', '1', 'family',
                SupportDomain(TARGET, (COMPILER,), (signature,), (dt,), ('cta',), features),
                (dt,), (dt,), semantics,
                'public input/output flatten views, shared staging offsets, private vector staging and helper workspace lifetime from source artifacts',
                'two 256-thread AllReduce graphs, 10 static stats barriers and optional two-barrier output pass; CTA rounds never multiply threads',
                '16-value private folds, vector conversion groups, source serial tile and optional output serial tile are distinct count domains',
                'source sites, dynamic executions, native collective rounds, scalar work and byte work remain separate',
                refs, 'implemented')
    registry = RuleRegistry()
    registry.register(rule)
    matched = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dt, 'cta', features, refs), 'family')
    if matched.status != 'matched':
        raise UnsupportedSyntax('cooperative normalization rule ' + matched.status + ': ' + repr(matched.reasons))
    receipt = CatalogReceipt('ts-c500.production-rules/3', matched, family, features, (rule,), (),
                             _native_intrinsics(a),
                             ('full compiler artifacts retained as static evidence',
                              'collectives are expanded once; no duplicate macro charge',
                              'public input/output identity and physical shared offsets retained',
                              'synthetic CPU data is not original input, target bit-level math or target latency'))
    return ir, receipt
