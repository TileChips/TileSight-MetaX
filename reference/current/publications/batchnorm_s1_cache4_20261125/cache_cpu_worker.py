"""Prepare and run the four original-only BatchNorm programs on frozen TS."""
import argparse
import ast
from dataclasses import asdict, replace
from difflib import unified_diff
from hashlib import sha256
import json
import math
import operator
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bandwidth_cpu_worker import canonical, check_inputs, configuration, isolate, load_module, read, sha, write


MACA = 'static_evidence/evidence/compilation/compile_00/compile_input.maca'
LLVM = 'static_evidence/ir/compile_00/kernel.ll'
ACTUAL_CONFIG = 'static_evidence/evidence/actual_configuration.json'
ORIGINAL_CONFIG = 'direction2_configuration.original.json'
ORIGINAL_PROGRAM = 'direction2_program.original.py'


def address_expression(expr, symbols):
    if expr['op'] == 'const':
        return expr['value']
    if expr['op'] == 'symbol':
        return symbols[expr['symbol']]
    operations = {'add': operator.add, 'mul': operator.mul, 'floordiv': operator.floordiv, 'mod': operator.mod}
    return operations[expr['op']](*(address_expression(arg, symbols) for arg in expr['args']))


def compile_evidence(base, original, case):
    import numpy as np

    is_forward = case.startswith('093_batch_norm_fwd_')
    pairs = {'x': ('load_reduction_input', 'load_output_input')} if is_forward else {
        'x': ('load_reduction_x', 'load_output_x'),
        'grad_out': ('load_reduction_grad_out', 'load_output_grad_out'),
    }
    launch, = original.launches
    resources = read(base / ACTUAL_CONFIG)['resources']
    assert [resources['grid_' + axis] for axis in 'xyz'] == [64, 1, 1]
    assert [resources['block_' + axis] for axis in 'xyz'] == [128, 1, 1]
    assert dict((axis.name, axis.extent) for axis in launch.work_axes) == {'bx': 64, 'by': 1, 'bz': 1}
    assert launch.threads == 128
    loops = {loop.loop_id: loop.trip_count for loop in launch.loops()}
    read_loop = 'input_reduction_tile_loop' if is_forward else 'reduction_tile_loop'
    assert loops[read_loop] == loops['output_tile_loop'] == 64

    source = (base / MACA).read_text()
    loop_positions = [m.start() for m in re.finditer(r'for \(int l_tile(?:_1)? = 0; l_tile(?:_1)? < 64; \+\+l_tile(?:_1)?\)', source)]
    assert len(loop_positions) == 2
    llvm = (base / LLVM).read_text()
    assert re.search(r'\bdefine\b[^\n]*@' + re.escape(launch.name) + r'\(', llvm)
    source_formula = '(k >> 3)*65536 + bx*1024 + (k & 7)*128 + tx' if is_forward else 'bx*8192 + k*128 + tx'
    formula_ast = ast.dump(ast.parse(source_formula, mode='eval'))
    bx = np.arange(64, dtype=np.int64)[:, None, None]
    tile = np.arange(64, dtype=np.int64)[None, :, None]
    thread = np.arange(128, dtype=np.int64)[None, None, :]
    if is_forward:
        physical = (tile // 8) * 65536 + bx * 1024 + (tile % 8) * 128 + thread
    else:
        physical = bx * 8192 + tile * 128 + thread
    assert np.array_equal(np.sort(physical.ravel()), np.arange(64 * 64 * 128))
    assert np.all(physical[:, :, 0] % 128 == 0)
    sites = {site.op.op_id: site for site in original.op_sites()}
    accesses, proofs = {}, {}
    dtype = 'half_t' if case.endswith('_d1') else 'bfloat16_t'
    for tensor, nodes in pairs.items():
        assert re.search(rf'const {dtype}\* __restrict__ {tensor}\b', source)
        refs = list(re.finditer(rf'\b{tensor}\[([^\]\n]+)\]', source))
        assert len(refs) == 2 and loop_positions[0] < refs[0].start() < loop_positions[1] < refs[1].start()
        lines = []
        for index, ref in enumerate(refs):
            expr = ref[1].replace('(int)', '').replace('blockIdx.x', 'bx').replace('threadIdx.x', 'tx')
            expr = re.sub(r'\bl_tile(?:_1)?\b', 'k', expr)
            assert ast.dump(ast.parse(expr, mode='eval')) == formula_ast, (case, tensor, expr)
            op_id = nodes[index]
            loop_id, symbol = (read_loop, 'k_reduce') if index == 0 else ('output_tile_loop', 'k_output')
            site = sites[op_id]
            assert site.chain == ((loop_id, 'body'),) and not site.in_pipeline
            address = json.loads(dict(site.op.metadata)['source_address'])
            assert address['buffer'] == tensor and address['space'] == 'global'
            env = {'bx': bx, 'tx': thread, symbol: tile}
            assert address_expression(address['mask'], env) is True
            offsets = address_expression(address['byte_offset'], env)
            assert np.array_equal(offsets, physical * 2), (case, site.path)
            accesses[op_id] = dict(tensor=tensor, loop_id=loop_id, threads=128, ctas=64, tiles=64, bytes=256)
            lines.append(source.count('\n', 0, ref.start()) + 1)
        proofs[tensor] = dict(maca_lines=lines, load_nodes=nodes, element_offset=source_formula,
                              unique_tiles=4096, source_elements_per_pass=524288, payload_bytes_per_pass=1048576)
    return accesses, dict(status='pass', case=case, kernel=launch.name, threads=128, grid=[64, 1, 1],
                          maca=dict(path=MACA, sha256=sha(base / MACA)),
                          llvm=dict(path=LLVM, sha256=sha(base / LLVM)),
                          actual_configuration=dict(path=ACTUAL_CONFIG, sha256=sha(base / ACTUAL_CONFIG)),
                          tensors=proofs, all_lane_byte_offsets_verified=True,
                          cache_scope='selected paired reads within one core launch; no new other-array cache events')


def load_program_inputs(base):
    from tilesight import program_to_snapshot

    profile = load_module(base / 'code/ts/tools/c500_profile.py', 'frozen_c500_profile')
    arch, _ = profile.load_c500()
    config = read(base / ORIGINAL_CONFIG)
    options, context = configuration(config, arch)
    original = load_module(base / ORIGINAL_PROGRAM, 'direction2_program').build_program()
    assert canonical(program_to_snapshot(original)) == canonical(read(base / 'direction2_program_snapshot.original.json'))
    return arch, config, options, context, original


def prepare(base):
    from tilesight import program_to_snapshot
    from cache_program import attach_batchnorm_reads

    arch, original_config, options, context, original = load_program_inputs(base)
    budget = read(base / 'context_bandwidth.json')
    case = budget['case']
    util = dict(context.max_util)
    assert options.cache == 'none' and budget['lookup_group'] == 'ap64_t128'
    assert budget['active_AP'] == 64 and budget['threads_per_CTA'] == 128 and budget['residency'] == 1
    for level in ('ddr', 'l2'):
        assert util[level] == budget['util'][level] == budget['total_budget_Bps'][level] / getattr(arch, level + '_bandwidth')
    accesses, proof = compile_evidence(base, original, case)
    paths = {site.path: site.op.op_id for site in original.op_sites() if site.op.op_id in accesses}
    assumptions = dict(context.traffic_assumptions)
    for path, op_id in paths.items():
        amount = accesses[op_id]['bytes']
        traffic = assumptions[path].traffic
        assert traffic.ddr_read_bytes == traffic.l2_read_request_bytes == amount
        assert traffic.ddr_write_bytes == traffic.l2_write_request_bytes == 0
    kept = tuple((path, value) for path, value in context.traffic_assumptions if path not in paths)
    new_context = replace(context, traffic_assumptions=kept)
    new_options = replace(options, cache='trace')
    new_config = dict(options=asdict(new_options), context=asdict(new_context),
                      options_canonical=new_options.canonical(), context_canonical=new_context.canonical(),
                      architecture=original_config['architecture'])
    configuration(new_config, arch)
    program = attach_batchnorm_reads(original, accesses)
    new_sites = {site.path: site.op for site in program.op_sites()}
    for site in original.op_sites():
        op = new_sites[site.path]
        if site.path in paths:
            assert replace(op, access=None, bytes=site.op.bytes) == site.op
        else:
            assert op == site.op
    original_source = (base / ORIGINAL_PROGRAM).read_text()
    patch = (base / 'cache_program.py').read_text()
    # The old build_program and build_variant call _build, so both use the same wrapper.
    exported_source = original_source + '\n' + patch + '\n\n_direction2_build = _build\n\n' + (
        'def _build():\n    return attach_batchnorm_reads(_direction2_build(), ' + repr(accesses) + ')\n'
    )
    (base / 'program.py').write_text(exported_source)
    (base / 'program_diff.patch').write_text(''.join(unified_diff(
        original_source.splitlines(keepends=True), exported_source.splitlines(keepends=True),
        fromfile=ORIGINAL_PROGRAM, tofile='program.py',
    )))
    rebuilt = load_module(base / 'program.py', 'cached_program')
    assert canonical(program_to_snapshot(rebuilt.build_program())) == canonical(program_to_snapshot(program))
    assert canonical(program_to_snapshot(rebuilt.build_variant())) == canonical(program_to_snapshot(program))
    write(base / 'program_snapshot.json', program_to_snapshot(program))
    write(base / 'configuration.json', new_config)
    write(base / 'cache_plan.json', dict(rule='c500.batchnorm-s1.paired-reads-cache/1', case=case,
                                        accesses=accesses, removed_traffic_assumptions=sorted(paths),
                                        cache='trace', original_only=True, target_latency_used=False))
    write(base / 'cache_channel_audit.json', {**proof, 'unchanged_ops': len(new_sites) - len(paths),
                                            'paired_read_ops': len(paths), 'unchanged_max_util': util})


def audit_analysis(baseline, candidate, plan):
    old_ops, new_ops = dict(baseline['ops']), dict(candidate['ops'])
    assert old_ops.keys() == new_ops.keys()
    paths = set(plan['removed_traffic_assumptions'])
    for path, old_op in old_ops.items():
        new_op = new_ops[path]
        for field in ('count', 'kind', 'executed_bytes', 'executed_flops'):
            assert old_op[field] == new_op[field], (path, field)
        if path not in paths:
            assert old_op['traffic_total'] == new_op['traffic_total'], path
            for before, after in zip(old_op['cost_groups'], new_op['cost_groups'], strict=True):
                # The identifier hashes the full binding Context and changes for all ops.
                key = {name: after['key'][name] for name in before['key'] if name != 'binding_context_id'}
                key['binding_context_id'] = before['key']['binding_context_id']
                assert before == {**after, 'key': key}, path
    cache, = candidate['cache']
    assert not baseline['cache']
    assert cache['exact'] and cache['backend'] == 'program-explicit-trace-v1'
    assert {row['op_path'] for row in cache['per_access']} == paths
    rows = []
    for report in cache['per_access']:
        path = report['op_path']
        assert report['request_count'] == 4096 and report['mode'] == 'read'
        traffic = report['traffic_per_request']
        assert traffic['l2_read_request_bytes'] == 256.0
        assert math.isclose(traffic['ddr_read_bytes'], 256.0 * report['ddr_miss_rate'], abs_tol=1e-12)
        if 'output_tile_loop/' in path:
            assert report['l2_served_rate'] > 0.9999
        else:
            assert report['ddr_miss_rate'] == 1 and traffic['ddr_read_bytes'] == 256
        rows.append(dict(op_path=path, tensor=report['tensor'], requests=report['request_count'],
                         l2_served_rate=report['l2_served_rate'], ddr_miss_rate=report['ddr_miss_rate'],
                         logical_read_bytes=4096 * 256, ddr_read_bytes=4096 * traffic['ddr_read_bytes']))
    return rows


def evaluate(base, output, pin):
    freeze = check_inputs(base, pin)
    isolate(base, output)
    import tilesight
    from tilesight import analyze, program_to_snapshot
    from tilesight.modeling.program import perfetto_trace

    assert Path(tilesight.__file__).resolve().is_relative_to(base / 'code/ts')
    arch, _, old_options, old_context, original = load_program_inputs(base)
    plan = read(base / 'cache_plan.json')
    options, context = configuration(read(base / 'configuration.json'), arch)
    assert options == replace(old_options, cache='trace')
    kept = tuple((path, item) for path, item in old_context.traffic_assumptions
                 if path not in plan['removed_traffic_assumptions'])
    assert context == replace(old_context, traffic_assumptions=kept)
    program = load_module(base / 'program.py', 'cache_program_export').build_program()
    assert canonical(program_to_snapshot(program)) == canonical(read(base / 'program_snapshot.json'))
    baseline = analyze(original, arch, options=old_options, context=old_context).to_snapshot()
    assert sha256(canonical(baseline)).hexdigest() == freeze['direction2_analysis_canonical_sha256']
    result = analyze(program, arch, options=options, context=context)
    snapshot = result.to_snapshot()
    launch, result_launch = next(iter(result.launches.items()))
    old_launch, new_launch = dict(baseline['launches'])[launch], dict(snapshot['launches'])[launch]
    for field, size in (('active_sms', 64), ('residency', 1), ('work_units', 64)):
        assert old_launch[field] == new_launch[field] == size
    proof = audit_analysis(baseline, snapshot, plan)
    prediction = dict(schema='ts-c500.batchnorm-s1-cache-prediction/1', case=plan['case'], core_launch=launch,
                      kernel_body_us=result_launch.kernel_body_s * 1e6, experiment=plan['rule'],
                      prediction_uses_measured_latency=False)
    write(output / 'analysis_result.json', snapshot)
    write(output / 'perfetto.json', perfetto_trace(result))
    write(output / 'prediction.json', prediction)
    write(output / 'cache_audit_result.json', dict(status='pass', control_analysis_identical=True,
          exact_tile_trace=True, rates_are_model_predictions=True,
          unchanged_other_op_cost_groups_excluding_context_id=True, reads=proof))
    print(plan['case'], prediction['kernel_body_us'], [(row['tensor'], row['l2_served_rate']) for row in proof], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'evaluate'))
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--input-sha256')
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    sys.path.insert(0, str(base / 'code/ts'))
    if args.mode == 'prepare':
        prepare(base)
    else:
        evaluate(base, args.output.resolve(strict=True), args.input_sha256)


if __name__ == '__main__':
    main()
