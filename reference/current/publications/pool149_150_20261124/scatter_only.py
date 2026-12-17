"""Freeze and evaluate the Pool149 scatter-only model with the archived TS API."""
from dataclasses import asdict, replace
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
import sys


SCIENCE = ('analysis_result.json', 'prediction.json', 'perfetto.json')
INPUTS = ('program_snapshot.json', 'configuration.json', 'program.py', 'dependency_locations.json',
          'scatter_only.py', 'simplification_audit.json')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
        handle.write('\n')


def nodes(value, kind):
    """Walk serialized regions and keep their original order."""
    if isinstance(value, dict):
        if value.get('type') == kind:
            yield value
        for child in value.values():
            yield from nodes(child, kind)
    elif isinstance(value, list):
        for child in value:
            yield from nodes(child, kind)


def model(base):
    code = (base / 'code').resolve(strict=True)
    helper = runpy.run_path(str(code / 'configuration_reader.py'))
    sys.meta_path.insert(0, helper['CPUOnlyImports']())
    sys.path.insert(0, str(code / 'ts'))
    import tilesight

    assert Path(tilesight.__file__).resolve().is_relative_to(code / 'ts')
    profile = helper['load_module'](code / 'ts/tools/c500_profile.py', 'frozen_pool149_profile')
    arch, _ = profile.load_c500()
    return tilesight, arch, helper


def prepare(base):
    deps = read(base / 'dependency_locations.json')
    reference = Path(deps['compiler_and_measurement_anchor'])
    tilesight, arch, helper = model(base)
    snapshot = read(reference / 'program_snapshot.json')
    original_loads = list(nodes(snapshot, 'Load'))
    removed = []
    for pipe in nodes(snapshot, 'Pipeline'):
        entries = pipe['carries']
        for entry in entries:
            source, target = entry['source'], entry['target']
            assert source['kind'] == 'done' and target['kind'] == 'start'
            assert source['op_id'] == target['op_id'] and source['op_id'].startswith('ordered_fadd')
            assert entry['distance'] == 1 and entry['storage'] == 'sum_val'
        removed.extend(entries)
        pipe['carries'] = []
    assert len(removed) == (1 if '_s1_' in deps['case'] else 2)
    program = tilesight.program_from_snapshot(snapshot)
    assert helper['canonical'](tilesight.program_to_snapshot(program)) == helper['canonical'](snapshot)
    assert original_loads == list(nodes(snapshot, 'Load'))

    old_config = read(reference / 'configuration.json')
    options, context = helper['configuration'](old_config, arch)
    capacities = options.throughput_fallback.explicit_capacities
    removed_capacity, = [entry for entry in capacities if entry[0] == 'cuda.fp32.add']
    fallback = replace(options.throughput_fallback, explicit_capacities=tuple(
        entry for entry in capacities if entry != removed_capacity
    ))
    simplified_options = replace(options, throughput_fallback=fallback)
    entries = context.latency_table.entries
    removed_latency, = [entry for entry in entries if (
        entry.kind, entry.engine, entry.dtype, entry.op_class, entry.measured_quantity
    ) == ('compute', 'cuda', 'fp32', 'add', 'completion_latency')]
    latency_table = replace(context.latency_table, entries=tuple(entry for entry in entries if entry != removed_latency))
    simplified_context = replace(context, latency_table=latency_table)
    config = dict(architecture=vars(arch), options=asdict(simplified_options), context=asdict(simplified_context),
                  options_canonical=simplified_options.canonical(), context_canonical=simplified_context.canonical())
    assert helper['configuration'](config, arch) == (simplified_options, simplified_context)
    assert config['architecture']['fp32_cuda_core_flops'] == old_config['architecture']['fp32_cuda_core_flops']
    write(base / 'program_snapshot.json', snapshot)
    write(base / 'configuration.json', config)
    write(base / 'simplification_audit.json', dict(
        case=deps['case'], original_execution_ir_sha256=deps['reference_sha256']['execution_ir.json'],
        removed_program_carries=removed, removed_explicit_capacity=removed_capacity,
        removed_add_latency_entry=asdict(removed_latency),
        default_fp32_cuda_core_flops=arch.fp32_cuda_core_flops,
        loads=[dict(op_id=node['op_id'], bytes=node['bytes'], timing=node['timing']) for node in original_loads],
        scope='Remove the cross-iteration Add constraint from the prediction schedule. The source IR documents the actual accumulation dependence.',
    ))
    write(base / 'input_freeze.json', dict(
        local={name: sha(base / name) for name in INPUTS},
        read_only_dependency_archive=str(Path(deps['stable_version_anchor']) / 'archive_freeze.json'),
        dependency_archive_sha256=deps['source_archive_freeze_sha256'],
        published_index_sha256=deps['published_index_sha256'],
    ))


def check_inputs(base, pin):
    freeze_path = base / 'input_freeze.json'
    assert sha(freeze_path) == pin
    freeze = read(freeze_path)
    assert set(freeze['local']) == set(INPUTS)
    for name, digest in freeze['local'].items():
        assert sha(base / name) == digest, name
    assert sha(freeze['read_only_dependency_archive']) == freeze['dependency_archive_sha256']
    deps = read(base / 'dependency_locations.json')
    archive = Path(deps['stable_version_anchor'])
    assert (base / 'code').resolve(strict=True) == (archive / 'code').resolve(strict=True)
    for name, digest in deps['verified_code_files'].items():
        assert sha(archive / name) == digest, name
    reference = Path(deps['compiler_and_measurement_anchor'])
    for name, digest in deps['reference_sha256'].items():
        assert sha(reference / name) == digest, name
    return deps


def audit_analysis(original, result, arch, context):
    before = original['launches'][0][1]
    after = result['launches'][0][1]
    for field in ('physical_ctas', 'active_sms', 'residency', 'waves', 'tail_work_units', 'traffic_total'):
        assert before[field] == after[field], field
    old_ops, new_ops = dict(original['ops']), dict(result['ops'])
    assert old_ops.keys() == new_ops.keys()
    count = 0
    for path, op in new_ops.items():
        for field in ('count', 'executed_bytes', 'executed_flops', 'traffic_total'):
            assert old_ops[path][field] == op[field], (path, field)
        if not op['op_id'].startswith('ordered_fadd'):
            continue
        for group in op['cost_groups']:
            prov = group['provenance']
            assert any('fp32_cuda_core_flops' in source for source in prov['throughput_sources'])
            assert all('explicit_capacity' not in source for source in prov['throughput_sources'])
            (operation, resource, _, amount, _), = prov['issue_demand']
            assert (operation, resource) == ('add', 'cuda')
            share = arch.fp32_cuda_core_flops / 2 / arch.sm_count * dict(context.max_util)['cuda'] / after['residency']
            assert math.isclose(dict(group['service_s'])['cuda'], amount / share, rel_tol=1e-13)
            count += 1
    assert count


def evaluate(base, output, pin):
    deps = check_inputs(base, pin)
    tilesight, arch, helper = model(base)
    from tilesight.modeling.program import perfetto_trace

    original = read(Path(deps['compiler_and_measurement_anchor']) / 'analysis_result.json')
    options, context = helper['configuration'](read(base / 'configuration.json'), arch)
    snapshot = read(base / 'program_snapshot.json')
    program = helper['load_module'](base / 'program.py', 'scatter_only_program').build_program()
    assert helper['canonical'](tilesight.program_to_snapshot(program)) == helper['canonical'](snapshot)
    result = tilesight.analyze(program, arch, options=options, context=context)
    result_snapshot = result.to_snapshot()
    assert not result_snapshot['diagnostics']['unsupported']
    audit_analysis(original, result_snapshot, arch, context)
    latency = result_snapshot['launches'][0][1]['kernel_body_s'] * 1e6
    write(output / 'analysis_result.json', result_snapshot)
    write(output / 'perfetto.json', perfetto_trace(result))
    write(output / 'prediction.json', dict(case=deps['case'], variant='scatter_only', kernel_body_us=latency,
          model='official TS CPU analyze', target_timing_input=False))
    print(deps['case'], f'{latency:.12f} µs', flush=True)


if __name__ == '__main__':
    purpose, path, *args = sys.argv[1:]
    base = Path(path).resolve(strict=True)
    if purpose == 'prepare':
        prepare(base)
    elif purpose == 'evaluate':
        directory, pin = args
        evaluate(base, Path(directory).resolve(strict=True), pin)
    else:
        raise ValueError(purpose)
