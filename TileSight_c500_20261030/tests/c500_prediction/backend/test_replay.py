"""Source-tree CPU replay tests. Fixtures need neither a compiler nor a case archive."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import tilesight as ts
from tilesight.c500_prediction.backend import load_frozen, run
from tilesight.c500_prediction.backend.profiles import load_c500


def _write(path, obj):
    path.write_text(json.dumps(obj))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(folder, *, schedule=False):
    arch, _ = load_c500()
    access = ts.TileAccess("X", ts.Projection(("i",)), (64,), 2)
    ops = tuple(ts.Load(n, "global", "smem", "ldst", access=access, actor="compute")
                for n in ("first", "second"))
    launches = tuple(ts.Launch(n, ts.Sequence(ops), (ts.WorkAxis("i", 4),))
                     for n in ("a", "b"))
    program = ts.Program(launches, (ts.LaunchEdge("a", "b", 1e-5),))
    options = ts.Options(cache="trace", kernel_launch_s=0.0,
                         resident_sharing="r7_interleaved" if schedule else "equal_share")
    context = ts.Context(max_util={"ddr": 0.75, "l2": 0.66, "smem": 0.8},
                         residency_overrides={"a": 2, "b": 1} if schedule else {})
    if schedule:
        program = ts.prepare_r7_program(program, arch, options=options, context=context)
    config = dict(architecture=vars(arch), options=asdict(options), context=asdict(context),
                  options_canonical=options.canonical(), context_canonical=context.canonical(),
                  launch_bandwidth={} if schedule else {
                      "b": {"key": [4, 128], "ddr": 0.01, "l2": 0.02}})
    return dict(program_sha256=_write(folder/"program_snapshot.json", ts.program_to_snapshot(program)),
                configuration_sha256=_write(folder/"configuration.json", config),
                has_launch_bandwidth=True)


def _change(folder, fn, file="configuration.json"):
    path = folder/file
    data = json.loads(path.read_bytes())
    fn(data)
    _write(path, data)


def target(field="sum_generated_launch.total_s", scope="generated", names=("a", "b")):
    return dict(prediction_field=field, timing_scope=scope, launch_names=names)


def test_one_analysis_preserves_edges_binding_scope_and_base(tmp_path):
    manifest = _inputs(tmp_path)
    p = load_frozen(tmp_path, manifest=manifest, target=target())
    assert p.provenance["manifest_verified"]
    with patch.object(ts, "analyze", wraps=ts.analyze) as analyze:
        r = run(p)
        analyze.assert_called_once()
    base = ts.analyze(p.program, p.arch, options=p.options, context=p.context)
    assert r.analysis.launches["a"] == base.launches["a"]
    assert r.analysis.launches["b"].kernel_body_s > base.launches["b"].kernel_body_s
    assert dict(p.context.max_util) == {"ddr": 0.75, "l2": 0.66, "smem": 0.8}
    assert r.launches["b"]["bandwidth_key"] == (4, 128)
    assert r.prediction_us == math.fsum(l.total_s * 1e6 for l in r.analysis.launches.values())
    assert r.analysis.program.total_s * 1e6 == pytest.approx(r.prediction_us + 10)
    assert r.analysis.to_snapshot() == run(p).analysis.to_snapshot()
    assert not r.diagnostics and r.prepared is p
    with pytest.raises(TypeError):
        p.launch_decisions[1].bandwidth["ddr"] = 0.4


def test_legacy_missing_and_empty_budgets(tmp_path):
    _inputs(tmp_path)
    snapshots = []
    for empty in (True, False):
        _change(tmp_path, lambda c: c.update(launch_bandwidth={}) if empty else c.pop("launch_bandwidth"))
        with patch.object(ts, "analyze", wraps=ts.analyze) as analyze:
            r = run(load_frozen(tmp_path))
            assert analyze.call_args.kwargs["context_for_launch"] is None
        assert r.diagnostics and r.prediction_us is None and r.prediction_field is None
        snapshots.append(r.analysis.to_snapshot())
    assert snapshots[0] == snapshots[1]


def test_r7_no_replanning_or_inferred_eligibility(tmp_path):
    manifest = _inputs(tmp_path, schedule=True)
    with patch.object(ts, "prepare_r7_program", side_effect=AssertionError):
        p = load_frozen(tmp_path, manifest=manifest)
        r = run(p)
    assert all(l.has_plan and l.r7_eligible is None for l in p.launch_decisions)
    assert [l.selected_limit for l in p.launch_decisions] == [2, 1]
    assert [r.launches[k]["pricing_residency"] for k in ("a","b")] == [1, 1]
    _change(tmp_path, lambda s: s["launches"][0].pop("cta_schedule"), "program_snapshot.json")
    with pytest.raises(ValueError, match="cta_schedule"):
        load_frozen(tmp_path)


@pytest.mark.parametrize("mutation,reason", [
    (lambda c: c["launch_bandwidth"].update(z={}), "unknown launch"),
    (lambda c: c["launch_bandwidth"]["b"].update(key=[4, 64]), "threads"),
    (lambda c: c["launch_bandwidth"]["b"].update(key=[3, 128]), "differs from TS"),
    (lambda c: c["launch_bandwidth"]["b"].update(ddr=True), "ddr"),
    (lambda c: c["launch_bandwidth"]["b"].update(l2=0), "l2"),
    (lambda c: c["launch_bandwidth"]["b"].update(ddr=1.1), "ddr"),
    (lambda c: c["launch_bandwidth"]["b"].update(ddr=float("nan")), "ddr"),
    (lambda c: c["architecture"].update(sm_count=99), "architecture"),
    (lambda c: c["options_canonical"].update(kernel_launch_s=False), "canonical"),
    (lambda c: c["options"].update(kernel_launch_s=1e-5), "canonical"),
    (lambda c: c["context_canonical"].update(label="changed"), "canonical"),
])
def test_corrupt_inputs(tmp_path, mutation, reason):
    _inputs(tmp_path)
    _change(tmp_path, mutation)
    with pytest.raises(ValueError, match=reason):
        run(load_frozen(tmp_path))


def test_manifest_detects_loss_and_drift(tmp_path):
    manifest = _inputs(tmp_path)
    for key in ("program_sha256", "configuration_sha256", "architecture_sha256",
                "microbenchmark_sha256", "defaults_sha256", "has_launch_bandwidth"):
        with pytest.raises(ValueError):
            load_frozen(tmp_path, manifest={**manifest, key: False})
    _change(tmp_path, lambda c: c.pop("launch_bandwidth"))
    with pytest.raises(ValueError, match="SHA256"):
        load_frozen(tmp_path, manifest=manifest)


def test_stale_prepared(tmp_path):
    _inputs(tmp_path)
    p = load_frozen(tmp_path)
    with pytest.raises(ValueError, match="order"):
        run(replace(p, launch_decisions=p.launch_decisions[::-1]))
    with pytest.raises(ValueError, match="changed"):
        run(replace(p, options=replace(p.options, kernel_launch_s=2e-6)))
    p.arch.freq *= 0.5
    with pytest.raises(ValueError, match="changed"):
        run(p)


@pytest.mark.parametrize("invalid", [
    target(names=()), target(names=("b", "a")), target(names=("a", "a")), target(names=("z",)),
    target("core_launch.total_s", "core"), target(scope="public_device"),
    target("sum_public_device_launch.total_s", "public_device", ("b",)),
    target("other", "core"), dict(target(), p50_us=1),
])
def test_invalid_target(tmp_path, invalid):
    _inputs(tmp_path)
    with pytest.raises(ValueError, match="target"):
        load_frozen(tmp_path, target=invalid)


def test_legacy_cli(tmp_path):
    _inputs(tmp_path)
    out = tmp_path / "new"
    cli = Path(__file__).resolve().parents[3] / "tools/replay_c500_frozen.py"
    args = [sys.executable, "-IB", str(cli), str(tmp_path), str(out)]
    result = subprocess.run(args, check=True, cwd=tmp_path, capture_output=True)
    expected = run(load_frozen(tmp_path)).analysis
    assert json.loads((out/"analysis_result.json").read_bytes()) == json.loads(json.dumps(expected.to_snapshot()))
    actual = json.loads(result.stdout)
    assert actual["total_us"] == expected.program.total_s * 1e6
    assert actual["launches"]["b"]["kernel_body_us"] == expected.launches["b"].kernel_body_s * 1e6
    assert json.loads((out/"prediction.json").read_bytes()) == actual
    assert (out/"perfetto.json").is_file()
    assert subprocess.run(args, cwd=tmp_path, capture_output=True).returncode != 0
