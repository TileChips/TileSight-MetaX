"""Replay either C500 frozen space with the active backend on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

CASES = Path(__file__).resolve().parent
LIB = CASES.parent / "TileSight_c500_20261030"
sys.path.insert(0, str(CASES / "_replay"))
sys.path.insert(0, str(LIB))
from sharelib import Bundle, safe_path, sha

BASE = "formal_current378"
REP = "representative198"
ANCHORS = {
    BASE: "05a9190034add4b323aed558e5f1c4fb08c874b32a1cf5060a994c90f0101d68",
    REP: "3d8ca0eb18070c1acefbab3694892504e76ea08968cdf0a2c1b8752459905f7c",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=1)
def baseline():
    bundle = Bundle()
    return bundle, {item["case"]: item for item in bundle.select()}


def index(space):
    if space == REP:
        path = CASES / REP / "index.json"
    else:
        path = CASES / "_replay/indexes/formal_current_index.original.json"
    require(sha(path) == ANCHORS[space], "unexpected index hash")
    data = json.loads(path.read_bytes())
    if space == REP:
        rows = data["cases_by_official_id"]
        require(len(rows) == 198, "invalid representative count")
    else:
        rows = {r["case"]: r for r in data["cases"]}
        require(len(rows) == 378, "invalid baseline count")
    return rows


def checked(path, expected):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    require(hashlib.sha256(raw).hexdigest() == expected, f"hash mismatch: {path}")
    return json.loads(raw)


def restore_base(case, row, folder):
    # Resolve by the original package digest, also for compressed snapshots.
    bundle, by_case = baseline()
    files = bundle.package(by_case[case])["files"]
    require(files["prediction.json"] == row["prediction_sha256"], "prediction binding")
    pred = json.loads(bundle.data(files["prediction.json"]))
    for name in ("program_snapshot.json", "configuration.json"):
        (folder / name).write_bytes(bundle.data(files[name]))
    manifest = dict(program_sha256=files["program_snapshot.json"],
                    configuration_sha256=files["configuration.json"],
                    has_launch_bandwidth=False)
    field = pred.get("prediction_field")
    if field is None:
        field = ("core_launch.total_s" if pred.get("quantity") == "core launch total_s * 1e6"
                 else "core_launch.kernel_body_s")
    target = dict(launch_names=[pred["core_launch"]], prediction_field=field, timing_scope="core")
    return target, manifest, files["analysis_result.json"]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compare(actual, expected, label):
    # Normalize tuple/list and JSON object keys without conflating bool/int/float.
    normalized = json.loads(json.dumps(actual, allow_nan=False))
    require(canonical(normalized) == canonical(expected), f"full {label} mismatch")


def run_one(task):
    space, case, row, output = task
    from tilesight.c500_prediction.backend import load_frozen, run
    from tilesight.modeling.program import perfetto_trace

    with tempfile.TemporaryDirectory() as tmp:
        if space == BASE:
            folder = Path(tmp)
            target, manifest, gold = restore_base(case, row, folder)
        else:
            folder = safe_path(CASES / REP, case)
            target, manifest = row["target"], row["manifest"]
        prepared = load_frozen(folder, target=target, manifest=manifest)
        result = run(prepared)

    for name, module in list(sys.modules.items()):
        if name == "tilesight" or name.startswith("tilesight."):
            require(Path(module.__file__).resolve().is_relative_to(LIB / "tilesight"),
                    f"foreign TS module: {name}")
    if space == BASE:
        expected = json.loads(baseline()[0].data(gold))
    else:
        checked(folder / "prediction.json", row["prediction_sha256"])
        expected = checked(folder / "analysis_result.json.gz", row["analysis_sha256"])
        if row["perfetto_sha256"]:
            compare(perfetto_trace(result.analysis),
                    checked(folder / "perfetto.json.gz", row["perfetto_sha256"]), "timeline")
    snapshot = result.analysis.to_snapshot()
    compare(snapshot, expected, "AnalysisResult")
    require(result.prediction_field == target["prediction_field"], "prediction field mismatch")
    require(result.prediction_us == row["prediction_us"],
            f"prediction mismatch: {result.prediction_us} vs {row['prediction_us']}")
    p50 = row["measurement_core_P50_us"] if space == BASE else row["p50_us"]
    summary = dict(case=case, space=space, prediction_us=result.prediction_us,
                   p50_us=p50, ape_percent=100 * abs(result.prediction_us - p50) / p50,
                   full_analysis_equal=True, launches=len(result.launches), **target)
    if output:
        dst = safe_path(output / space, case)
        dst.mkdir(parents=True, exist_ok=False)
        (dst / "analysis_result.json").write_text(json.dumps(snapshot, allow_nan=False))
        (dst / "prediction.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--space", choices=(BASE, REP, "both"), default="both")
    select = cli.add_mutually_exclusive_group(required=True)
    select.add_argument("--case", help="exact baseline directory name or official representative ID")
    select.add_argument("--all", action="store_true")
    cli.add_argument("--jobs", type=int, choices=range(1, 17), default=4)
    cli.add_argument("--output", type=Path, help="new directory outside the delivery tree")
    args = cli.parse_args()
    spaces = [BASE, REP] if args.space == "both" else [args.space]
    if args.case and len(spaces) != 1:
        cli.error("select one --space for --case")
    tasks = []
    for space in spaces:
        rows = index(space)
        if args.case and args.case not in rows:
            cli.error("unknown case in " + space)
        tasks.extend((space, k, v, args.output) for k, v in rows.items() if args.all or k == args.case)
    if args.output:
        if args.output.resolve().is_relative_to(CASES.parent):
            cli.error("--output must be outside the delivery tree")
        args.output.mkdir(parents=True, exist_ok=False)
    results = []
    failed = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = [(task, pool.submit(run_one, task)) for task in tasks]
        for (space, case, _, _), future in pending:
            try:
                item = future.result()
            except Exception as exc:
                failed += 1
                print(json.dumps(dict(space=space, case=case, error=str(exc))), file=sys.stderr, flush=True)
                continue
            results.append(item)
            if args.case:
                print(json.dumps(item, ensure_ascii=False))
    for space in spaces:
        group = [r for r in results if r["space"] == space]
        print(json.dumps(dict(space=space, planned=sum(t[0] == space for t in tasks),
                              passed=len(group), launches=sum(r["launches"] for r in group),
                              mape_percent=math.fsum(r["ape_percent"] for r in group) / len(group)
                              if group else None)))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
