# C500 first-stage workflow

Use the project's existing Python environment; no install is needed. From the project root:

```bash
PYTHONDONTWRITEBYTECODE=1 deploy/c500_20261025/run-python TileSight_c500_20261030/tools/c500_workflow.py inventory --output-root run/150Test_TS_predict_20261030 --run-id NEW_UNIQUE_RUN_ID
PYTHONDONTWRITEBYTECODE=1 deploy/c500_20261025/run-python TileSight_c500_20261030/tools/c500_workflow.py extract --output-root run/150Test_TS_predict_20261030 --run-id NEW_UNIQUE_RUN_ID
PYTHONDONTWRITEBYTECODE=1 deploy/c500_20261025/run-python TileSight_c500_20261030/tools/c500_workflow.py audit --stage static --output-root run/150Test_TS_predict_20261030 --run-id NEW_UNIQUE_RUN_ID
PYTHONDONTWRITEBYTECODE=1 deploy/c500_20261025/run-python TileSight_c500_20261030/tools/c500_workflow.py verify --stage evidence --output-root run/150Test_TS_predict_20261030 --run-id NEW_UNIQUE_RUN_ID --deny-original-ts
```

Existing run is `static_20261030_9e91a1e4`. Inventory/extraction refuse reuse. Verification requires the requested run's successful evidence, validates hashes and baseline, then publishes full case-local static packages and the evidence index. A failed verification does not publish another index. No prediction index is created. Exclusions only contain the exclusion record and report.

`--check-original` additionally verifies original TS bytes and Git state. It is mutually exclusive with `--deny-original-ts`; the latter denies access to the source_root recorded in baseline_manifest, including after migration. `tools/verify_relocated.py` exercises full relocated verification. Future stage commands fail explicitly.

Collected source/TIR is parsed lexically/with Python AST only; compiled kernels/shared libraries/pickle are not executed. Byte copies and hashing of `.so`/`.pkl` do not prove executable binary identity with archived mcbin; cache association requires identical device AND host source bytes and the environment-recorded cache scope. Unknown historical header/toolchain hashes stay unknown.

`tools/finalize_static_materials.py` adds case reports and TS-consumption notes, preserving source/scientific JSON. It uses ACTIVE_STAGE1_RUN.txt for this stage's supplemental review. `tools/review_planning_and_freeze.py` records planned-class changes and a package hash manifest. These are evidence archive attestations, never prediction freezes. The main inventory/extract/audit/verify commands take an explicit run id. Supplemental scripts are for this delivery; change their explicit context only for a separately authorized stage.

21 CPU regression tests: `deploy/c500_20261025/run-python TileSight_c500_20261030/tests/c500_prediction/test_evidence.py`. Tests use only static evidence. No formal Program, analyze, GPU, compiler, microbenchmark, target latency or APE work is implemented in this package.

Structured AST/LLVM supplements: `tools/enrich_structured.py` writes `structured_static.json` without changing the initial flat facts. It parses TIR buffer shape/dtype, launch/loop arguments, region direction, stores, math and explicit conversions; symbolic values remain unknown. The collection-time extractor source is preserved in the run for provenance.
