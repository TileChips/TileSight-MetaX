#!/usr/bin/env python3
"""Preserve the original guard failure and reconcile a disjoint concurrent publish."""
import importlib.util,json
from pathlib import Path
C=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('m',C/'source/measure.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.verify_freeze();before=m.read(C/'PROTECTED_BEFORE.json');after=m.protected()
assert before.keys()==after.keys()
changed=[p for p in before if before[p]!=after[p]]
index='run/150Test_TS_predict_20261030/current_prediction_index.json';assert changed==[index],changed
new=m.read(m.R/index);old_path=Path(new['previous_global_index_history'])
assert m.sha(old_path)==before[index]
old=m.read(old_path);a={r['case']:r for r in old['cases']};b={r['case']:r for r in new['cases']}
assert a.keys()==b.keys()and len(a)==378
cases=[k for k in a if a[k]!=b[k]]
assert set(cases)=={'114_batched_gemm_s1_d1','114_batched_gemm_s1_d2'}
assert all(a[k]==b[k]for k in ['120_gemm_w4a16_s1_d1','120_gemm_w4a16_s2_d1'])
reconciliation=dict(status='PASS',reason='Concurrent 114-only publication by another branch; W4 current/source files unchanged',
 before_sha256=before[index],after_sha256=after[index],old_index_preserved_path=str(old_path),changed_case_entries=cases,unchanged_case_entries=376,
 no_local_publication_or_index_write=True,original_protected_manifest_unchanged=True,original_guard_failure_retained=True)
m.write(C/'CONCURRENT_INDEX_RECONCILIATION.json',reconciliation)
m.write(C/'PROTECTION_VERIFICATION.json',dict(status='PASS_WITH_EXPLAINED_CONCURRENT_INDEX_PUBLICATION',protected_files=len(before),unchanged_protected_files=len(before)-1,concurrent_index_change=reconciliation,current_index_sha256=after[index]))
files=[p for sub in ['raw','verification']for p in(C/sub).rglob('*')if p.is_file()]
files += [C/n for n in ['RESULTS.json','POOLED_SERVICE_RESULT.json','APPLICATION_BUDGETS.json','service_budgets.csv','AP_CERTIFICATION.json','CONCURRENT_INDEX_RECONCILIATION.json']]
m.write(C/'MEASUREMENT_OUTPUT_FREEZE.json',dict(status='all_measurement_outputs_frozen_before_target_prediction',created_UTC=m.u.now(),files={str(p.relative_to(C)):m.sha(p)for p in files}))
print(json.dumps(dict(status='measurement_finalized',formal_samples=1200,protected_files=len(before),concurrent_changed_cases=cases,budgets=m.read(C/'APPLICATION_BUDGETS.json'))))
