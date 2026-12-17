#!/usr/bin/env python3
"""Predefined reproducibility follow-up; all five batches retained and pooled."""
import importlib.util,json,statistics,fcntl
from pathlib import Path
C=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('measurement',C/'source/measure.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
locks=[]
try:
 for p in [m.R/'gpu.lock',m.R/'run/gemm_maca_pilot_20261019/gpu.lock']:
  f=p.open('r+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
 policy=m.read(C/'HOT_REPLICATION_POLICY.json');assert policy['additional_hot_batches']==3
 assert not(C/'PREDICTION_BATCH_FREEZE.json').exists()
 m.verify_freeze();m.write(C/'HOT_REPLICATION_FREEZE.json',dict(policy_sha256=m.sha(C/'HOT_REPLICATION_POLICY.json'),script_sha256=m.sha(Path(__file__)),measurement_input_sha256=m.sha(C/'MEASUREMENT_INPUT_FREEZE.json')))
 extra=[]
 for i in range(3):
  f=C/f'raw/hot_repeat_{i+1}';m.u.monitored(m.args('hot',f),f,45);row=m.parse(f,'hot',100);extra.append(row);print(json.dumps(row),flush=True)
 m.write(C/'ADDITIONAL_HOT_RESULTS.json',extra)
 original=m.read(C/'RESULTS.json')+m.read(C/'CONFIRMATION.json');allrows=original+extra;budgets={};details={}
 for cache in ['cold','hot']:
  rows=[x for x in allrows if x['cache']==cache];ns=[]
  for r in rows:
   raw=m.read(Path(r['source'])/'mcpti_activity.json');ns.extend(x['end_ns']-x['start_ns']for x in raw['records']if'bmm_transport'in x['name'])
  assert len(ns)==(200 if cache=='cold'else 500)
  med=statistics.median(ns);budgets[cache]=393216/med*1e9
  details[cache]=dict(samples=len(ns),batch_P50_us=[x['p50_us']for x in rows],pooled_P50_us=med/1000,effective_GBps=393216/med,all_rows_retained=True)
 m.write(C/'POOLED_SERVICE_RESULT.json',details)
 m.write(C/'APPLICATION_BUDGETS.json',[dict(name='AB_K1_DISJOINT_384KiB',primary=True,DDR_Bps=budgets['cold'],L2_Bps=budgets['hot'],
  DDR_basis='393216 requested=unique read bytes / all200 cold sample median, disjoint single pass',L2_basis='same393216 bytes / all500 hot sample median, all five batches included',
  no_target_reuse_adjustment=True,target_latency_used=False)])
 m.verify_freeze();assert m.protected()==m.read(C/'PROTECTED_BEFORE.json')
 print(json.dumps(dict(status='replication_complete',pooled=details)),flush=True)
finally:
 for f in reversed(locks):fcntl.flock(f,fcntl.LOCK_UN);f.close()
