#!/usr/bin/env python3
"""Independent CPU-only checks for disjoint geometry, raw MCPTI and TS reuse."""
import csv,hashlib,json,re,statistics
from pathlib import Path
from decimal import Decimal
C=Path(__file__).resolve().parent;R=C.parents[1];read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_measurement():
 f=read(C/'MEASUREMENT_INPUT_FREEZE.json')
 for p,h in f['files'].items():assert sha(C/p)==h,p
 for p,h in f['external_dependencies'].items():assert sha(p)==h,p
 if(C/'MEASUREMENT_OUTPUT_FREEZE.json').exists():
  for p,h in read(C/'MEASUREMENT_OUTPUT_FREEZE.json')['files'].items():assert sha(C/p)==h,p
 a=[];b=[];seenA=set();seenB=set()
 # Independent row/column enumeration, not the producer's thread/i enumeration.
 for block in range(16):
  A={block*1024+row*16+col for row in range(64)for col in range(8)}
  B=set(range(block*1024,(block+1)*1024))
  assert len(A)==512 and len(B)==1024 and not(A&seenA)and not(B&seenB)
  seenA|=A;seenB|=B;a.extend(A);b.extend(B)
 assert len(a)==len(set(a))==8192 and len(b)==len(set(b))==16384 and (len(a)+len(b))*16==393216
 rows=read(C/'RESULTS.json')+read(C/'CONFIRMATION.json')+read(C/'ADDITIONAL_HOT_RESULTS.json');count=0;pooled={'cold':[],'hot':[]}
 for row in rows:
  d=Path(row['source']);raw=read(d/'mcpti_activity.json');m=read(d/'runtime_metadata.json');t=[x for x in raw['records']if'bmm_transport'in x['name']];pre=[x for x in raw['records']if'bmm_transport'not in x['name']]
  assert len(t)==len(pre)==100 and len(raw['records'])==200 and raw['error']==''and raw['dropped_records']==0
  assert m['numerical_valid']and m['warmup']==500 and m['samples']==100 and not m['diagnostic']and m['A_B_allocations_disjoint']
  assert m['payload_logical_bytes']==m['unique_read_bytes']==393216
  assert all((x['grid_x'],x['grid_y'],x['grid_z'],x['block_x'])==(1,2,8,256)for x in t)
  assert all(x['end_ns']<=y['start_ns']for x,y in zip(pre,t));ns=[x['end_ns']-x['start_ns']for x in t];assert min(ns)>0
  assert row['p50_us']==statistics.median(ns)/1000 and row['effective_read_GBps']==393216/statistics.median(ns)
  with(d/'samples.csv').open()as h:s=list(csv.DictReader(h))
  assert len(s)==100 and all(int(x['duration_ns'])==n for x,n in zip(s,ns));pooled[row['cache']].extend(ns);count+=100
 for row in read(C/'LONG_CONTROLS.json'):
  d=Path(row['source']);raw=read(d/'mcpti_activity.json');m=read(d/'runtime_metadata.json');name='ddr_read_once'if row['kind']=='ddr'else'l2_hot_read';t=[x for x in raw['records']if x['name']==name]
  assert len(t)==100 and raw['error']==''and raw['dropped_records']==0 and m['numerical_valid'];assert row['effective_read_GBps']==row['requested_bytes']/statistics.median([x['end_ns']-x['start_ns']for x in t]);count+=100
 assert count==900 and len(pooled['cold'])==200 and len(pooled['hot'])==500
 summary=read(C/'POOLED_SERVICE_RESULT.json');budget=read(C/'APPLICATION_BUDGETS.json')[0]
 for k,field in [('cold','DDR_Bps'),('hot','L2_Bps')]:
  med=statistics.median(pooled[k]);assert summary[k]['pooled_P50_us']==med/1000 and budget[field]==393216/med*1e9
 cert=read(C/'AP_CERTIFICATION.json');assert cert['actual_active_AP']==16 and cert['atomic_counts']=={'running_after':0,'peak_concurrent_CTAs':16,'entered':16,'completed':16}
 d=C/'verification/placement';cmd=read(d/'command.json');st={k:int(v)for k,v in re.findall(r'stage=(\S+) monotonic_ns=(\d+)',(d/'stderr.log').read_text())};obs=[x for x in cmd['telemetry']if x['start_monotonic_ns']>=st['diagnostic_target:enqueued']+2000000000 and x['end_monotonic_ns']<=st['diagnostic_target:complete']-500000000];assert len(obs)>=3
 for x in obs:
  entries=[]
  for line in x['AP']['stdout'].splitlines():
   m=re.fullmatch(r'dpc\d+\s+((?:\d+\s+){12}\d+)\s*',line.strip())
   if m:entries.extend(map(int,m[1].split()))
  assert len(entries)==104 and sum(v>0 for v in entries)==16
 extra=read(C/'HOT_REPLICATION_FREEZE.json');assert sha(C/'HOT_REPLICATION_POLICY.json')==extra['policy_sha256']and sha(C/'source/repeat_hot.py')==extra['script_sha256']
 for p,h in read(C/'PROTECTED_BEFORE.json').items():assert sha(R/p)==h,p
 return dict(status='PASS',formal_MCPTI_samples=count,cold_samples=200,hot_samples=500,requested_equals_unique_bytes=393216,no_CTA_overlap=True,AP_atomic_witness=16,extra_hot_batches_all_included=True,current_index_sha256=sha(R/'run/150Test_TS_predict_20261030/current_prediction_index.json'))
def verify_prediction():
 batch=read(C/'PREDICTION_BATCH_FREEZE.json');assert len(batch['cases'])==2 and sha(C/'PREDICTION_BATCH_FREEZE.json')==(C/'PREDICTION_BATCH_FREEZE.sha256').read_text().strip()
 for p,h in batch['code'].items():assert sha(C/p)==h
 pairs=0
 for r in read(C/'PREDICTION_OUTPUT_FREEZE.json')['cases']:
  b=Path(r['path']);replay=C/'external_replay'/r['variant']/r['case']
  for n in ['input_freeze.json','output_freeze.json']:
   for p,h in read(b/n)['files'].items():assert sha(b/p)==h
  for n in ['program_snapshot','configuration','analysis_result','prediction','perfetto']:assert sha(b/(n+'.json'))==sha(replay/('replay_'+n+'.json'));pairs+=1
  f=read(b/'context_bandwidth.json');cfg=read(b/'configuration.json');u=dict(cfg['context']['max_util']);arch=cfg['architecture'];assert u['ddr']==f['DDR_Bps']/arch['ddr_bandwidth']and u['l2']==f['L2_Bps']/arch['l2_bandwidth']
 for row in read(C/'COMPARISON2.json'):
  val=float(abs(Decimal(str(row['candidate_us']))/Decimal(str(row['measurement_P50_us']))-1)*100);assert abs(val-row['candidate_APE_percent'])<1e-10
 assert pairs==10
 return dict(status='PASS',CPU_analyze=2,independent_replays=2,full_scientific_JSON_byte_pairs=10)
if __name__=='__main__':
 result={'measurement':verify_measurement()}
 if(C/'COMPARISON2.json').exists():result['prediction']=verify_prediction()
 (C/'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
