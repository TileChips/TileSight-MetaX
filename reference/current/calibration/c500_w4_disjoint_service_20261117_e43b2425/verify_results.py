#!/usr/bin/env python3
"""CPU-only independent byte coverage, activity timing and candidate verification."""
import hashlib,json,math,statistics
from pathlib import Path
C=Path(__file__).resolve().parent;R=C.parents[1]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def quantile(v,q):
 v=sorted(v);x=(len(v)-1)*q;i=int(x);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)
def close(a,b):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)
def measurement():
 for freeze in ['MEASUREMENT_INPUT_FREEZE.json','MEASUREMENT_OUTPUT_FREEZE.json']:
  d=read(C/freeze)
  for rel,h in d['files'].items():assert sha(C/rel)==h,rel
  for p,h in d.get('external_dependencies',{}).items():assert sha(p)==h,p
 reconciliation=read(C/'CONCURRENT_INDEX_RECONCILIATION.json')
 for p,h in read(C/'PROTECTED_BEFORE.json').items():
  expected=reconciliation['after_sha256']if p=='run/150Test_TS_predict_20261030/current_prediction_index.json'else h
  assert sha(R/p)==expected,p
 assert sha(reconciliation['old_index_preserved_path'])==reconciliation['before_sha256']
 # Row/byte coverage independent of the thread-based generator and host formulas.
 for shape,n in [(1,8),(2,64)]:
  all_bytes={k:set()for k in ['a','p','s','z']}
  for cta in range(n):
   regions={'a':[(cta*4096,4096)]if shape==1 else[(cta*8192+row*512,256)for row in range(16)],
    'p':[(cta*2048,2048)]if shape==1 else[(cta*4096+row*128,64)for row in range(32)],
    's':[(cta*128,128)]if shape==1 else[(cta*256+row*8,4)for row in range(32)],
    'z':[(cta*32,32)]if shape==1 else[(cta*64+row*2,1)for row in range(32)]}
   for name,spans in regions.items():
    bytes_list=[a+b for a,width in spans for b in range(width)];unique=set(bytes_list)
    assert len(unique)==len(bytes_list)and not(unique&all_bytes[name]);all_bytes[name]|=unique
  assert [len(all_bytes[k])for k in ['a','p','s','z']]==[n*4096,n*2048,n*128,n*32]
 pooled=read(C/'POOLED_SERVICE_RESULT.json');total=0
 for row in pooled:
  shape=row['shape'];cache=row['cache'];n=8 if shape==1 else 64;times=[]
  for batch in range(1,4):
   f=C/f'raw/batch{batch}_s{shape}_{cache}';raw=read(f/'mcpti_activity.json');meta=read(f/'runtime_metadata.json')
   assert raw['error']==''and raw['dropped_records']==0
   assert meta['input_allocations_disjoint']and meta['numerical_valid']and meta['warmup']==500 and meta['samples']==100
   assert meta['unique_read_bytes']==meta['payload_logical_bytes']==n*6304 and meta['threads']==128
   assert meta['aux_checksum_bytes']==n*16 and meta['checksum_vectors_checked']==n
   records=raw['records'];assert len(records)==200
   for i in range(100):
    pre,target=records[2*i:2*i+2]
    assert ('evict'if cache=='cold'else'w4_prewarm')in pre['name']and'w4_service'in target['name']
    assert pre['end_ns']<=target['start_ns']and target['end_ns']>target['start_ns']
    assert [target[k]for k in ['grid_x','grid_y','grid_z','block_x']]==([2,4,1,128]if shape==1 else[8,8,1,128])
    times.append(target['end_ns']-target['start_ns'])
  assert len(times)==row['samples']==300;total+=len(times)
  close(row['p50_us'],statistics.median(times)/1000);close(row['p10_us'],quantile(times,.1)/1000);close(row['p90_us'],quantile(times,.9)/1000)
  close(row['effective_GBps'],n*6304/statistics.median(times))
  case=f'120_gemm_w4a16_s{shape}_d1';budget=read(C/'APPLICATION_BUDGETS.json')[case]
  close(budget['DDR_Bps'if cache=='cold'else'L2_Bps'],row['effective_GBps']*1e9)
 assert total==1200
 for cert in read(C/'AP_CERTIFICATION.json'):
  n=8 if cert['shape']==1 else 64
  assert cert['actual_active_AP']==n and len(cert['stable_AP_counts'])>=3 and all(x==n for x in cert['stable_AP_counts'])
  assert cert['atomic_counts']==dict(running_after=0,peak_concurrent_CTAs=n,entered=n,completed=n)
 return dict(status='PASS',formal_MCPTI_samples=total,independent_nonoverlap_byte_enumeration=True,pooled_samples_per_point=300,actual_AP=[8,64],current_index_sha256=sha(R/'run/150Test_TS_predict_20261030/current_prediction_index.json'))
def prediction():
 if not(C/'COMPARISON2.json').exists():return dict(status='not_started')
 batch=read(C/'PREDICTION_BATCH_FREEZE.json');rows=read(C/'COMPARISON2.json');assert len(rows)==2
 assert sha(R/'run/150Test_TS_predict_20261030/current_prediction_index.json')==batch['current_index_sha256']
 for row in rows:
  b=Path(row['path']);dest=C/'external_replay'/row['variant']/row['case'];original=Path(read(b/'origin.json')['original_current'])
  for name in ['program_snapshot','configuration','analysis_result','prediction','perfetto']:assert sha(b/(name+'.json'))==sha(dest/('replay_'+name+'.json'))
  for name in ['program.py','program_snapshot.json','execution_ir.json','cost_policy.json','cache_plan.json']:assert sha(b/name)==sha(original/name)
  assert read(b/'analysis_result.json')['cache']==read(original/'analysis_result.json')['cache']
  for freeze in ['input_freeze.json','output_freeze.json']:
   for rel,h in read(b/freeze)['files'].items():assert sha(b/rel)==h,rel
  cfg=read(b/'configuration.json');fixed=read(b/'context_bandwidth.json');util=dict(cfg['context']['max_util'])
  for k in ['ddr','l2']:close(util[k],fixed[k.upper()+'_Bps']/cfg['architecture'][k+'_bandwidth'])
  close(row['candidate_APE_percent'],abs(row['candidate_us']/row['measurement_P50_us']-1)*100)
 return dict(status='PASS',CPU_analyze=2,independent_replays=2,full_scientific_JSON_byte_pairs=10,Program_IR_cache_unchanged=True)
if __name__=='__main__':
 result=dict(measurement=measurement(),prediction=prediction());(C/'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
