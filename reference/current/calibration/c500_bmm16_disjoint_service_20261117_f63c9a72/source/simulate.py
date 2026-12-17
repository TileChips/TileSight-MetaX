#!/usr/bin/env python3
"""Apply preselected independent budgets to BMM-small; freeze then CPU+replay."""
import json,os,sys,shutil,subprocess,hashlib,math,csv
from pathlib import Path
from decimal import Decimal
R=Path('/data/c500/c500_learning');C=Path(__file__).resolve().parents[1];E=R/'run/150Test_TS_predict_20261030'
ID='bmm16_disjoint_service_20261117_f63c9a72'
CASES=['114_batched_gemm_s1_d1','114_batched_gemm_s1_d2']
read=lambda p:json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
def environment():return {**os.environ,'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(C/'tmp'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
def invoke(b,mode,pin=None):
 cmd=[sys.executable,str(b/'cpu_worker.py'),'--base',str(b),'--mode',mode]
 if pin:cmd+=['--batch-sha256',pin]
 dump(b/(mode+'.command.json'),{'args':cmd,'cwd':str(b),'TMPDIR':str(C/'tmp')})
 p=subprocess.run(cmd,cwd=b,capture_output=True,text=True,env=environment(),timeout=90)
 (b/(mode+'.stdout.log')).write_text(p.stdout);(b/(mode+'.stderr.log')).write_text(p.stderr)
 assert p.returncode==0,(str(b),mode,p.stderr)
def prepare():
 assert not(C/'PREDICTION_BATCH_FREEZE.json').exists()
 index=read(E/'current_prediction_index.json');rows={x['case']:x for x in index['cases']if x['case']in CASES};assert len(rows)==2
 budgets=read(C/'APPLICATION_BUDGETS.json');assert len(budgets)==1 and budgets[0]['primary']and budgets[0]['name']=='AB_K1_DISJOINT_384KiB'
 for rel,h in read(C/'MEASUREMENT_INPUT_FREEZE.json')['files'].items():assert sha(C/rel)==h
 dump(C/'BASELINE_BMM2.json',list(rows.values()));rec=[]
 for budget in budgets:
  variant=budget['name'];manual={case:dict(case=case,expected_model_active_AP=16,DDR_Bps=budget['DDR_Bps'],L2_Bps=budget['L2_Bps'],DDR_GBps=budget['DDR_Bps']/1e9,L2_GBps=budget['L2_Bps']/1e9,selection='explicit_granularity_microbenchmark')for case in CASES}
  policy=dict(schema='c500.bmm16.granularity-context/1',variant=variant,primary=budget['primary'],explicit_case_budgets=manual,
    input_is_total_budget=True,Context_util='selected_total_Bps / original_arch_Bps',per_CTA_share='total_Bps / (active_AP * residency)',
    measurement_results_sha256=sha(C/'RESULTS.json'),measurement_freeze_sha256=sha(C/'MEASUREMENT_INPUT_FREEZE.json'),measurement_budget=budget,pooled_service_sha256=sha(C/'POOLED_SERVICE_RESULT.json'),measurement_output_freeze_sha256=sha(C/'MEASUREMENT_OUTPUT_FREEZE.json'),target_reuse_handled_only_by_unchanged_TS_cache=True,
    no_target_APE_selection=True,no_Model_Program_cache_Options_arch_change=True,current_publication=False)
  for case in CASES:
   old=E/rows[case]['current_package'];b=old.parent/'runs'/ID/variant/'attempts/predict_r01';b.mkdir(parents=True,exist_ok=False)
   for rel,h in read(old/'input_freeze.json')['files'].items():
    assert sha(old/rel)==h,(case,rel);p=b/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old/rel,p)
   if(old/'cache_plan.json').exists()and not(b/'cache_plan.json').exists():shutil.copy2(old/'cache_plan.json',b/'cache_plan.json')
   shutil.copy2(old/'configuration.json',b/'baseline_configuration.json');shutil.copy2(old/'input_freeze.json',b/'baseline_input_freeze.original.json')
   shutil.copy2(C/'source/cpu_worker.py',b/'cpu_worker.py');dump(b/'experiment_policy.json',policy);dump(b/'context_bandwidth.json',manual[case])
   dump(b/'origin.json',dict(attempt=str(b),original_current=str(old),campaign=str(C),case=case))
   invoke(b,'configuration')
   cfg=read(b/'configuration.json');base=read(b/'baseline_configuration.json');a=cfg['architecture'];u=dict(cfg['context']['max_util']);v=dict(base['context']['max_util']);assert v['ddr']==v['l2']==1
   assert u['ddr']==manual[case]['DDR_Bps']/a['ddr_bandwidth']and u['l2']==manual[case]['L2_Bps']/a['l2_bandwidth']
   for rel in ['program.py','program_snapshot.json','execution_ir.json','cost_policy.json']:assert sha(b/rel)==sha(old/rel)
   files={str(p.relative_to(b)):sha(p)for p in b.rglob('*')if p.is_file()and'__pycache__'not in p.parts}
   dump(b/'input_freeze.json',dict(schema='c500.bmm16.input/1',case=case,variant=variant,status='frozen',case_status='audits_pass',files=files,analyze_started=False))
   (b/'input_freeze.sha256').write_text(sha(b/'input_freeze.json')+'\n')
   rec.append(dict(case=case,variant=variant,primary=budget['primary'],path=str(b),status='frozen',input_freeze_sha256=sha(b/'input_freeze.json')))
 batch=dict(schema='c500.bmm16.batch/1',status='all2_frozen_before_first_analyze',cases=rec,source_budget_sha256=sha(C/'APPLICATION_BUDGETS.json'),
            code={str(p.relative_to(C)):sha(p)for p in [Path(__file__),C/'source/cpu_worker.py']},current_index_sha256=sha(E/'current_prediction_index.json'))
 dump(C/'PREDICTION_BATCH_FREEZE.json',batch);pin=sha(C/'PREDICTION_BATCH_FREEZE.json');(C/'PREDICTION_BATCH_FREEZE.sha256').write_text(pin+'\n')
 for x in rec:shutil.copy2(C/'PREDICTION_BATCH_FREEZE.json',Path(x['path'])/'BATCH_INPUT_FREEZE.json')
 print(json.dumps(dict(status='2 candidates frozen',batch_sha256=pin)),flush=True)
def evaluate():
 pin=(C/'PREDICTION_BATCH_FREEZE.sha256').read_text().strip();assert sha(C/'PREDICTION_BATCH_FREEZE.json')==pin;batch=read(C/'PREDICTION_BATCH_FREEZE.json');done=[]
 for rel,h in batch['code'].items():assert sha(C/rel)==h
 for r in batch['cases']:
  b=Path(r['path']);assert not(b/'prediction.json').exists()
  for rel,h in read(b/'input_freeze.json')['files'].items():assert sha(b/rel)==h
 for r in batch['cases']:
  b=Path(r['path']);invoke(b,'analyze',pin);names=['program_snapshot','configuration','analysis_result','prediction','perfetto']
  dump(b/'output_freeze.json',dict(status='frozen',input_freeze_sha256=sha(b/'input_freeze.json'),comparison_started=False,files={n+'.json':sha(b/(n+'.json'))for n in names}))
  dest=C/'external_replay'/r['variant']/r['case'];dest.mkdir(parents=True,exist_ok=False)
  for rel,h in read(b/'input_freeze.json')['files'].items():
   p=dest/rel;p.parent.mkdir(parents=True,exist_ok=True)
   if rel.startswith('code/ts/')or rel=='cpu_worker.py':os.link(b/rel,p)
   else:shutil.copy2(b/rel,p)
  for n in ['input_freeze.json','input_freeze.sha256','BATCH_INPUT_FREEZE.json']:shutil.copy2(b/n,dest/n)
  invoke(dest,'replay',pin);pairs=[]
  for n in names:
   assert sha(b/(n+'.json'))==sha(dest/('replay_'+n+'.json')),(r['case'],r['variant'],n)
   pairs.append({'name':n,'sha256':sha(b/(n+'.json'))})
  receipt=read(dest/'replay_execution_receipt.json');assert receipt['status']=='pass'and not receipt['guard_events']and len(receipt['explicit_read_denials'])==3
  for rel,h in read(b/'input_freeze.json')['files'].items():assert sha(b/rel)==sha(dest/rel)==h
  dump(b/'replay_receipt.json',dict(status='pass',pairs=pairs,independent_directory=str(dest),full_five_JSON_byte_equal=True))
  done.append({**r,'status':'CPU_prediction_and_independent_replay_pass','prediction_us':read(b/'prediction.json')['kernel_body_us']})
  dump(C/'PREDICTION_PROGRESS.json',done);print(json.dumps(done[-1]),flush=True)
 dump(C/'PREDICTION_OUTPUT_FREEZE.json',dict(status='all2_outputs_frozen_before_compare',cases=done,batch_sha256=pin,full_scientific_JSON_pairs=10))
def compare():
 batch=read(C/'PREDICTION_BATCH_FREEZE.json');out=read(C/'PREDICTION_OUTPUT_FREEZE.json');base={r['case']:r for r in read(C/'BASELINE_BMM2.json')};rows=[];proof=[]
 prior={r['case']:r for r in read(R/'run/ts_c500_gemm_context_v1_20261117_5ce216b4/COMPARISON12.json')}
 for r in out['cases']:
  b=Path(r['path']);old=E/base[r['case']]['current_package'];cfg=read(b/'configuration.json');cfg0=read(old/'configuration.json');res=read(b/'analysis_result.json');res0=read(old/'analysis_result.json')
  assert cfg['architecture']==cfg0['architecture']and cfg['options']==cfg0['options']and res['cache']==res0['cache']
  c=dict(cfg['context']);d=dict(cfg0['context']);u=dict(c.pop('max_util'));v=dict(d.pop('max_util'));assert c==d
  for rel in ['program.py','program_snapshot.json','execution_ir.json','cost_policy.json']:assert sha(b/rel)==sha(old/rel)
  for n in ['input_freeze.json','output_freeze.json']:
   for rel,h in read(b/n)['files'].items():assert sha(b/rel)==h
  ops={x['op_id']:x for _,x in res['ops']};oldops={x['op_id']:x for _,x in res0['ops']};assert ops.keys()==oldops.keys();service_checks=0
  for op,z in oldops.items():
   w=ops[op]
   for key in ['count','executed_bytes','executed_flops','kind']:assert z[key]==w[key]
   for g,h in zip(z['cost_groups'],w['cost_groups']):
    assert g['count']==h['count']and g['traffic_per_execution']==h['traffic_per_execution']
    for k,value in dict(g['service_s']).items():assert math.isclose(dict(h['service_s'])[k],value*v.get(k,1)/u.get(k,1),rel_tol=1e-12,abs_tol=1e-18)
    service_checks+=1
  m=Decimal(str(base[r['case']]['measurement_core_P50_us']));p=Decimal(str(r['prediction_us']));oldtime=base[r['case']]['prediction_us'];v1=prior[r['case']]['candidate_prediction_us']
  ape=float(abs(p/m-1)*100);f=read(b/'context_bandwidth.json')
  row=dict(case=r['case'],variant=r['variant'],primary=r['primary'],DDR_total_GBps=f['DDR_GBps'],L2_total_GBps=f['L2_GBps'],formal_current_us=oldtime,long_microbench_V1_us=v1,candidate_us=r['prediction_us'],measurement_P50_us=float(m),formal_APE_percent=base[r['case']]['APE_percent'],long_V1_APE_percent=prior[r['case']]['new_APE_percent'],candidate_APE_percent=ape,path=str(b))
  dump(b/'comparison.json',row);dump(b/'service_audit.json',dict(status='pass',resource_groups_checked=service_checks,only_DDR_L2_service_scaled=True,Program_IR_cache_math_work_sync_unchanged=True,explicit_total_budget=True))
  files={str(p.relative_to(b)):sha(p)for p in b.rglob('*')if p.is_file()and'__pycache__'not in p.parts};dump(b/'artifact_manifest.json',dict(files=files));dump(b/'archive_freeze.json',dict(manifest_sha256=sha(b/'artifact_manifest.json'),current_published=False))
  rows.append(row);proof.append(dict(case=r['case'],variant=r['variant'],status='pass',resource_groups=service_checks))
 dump(C/'COMPARISON2.json',rows);dump(C/'MODEL_SERVICE_AUDIT2.json',proof)
 with(C/'COMPARISON2.csv').open('w')as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 assert sha(E/'current_prediction_index.json')==batch['current_index_sha256']
 for rel,h in batch['code'].items():assert sha(C/rel)==h
 dump(C/'SIMULATION_ACCEPTANCE.json',dict(status='PASS',CPU_analyze=2,independent_replays=2,full_JSON_byte_pairs=10,candidates=rows,current_published=False,no_GPU_target_measurements=True))
 print(json.dumps({'status':'comparison_complete','rows':rows}),flush=True)

if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='evaluate':evaluate()
 elif sys.argv[1]=='compare':compare()
 else:raise ValueError(sys.argv[1])
