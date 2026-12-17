#!/usr/bin/env python3
"""Disjoint 384KiB read service: no cross-CTA reuse and no de-duplication."""
import importlib.util,json,os,re,sys,time,csv,statistics,fcntl
from pathlib import Path
R=Path('/data/c500/c500_learning');C=Path(__file__).resolve().parents[1]
HELP=R/'run/c500_bandwidth104_ceiling_20261117_73ae81c6/source/run_ceiling.py'
spec=importlib.util.spec_from_file_location('common',HELP);u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u);u.RUN=C
S=C/'source/disjoint_service.maca';B=C/'build/disjoint_service';PAYLOAD=393216
write=u.write;sha=u.sha;read=lambda p:json.loads(p.read_text())
def protected():
 d=u.protected()
 for case in ['114_batched_gemm_s1_d1','114_batched_gemm_s1_d2']:
  p=R/'run/150Test_TS_predict_20261030/114_batched_gemm'/case/'prediction_current'
  for f in p.rglob('*'):
   if f.is_file():d[str(f.relative_to(R))]=sha(f)
 old=R/'run/c500_bmm16_granularity_20261117_8f2c64d1'
 for rel in ['REPORT.md','DELIVERY_MANIFEST.json','SELECTED_BUDGETS.json','APPLICATION_BUDGETS4.json','source/bmm_transport.maca']:
  d[str((old/rel).relative_to(R))]=sha(old/rel)
 return d
def geometry():
 a_all=set();b_all=set();details=[]
 for cta in range(16):
  a=[cta*1024+i*512+(t>>3)*16+(t&7)for t in range(256)for i in range(2)]
  b=[cta*1024+i*256+t for t in range(256)for i in range(4)]
  assert len(a)==len(set(a))==512 and len(b)==len(set(b))==1024
  assert not(a_all&set(a))and not(b_all&set(b));a_all.update(a);b_all.update(b)
  assert min(a)>=cta*1024 and max(a)<(cta+1)*1024 and min(b)>=cta*1024 and max(b)<(cta+1)*1024
  details.append(dict(cta=cta,A_requested_unique_bytes=8192,B_requested_unique_bytes=16384,
     A_allocated_region_bytes=[cta*16384,(cta+1)*16384],B_allocated_region_bytes=[cta*16384,(cta+1)*16384]))
 assert len(a_all)==8192 and len(b_all)==16384 and (len(a_all)+len(b_all))*16==PAYLOAD
 return dict(status='PASS',CTAs=16,threads=256,A_total_read_bytes=len(a_all)*16,B_total_read_bytes=len(b_all)*16,
             total_requested_bytes=PAYLOAD,total_unique_read_bytes=PAYLOAD,no_cross_CTA_overlap=True,
             separate_live_A_B_allocations_checked_at_runtime=True,A_strided_layout_retained=True,
             A_allocation_has_unread_gaps=True,details=details)
def args(cache,folder,mode='formal',warm=500,samples=100):
 return [str(B),mode,cache,'2',str(warm),str(samples),str(folder/'mcpti_activity.json'),str(folder/'runtime_metadata.json')]
def parse(folder,cache,samples):
 raw=read(folder/'mcpti_activity.json');m=read(folder/'runtime_metadata.json');assert raw['error']==''and raw['dropped_records']==0 and m['numerical_valid']
 t=[x for x in raw['records']if'bmm_transport'in x['name']];pre=[x for x in raw['records']if'bmm_transport'not in x['name']]
 assert len(t)==len(pre)==samples and len(raw['records'])==samples*2
 assert all((x['grid_x'],x['grid_y'],x['grid_z'],x['block_x'])==(1,2,8,256)for x in t)
 assert all(('evict'if cache=='cold'else'bmm_prewarm')in x['name']for x in pre)
 assert all(a['end_ns']<=b['start_ns']for a,b in zip(pre,t))
 assert m['payload_logical_bytes']==m['unique_read_bytes']==PAYLOAD and m['A_B_allocations_disjoint']
 ns=[x['end_ns']-x['start_ns']for x in t];assert min(ns)>0
 row=dict(cache=cache,requested_bytes=PAYLOAD,unique_read_bytes=PAYLOAD,effective_read_GBps=PAYLOAD/statistics.median(ns),
          p10_us=u.quantile(ns,.1)/1000,p50_us=statistics.median(ns)/1000,p90_us=u.quantile(ns,.9)/1000,
          samples=samples,registers_per_thread=m['registers_per_thread'],shared_bytes=m['shared_bytes'],local_bytes=m['local_bytes'],
          aux_checksum_bytes=256,numerical_valid=True,source=str(folder))
 with(folder/'samples.csv').open('w')as h:
  w=csv.writer(h);w.writerow(['sample','start_ns','end_ns','duration_ns'])
  for i,x in enumerate(t):w.writerow([i,x['start_ns'],x['end_ns'],ns[i]])
 write(folder/'result.json',row);return row
def prepare():
 for name in ['build','tmp','cache','raw','verification']:(C/name).mkdir(exist_ok=True)
 write(C/'PROTECTED_BEFORE.json',protected());write(C/'ADDRESS_DISJOINTNESS.json',geometry())
 env={k:u.command(v)for k,v in {'gpu':['mx-smi','-L'],'process':['mx-smi','--show-process'],'version':['mx-smi','--show-version'],'clock':['mx-smi','--show-clock'],'compiler':['/opt/maca/mxgpu_llvm/bin/mxcc','--version']}.items()}
 assert u.UUID in env['gpu']['stdout']and'no process found'in env['process']['stdout'].lower();write(C/'ENVIRONMENT.json',env)
 protocol=dict(status='pre_registered_before_sampling',source_contract='16CTA x256thread, A8KiB+B16KiB/CTA/step; independent nonoverlapping A/B regions',
  requested_bytes=PAYLOAD,unique_read_bytes=PAYLOAD,formal_steps_per_sample=1,warmup=500,samples=100,
  primary='first disjoint cold P50 => DDR total service budget; first disjoint hot P50 => L2 total service budget; same393216B numerator',
  no_target_reuse_or_de_duplication_in_microbenchmark=True,target_addresses_and_TS_cache_traffic_unchanged=True,
  cold='64MiB eviction outside timed single pass',hot='identical prewarm outside timed single pass',
  confirmation='independent500warmup/100sample cold and hot; not selected by best rate or APE',
  long_controls='same-session old independent260MiB DDR and3.25MiB x512 HOT at16CTA',
  diagnostic='same compiled function hold/atomic/AP witness; formal hold=0, no formal barriers/spin',
  aux='16B checksum/CTA=256B timed write, excluded from requested READ bytes',
  hardware_transaction_counter_claim=False,L1_bypass_verified=False,HOT_used_as_L2_by_accepted_model_assumption=True,
  TS_model_source_default_current_changes=False)
 write(C/'PROTOCOL.json',protocol)
 common=['/opt/maca/mxgpu_llvm/bin/mxcc','-x','maca','--offload-arch=xcore1000','-O3','-std=c++17']
 llvm=C/'build/disjoint_service.ll';u.checked(common+['-maca-device-only','-S','-emit-llvm',str(S),'-o',str(llvm)],C/'build/llvm.command.json',120)
 u.checked(common+[str(S),'-ldl','-Wl,-rpath,/opt/maca/lib','-o',str(B)],C/'build/binary.command.json',120)
 text=llvm.read_text();kernels=list(re.finditer(r'^define[^\n]*@[^\s(]*bmm_transport[^\s(]*\(.*?^}',text,re.S|re.M));assert len(kernels)==1
 assert 'ILi2E'in kernels[0].group().split('\n')[0]and len(re.findall(r'load volatile <2 x i64>[^\n]*align 16',kernels[0].group()))>=6 and 'mxc_mma'not in text
 write(C/'STATIC_AUDIT.json',dict(status='PASS',only_AB_one_step_instantiated=True,aligned_volatile_loads=True,LLVM_sha256=sha(llvm),source_sha256=sha(S),physical_ISA_width_verified=False))
 u.checked([str(u.OLD/'build/c500_bandwidth_lookup'),'smoke'],C/'verification/device_smoke.json',20)
 for cache in ['cold','hot']:
  f=C/f'verification/backend_{cache}';f.mkdir();u.checked(args(cache,f,warm=1,samples=2),f/'command.json',20,True);parse(f,cache,2)
 files=[S,Path(__file__),B,llvm,C/'PROTOCOL.json',C/'ADDRESS_DISJOINTNESS.json',C/'STATIC_AUDIT.json',C/'SUPERSESSION.json']
 deps=[HELP,u.COLLECTOR,u.OLD/'build/c500_bandwidth_lookup',u.OLD/'source/collector.cpp',Path('/opt/maca/lib/libmcpti.so'),Path('/opt/maca/lib/libmcruntime.so')]
 write(C/'MEASUREMENT_INPUT_FREEZE.json',dict(status='frozen_before_sampling',created_UTC=u.now(),files={str(p.relative_to(C)):sha(p)for p in files},external_dependencies={str(p):sha(p)for p in deps}))
 print('prepare PASS, exact384KiB disjoint requests and source/config frozen',flush=True)
def verify_freeze():
 d=read(C/'MEASUREMENT_INPUT_FREEZE.json')
 for p,h in d['files'].items():assert sha(C/p)==h,p
 for p,h in d['external_dependencies'].items():assert sha(p)==h,p
def diagnostic():
 f=C/'verification/placement';rec=u.monitored(args('cold',f,'diagnostic',0,1),f,30);row=parse(f,'cold',1)
 st={k:int(v)for k,v in re.findall(r'stage=(\S+) monotonic_ns=(\d+)',(f/'stderr.log').read_text())}
 stable=[x for x in rec['telemetry']if x['start_monotonic_ns']>=st['diagnostic_target:enqueued']+2000000000 and x['end_monotonic_ns']<=st['diagnostic_target:complete']-500000000]
 counts=json.loads((f/'stdout.log').read_text().strip().splitlines()[-1]);ok=len(stable)>=3 and all(x['AP_parsed']['active_AP_count']==16 for x in stable)and counts=={'running_after':0,'peak_concurrent_CTAs':16,'entered':16,'completed':16}
 cert=dict(actual_active_AP=16 if ok else None,status='same_function_AP_atomic_overlap_witness'if ok else'unknown',stable_AP_counts=[x['AP_parsed']['active_AP_count']for x in stable],atomic_counts=counts,resources={k:row[k]for k in ['registers_per_thread','shared_bytes','local_bytes']},scope='matched target diagnostic, not per-sample SM-ID')
 write(C/'AP_CERTIFICATION.json',cert);return cert
def long_control(kind):
 f=C/f'raw/long_control_{kind}';a=[str(u.OLD/'build/c500_bandwidth_lookup'),'formal',kind,'16','500','100','512',str(f/'mcpti_activity.json'),str(f/'runtime_metadata.json')];u.monitored(a,f,45)
 raw=read(f/'mcpti_activity.json');m=read(f/'runtime_metadata.json');name='ddr_read_once'if kind=='ddr'else'l2_hot_read';t=[x for x in raw['records']if x['name']==name];assert len(t)==100 and raw['error']==''and raw['dropped_records']==0 and m['numerical_valid'];ns=[x['end_ns']-x['start_ns']for x in t];assert min(ns)>0
 row=dict(kind=kind,requested_bytes=m['logical_read_bytes_per_sample'],p50_us=statistics.median(ns)/1000,effective_read_GBps=m['logical_read_bytes_per_sample']/statistics.median(ns),samples=100,source=str(f));write(f/'result.json',row);return row
def measure():
 verify_freeze();cert=diagnostic();rows=[];confirm=[]
 for label,out in [('primary',rows),('confirmation',confirm)]:
  for cache in ['cold','hot']:
   f=C/f'raw/{label}_{cache}';u.monitored(args(cache,f),f,45);row=parse(f,cache,100)
   assert cert['resources']=={k:row[k]for k in cert['resources']};row['actual_active_AP']=cert['actual_active_AP'];out.append(row)
   print(json.dumps(dict(batch=label,cache=cache,P50_us=row['p50_us'],GBps=row['effective_read_GBps'],active_AP=row['actual_active_AP'])),flush=True)
 controls=[long_control(k)for k in ['ddr','l2']]
 write(C/'RESULTS.json',rows);write(C/'CONFIRMATION.json',confirm);write(C/'LONG_CONTROLS.json',controls)
 cold=next(x for x in rows if x['cache']=='cold');hot=next(x for x in rows if x['cache']=='hot')
 write(C/'SELECTED_BUDGETS.json',[dict(name='AB_K1_DISJOINT_384KiB',primary=True,DDR_Bps=cold['effective_read_GBps']*1e9,L2_Bps=hot['effective_read_GBps']*1e9,
   DDR_basis='393216 requested =393216 unique read bytes / first cold P50, no de-duplication and no target reuse',L2_basis='same393216 read bytes / first hot P50',target_latency_used=False)])
 with(C/'service_budget16.csv').open('w')as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 verify_freeze();before=read(C/'PROTECTED_BEFORE.json');assert before==protected();write(C/'PROTECTION_VERIFICATION.json',dict(status='PASS',protected_files=len(before),current_index_sha256=sha(u.INDEX)))
 print(json.dumps(dict(status='measurement_complete',formal_samples=600,budgets=read(C/'SELECTED_BUDGETS.json'))),flush=True)
def main():
 locks=[]
 try:
  for p in [R/'gpu.lock',R/'run/gemm_maca_pilot_20261019/gpu.lock']:
   f=p.open('r+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
  if sys.argv[1]=='prepare':prepare()
  elif sys.argv[1]=='measure':measure()
  else:raise ValueError(sys.argv[1])
 except Exception as ex:write(C/f'FAILURE_{sys.argv[1]}.json',dict(error=repr(ex),created_UTC=u.now(),automatic_reset_retry=False));raise
 finally:
  for f in reversed(locks):fcntl.flock(f,fcntl.LOCK_UN);f.close()
if __name__=='__main__':main()
