#!/usr/bin/env python3
"""Independent W4 global-read service, fixed three-batch pooled protocol."""
import csv,fcntl,importlib.util,json,re,statistics,sys
from pathlib import Path
R=Path('/data/c500/c500_learning');C=Path(__file__).resolve().parents[1]
HELP=R/'run/c500_bandwidth104_ceiling_20261117_73ae81c6/source/run_ceiling.py'
spec=importlib.util.spec_from_file_location('common',HELP);u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u);u.RUN=C
S=C/'source/w4_service.maca';B=C/'build/w4_service';read=lambda p:json.loads(Path(p).read_text());write=u.write;sha=u.sha

def protected():
 d=u.protected()
 for row in read(C/'TARGET_CONFIGURATIONS.json'):
  for p in Path(row['current']).rglob('*'):
   if p.is_file():d[str(p.relative_to(R))]=sha(p)
 previous=R/'run/c500_bmm16_disjoint_service_20261117_f63c9a72'
 for p in previous.rglob('*'):
  if p.is_file()and '__pycache__'not in p.parts:d[str(p.relative_to(R))]=sha(p)
 return d

def geometry():
 result=[]
 for shape,n in [(1,8),(2,64)]:
  seen={k:set()for k in ['activation','packed_weight','scale','zero']};details=[]
  for cta in range(n):
   addresses={
    'activation':[(cta*(4096 if shape==1 else 8192)+(i*128+t if shape==1 else i*256+(t//16)*32+t%16)*16,16)for t in range(128)for i in range(2)],
    'packed_weight':[(cta*(2048 if shape==1 else 4096)+(t if shape==1 else (t//4)*8+t%4)*16,16)for t in range(128)],
    'scale':[((cta*(32 if shape==1 else 64)+t*(1 if shape==1 else 2))*4,4)for t in range(32)],
    'zero':[(cta*(32 if shape==1 else 64)+t*(1 if shape==1 else 2),1)for t in range(32)]}
   counts={}
   for k,spans in addresses.items():
    byte_list=[p+j for p,w in spans for j in range(w)];covered=set(byte_list)
    assert len(byte_list)==len(covered)and not(seen[k]&covered),(shape,cta,k)
    seen[k]|=covered;counts[k]=len(covered)
   assert counts==dict(activation=4096,packed_weight=2048,scale=128,zero=32)
   details.append(dict(cta=cta,unique_read_bytes=counts))
  total=sum(len(v)for v in seen.values());assert total==n*6304
  result.append(dict(shape=shape,CTAs=n,threads=128,per_CTA_bytes=6304,requested_bytes=total,unique_read_bytes=total,no_CTA_overlap=True,buffer_allocations_separately_checked_at_runtime=True,details=details))
 return result

def args(shape,cache,folder,mode='formal',warm=500,samples=100):
 return [str(B),mode,cache,str(shape),str(warm),str(samples),str(folder/'mcpti_activity.json'),str(folder/'runtime_metadata.json')]

def parse(folder,shape,cache,samples):
 raw=read(folder/'mcpti_activity.json');m=read(folder/'runtime_metadata.json');n=8 if shape==1 else 64;payload=n*6304
 assert raw['error']==''and raw['dropped_records']==0 and m['numerical_valid']and m['input_allocations_disjoint']
 targets=[x for x in raw['records']if 'w4_service'in x['name']];pre=[x for x in raw['records']if 'w4_service'not in x['name']]
 assert len(targets)==len(pre)==samples and len(raw['records'])==2*samples
 assert all((x['grid_x'],x['grid_y'],x['grid_z'],x['block_x'])==((2,4,1,128)if shape==1 else(8,8,1,128))for x in targets)
 assert all(('evict'if cache=='cold'else'w4_prewarm')in x['name']for x in pre)
 assert all(p['end_ns']<=t['start_ns']for p,t in zip(pre,targets))
 assert m['payload_logical_bytes']==m['unique_read_bytes']==payload and m['checksum_vectors_checked']==n
 ns=[x['end_ns']-x['start_ns']for x in targets];assert min(ns)>0
 row=dict(shape=shape,cache=cache,launch_CTAs=n,threads=128,requested_bytes=payload,unique_read_bytes=payload,
  samples=samples,p10_us=u.quantile(ns,.1)/1000,p50_us=statistics.median(ns)/1000,p90_us=u.quantile(ns,.9)/1000,
  effective_GBps=payload/statistics.median(ns),registers_per_thread=m['registers_per_thread'],shared_bytes=m['shared_bytes'],local_bytes=m['local_bytes'],aux_checksum_bytes=n*16,source=str(folder))
 with(folder/'samples.csv').open('w')as h:
  w=csv.writer(h);w.writerow(['sample','start_ns','end_ns','duration_ns'])
  for i,x in enumerate(targets):w.writerow([i,x['start_ns'],x['end_ns'],ns[i]])
 write(folder/'result.json',row);return row

def verify_freeze():
 d=read(C/'MEASUREMENT_INPUT_FREEZE.json')
 for p,h in d['files'].items():assert sha(C/p)==h,p
 for p,h in d['external_dependencies'].items():assert sha(p)==h,p

def prepare():
 for name in ['build','tmp','cache','raw','verification']:(C/name).mkdir(exist_ok=True)
 write(C/'PROTECTED_BEFORE.json',protected());write(C/'ADDRESS_DISJOINTNESS.json',geometry())
 environment={k:u.command(v)for k,v in {'gpu':['mx-smi','-L'],'hw':['mx-smi','--show-hwinfo'],'process':['mx-smi','--show-process'],'version':['mx-smi','--show-version'],'compiler':['/opt/maca/mxgpu_llvm/bin/mxcc','--version']}.items()}
 assert u.UUID in environment['gpu']['stdout']and'no process found'in environment['process']['stdout'].lower();write(C/'ENVIRONMENT.json',environment)
 write(C/'PROTOCOL.json',dict(created_UTC=u.now(),status='pre_registered_before_sampling',configs=geometry(),
  formal_K_steps=1,formal_passes=1,batches_per_shape_and_cache=3,warmups_per_batch=500,samples_per_batch=100,
  aggregation='all three batches pooled median per shape/cache, 300 samples; no best-batch/APE selection',
  budget='requested=unique read bytes / MCPTI target P50, total Bps; cold=>DDR, hot=>L2 under accepted assumption',
  cold='64MiB eviction outside each timed target',hot='identical read-only prewarm outside each timed target',
  per_CTA_reads=dict(activation=4096,packed_weight=2048,scale=128,zero=32),widths_bytes=[16,16,4,1],
  lanes='128 all for activation/packed; first32 for scale/zero',s2_strides_retained=True,
  no_cross_CTA_reuse=True,no_dequant_MMA_shared_or_formal_barrier=True,auxiliary_write='16B checksum per CTA, excluded from read numerator',
  diagnostic='same compiled function with hold/atomic/AP witness; formal hold0',physical_ISA_width_verified=False,L1_bypass_verified=False,
  target_Program_addresses_cache_and_other_costs_unchanged=True,no_target_GPU_measurement=True,current_publication=False,
  read_budget_shared_with_Store_in_existing_Context=True))
 common=['/opt/maca/mxgpu_llvm/bin/mxcc','-x','maca','--offload-arch=xcore1000','-O3','-std=c++17']
 llvm=C/'build/w4_service.ll';u.checked(common+['-maca-device-only','-S','-emit-llvm',str(S),'-o',str(llvm)],C/'build/llvm.command.json',120)
 u.checked(common+[str(S),'-ldl','-Wl,-rpath,/opt/maca/lib','-o',str(B)],C/'build/binary.command.json',120)
 text=llvm.read_text();kernels=re.findall(r'^define[^\n]*@[^\s(]*w4_service[^\s(]*\(.*?^}',text,re.S|re.M);assert len(kernels)==2
 for kernel in kernels:
  assert len(re.findall(r'load volatile <2 x i64>[^\n]*align 16',kernel))>=3
  assert 'load volatile i32'in kernel and'load volatile i8'in kernel and 'mxc_mma'not in kernel
 write(C/'STATIC_AUDIT.json',dict(status='PASS',kernels=2,three_vector_loads_plus_scalar32_and_byte_load_preserved=True,source_sha256=sha(S),LLVM_sha256=sha(llvm),formal_no_MMA=True))
 u.checked([str(u.OLD/'build/c500_bandwidth_lookup'),'smoke'],C/'verification/device_smoke.json',20)
 for shape in [1,2]:
  for cache in ['cold','hot']:
   f=C/f'verification/backend_s{shape}_{cache}';f.mkdir();u.checked(args(shape,cache,f,warm=1,samples=2),f/'command.json',20,True);parse(f,shape,cache,2)
 files=[S,Path(__file__),B,llvm,C/'PROTOCOL.json',C/'ADDRESS_DISJOINTNESS.json',C/'STATIC_AUDIT.json',C/'TARGET_CONFIGURATIONS.json']
 deps=[HELP,u.COLLECTOR,u.OLD/'build/c500_bandwidth_lookup',u.OLD/'source/collector.cpp',Path('/opt/maca/lib/libmcpti.so'),Path('/opt/maca/lib/libmcruntime.so')]
 write(C/'MEASUREMENT_INPUT_FREEZE.json',dict(status='frozen_before_sampling',created_UTC=u.now(),files={str(p.relative_to(C)):sha(p)for p in files},external_dependencies={str(p):sha(p)for p in deps}))
 print('prepare PASS; source/geometry/protocol frozen before formal sampling',flush=True)

def diagnostic(shape):
 n=8 if shape==1 else 64;f=C/f'verification/placement_s{shape}';rec=u.monitored(args(shape,'cold',f,'diagnostic',0,1),f,30);row=parse(f,shape,'cold',1)
 stages={k:int(v)for k,v in re.findall(r'stage=(\S+) monotonic_ns=(\d+)',(f/'stderr.log').read_text())}
 stable=[x for x in rec['telemetry']if x['start_monotonic_ns']>=stages['diagnostic_target:enqueued']+2000000000 and x['end_monotonic_ns']<=stages['diagnostic_target:complete']-500000000]
 counts=json.loads((f/'stdout.log').read_text().strip().splitlines()[-1]);ok=len(stable)>=3 and all(x['AP_parsed']['active_AP_count']==n for x in stable)and counts==dict(running_after=0,peak_concurrent_CTAs=n,entered=n,completed=n)
 return dict(shape=shape,actual_active_AP=n if ok else None,status='matched_function_AP_atomic_witness'if ok else'unknown',stable_AP_counts=[x['AP_parsed']['active_AP_count']for x in stable],atomic_counts=counts,resources={k:row[k]for k in ['registers_per_thread','shared_bytes','local_bytes']},scope='matched compiled function, not per-formal-sample SM-ID trace')

def measure():
 verify_freeze();certs=[diagnostic(s)for s in [1,2]];write(C/'AP_CERTIFICATION.json',certs);assert all(c['actual_active_AP']is not None for c in certs)
 rows=[]
 for batch in range(3):
  for shape in [1,2]:
   for cache in ['cold','hot']:
    f=C/f'raw/batch{batch+1}_s{shape}_{cache}';u.monitored(args(shape,cache,f),f,45);row=parse(f,shape,cache,100)
    assert certs[shape-1]['resources']=={k:row[k]for k in certs[shape-1]['resources']}
    row.update(batch=batch+1,actual_active_AP=certs[shape-1]['actual_active_AP']);rows.append(row);write(C/'MEASUREMENT_PROGRESS.json',rows)
    print(json.dumps({k:row[k]for k in ['batch','shape','cache','p50_us','effective_GBps','actual_active_AP']}),flush=True)
 pooled=[];budgets={}
 for shape,n in [(1,8),(2,64)]:
  by_cache={}
  for cache in ['cold','hot']:
   group=[r for r in rows if r['shape']==shape and r['cache']==cache];ns=[]
   for r in group:ns += [x['end_ns']-x['start_ns']for x in read(Path(r['source'])/'mcpti_activity.json')['records']if'w4_service'in x['name']]
   assert len(ns)==300;median=statistics.median(ns);by_cache[cache]=n*6304/median*1e9
   pooled.append(dict(shape=shape,cache=cache,launch_CTAs=n,actual_active_AP=n,threads=128,requested_bytes=n*6304,unique_read_bytes=n*6304,samples=300,batch_P50_us=[r['p50_us']for r in group],p10_us=u.quantile(ns,.1)/1000,p50_us=median/1000,p90_us=u.quantile(ns,.9)/1000,effective_GBps=n*6304/median))
  case=f'120_gemm_w4a16_s{shape}_d1';budgets[case]=dict(case=case,expected_model_active_AP=n,DDR_Bps=by_cache['cold'],L2_Bps=by_cache['hot'],DDR_GBps=by_cache['cold']/1e9,L2_GBps=by_cache['hot']/1e9,selection='explicit_independent_W4_single_step_service')
 write(C/'RESULTS.json',rows);write(C/'POOLED_SERVICE_RESULT.json',pooled);write(C/'APPLICATION_BUDGETS.json',budgets)
 with(C/'service_budgets.csv').open('w')as h:
  columns=[k for k in pooled[0]if k!='batch_P50_us'];w=csv.DictWriter(h,fieldnames=columns);w.writeheader();w.writerows({k:v for k,v in r.items()if k in columns}for r in pooled)
 verify_freeze();assert protected()==read(C/'PROTECTED_BEFORE.json')
 write(C/'PROTECTION_VERIFICATION.json',dict(status='PASS',protected_files=len(protected()),current_index_sha256=sha(u.INDEX)))
 files=[p for sub in ['raw','verification']for p in(C/sub).rglob('*')if p.is_file()]+[C/n for n in ['RESULTS.json','POOLED_SERVICE_RESULT.json','APPLICATION_BUDGETS.json','service_budgets.csv','AP_CERTIFICATION.json']]
 write(C/'MEASUREMENT_OUTPUT_FREEZE.json',dict(status='all_measurement_outputs_frozen_before_target_prediction',files={str(p.relative_to(C)):sha(p)for p in files}))
 print(json.dumps(dict(status='measurement_complete',formal_samples=1200,budgets=budgets)),flush=True)

if __name__=='__main__':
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
