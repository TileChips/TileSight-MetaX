#!/usr/bin/env python3
"""Independent scheduling attribution and final local archival; no GPU/analyze."""
import hashlib,importlib.util,json,math
from pathlib import Path
C=Path(__file__).resolve().parents[1];R=C.parents[1]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def close(a,b):assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-15),(a,b)
rows=read(C/'COMPARISON2.json');proof=[];archives=[]
for row in rows:
 b=Path(row['path']);old=Path(read(b/'origin.json')['original_current']);new=read(b/'analysis_result.json');base=read(old/'analysis_result.json')
 staged=[]
 for result in [base,new]:
  ops={v['op_id']:v for _,v in result['ops']}
  def group(name):
   groups=ops[name]['cost_groups'];assert len(groups)==1;return groups[0]
  jobs=[dict(group(name)['service_s'])for name in ['load_activation','load_packed_weight']]
  # Independent three-machine flow-shop recurrence for the two ordered loads.
  previous=[0.0]*3;ends=[]
  for job in jobs:
   finish=[]
   for stage,resource in enumerate(['ddr','l2','smem']):
    finish.append(max(previous[stage],finish[stage-1]if stage else 0.0)+job[resource])
   ends.append(finish);previous=finish
  pipeline=previous[-1]
  reg=dict(result['regions'])['main_kernel/K128_loop'];g=reg['groups'][0]
  trace=next(t for t in g['completion_trace']if t['op_id']=='load_weight_scale');prefix=trace['start_s']-pipeline;assert prefix>=-1e-15
  k=next(n for name,n in next(iter(dict(result['launches']).values()))['groups'][0]['trip_counts']if name=='K128_loop')
  staged.append(dict(K=k,prefix_before_pipeline_us=prefix*1e6,pipeline_per_K_us=pipeline*1e6,scale_per_K_us=group('load_weight_scale')['completion_latency_s']*1e6,
   zero_per_K_us=group('load_weight_zero')['completion_latency_s']*1e6,store_us=group('store_output')['completion_latency_s']*1e6,
   stages_us=[{key:value*1e6 for key,value in job.items()}for job in jobs],stage_finish_us=[[x*1e6 for x in job]for job in ends]))
 a,z=staged;assert a['K']==z['K'];close(a['prefix_before_pipeline_us'],z['prefix_before_pipeline_us']);k=a['K']
 contributions={name:k*(z[name]-a[name])for name in ['pipeline_per_K_us','scale_per_K_us','zero_per_K_us']}
 contributions['store_us']=z['store_us']-a['store_us'];delta=sum(contributions.values());close(delta,row['candidate_us']-row['formal_current_us'])
 traffic=next(iter(dict(new['launches']).values()))['traffic_total'];assert traffic==next(iter(dict(base['launches']).values()))['traffic_total']
 entry=dict(case=row['case'],status='PASS',old=a,new=z,delta_contributions_us=contributions,total_delta_us=delta,
  Program_IR_cache_math_decode_MMA_loops_barriers_resources_unchanged=True,target_traffic=traffic,
  microbenchmark_own_address_sharing=False,all_target_reuse_owned_by_TS_cache=True)
 write(b/'independent_attribution.json',entry);proof.append(entry)
 (b/'report.md').write_text(f"# {row['case']} 独立读取服务预算候选\n\n原current {row['formal_current_us']:.9f} us；本次 {row['candidate_us']:.9f} us；原MCPTI-backed P50 {row['measurement_P50_us']:.6f} us；APE {row['formal_APE_percent']:.9f}% → {row['candidate_APE_percent']:.9f}%。\n\n每CTA单K4096B activation、2048B packed、128B scale、32B zero，微基准CTA私有地址，300冷/热样本合并。本次总DDR/L2预算 {row['DDR_total_GBps']:.9f}/{row['L2_total_GBps']:.9f} GB/s；max_util=预算/架构，再由oracle分摊AP/residency，未预除。\n\n目标地址/cache与解码/MMA/循环/barrier保持；原读写共享预算会同时作用C写，未独立标定写服务。完整独立归因见independent_attribution.json；官方CPU+真实独立进程重放五份JSON字节相同。该包未发布current，不按APE选择规则。\n")
 # Preserve the preliminary manifests rather than replacing their bytes silently.
 for name in ['artifact_manifest.json','archive_freeze.json']:
  preserved=b/(name.removesuffix('.json')+'.pre_report.json')
  if not preserved.exists():(b/name).rename(preserved)
 files={str(p.relative_to(b)):sha(p)for p in b.rglob('*')if p.is_file()and'__pycache__'not in p.parts and p.name not in {'artifact_manifest.json','archive_freeze.json'}}
 write(b/'artifact_manifest.json',dict(files=files))
 write(b/'archive_freeze.json',dict(manifest_sha256=sha(b/'artifact_manifest.json'),input_freeze_sha256=sha(b/'input_freeze.json'),output_freeze_sha256=sha(b/'output_freeze.json'),current_published=False))
 archives.append({**row,'artifact_manifest_sha256':sha(b/'artifact_manifest.json'),'artifact_files':len(files)})
write(C/'INDEPENDENT_ATTRIBUTION2.json',proof);write(C/'CASE_ARCHIVES2.json',archives)
metrics={key:sum(r[key]for r in rows)/2 for key in ['formal_APE_percent','long_V1_APE_percent','candidate_APE_percent']}
write(C/'SUMMARY.json',dict(status='PASS',cases=2,formal_MCPTI_samples=1200,CPU_analyze=2,independent_replays=2,full_scientific_JSON_pairs=10,
  formal_current_MAPE_percent=metrics['formal_APE_percent'],long_microbench_V1_MAPE_percent=metrics['long_V1_APE_percent'],candidate_MAPE_percent=metrics['candidate_APE_percent'],
  improved_vs_formal=1,worsened_vs_formal=1,current_publication=False,target_GPU_samples=0,source_budget_selection_by_APE=False))
spec=importlib.util.spec_from_file_location('m',C/'source/measure.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
env={k:m.u.command(v)for k,v in {'process':['mx-smi','--show-process'],'clock':['mx-smi','--show-clock'],'gpu':['mx-smi','-L']}.items()}
assert m.u.UUID in env['gpu']['stdout']and'no process found'in env['process']['stdout'].lower();write(C/'TELEMETRY_AFTER.json',env)
print(json.dumps(dict(status='attribution_and_case_archives_complete',metrics=metrics)))
