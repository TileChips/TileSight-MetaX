"""Read-only local freeze/legacy/baseline validation, and final append-only delivery."""
import sys,json,math,csv,shutil,concurrent.futures
from pathlib import Path
from .common import *
from .workflow import OLD,OLDSHAS,code_files
from .review import audit

def historical(out,meta,root):
 mapping=read(meta/'historical_path_mapping.json');files=read(meta/'old_output_seal.json');bad=[]
 def one(item):
  n,h=item;p=out/mapping.get(n,n)
  return None if p.is_file() and sha(p)==h else n
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
  for x in ex.map(one,files.items()):
   if x:bad.append(x)
 if bad:raise ValueError('historical drift '+str(bad[:30]))
 check(root,read(meta/'old_code_seal.json'));baseline=read(root/'provenance/baseline_manifest.json')
 for folder in (root,Path(baseline['source_root'])):
  for x in baseline['files']:
   if sha(folder/x['path'])!=x['sha256'] or (folder/x['path']).stat().st_mode&0o777!=x['mode']:raise ValueError('original/copy179 drift '+x['path'])
 for n,h in OLDSHAS.items():
  if sha(out/'runs'/OLD/n)!=h:raise ValueError('old18 anchor drift')
 return {'status':'PASS','old_output_files':len(files),'old_code_files':len(read(meta/'old_code_seal.json')),'old18_three_external_SHA_unchanged':True,'original_and_copy179_hash_mode_unchanged':True,'all_old_science_and_freezes_unchanged':True,'global_index_only_changed_with_original_bytes_historical_mapping':mapping,'no_old_manifest_resigned':True}

def audit_all(out,meta,root):
 rows=read(meta/'index.json')['cases'][18:];dest=meta/'receipts/independent_basic_audit';dest.mkdir(parents=True,exist_ok=True);results=[]
 for i,row in enumerate(rows):
  b=out/row['archive'];r=audit(b);dump(dest/(row['case']+'.json'),r);results.append({'case':row['case'],'status':r['status'],'snapshot_sha256':r['snapshot_sha256'],'proof_scope':r.get('scope')})
  if (i+1)%30==0:print('independent source/Program audits '+str(i+1)+'/'+str(len(rows)),flush=True)
 dump(meta/'receipts/independent_basic_audit_summary.json',{'cases':results,'PASS':len(results),'independent_of_builder':True,'scope':'exact source expressions/dependencies, normalized work and configuration; shared source frontend and fixed count assumptions remain; no claim of all-case full SSA/device numerical certification'})
 return len(results)

def delivery(out,meta,root):
 index=read(meta/'index.json');assert index['success_count']==378 and not index['unsuccessful'];rows=index['cases'];assert len({r['case'] for r in rows})==378
 baseline_files=read(root/'provenance/baseline_manifest.json')['files'];input_rows=[];output_rows=[];code_variants={};groups=__import__('collections').Counter({'baseline':18});tags=__import__('collections').Counter();schema=[]
 for row in rows:
  if row['case'] in read(meta/'old18_cases.json'):continue
  b=out/row['archive'];current=out/row['current_package']
  from .worker import validate
  validate(b,row['input_sha256'])
  f=read(b/'archive_freeze.json');check(b,f['files']);check(current,f['files']);check(b,read(b/'input_freeze.json')['files'])
  assert sha(b/'input_freeze.json')==row['input_sha256'];assert sha(b/'output_freeze.json')==row['output_sha256'];assert sha(b/'archive_freeze.json')==row['archive_sha256'];assert read(b/'migration_receipt.json')['status']=='PASS';pred=read(b/'prediction.json');assert math.isfinite(pred['kernel_body_us']) and pred['kernel_body_us']>0
  # Each case code, loader, defaults and independent profile match its local freeze.
  for x in baseline_files:
   if sha(b/'code/TileSight'/x['path'])!=x['sha256']:raise ValueError('case official baseline drift')
  for n in ('tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json'):
   assert sha(b/'code/TileSight'/n)==sha(root/n)
  cfg=read(b/'configuration.json');assert not cfg['Options']['kernel_launch_s'] and not cfg['Options']['host_dispatch_s'];assert cfg['capacity_sources']['communication_proxy']['latency']>0
  imports=read(b/'migration_receipt.json')['actual_imports'];assert all('c500_coverage_migrate_' in p for p in imports['modules'].values())
  analysis=read(b/'AnalysisResult.json')
  for path,node in analysis['ops']:
   if node['kind']=='sync':assert all(g['completion_latency_s']>0 for g in node['cost_groups']),'unpriced sync'
  guard=read(b/'read_guard.json');assert guard['forbidden_timing_files_attempts']==0 and guard['GPU_import_attempts']==0
  groups[pred['primary_group']]+=1;tags.update(pred['assumption_tags']);input_rows.append({'case':row['case'],'path':str((b/'input_freeze.json').relative_to(out)),'sha256':row['input_sha256'],'Program_sha256':sha(b/'Program.snapshot.json'),'configuration_sha256':sha(b/'configuration.json'),'assumption_registry_sha256':sha(b/'assumption_registry.json')});output_rows.append({'case':row['case'],'output_path':str((b/'output_freeze.json').relative_to(out)),'sha256':row['output_sha256'],'archive_path':str((b/'archive_freeze.json').relative_to(out)),'archive_sha256':row['archive_sha256'],'replay':str((b/'migration_receipt.json').relative_to(out))})
  code=manifest(b/'code/TileSight/tilesight/c500_prediction/coverage_v1');signature=__import__('hashlib').sha256(json.dumps(code,sort_keys=True).encode()).hexdigest();code_variants.setdefault(signature,{'files':code,'cases':[]})['cases'].append(row['case'])
  schema.append({'case':row['case'],'assumptions':pred['assumption_tags'],'primary_group':pred['primary_group'],'model_support':str((current/'model_support.json').relative_to(out)),'Program':str((current/'Program.snapshot.json').relative_to(out)),'configuration':str((current/'configuration.json').relative_to(out)),'AnalysisResult':str((current/'AnalysisResult.json').relative_to(out)),'Perfetto':str((current/'Perfetto.json').relative_to(out)),'replay':str((current/'replay.py').relative_to(out))})
 dump(meta/'input_freeze_manifest.json',{'cases':input_rows,'retained18':OLDSHAS,'scope':'each input was frozen before its own analyze; this manifest aggregates existing immutable input anchors, no re-signing'})
 dump(meta/'output_freeze_manifest.json',{'cases':output_rows,'retained18':OLDSHAS,'success':378,'comparison_status':'pending'})
 dump(meta/'code_manifest.json',{'final_tools':code_files(root),'case_code_versions':code_variants,'freeze_basis':'every case input freezes exact local code; later tool hardening is a new frozen variant, not mutation of earlier bundles'})
 dump(meta/'artifact_index378.json',{'new360':schema,'retained18':read(meta/'current_prediction_index.predict18.original.json')['cases'],'groups':dict(groups),'assumption_tag_counts':dict(tags),'exclusions':['118_gemm_fp8_s1_d1','118_gemm_fp8_s2_d1'],'comparison_status':'pending'})
 with (meta/'predictions378.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['case','predicted_core_kernel_us','status','primary_group','current_package','comparison_status'])
  for row in sorted(rows,key=lambda x:x['case']):
   p=read(out/row['current_package']/'prediction.json');w.writerow([row['case'],format(p['kernel_body_us'],'.17g'),'success',p.get('primary_group','baseline'),row['current_package'],'pending'])
 return {'success':378,'new360':360,'groups':dict(groups),'tags':dict(tags),'case_code_variants':len(code_variants),'local_freeze_published_validation':'PASS','replay360':'PASS','target_time_access_attempts':0,'physical_cost_verified':False}

VERIFY_SCRIPT='''import sys,json,hashlib,argparse
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('--archive-sha256',required=True);a=p.parse_args()
freeze=BASE/'archive_freeze.json'
if sha(freeze)!=a.archive_sha256:raise ValueError('external archive SHA mismatch')
s=json.loads(freeze.read_text())
for name,h in s['files'].items():
 q=BASE/name
 if q.is_symlink() or not q.resolve().is_relative_to(BASE) or sha(q)!=h:raise ValueError('artifact drift '+name)
print(json.dumps({'status':'PASS','read_only':True,'files':len(s['files']),'archive_sha256':a.archive_sha256}))
'''

def append_local_receipts(out,meta):
 index=read(meta/'index.json')
 for row in index['cases'][18:]:
  base=out/row['archive'];published=out/row['current_package'];dest=base/'delivery';dest.mkdir(exist_ok=True)
  (dest/'verify_archive.py').write_text(VERIFY_SCRIPT);shutil.copy2(meta/'receipts/independent_basic_audit'/(row['case']+'.json'),dest/'independent_basic_audit.json')
  dump(dest/'appendix_freeze.json',{'core_archive_sha256':row['archive_sha256'],'files':manifest(dest),'scope':'append-only final review/readonly verification; original input/output/core archive freezes unchanged'})
  shutil.copytree(dest,published/'delivery',dirs_exist_ok=True);row['delivery_appendix_sha256']=sha(dest/'appendix_freeze.json');row['readonly_verify']=str((published/'delivery/verify_archive.py').relative_to(out))
 dump(meta/'index.json',index);dump(out/'current_prediction_index.json',index)
 return len(index['cases'])-18

def freeze_campaign(out,meta,root):
 if (meta/'campaign_freeze.json').exists():raise FileExistsError('campaign freeze write once')
 index=read(meta/'index.json');assert index['success_count']==378
 files={str(f.relative_to(out)):sha(f) for f in meta.rglob('*') if f.is_file() and f.name not in ('campaign_freeze.json','campaign_freeze.sha256') and 'postfreeze' not in f.parts}
 files['current_prediction_index.json']=sha(out/'current_prediction_index.json')
 for row in index['cases']:
  b=out/row['archive'];pub=out/row['current_package']
  names=('input_freeze.json','output_freeze.json','archive_freeze.json')
  for name in names:
   if (b/name).exists():files[str((b/name).relative_to(out))]=sha(b/name)
   if (pub/name).exists():files[str((pub/name).relative_to(out))]=sha(pub/name)
  if row['case'] not in read(meta/'old18_cases.json'):
   for folder in (b,pub):files[str((folder/'delivery/appendix_freeze.json').relative_to(out))]=sha(folder/'delivery/appendix_freeze.json')
 for n,h in OLDSHAS.items():files['runs/'+OLD+'/'+n]=h
 dump(meta/'campaign_freeze.json',{'schema':'coverage.campaign-freeze.v1','run_id':meta.name,'success':378,'excluded':2,'files':files,'transitive_evidence':'each immutable case input/output/archive freeze + local final appendix; retained18 linked to original external three anchors; readonly verifier validates case manifests without re-signing','comparison_status':'pending','statement':'预测已冻结，尚未进行本轮实测误差比较'})
 anchor=sha(meta/'campaign_freeze.json');(meta/'campaign_freeze.sha256').write_text(anchor+'  campaign_freeze.json\n');return anchor
