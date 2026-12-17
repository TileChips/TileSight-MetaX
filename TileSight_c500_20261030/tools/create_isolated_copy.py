from pathlib import Path
import os, json, hashlib, shutil, subprocess, stat, uuid
P=Path.cwd(); src=P/'src/TileSight_75428c41b7a1'; dst=P/'TileSight_c500_20261030'; out=P/'run/150Test_TS_predict_20261030'
assert not dst.exists() or not any(dst.iterdir()), 'Do not overwrite nonempty existing package'
rid='static_20261030_'+uuid.uuid4().hex[:8]; meta=out/'runs'/rid; meta.mkdir(parents=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def git(*args): return subprocess.check_output(['git','-C',str(src),*args],text=True)
excluded=[]; files=[]
for root,ds,fs in os.walk(src):
 for d in list(ds):
  if d in {'.git','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.ipynb_checkpoints','build','dist'} or d.endswith('.egg-info'):
   excluded.append({'path':str((Path(root)/d).relative_to(src)), 'reason':'Git metadata or generated/non-source cache'});ds.remove(d)
 for n in sorted(fs):
  p=Path(root)/n;rel=p.relative_to(src)
  if p.suffix in {'.pyc','.pyo'}:excluded.append({'path':str(rel),'reason':'bytecode'});continue
  assert not p.is_symlink(),str(p)
  q=dst/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
  s=p.stat();t=q.stat();assert sha(p)==sha(q) and s.st_ino!=t.st_ino and s.st_mode==t.st_mode and s.st_mtime_ns==t.st_mtime_ns
  files.append({'path':str(rel),'sha256':sha(p),'size':s.st_size,'mode':stat.S_IMODE(s.st_mode),'mtime_ns':s.st_mtime_ns,'source_inode':s.st_ino,'copy_inode':t.st_ino})
base=dst/'provenance';base.mkdir()
dump(base/'baseline_manifest.json',{'upstream_head':git('rev-parse','HEAD').strip(),'branch':git('branch','--show-current').strip(),'source_root':str(src),'copy_root':str(dst),'files':files,'exclusions':excluded,'mapping':'source_root / path -> copy_root / path; independent physical copy','attributes':'sha256,size,mode,mtime_ns verified; ownership/ctime not preserved'})
(base/'upstream_status.txt').write_text(git('status','--short','--untracked-files=all'))
(base/'upstream_diff.patch').write_text(git('diff','--binary','HEAD'))
(base/'upstream_untracked.txt').write_text(git('ls-files','--others','--exclude-standard'))
shutil.copy2(P/'tools/c500_profile.py',dst/'tools/c500_profile.py') if (dst/'tools').exists() else None
(dst/'tools').mkdir(exist_ok=True);shutil.copy2(P/'tools/c500_profile.py',dst/'tools/c500_profile.py')
shutil.copy2(P/'C500_PREDICTION_DEFAULTS.json',base/'C500_PREDICTION_DEFAULTS.original.json')
c=json.loads((P/'C500_PREDICTION_DEFAULTS.json').read_text());c.update(tilesight_root='.',architecture_source='tilesight/arch/c500.py',microbenchmark_data='profiles/c500_microbenchmark_gemm_2026-08-16.json',prediction_entry='tools/c500_workflow.py');dump(dst/'C500_PREDICTION_DEFAULTS.json',c)
dump(base/'config_migration.json',{'original':str(P/'C500_PREDICTION_DEFAULTS.json'),'original_local':'provenance/C500_PREDICTION_DEFAULTS.original.json','original_sha256':sha(P/'C500_PREDICTION_DEFAULTS.json'),'migrated':'C500_PREDICTION_DEFAULTS.json','migrated_sha256':sha(dst/'C500_PREDICTION_DEFAULTS.json'),'changes':'Only package-local paths and workflow entry; original bytes preserved','profile_helper_sha256':sha(dst/'tools/c500_profile.py')})
dump(meta/'bootstrap.json',{'run_id':rid,'copy_files':len(files),'baseline':str(base/'baseline_manifest.json')})
(out/'ACTIVE_STAGE1_RUN.txt').write_text(rid+'\n')
print(json.dumps({'run_id':rid,'files':len(files),'excluded':len(excluded)}))
