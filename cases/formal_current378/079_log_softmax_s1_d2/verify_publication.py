"""Read-only normalization publication verification. No TS import or analyze."""
from pathlib import Path
import argparse,json,hashlib,os,stat
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(base,pin):
 p=Path(base).resolve(strict=True);assert sha(p/'publication_freeze.json')==pin
 f=load(p/'publication_freeze.json');assert sha(p/'publication_manifest.json')==f['manifest_sha256'];assert sha(p/'package_freeze.json')==f['package_freeze_sha256']
 m=load(p/'publication_manifest.json');count=0
 for rel,x in m['objects'].items():
  q=p/rel;s=q.lstat();assert stat.S_IMODE(s.st_mode)==x['mode'],rel
  assert(s.st_dev,s.st_ino)==(x['dev'],x['ino']),rel
  if x['kind']=='file':assert s.st_size==x['size']and sha(q)==x['sha256']and s.st_mtime_ns==x['mtime_ns'],rel
  elif x['kind']=='link':
   assert q.is_symlink()and os.readlink(q)==x['target'],rel;t=q.resolve(strict=True).stat();assert(t.st_dev,t.st_ino)==(x['resolved_dev'],x['resolved_ino']),rel
   if 'resolved_sha256'in x:assert sha(q)==x['resolved_sha256'],rel
  else:assert q.is_dir()and not q.is_symlink(),rel
  count+=1
 d=load(p/'dependency_locations.json');registry=load(d['version_registry']);assert Path(registry['physical_location']).resolve()==p
 assert registry['original_archive_freeze_sha256']==sha(p/'archive_freeze.json');assert Path(d['original_run']).resolve()==p
 for rel,h in load(p/'shared_model_closure.json')['runtime_members'].items():assert sha(p/rel)==h,rel
 assert sha(Path(d['source_archive']))==d['source_archive_sha256']
 return {'status':'pass','case':m['case'],'objects':count,'canonical_base':str(p),'publication_freeze_sha256':pin,'analyze':'not_run'}
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--base',required=True);a.add_argument('--publication-freeze-sha256',required=True);v=a.parse_args();print(json.dumps(verify(v.base,v.publication_freeze_sha256)))
