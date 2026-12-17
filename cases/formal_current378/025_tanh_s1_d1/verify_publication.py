"""Read-only pinned current-package verification, canonical base + exact links."""
from pathlib import Path
import argparse,json,hashlib,stat,os
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def verify(base,freeze_pin):
 base=Path(base).resolve();f=base/'publication_freeze.json'
 if sha(f)!=freeze_pin:raise ValueError('external publication freeze mismatch')
 frozen=json.loads(f.read_text());m=base/'publication_manifest.json'
 if sha(m)!=frozen['manifest_sha256']:raise ValueError('publication manifest drift')
 d=json.loads(m.read_text());errors=[]
 for rel,r in d['objects'].items():
  p=base/rel
  if not os.path.lexists(p):errors.append(rel+':missing');continue
  s=p.lstat()
  if stat.S_IMODE(s.st_mode)!=r['mode']:errors.append(rel+':mode')
  if r['type']=='file':
   if not stat.S_ISREG(s.st_mode)or s.st_size!=r['size']or sha(p)!=r['sha256']or s.st_mtime_ns!=r['mtime_ns']:errors.append(rel+':bytes/metadata')
  elif r['type']=='symlink':
   if not p.is_symlink()or os.readlink(p)!=r['target']:errors.append(rel+':link')
   elif r.get('target_sha256')and sha(p.resolve())!=r['target_sha256']:errors.append(rel+':target bytes')
   elif not p.resolve().exists():errors.append(rel+':dangling')
  elif not p.is_dir():errors.append(rel+':directory')
 closure=json.loads((base/'shared_model_closure.json').read_text());loc=json.loads((base/'dependency_locations.json').read_text());runtime=Path(loc['runtime_shared']).resolve()
 for rel,h in closure['runtime_members'].items():
  p=(runtime/rel).resolve()
  if not p.is_relative_to(runtime)or sha(p)!=h:errors.append('runtime:'+rel)
 if sha(Path(loc['source_archive']))!=closure['archive_sha256']:errors.append('shared source archive')
 registry=json.loads(Path(loc['version_registry']).read_text())
 if registry['original_package_freeze_sha256']!=sha(base/'package_freeze.json')or Path(registry['physical_location']).resolve()!=base:errors.append('version registry identity')
 if Path(loc['original_run']).resolve()!=base:errors.append('original versioned run alias')
 return {'status':'pass'if not errors else'failed','canonical_base':str(base),'objects':len(d['objects']),'runtime_members':len(closure['runtime_members']),'publication_freeze_sha256':freeze_pin,'errors':errors,'analyze':'not_run'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--publication-freeze-sha256',required=True);a=p.parse_args();r=verify(a.base,a.publication_freeze_sha256);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='pass')
