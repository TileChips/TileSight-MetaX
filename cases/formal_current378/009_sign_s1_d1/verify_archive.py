"""Read-only prediction core package verification; no model or timing reads."""
from pathlib import Path
import argparse,json,hashlib
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def verify(base,pin,shared=None):
 p=base/'package_manifest.json'
 if sha(p)!=pin:raise ValueError('external package pin mismatch')
 d=json.loads(p.read_text());errors=[]
 for rel,h in d['files'].items():
  q=(base/rel).resolve()
  if not q.is_relative_to(base.resolve())or not q.is_file()or sha(q)!=h:errors.append(rel)
 f=json.loads((base/'input_freeze.json').read_text());meta=json.loads((base/'shared_model_closure.json').read_text())['runtime_members']
 if shared:
  for rel,h in meta.items():
   if sha(Path(shared)/rel)!=h:errors.append('shared:'+rel)
 a=json.loads((base/'archive_freeze.json').read_text())
 if sha(base/'artifact_manifest.json')!=a['artifact_manifest_sha256']:errors.append('original core archive')
 result={'status':'pass'if not errors else'failed','files_checked':len(d['files']),'shared_runtime_checked':len(meta)if shared else'not_run; provide --shared','package_sha256':pin,'errors':errors,'no_analyze':True};return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--package-sha256',required=True);p.add_argument('--shared',type=Path);a=p.parse_args();r=verify(a.base,a.package_sha256,a.shared);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='pass')
