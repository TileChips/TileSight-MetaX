"""Read-only case archive verifier; no TS import or analyze."""
from pathlib import Path
import hashlib,json,argparse

def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def verify(base):
 b=Path(base).resolve(strict=True);f=read(b/'archive_freeze.json');assert sha(b/'artifact_manifest.json')==f['artifact_manifest_sha256']
 manifest=read(b/'artifact_manifest.json')
 for rel,h in manifest['files'].items():assert sha(b/rel)==h,rel
 for name in('input_freeze.json','output_freeze.json'):
  assert sha(b/name)==f[name.replace('.json','_sha256')]
  for rel,h in read(b/name)['files'].items():assert sha(b/rel)==h,(name,rel)
 closure=read(b/'shared_model_closure.json');assert sha(closure['archive'])==closure['archive_sha256']
 for rel,h in closure['runtime_members'].items():assert sha(b/rel)==h,rel
 assert sha(b/'comparison/comparison.json')==f['comparison_sha256']
 return {'status':'pass','case':manifest['case'],'objects':len(manifest['files']),'analyze':'not_run'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();print(json.dumps(verify(a.base)))
