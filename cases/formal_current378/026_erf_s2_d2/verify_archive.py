"""Read-only standalone verification of this candidate and declared closure."""
from pathlib import Path
import argparse,json,hashlib,os
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(base,expected=None):
    base=Path(base).resolve();freeze=base/'archive_freeze.json'
    pin=expected or (base/'archive_freeze.sha256').read_text().strip()
    if sha(freeze)!=pin:raise ValueError('archive external pin mismatch')
    record=json.loads(freeze.read_text())
    manifest=base/'artifact_manifest.json'
    if sha(manifest)!=record['artifact_manifest_sha256']:raise ValueError('manifest drift')
    members=json.loads(manifest.read_text())
    for rel,h in members['files'].items():
        p=base/rel
        if p.is_symlink()or not p.resolve().is_relative_to(base)or sha(p)!=h:
            raise ValueError('candidate member drift '+rel)
    for rel,item in members['links'].items():
        p=base/rel
        if not p.is_symlink()or os.readlink(p)!=item['target']or sha(p)!=item['target_sha256']:
            raise ValueError('declared external measurement drift '+rel)
    for name in ('input_freeze.json','output_freeze.json'):
        f=json.loads((base/name).read_text())
        for rel,h in f['files'].items():
            if sha(base/rel)!=h:raise ValueError('science freeze drift '+rel)
    closure=json.loads((base/'shared_model_closure.json').read_text())
    if sha(Path(closure['archive']))!=closure['archive_sha256']:raise ValueError('shared frozen source drift')
    return {'status':'pass','files':len(members['files']),'links':len(members['links']),
            'archive_freeze_sha256':pin,'new_analyze_calls':0}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--expected-sha256');a=p.parse_args()
    print(json.dumps(verify(a.base,a.expected_sha256),sort_keys=True))
