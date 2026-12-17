"""Read-only verification of a pinned new M1 archive/delivery manifest."""
from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--manifest-sha256',required=True);a=p.parse_args()
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
if sha(a.manifest)!=a.manifest_sha256:raise SystemExit('manifest external SHA mismatch')
root=a.root.resolve();data=json.loads(a.manifest.read_text());fail=[]
for row in data['files']:
 path=(root/row['path']).resolve()
 if not path.is_relative_to(root) or not path.is_file() or sha(path)!=row['sha256'] or path.stat().st_size!=row['size']:fail.append(row['path'])
print(json.dumps({'status':'pass' if not fail else 'failed','records':len(data['files']),'failures':fail,'mode':'read_only'}));raise SystemExit(bool(fail))
