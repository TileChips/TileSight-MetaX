import json,hashlib
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def manifest(root):return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
def check(root,files):
 for n,h in files.items():
  p=root/n
  if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):raise ValueError('unsafe path '+n)
  if sha(p)!=h:raise ValueError('hash drift '+str(p))
def operations(snapshot):
 result=[]
 def visit(x):
  if isinstance(x,dict):
   if x.get('type') in ['Load','Store','Compute','Sync'] and 'op_id' in x:result.append(x)
   else:
    for v in x.values():visit(v)
  elif isinstance(x,list):
   for v in x:visit(v)
 visit(snapshot);return result
