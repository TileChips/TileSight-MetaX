import json,hashlib,ast,math
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def manifest(p):return {str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
def check(p,m):
 for f,h in m.items():
  q=p/f
  if q.is_symlink() or not q.resolve().is_relative_to(p.resolve()):raise ValueError('unsafe manifest path '+f)
  if sha(q)!=h:raise ValueError('hash drift '+str(q))
def fn(n):return n.attr if isinstance(n,ast.Attribute) else n.id if isinstance(n,ast.Name) else ast.unparse(n)
def literal(n):
 try:return ast.literal_eval(n)
 except (ValueError,TypeError):return None
def expr(n):return ast.unparse(n)
def dt(d):return {'float16':'fp16','bfloat16':'bf16','float32':'fp32','float64':'fp64','bool':'bool','uint8':'uint8','int8':'int8','int32':'int32','int64':'int64'}[d]
def operations(s):
 out=[]
 def walk(x):
  if isinstance(x,dict):
   if x.get('type') in ('Compute','Load','Store','Sync') and 'op_id' in x:out.append(x)
   else:
    for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
 walk(s);return out
class PendingAdapter(Exception):pass
class AddressCondition(Exception):pass
