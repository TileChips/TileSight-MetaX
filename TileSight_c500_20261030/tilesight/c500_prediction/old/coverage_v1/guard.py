"""CPU-only prediction process read guard, installed before tilesight imports."""
import sys,os
from pathlib import Path

def install(denied=()):
 roots=[os.path.realpath(x) for x in denied];events={'denied_roots':roots,'forbidden_timing_files_attempts':0,'GPU_import_attempts':0}
 def guard(event,args):
  if event=='import' and args and str(args[0]).split('.')[0] in ('torch','tileops','tilelang'):
   events['GPU_import_attempts']+=1;raise PermissionError('target runtime import prohibited')
  if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=os.path.realpath(os.fsdecode(args[0]));base=os.path.basename(p).lower()
   if any(p==r or p.startswith(r+os.sep) for r in roots):raise PermissionError('original source root denied: '+p)
   if base in ('result.json','samples.csv','samples.json','mcpti_activities.csv','executable.so','params.pkl') or base.endswith(('.pkl','.pickle')) or ('mcpti' in base and base.endswith(('.csv','.jsonl'))) or ('samples' in base and base.endswith(('.csv','.jsonl'))):
    events['forbidden_timing_files_attempts']+=1;raise PermissionError('target timing/executable artifact denied: '+p)
  if event=='ctypes.dlopen' and args and args[0] and 'executable.so' in str(args[0]):raise PermissionError('target library execution denied')
 sys.addaudithook(guard)
 for root in roots:
  try:open(root+'/__explicit_denial_probe__','rb')
  except PermissionError:pass
  else:raise AssertionError('denial hook failed')
 return events
