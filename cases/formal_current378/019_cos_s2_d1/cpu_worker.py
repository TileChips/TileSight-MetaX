"""Campaign-only batch gate and IO guard; official CPU worker/run unchanged."""
from pathlib import Path
import sys,json,hashlib,runpy,os,importlib.abc
from common import check_batch
args=sys.argv[1:];base=Path(args[args.index('--base')+1]).resolve();mode=args[args.index('--mode')+1]
i=args.index('--batch-sha256');pin=args[i+1];del args[i:i+2]
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
frozen=json.loads((base/'input_freeze.json').read_text());ticket=json.loads((base/'BATCH_INPUT_FREEZE.json').read_text())
check_batch(ticket,pin,frozen['case'],sha(base/'input_freeze.json'))
# The batch gate is complete before the official worker can import or call analyze.
for rel,h in frozen['files'].items():
 p=(base/rel).resolve()
 if not p.is_relative_to(base)or sha(p)!=h:raise ValueError('input drift before official worker '+rel)
root=Path('/data/c500/c500_learning');denials=[];unexpected=[]
class ImportGuard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0]in{'torch','tileops','tilelang','tvm','tvm_ffi'}or any(fullname.startswith('tilesight.c500_prediction.'+x)for x in('compiler_frontend','program_builder','execution_ir')):raise ImportError('target/frontend dependency denied '+fullname)
sys.meta_path.insert(0,ImportGuard())
def hook(event,values):
 if event in('subprocess.Popen','os.system','os.exec','os.posix_spawn'):raise PermissionError('no child/JIT')
 if event=='open'and values and isinstance(values[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(values[0])).resolve();inside=p.is_relative_to(base)
  if p.is_relative_to(root)and not p.is_relative_to(root/'.venvs/c500-20261025')and not inside:raise PermissionError('original project read denied')
  if p.is_relative_to(Path('/tmp'))and not inside:raise PermissionError('other tmp archive denied')
  flags=values[2]if len(values)>2 and isinstance(values[2],int)else 0
  writing=bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:
   if not inside or str(p.relative_to(base))in frozen['files']or p.name in('input_freeze.json','BATCH_INPUT_FREEZE.json'):raise PermissionError('frozen/outside writes denied')
 if event=='ctypes.dlopen'and values and values[0]and('/run/'in str(values[0])or'/tmp/'in str(values[0])):raise PermissionError('archived shared library denied')
sys.addaudithook(hook)
for path in(root/'TileSight_c500_20261030/tilesight/__init__.py',root/'src/TileSight_75428c41b7a1/tilesight/__init__.py',root/'TileOPs-Metax_20f4badf6919/tileops/__init__.py',root/'run/150TestCASES_C500_20261029/README.md',Path(json.loads((base/'origin.json').read_text())['attempt'])/'program.py'):
 try:path.read_bytes()
 except PermissionError:denials.append(str(path))
 else:raise AssertionError('original archive readable')
sys.argv=[str(base/'official_cpu_worker.py'),*args]
runpy.run_path(str(base/'official_cpu_worker.py'),run_name='__main__')
loaded={n:str(Path(m.__file__).resolve())for n,m in sys.modules.items()if n.startswith('tilesight')and getattr(m,'__file__',None)}
if not loaded or any(not Path(p).is_relative_to(base/'code/ts')for p in loaded.values()):raise ValueError('nonlocal TS import')
if any(n.split('.')[0]in{'torch','tileops','tilelang','tvm','tvm_ffi'}for n in sys.modules):raise ValueError('target runtime imported')
receipt={'status':'pass','batch_pin':pin,'case_input_freeze_sha256':sha(base/'input_freeze.json'),'mode':mode,'explicit_read_denials':denials,'imports':loaded,'frontend_imports':[],'target_runtime_imports':[],'official_cpu_worker_sha256':sha(base/'official_cpu_worker.py'),'official_cpu_prediction_sha256':sha(base/'code/ts/tilesight/c500_prediction/unified_workflow/cpu_prediction.py'),'batch_gate_before_official_worker':True}
(base/('batch_guard_'+mode+'.json')).write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
