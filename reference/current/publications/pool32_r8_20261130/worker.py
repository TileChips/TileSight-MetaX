from pathlib import Path
import sys, json, os, importlib.util, hashlib
from dataclasses import asdict
p,lib,out=map(lambda x:Path(x).resolve(),sys.argv[1:4]);out.mkdir()
roots=[p,lib,out];project=Path('/data/c500/c500_learning')
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  f=Path(os.fsdecode(args[0])).resolve()
  if f.is_relative_to(project) and not (any(f.is_relative_to(k) for k in roots) or f.is_relative_to(project/'.venvs')):raise PermissionError(str(f))
  if f.is_relative_to(p) and not f.is_relative_to(out) and not (f.is_relative_to(lib) or f.name in ('program_snapshot.json','configuration.json','reader.py')):raise PermissionError(str(f))
sys.addaudithook(guard)
def module(name,f):
 s=importlib.util.spec_from_file_location(name,f);v=importlib.util.module_from_spec(s);s.loader.exec_module(v);return v
r=module('reader',p/'reader.py');sys.meta_path.insert(0,r.CPUOnlyImports());sys.path.insert(0,str(lib));import tilesight as ts
assert Path(ts.__file__).resolve()==lib/'tilesight/__init__.py'
arch,info=module('profile',lib/'tools/c500_profile.py').load_c500()
snap=json.loads((p/'program_snapshot.json').read_bytes());pr=ts.program_from_snapshot(snap);assert r.canonical(ts.program_to_snapshot(pr))==r.canonical(snap)
opts,ctx=r.configuration(json.loads((p/'configuration.json').read_bytes()),arch);res=ts.analyze(pr,arch,options=opts,context=ctx);assert not res.diagnostics.unsupported
ln,=pr.launches;x=res.launches[ln.name];assert x.launch_overhead_s==opts.kernel_launch_s==2.5590829749474158e-6 and x.host_dispatch_s==0 and abs(x.total_s-x.kernel_body_s-x.launch_overhead_s)<1e-16
from tilesight.modeling.program import perfetto_trace
for name,v in [('analysis_result',res.to_snapshot()),('prediction',dict(core_launch=ln.name,prediction_field='core_launch.total_s',prediction_us=x.total_s*1e6,kernel_body_us=x.kernel_body_s*1e6,launch_overhead_us=x.launch_overhead_s*1e6)),('perfetto',perfetto_trace(res))]:(out/(name+'.json')).write_bytes(r.canonical(v))
(out/'import.json').write_text(json.dumps({'tilesight':ts.__file__,'arch':info['architecture_sha256'],'profile':info.get('microbenchmark_sha256')}))
