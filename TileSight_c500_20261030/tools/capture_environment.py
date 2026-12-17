"""CPU import/provenance capture. No target kernels or compilation."""
import sys,json,subprocess,importlib,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from c500_profile import load_c500
from tilesight.c500_prediction.workflow import dump,sha,guard_imports,verify_baseline
arch,profile=load_c500()
v={'python':sys.version,'executable':sys.executable,'profile':profile,'modules':{},'versions':{},'checkouts':{}}
for name in ['tilesight','tileops','tilelang','torch','numpy']:
 m=importlib.import_module(name);v['modules'][name]={'file':m.__file__,'version':getattr(m,'__version__',None)}
for name in ['tilesight','tileops','tilelang','torch','numpy','sympy','pandas']:
 try:v['versions'][name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:v['versions'][name]='not installed distribution'
for name,path in [('tileops',ROOT.parent/'TileOPs-Metax_20f4badf6919'),('tilelang',ROOT.parent/'src/TileLang_MetaX_0_1_13_ee99db66')]:
 def g(*a):return subprocess.check_output(['git','-C',str(path),*a],text=True)
 v['checkouts'][name]={'path':str(path),'head':g('rev-parse','HEAD').strip(),'branch':g('branch','--show-current').strip(),'status':g('status','--short','--untracked-files=all'),'diff_sha256':__import__('hashlib').sha256(g('diff','--binary','HEAD').encode()).hexdigest()}
 assert v['checkouts'][name]['head']=={'tileops':'20f4badf6919fd0cf838481023c76e9fc07dcbeb','tilelang':'ee99db668929e2da70b1e01ae70d0f59bb0e455d'}[name]
v['tilesight_modules']=guard_imports(ROOT);v['baseline']=verify_baseline(ROOT,True)
dump(ROOT/'provenance/runtime_environment.json',v)
print(json.dumps({'status':'PASS','baseline_files':v['baseline']['files'],'module_paths':{n:m['file'] for n,m in v['modules'].items()}},indent=2))
