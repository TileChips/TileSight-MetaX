"""M2 CPU regression runner using preserved M0 runtime/read/analyze guards."""
import run_cpu_tests as base
import argparse,json,unittest,time,sys,importlib.metadata
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
if out.parent!=base.ROOT/'run' or not out.name.startswith('ts_c500_v1_m2_'):raise ValueError('M2 campaign output required')
start=time.monotonic();suite=unittest.TestLoader().discover(str(base.HERE),pattern='test_*.py');r=unittest.TextTestRunner(verbosity=2,resultclass=base.RecordingResult).run(suite)
from test_official import PROBE_RESULTS
imports={n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items() if n.startswith('tilesight') and getattr(m,'__file__',None)};valid=all(p.startswith(str(base.COPY)+'/') for p in imports.values());deps={}
for n in ('numpy','scipy','ml-dtypes','Cython','tilelang','tileops','torch','tvm-ffi'):
 try:deps[n]=importlib.metadata.version(n)
 except importlib.metadata.PackageNotFoundError:deps[n]='missing'
result={'schema':'ts-c500.m2.cpu-tests/1','status':'pass' if r.wasSuccessful() and valid and not any(base.EVENTS.values()) else 'failed','tests_run':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'skipped':len(r.skipped),'records':r.records,'official_probes':PROBE_RESULTS,'all_tilesight_from_copy':valid,'actual_imports':imports,'guard_events':base.EVENTS,'dependency_metadata_only':deps,'python':sys.version,'python_executable':sys.executable,'elapsed_seconds':time.monotonic()-start,'not_run':['analyze','GPU','JIT','compilation','target timing','new shape','comparison','calibration']}
(out/'cpu_tests.json').write_text(json.dumps(result,indent=2)+'\n');(out/'official_probes.json').write_text(json.dumps(PROBE_RESULTS,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','tests_run','failures','errors','skipped','guard_events')}));raise SystemExit(result['status']!='pass')
