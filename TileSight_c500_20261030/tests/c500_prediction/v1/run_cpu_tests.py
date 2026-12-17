"""Reproducible CPU M0 checks. Explicit standalone copy, runtime/read guards.

Run through deploy/c500_20261025/run-python, with PYTHONDONTWRITEBYTECODE=1.
No pytest/plugin discovery, archived code imports or target runtime imports.
"""
from pathlib import Path
import argparse
import importlib.abc
import importlib.metadata
import json
import os
import sys
import unittest
import time

HERE=Path(__file__).resolve().parent
COPY=HERE.parents[2]
ROOT=COPY.parent
sys.path.insert(0,str(COPY));sys.path.insert(0,str(HERE))
EVENTS={"blocked_runtime_imports":[],"blocked_archive_payloads":[],"blocked_analyze_calls":[],"blocked_processes":[]}
class NoTargetRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','tileops','tilelang','tvm','tvm_ffi'}:
            EVENTS['blocked_runtime_imports'].append(fullname);raise ImportError('M0 CPU runtime prohibited: '+fullname)
sys.meta_path.insert(0,NoTargetRuntime())
def audit(event,args):
    if event=='subprocess.Popen' or event in {'os.system','os.exec','os.posix_spawn'}:
        EVENTS['blocked_processes'].append(event);raise PermissionError('CPU M0 runner prohibits child processes')
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();name=p.name.lower()
        in_science=any(x in p.parts for x in ('150Test_TS_predict_20261030','150TestCASES_C500_20261029'))
        if in_science:
            if name in {'result.json','prediction.json','analysisresult.json','params.pkl','inputs.pt','executable.so'} or name.endswith(('.pkl','.pt','.so')) or 'samples' in name or ('mcpti' in name and p.suffix in {'.csv','.jsonl'}):
                EVENTS['blocked_archive_payloads'].append(str(p));raise PermissionError('M0 forbidden scientific payload: '+str(p))
            mode=args[1] if len(args)>1 else None
            if isinstance(mode,str) and any(x in mode for x in 'wax+'):
                raise PermissionError('historical science readonly')
    if event=='ctypes.dlopen' and args and args[0] and '/run/' in str(args[0]):
        raise PermissionError('archived native library prohibited')
sys.addaudithook(audit)
def profile(frame,event,arg):
    if event=='call' and frame.f_code.co_name=='analyze' and frame.f_globals.get('__name__','').startswith('tilesight'):
        EVENTS['blocked_analyze_calls'].append(frame.f_globals['__name__']);raise RuntimeError('M0 prohibits analyze')
sys.setprofile(profile)

class RecordingResult(unittest.TextTestResult):
    def __init__(self,*a,**k):super().__init__(*a,**k);self.records=[]
    def addSuccess(self,test):super().addSuccess(test);self.records.append({'test':test.id(),'status':'pass'})
    def addError(self,test,err):super().addError(test,err);self.records.append({'test':test.id(),'status':'error','error':self._exc_info_to_string(err,test)})
    def addFailure(self,test,err):super().addFailure(test,err);self.records.append({'test':test.id(),'status':'failed','error':self._exc_info_to_string(err,test)})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve()
    if output.parent!=ROOT/'run' or not output.name.startswith('ts_c500_v1_m0_'):raise ValueError('output must be unique M0 delivery root')
    suite=unittest.TestLoader().discover(str(HERE),pattern='test_*.py')
    start=time.monotonic();r=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(suite)
    import tilesight
    imports={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items() if name.startswith('tilesight') and getattr(module,'__file__',None)}
    valid=all(str(COPY)+'/' in p for p in imports.values())
    dependency={}
    for name in ('numpy','scipy','ml-dtypes','Cython','tilelang','tileops','torch','tvm-ffi'):
        try:dependency[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:dependency[name]='not installed'
    from test_official import PROBE_RESULTS
    from test_real_archives import real_receipts
    output.mkdir(exist_ok=True)
    (output/'real_archive_checks.json').write_text(json.dumps(real_receipts(),indent=2)+'\n')
    receipt={'schema':'ts-c500.m0.cpu-tests/1.0','status':'pass' if r.wasSuccessful() and valid and not any(EVENTS.values()) else 'failed',
        'tests_run':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'elapsed_seconds':time.monotonic()-start,'records':r.records,
        'guard_events':EVENTS,'actual_imports':imports,'all_tilesight_from_copy':valid,'python_executable':sys.executable,
        'python_version':sys.version,'dependency_metadata_only':dependency,'official_probes':PROBE_RESULTS,
        'not_run':['analyze','GPU','JIT','compilation','prediction','replay','compare','new_shape','semantic extraction audit']}
    (output/'cpu_tests.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (output/'official_probes.json').write_text(json.dumps(PROBE_RESULTS,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','tests_run','failures','errors','all_tilesight_from_copy','guard_events')}))
    return 0 if receipt['status']=='pass' else 1
if __name__=='__main__':raise SystemExit(main())
