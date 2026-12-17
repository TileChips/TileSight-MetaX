"""Fresh-process official CPU evaluator with a case-local runtime closure."""
import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
from dataclasses import asdict

p = argparse.ArgumentParser(); p.add_argument('--base', type=Path, required=True)
p.add_argument('--mode', choices=('configuration', 'analyze', 'replay'), required=True)
p.add_argument('--batch-sha256')
a = p.parse_args(); B = a.base.resolve(); R = Path('/data/c500/c500_learning')
sys.path.insert(0, str(B/'code/ts'))
events = []; denied = []


class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','tileops','tilelang','tvm','tvm_ffi'} or any(fullname.startswith('tilesight.c500_prediction.'+x) for x in ('compiler_frontend','program_builder','execution_ir')):
            raise ImportError('CPU evaluator denies target/frontend dependency: '+fullname)


sys.meta_path.insert(0, Guard())


def hook(event, values):
    if event in ('subprocess.Popen','os.system','os.exec','os.posix_spawn'):
        raise PermissionError('CPU evaluator denies child/JIT')
    if event == 'open' and values and isinstance(values[0], (str,bytes,os.PathLike)):
        path = Path(os.fsdecode(values[0])).resolve()
        if path.is_relative_to(R) and not path.is_relative_to(B) and not path.is_relative_to(R/'.venvs/c500-20261025'):
            events.append(str(path)); raise PermissionError('case-local closure only')
        mode = values[1] if len(values)>1 else ''
        if path.is_relative_to(B/'static_evidence') and isinstance(mode, str) and any(s in mode for s in 'wax+'):
            raise PermissionError('archived evidence is read-only')
    if event == 'ctypes.dlopen' and values and values[0] and '/run/' in str(values[0]):
        raise PermissionError('archived binary loading denied')


sys.addaudithook(hook)


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def dump(name, value):
    (B/name).write_text(json.dumps(json.loads(json.dumps(value,allow_nan=False)),indent=2,sort_keys=True,allow_nan=False)+'\n')


cpu=load(B/'code/ts/tilesight/c500_prediction/unified_workflow/cpu_prediction.py','case_local_cpu')
if a.mode == 'configuration':
    import tilesight
    def forbidden(*args, **kwargs):
        raise AssertionError('analyze is forbidden before input freeze')
    tilesight.analyze=forbidden
    script=load(B/'program.py','cache_program_configuration'); program=script.build_program()
    arch, provenance=load(B/'code/ts/tools/c500_profile.py','case_local_c500_loader').load_c500()
    options, context=cpu.configuration(program,arch)
    dump('configuration.json',{'options':asdict(options),'context':asdict(context),'options_canonical':options.canonical(),'context_canonical':context.canonical(),'architecture':vars(arch)})
    dump('architecture_provenance.json',provenance)
    dump('configuration_preparation_receipt.json',{'status':'pass','analyze_calls':0,'actual_TS_import':tilesight.__file__,'guard_events':events})
else:
    ticket=B/'BATCH_INPUT_FREEZE.json'
    if not a.batch_sha256 or hashlib.sha256(ticket.read_bytes()).hexdigest()!=a.batch_sha256:raise ValueError('batch external pin mismatch')
    batch=json.loads(ticket.read_text());rows=batch['cases']
    if len(rows)!=24 or len({r['case']for r in rows})!=24 or any(r['status']!='frozen'for r in rows):raise ValueError('all24 frozen gate')
    own=json.loads((B/'input_freeze.json').read_text())
    if len([r for r in rows if r['case']==own['case']and r['input_freeze_sha256']==hashlib.sha256((B/'input_freeze.json').read_bytes()).hexdigest()])!=1:raise ValueError('case not bound to frozen batch')
    if a.mode == 'replay':
        for path in (R/'TileSight_c500_20261030/tilesight/__init__.py', R/'src/TileSight_75428c41b7a1/tilesight/__init__.py', Path(json.loads((B/'origin.json').read_text())['attempt'])/'program.py'):
            try: path.read_bytes()
            except PermissionError: denied.append(str(path))
            else: raise AssertionError('external original source was readable')
        events.clear()
    data=cpu.run(B)
    if events: raise ValueError('unexpected out-of-closure reads: '+repr(events))
    prefix='replay_' if a.mode=='replay' else ''
    names=('analysis_result','prediction','perfetto','program_snapshot','configuration') if prefix else ('analysis_result','prediction','perfetto')
    for name in names: dump(prefix+name+'.json',data[name])
    dump(prefix+'execution_receipt.json',{'status':'pass','mode':a.mode,'guard_events':events,'explicit_read_denials':denied,'import_paths':data['import_paths'],'python':sys.executable,'scope':'official CPU analyze, no GPU/JIT/target runtime, local frozen inputs only'})
    print(json.dumps(data['prediction']),flush=True)
