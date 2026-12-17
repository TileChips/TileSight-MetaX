from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib, json, multiprocessing, os, runpy, sys, tempfile

ROOT=Path('/data/c500/c500_learning')
REPO=Path(sys.argv[1]).resolve()
TS=REPO/'TileSight_c500_20261030'
ENV=ROOT/'.venvs'
OUT=Path(sys.argv[2]).resolve()
def objsha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False).encode()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def init(stage):
    global helper,ts,arch,basedir
    basedir=Path(stage)
    def audit(event, args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(ROOT) and not (path.is_relative_to(TS) or path.is_relative_to(ENV)):
                raise PermissionError(f"outside distributed TileSight source: {path}")
            if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT):
                raise PermissionError(f"read-only CPU audit: {path}")
        if event in {'subprocess.Popen','os.system','os.posix_spawn'}:
            raise PermissionError("external process outside CPU audit")
    sys.addaudithook(audit)
    sys.path.insert(0,str(TS))
    helper=runpy.run_path(str(basedir/'configuration_reader.py'))
    sys.meta_path.insert(0,helper['CPUOnlyImports']())
    import tilesight
    ts=tilesight
    assert Path(ts.__file__).resolve().is_relative_to(TS)
    arch,_=runpy.run_path(str(TS/'tools/c500_profile.py'))['load_c500']()
def evaluate(job):
    case,core,field=job
    p=basedir/case
    out={'case':case}
    snap=read(p/'program_snapshot.json')
    try:
        program=ts.program_from_snapshot(snap)
        assert objsha(ts.program_to_snapshot(program))==objsha(snap)
        launch,=program.launches
        assert launch.name==core
        options,context=helper['configuration'](read(p/'configuration.json'),arch)
        result=ts.analyze(program,arch,options=options,context=context)
        assert not result.diagnostics.unsupported
        assert field in ('core_launch.total_s','core_launch.kernel_body_s')
        out['latency_us']=getattr(result.launches[core],field.rsplit('.',1)[1])*1e6
        out['analysis_sha']=objsha(result.to_snapshot())
        if case.split('_',1)[0] in {'109','114','117','120'}:
            from tilesight.modeling.program import perfetto_trace
            out['perfetto_sha']=objsha(perfetto_trace(result))
    except Exception as e:
        out['analysis_error']=f'{type(e).__name__}: {e}'[:2048]
    try:
        script=runpy.run_path(str(p/'program.py'))
        out['build_program_equals_snapshot']=objsha(ts.program_to_snapshot(script['build_program']()))==objsha(snap)
    except Exception as e:
        out['builder_error']=f'{type(e).__name__}: {e}'[:2048]
    return out
def main():
    sys.path.insert(0,str(REPO/'tools'))
    from sharelib import Bundle
    bundle=Bundle(REPO)
    idx={r['case']:r for r in read(REPO/'reference/current/formal_current_index.original.json')['cases']}
    jobs=[]; targets={}; perfetto_targets={}; members=Counter(); codes=Counter()
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        stage=Path(d)
        for route in bundle.select('formal_current378'):
            case=route['case']
            p=stage/case;p.mkdir()
            f=bundle.package(route)['files']; row=idx[case]
            pred=json.loads(bundle.data(f['prediction.json']))
            jobs.append((case,pred['core_launch'],row.get('prediction_field','core_launch.kernel_body_s')))
            targets[case]=(row['prediction_us'],objsha(json.loads(bundle.data(f['analysis_result.json']))))
            if case.split('_',1)[0] in {'109','114','117','120'}:
                perfetto_targets[case]=objsha(json.loads(bundle.data(f['perfetto.json'])))
            for name in ('program.py','program_snapshot.json','configuration.json'):
                (p/name).write_bytes(bundle.data(f[name]))
            if case=='034_relu_s2_d1':
                (stage/'configuration_reader.py').write_bytes(bundle.data(f['frozen_candidate/configuration_reader.py']))
            if 'warp64_occupancy/compute_ceiling.py' in f: members['occupancy_script_cases']+=1
            if 'warp64_occupancy/inputs.json' in f: members['occupancy_input_cases']+=1
        ctx=multiprocessing.get_context('fork')
        with ProcessPoolExecutor(max_workers=6,mp_context=ctx,initializer=init,initargs=(str(stage),)) as pool:
            results=list(pool.map(evaluate,jobs,chunksize=2))
    report={'cases':len(results),**dict(members)}
    for row in results:
        case=row['case'];delay,expected=targets[case]
        if 'latency_us' in row:
            row['absolute_delta_us']=abs(row['latency_us']-delay)
            row['exact_analysis']=row['analysis_sha']==expected
        codes[row.get('analysis_error','ok').split(':')[0]]+=1
    report.update(latency_equal_1e_9_us=sum(r.get('absolute_delta_us',float('inf'))<=1e-9 for r in results),latency_exact=sum(r.get('absolute_delta_us')==0 for r in results),
                  complete_analysis_equal=sum(bool(r.get('exact_analysis')) for r in results),
                  build_program_equal=sum(r.get('build_program_equals_snapshot') is True for r in results),
                  build_program_different=sum(r.get('build_program_equals_snapshot') is False for r in results),
                  builder_error=sum('builder_error' in r for r in results),evaluation_status=dict(codes))
    report['GEMM_Perfetto_equal']=sum(r.get('perfetto_sha') == perfetto_targets[r['case']] for r in results if r['case'] in perfetto_targets)
    report['shared_source_tree_sha256']=read(REPO/'versions/source_checkpoint.json')['source_tree_sha256']
    (OUT/'UNIFIED_TS_RETROSPECTIVE.json').write_text(json.dumps({'summary':report,'rows':results},ensure_ascii=False,indent=2))
    print(report,flush=True)
    assert report['latency_exact']==report['complete_analysis_equal']==report['build_program_equal']==378 and report['GEMM_Perfetto_equal']==12,report
    print('fail examples',[(r['case'],r.get('analysis_error'),r.get('absolute_delta_us'),r.get('builder_error')) for r in results if r.get('absolute_delta_us',1)>1e-9 or 'builder_error' in r][:5],flush=True)
if __name__=='__main__':
    main()
