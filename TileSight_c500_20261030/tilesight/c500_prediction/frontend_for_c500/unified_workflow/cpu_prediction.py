"""Frozen-input CPU prediction/replay. Only case-local explicit construction.

No front-end, raw source, legacy adapter, measurement or target-runtime reads.
Caller must verify input freeze and successful current-attempt audits first.
"""
import importlib.util
import hashlib
import json
from pathlib import Path
from dataclasses import asdict

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def configuration(program,arch):
    from tilesight import Options,Context,TrafficAssumption,LatencyEntry,LatencyTable
    from tilesight.modeling.program import Traffic
    from tilesight.modeling.program.contract import Load,Store,Sync,move_executed_bytes
    options=Options(cache='none',missing_traffic_policy='error',kernel_launch_s=0.,host_dispatch_s=0.,capacity_policy='error')
    policy=dict(program.launches[0].metadata).get('policy')
    if policy not in {'c500.m1.fixed/2','c500.m2.fixed/1','c500.m2.fixed/2'}:raise ValueError('unsupported explicit cost policy')
    assumptions=[]
    for site in program.op_sites():
        op=site.op
        if isinstance(op,Sync) and op.sync_kind!='barrier':raise ValueError('only source-audited CTA barrier Sync supported')
        if isinstance(op,(Load,Store)) and (op.engine!='ldst' or op.actor!='compute'):raise ValueError('unregistered memory engine')
        if not isinstance(op,(Load,Store)):continue
        amount=float(move_executed_bytes(op));values={}
        for storage,direction in ((op.source,'read'),(op.destination,'write')):
            if storage=='global':
                values['payload_'+direction+'_bytes']=amount
                values['ddr_'+direction+'_bytes']=amount
                values['l2_'+direction+'_request_bytes']=amount
            else:values[storage+'_'+direction+'_bytes']=amount
        assumptions.append((site.path,TrafficAssumption(Traffic(**values),policy+': logical issued bytes; cold miss/no RFO/transaction amplification; source addresses retained')))
    entries=[]
    # Sync is restricted above: no wildcard shuffle/unknown Sync borrowing.
    if any(isinstance(s.op,Sync) for s in program.op_sites()):
        cycles=float(arch.barrier_latency_cycles)
        if cycles<=0:raise ValueError('missing positive independent barrier cost')
        entries.append(LatencyEntry(arch='*',kind='sync',latency=cycles,unit='cycle',clock_domain='sm',measured_quantity='completion_latency',source_file='unchanged official C500.barrier_latency_cycles; barrier-only validated domain'))
    if any(isinstance(s.op,Load) and s.op.source=='smem' and s.op.destination=='register' for s in program.op_sites()):
        entries.append(LatencyEntry(arch='*',kind='load',engine='ldst',source='smem',destination='register',latency=float(arch.shared_memory_latency_cycles),unit='cycle',clock_domain='sm',measured_quantity='completion_latency',source_file='unchanged official C500.shared_memory_latency_cycles; logical SMEM read proxy'))
    context=Context.from_arch_utilization(arch,traffic_assumptions=tuple(assumptions),latency_table=LatencyTable(tuple(entries)),label='c500_m2_fixed_v2' if policy=='c500.m2.fixed/2' else 'c500_m2_fixed_v1' if policy=='c500.m2.fixed/1' else 'c500_m1_fixed_v2')
    if dict(program.launches[0].metadata).get('cache_channel') == 'c500.conv.source-packet-cache/1':
        from tilesight.c500_prediction.unified_workflow.conv_cache import cache_configuration
        return cache_configuration(program,arch,options,context)
    if dict(program.launches[0].metadata).get('cache_channel') == 'c500.reduction.tile-cache/1':
        from tilesight.c500_prediction.unified_workflow.reduction_cache import cache_configuration
        return cache_configuration(program,arch,options,context)
    if dict(program.launches[0].metadata).get('cache_channel') == 'c500.normalization.tile-cache/1':
        from tilesight.c500_prediction.unified_workflow.normalization_cache import cache_configuration
        return cache_configuration(program,arch,options,context)
    if dict(program.launches[0].metadata).get('cache_channel') == 'c500.grouped.tile-cache/1':
        from tilesight.c500_prediction.unified_workflow.grouped_binding import cache_configuration
        return cache_configuration(program,arch,options,context)
    if dict(program.launches[0].metadata).get('cache_channel') == 'c500.gemm.tile-cache/2':
        from tilesight.c500_prediction.unified_workflow.gemm_cache_family import cache_configuration
        return cache_configuration(program,arch,options,context)
    if dict(program.launches[0].metadata).get('cache_channel') is not None:
        from tilesight.c500_prediction.unified_workflow.gemm_cache import cache_configuration
        return cache_configuration(program,arch,options,context)
    return options,context

def run(base):
    import tilesight
    from tilesight import analyze,program_to_snapshot
    from tilesight.modeling.program import perfetto_trace
    base=Path(base).resolve()
    frozen=json.loads((base/'input_freeze.json').read_text())
    if frozen['status']!='frozen' or frozen['case_status']!='audits_pass':raise ValueError('prediction requires frozen successful current attempt')
    for rel,digest in frozen['files'].items():
        path=(base/rel).resolve()
        if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('frozen input drift '+rel)
    for file in ('evidence_audit.json','program_audit.json','export_audit.json'):
        if json.loads((base/file).read_text())['status']!='pass':raise ValueError('audit not passed '+file)
    script=load(base/'program.py','fixed_case_program')
    program=script.build_program();snapshot=json.loads(json.dumps(program_to_snapshot(program)))
    if json.loads(json.dumps(program_to_snapshot(script.build_variant(**script.ORIGINAL_PARAMETERS))))!=snapshot:raise ValueError('original variant differs')
    if snapshot!=json.loads((base/'program_snapshot.json').read_text()):raise ValueError('rebuilt Program differs')
    profile=load(base/'code/ts/tools/c500_profile.py','canonical_local_loader')
    arch,provenance=profile.load_c500()
    options,context=configuration(program,arch)
    settings={'options':asdict(options),'context':asdict(context),'options_canonical':options.canonical(),'context_canonical':context.canonical(),'architecture':vars(arch)}
    if settings!=json.loads(json.dumps(json.loads((base/'configuration.json').read_text()))):
        # tuples in dataclasses canonicalize through JSON without semantic loss.
        if json.loads(json.dumps(settings))!=json.loads((base/'configuration.json').read_text()):raise ValueError('configuration replay differs')
    result=analyze(program,arch,options=options,context=context)
    complete=result.to_snapshot()
    launches=list(result.launches.items())
    if len(launches)!=1:raise ValueError('M1 one core Launch only')
    micros=launches[0][1].kernel_body_s*1e6
    if micros<=0:raise ValueError('nonpositive full core duration')
    return {'analysis_result':complete,'prediction':{'schema':'ts-c500.m1.prediction/1','case':frozen['case'],'core_launch':launches[0][0],'kernel_body_us':micros,'quantity':'complete core Launch.kernel_body_s * 1e6','target_timing_used':False,'comparison':'not_run','calibration':'not_run'},'perfetto':perfetto_trace(result),'configuration':json.loads(json.dumps(settings)),'program_snapshot':snapshot,'import_paths':{n:str(Path(m.__file__).resolve()) for n,m in __import__('sys').modules.items() if n.startswith('tilesight') and getattr(m,'__file__',None)},'architecture_provenance':provenance}
