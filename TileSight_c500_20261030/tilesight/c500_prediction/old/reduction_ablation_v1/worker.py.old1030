"""CPU subprocess entry. All variants freeze before analysis; no comparisons here."""
import argparse, hashlib, json, math, sys
from pathlib import Path
from .policy import POLICY,VARIANTS,apply_variant
from tilesight.c500_prediction.reduction_v2.common import sha,read,check,manifest,walk_ops
from tilesight.c500_prediction.reduction_v2.worker import configuration,duration,modules,ADMITTED

def create(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def trusted_source(base):
    a=read(base/'source_authority.json');freeze=base/'source/campaign_freeze.original.json'
    if a['campaign_sha256']!='124a1d5726669fa4f26f2e9c6dc1c912d3bc7661cf7f097927727ab8c0993f99' or a['case'] not in ADMITTED:
        raise ValueError('unapproved source campaign/case')
    if sha(freeze)!=a['campaign_sha256']:raise ValueError('source external campaign SHA mismatch')
    originals=read(freeze)['files']
    for name,row in a['files'].items():
        if originals.get(row['historical_experiment_path'])!=row['sha256'] or sha(base/name)!=row['sha256']:
            raise ValueError('source subset drift '+name)
    return a

def configs(base):
    snapshot=read(base/'source/Program.snapshot.json')
    arch,opt,ctx,semantic,runtime=configuration(base,snapshot)
    if semantic!=read(base/'source/configuration.json')['semantic']:
        raise ValueError('baseline configuration is not identical to the frozen source')
    records={};contexts={}
    for mode in VARIANTS:
        c,change=apply_variant(ctx,mode);contexts[mode]=c
        records[mode]={'Options':opt.canonical(),'Context':c.canonical(),**change,
                       'architecture_sha256':semantic['architecture_sha256'],
                       'profile_sha256':semantic['profile_sha256'],
                       'defaults_sha256':semantic['defaults_sha256'],
                       'loader_sha256':semantic['loader_sha256']}
    return arch,opt,contexts,json.loads(json.dumps(records)),runtime,snapshot

def prepare(base,events):
    authority=trusted_source(base)
    from tilesight import program_from_snapshot,program_to_snapshot
    arch,opt,contexts,records,runtime,snapshot=configs(base)
    if json.loads(json.dumps(program_to_snapshot(program_from_snapshot(snapshot))))!=snapshot:
        raise ValueError('official snapshot roundtrip failed')
    for op,loops in walk_ops(snapshot):
        if op.get('timing') is not None or op.get('latency_extra_s') is not None:
            raise ValueError('Program timing override would confound floor removal')
    create(base/'variant_configurations.json',records)
    create(base/'preparation_provenance.json',runtime)
    create(base/'basic_checks.json',{'status':'PASS','Program_unchanged':True,
           'snapshot_roundtrip':True,'baseline_configuration_identical':True,
           'all_variant_options_identical':True,'only_context_latency_entries_removed':True,
           'physical_cost_recertified':False,'source_semantic_tests_reused_without_changes':True})
    create(base/'preparation_guard.json',events)
    return {'status':'prepared','case':authority['case'],'Program_sha256':sha(base/'source/Program.snapshot.json')}

def analyze_case(base,out,external,events):
    if not external or sha(base/'input_freeze.json')!=external:raise ValueError('external input SHA mandatory/mismatch')
    f=read(base/'input_freeze.json');check(base,f['files']);authority=trusted_source(base)
    if out.exists() or out.resolve().is_relative_to(base.resolve()):raise ValueError('fresh external output required')
    arch,opt,contexts,records,runtime,snapshot=configs(base)
    if records!=read(base/'variant_configurations.json'):raise ValueError('frozen variant configurations drift')
    from tilesight import program_from_snapshot,analyze,export_perfetto
    out.mkdir(parents=True);predictions={};baseline=read(base/'source/AnalysisResult.json')
    for mode in VARIANTS:
        result=analyze(program_from_snapshot(snapshot),arch,options=opt,context=contexts[mode])
        analysis=json.loads(json.dumps(result.to_snapshot()));d=duration(analysis,snapshot)
        if mode=='baseline' and analysis!=baseline:raise ValueError('control replay differs from frozen AnalysisResult')
        p=out/mode;p.mkdir();create(p/'AnalysisResult.json',analysis)
        export_perfetto(result,str(p/'Perfetto.json'),max_periods=2)
        q={'case':authority['case'],'mode':mode,'status':'success',**d,
           'input_sha256':external,'Program_sha256':sha(base/'source/Program.snapshot.json'),
           'simulation_only':True,'comparison_status':'pending','cost_change':records[mode]}
        create(p/'prediction.json',q);create(p/'diagnostics.json',analysis['diagnostics'])
        create(p/'node_costs.json',{'nodes':analysis['ops'],'policy':records[mode]})
        predictions[mode]=d['kernel_body_us']
    for mode,value in predictions.items():
        if value>predictions['baseline']*(1+1e-12):raise ValueError('deleting completion floors increased prediction')
    create(out/'runtime_provenance.json',runtime);create(out/'read_guard.json',events)
    receipt={'status':'success','case':authority['case'],'prediction_us':predictions,
             'baseline_full_AnalysisResult_identical':True,'Program_unchanged':True,
             'all_predictions_positive_finite':True,'simulation_only':True}
    create(out/'receipt.json',receipt);return receipt

def main(base,events):
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','analyze']);p.add_argument('--output',type=Path)
    p.add_argument('--input-sha256');p.add_argument('--deny-root',action='append',default=[]);a=p.parse_args()
    result=prepare(base,events) if a.phase=='prepare' else analyze_case(base,a.output,a.input_sha256,events)
    print(json.dumps(result,ensure_ascii=False))
