"""Deletion-only CPU sensitivity run. Never replaces a prediction_current/index."""
import argparse,concurrent.futures,csv,hashlib,json,math,os,shutil,statistics,subprocess,sys,tempfile
from pathlib import Path
from .policy import POLICY,VARIANTS
from .worker import create
from tilesight.c500_prediction.reduction_v2.common import sha,read,check,manifest

SOURCE_RUN='reduce20_20261031_7c7fd571'
SOURCE_SHA='124a1d5726669fa4f26f2e9c6dc1c912d3bc7661cf7f097927727ab8c0993f99'
COMPARE_SHA='b0900df04d17a0bc3a41b222d14e5d778e77acee276ca905a3b9fcc5e7b2f8c2'
COPY=Path(__file__).resolve().parents[3]
PROJECT=COPY.parent
EXACT={f'{o}_s{s}_d{d}' for o in ('063_reduce_prod','066_argmax','067_argmin','074_cumsum','075_cumprod') for s in (1,2) for d in (1,2)}

def new_code():
    paths=list((COPY/'tilesight/c500_prediction/reduction_ablation_v1').glob('*.py'))+[COPY/'tools/c500_reduce20_ablation.py']
    return {str(p.relative_to(COPY)):sha(p) for p in paths}

def bootstrap():
    return '''import sys,importlib.util
from pathlib import Path
base=Path(__file__).resolve().parent;code=base/'code/TileSight'
spec=importlib.util.spec_from_file_location('ablation_read_guard',code/'tilesight/c500_prediction/reduction_ablation_v1/guard.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
events=g.install([sys.argv[i+1] for i,x in enumerate(sys.argv) if x=='--deny-root'])
sys.dont_write_bytecode=True;sys.path.insert(0,str(code))
from tilesight.c500_prediction.reduction_ablation_v1.worker import main
main(base,events)
'''

def invoke(base,phase,out=None,anchor=None,deny=()):
    cmd=[sys.executable,str(base/'replay.py'),phase]
    if out is not None:cmd+=['--output',str(out)]
    if anchor:cmd+=['--input-sha256',anchor]
    for root in deny:cmd+=['--deny-root',str(root)]
    r=subprocess.run(cmd,text=True,capture_output=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    if r.returncode:raise RuntimeError(r.stderr[-6000:]+r.stdout[-1000:])
    return json.loads(r.stdout.splitlines()[-1])

def prepare(exp,meta,workers):
    if (meta/'input_index.json').exists():raise ValueError('input run already frozen; use analyze/replay/compare/verify')
    old=exp/'runs'/SOURCE_RUN;freeze=old/'campaign_freeze.json'
    if sha(freeze)!=SOURCE_SHA:raise ValueError('trusted source campaign drift')
    authority=read(freeze)['files'];rows=read(old/'index.json')['cases']
    if len(rows)!=20 or {r['case'] for r in rows}!=EXACT:raise ValueError('source must be exact20')
    meta.mkdir(parents=True,exist_ok=True)
    if not (meta/'MEMORY.before.md').exists():shutil.copy2(PROJECT/'MEMORY.md',meta/'MEMORY.before.md')
    create(meta/'policy.json',POLICY);create(meta/'code_manifest.json',new_code())
    create(meta/'source_index.original.json',rows)
    create(meta/'immutable_workcopy_manifest.json',{str(p.relative_to(COPY)):sha(p) for p in COPY.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'reduction_ablation_v1' not in p.parts and p.name!='c500_reduce20_ablation.py'})
    shutil.copy2(exp/'current_prediction_index.json',meta/'current_prediction_index.original.json')
    source_meta=['Program.snapshot.json','configuration.json','native_execution.json','model_support.json','AnalysisResult.json']
    def one(row):
        source=exp/row['archive'];base=exp/row['operator']/row['case']/'runs'/meta.name
        if base.exists():raise ValueError('fresh case run required; failed runs not reused')
        base.mkdir(parents=True);mapping={}
        items=[(source/n,base/'source'/n) for n in source_meta]
        items += [(p,base/'code/TileSight'/p.relative_to(source/'code/TileSight')) for p in (source/'code/TileSight').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        for src,dest in items:
            key=str(src.relative_to(exp));digest=sha(src)
            if authority.get(key)!=digest:raise ValueError('source not authenticated '+key)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
            mapping[str(dest.relative_to(base))]={'historical_experiment_path':key,'sha256':digest}
        for name in new_code():
            dst=base/'code/TileSight'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(COPY/name,dst)
        shutil.copy2(freeze,base/'source/campaign_freeze.original.json')
        create(base/'source_authority.json',{'case':row['case'],'source_run':SOURCE_RUN,'campaign_sha256':SOURCE_SHA,'files':mapping,'scope':'only this case source subset; historical paths unchanged'})
        create(base/'artifact_locations.json',{'original_archive':row['archive'],'source_subset':'source','local_code':'code/TileSight','simulation_only':True})
        create(base/'ablation_policy.json',POLICY);(base/'replay.py').write_text(bootstrap())
        r=invoke(base,'prepare');assert r['status']=='prepared'
        create(base/'input_freeze.json',{'case':row['case'],'files':manifest(base),'variant_policy':POLICY,'before_new_analysis':True,'simulation_only':True})
        return {'case':row['case'],'operator':row['operator'],'archive':str(base.relative_to(exp)),'input_sha256':sha(base/'input_freeze.json')}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:records=list(pool.map(one,rows))
    create(meta/'input_index.json',records)
    create(meta/'input_freeze_manifest.json',{'cases':records,'all20_frozen_before_analysis':True,'code_manifest_sha256':sha(meta/'code_manifest.json'),'policy_sha256':sha(meta/'policy.json')})
    return {'status':'PASS','prepared':len(records),'input_sha256':sha(meta/'input_freeze_manifest.json')}

def analyze_all(exp,meta,workers):
    check(COPY,read(meta/'code_manifest.json'))
    records=read(meta/'input_index.json')
    if len(records)!=20 or {r['case'] for r in records}!=EXACT:raise ValueError('all20 required')
    def one(row):
        b=exp/row['archive'];dest=b/'attempt_001'
        if dest.exists() or (b/'output_freeze.json').exists():raise ValueError('never reuse prior success/failure attempt')
        try:
            with tempfile.TemporaryDirectory(prefix='floor_ablation_analyze_') as tmp:
                out=Path(tmp)/'out';r=invoke(b,'analyze',out,row['input_sha256'],[PROJECT/'run/150TestCASES_C500_20261029'])
                shutil.copytree(out,dest)
            create(b/'output_freeze.json',{'input_sha256':row['input_sha256'],'files':{str(p.relative_to(b)):sha(p) for p in dest.rglob('*') if p.is_file()},'before_comparison':True,'simulation_only':True})
            r={**row,**r,'output_sha256':sha(b/'output_freeze.json')}
            print(row['case']+' '+str(r['prediction_us']),flush=True);return r
        except Exception as e:
            failure={**row,'status':'failed','error':str(e),'old_result_consumed':False};create(meta/'failures'/(row['case']+'.json'),failure);return failure
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(one,records))
    create(meta/'index.json',{'run_id':meta.name,'cases':rows,'success':sum(r['status']=='success' for r in rows),'failed':sum(r['status']!='success' for r in rows),'simulation_only':True})
    create(meta/'output_freeze_manifest.json',{'files':{r['archive']+'/output_freeze.json':r['output_sha256'] for r in rows if r['status']=='success'},'all_success':all(r['status']=='success' for r in rows)})
    return {'success':sum(r['status']=='success' for r in rows),'failed':sum(r['status']!='success' for r in rows)}

def replay(exp,meta,workers):
    rows=read(meta/'index.json')['cases'];deny=[PROJECT/'src/TileSight_75428c41b7a1',PROJECT/'TileOPs-Metax_20f4badf6919',PROJECT/'run/150TestCASES_C500_20261029',COPY,exp]
    def one(row):
        if row['status']!='success':raise ValueError('cannot replay failure')
        b=exp/row['archive'];check(b,read(b/'input_freeze.json')['files']);check(b,read(b/'output_freeze.json')['files'])
        with tempfile.TemporaryDirectory(prefix='floor_ablation_relocate_') as tmp:
            local=Path(tmp)/'case';local.mkdir()
            for name in list(read(b/'input_freeze.json')['files'])+['input_freeze.json']:
                dst=local/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(b/name,dst)
            out=Path(tmp)/'out';receipt=invoke(local,'analyze',out,row['input_sha256'],deny)
            for mode in VARIANTS:
                for name in ('AnalysisResult.json','prediction.json','Perfetto.json'):
                    if read(out/mode/name)!=read(b/'attempt_001'/mode/name):raise ValueError('nondeterministic local replay '+mode+'/'+name)
            result={'status':'PASS','case':row['case'],'all_modes':list(VARIANTS),'Program_unchanged':True,'configuration_and_results_equal':True,'denied_roots':[str(x) for x in deny],'actual_runtime_provenance':read(out/'runtime_provenance.json'),'read_guard':read(out/'read_guard.json'),'source_scope':'official frozen Program, no new semantic/builder claims'}
        create(b/'migration_replay.json',result);return {'case':row['case'],'status':'PASS','receipt_sha256':sha(b/'migration_replay.json')}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:rs=list(pool.map(one,rows))
    create(meta/'migration_index.json',rs);return {'status':'PASS','replayed_cases':len(rs),'analyses':len(rs)*len(VARIANTS)}

def verify_case(exp,row):
    b=exp/row['archive']
    for name,key in (('input_freeze.json','input_sha256'),('output_freeze.json','output_sha256')):
        if sha(b/name)!=row[key]:raise ValueError('external SHA mismatch')
        check(b,read(b/name)['files'])
    return b

def compare(exp,meta):
    rows=read(meta/'index.json')['cases']
    if len(rows)!=20 or any(r['status']!='success' for r in rows):raise ValueError('all20 successes required before comparison')
    for r in rows:
        b=verify_case(exp,r)
        if not read(b/'output_freeze.json')['before_comparison']:raise ValueError('must freeze before comparison')
    # First and only target-time parsing occurs below, after every output freeze.
    source=exp/'runs'/SOURCE_RUN;f=source/'comparison/comparison_freeze.json'
    if sha(f)!=COMPARE_SHA:raise ValueError('trusted comparison SHA mismatch')
    check(exp,read(f)['files']);targets=read(source/'comparison/merged378.json');by={r['case']:r for r in targets}
    if len(by)!=378:raise ValueError('comparison does not contain unique378')
    results=[]
    for r in rows:
        b=exp/r['archive'];baseline=r['prediction_us']['baseline'];old=by[r['case']]
        if not math.isclose(baseline,old['predicted_us'],rel_tol=1e-12,abs_tol=1e-10):raise ValueError('wrong target/control pairing')
        measured=old['measured_core_MCPTI_P50_us']
        one={'case':r['case'],'operator':r['operator'],'measured_MCPTI_P50_us':measured}
        for mode in VARIANTS:
            pred=r['prediction_us'][mode];one[mode+'_us']=pred;one[mode+'_APE']=abs(pred-measured)/measured*100
            one[mode+'_delta_APE_pp']=one[mode+'_APE']-abs(baseline-measured)/measured*100
        results.append(one)
    def summary(sub):
        return {mode:{'MAPE':statistics.mean(x[mode+'_APE'] for x in sub),'delta_MAPE_pp':statistics.mean(x[mode+'_delta_APE_pp'] for x in sub),'APE_le20':sum(x[mode+'_APE']<=20 for x in sub),'improved_vs_control':sum(x[mode+'_delta_APE_pp'] < -1e-10 for x in sub),'worsened_vs_control':sum(x[mode+'_delta_APE_pp'] > 1e-10 for x in sub)} for mode in VARIANTS}
    groups={op:summary([x for x in results if x['operator']==op]) for op in sorted({r['operator'] for r in rows})}
    sim={r['case']:r for r in rows};global_summaries={}
    for mode in VARIANTS:
        ape=[abs((sim[t['case']]['prediction_us'][mode] if t['case'] in sim else t['predicted_us'])-t['measured_core_MCPTI_P50_us'])/t['measured_core_MCPTI_P50_us']*100 for t in targets]
        global_summaries[mode]={'MAPE':statistics.mean(ape),'APE_le20':sum(v<=20 for v in ape),'changed_cases':20,'retained_cases':358}
    out=meta/'comparison';out.mkdir()
    create(out/'per_case20.json',results);create(out/'summary.json',{'case20':summary(results),'by_operator':groups,'simulation378':global_summaries,'current_results_replaced':False,'targets':'unchanged frozen R20 comparison; no raw samples reread','target_fit':False})
    with (out/'per_case20.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    source_manifest={'historical_comparison_freeze_sha256':COMPARE_SHA,'historical_comparison_values_sha256':sha(source/'comparison/merged378.json'),'outputs_all_frozen_first':True}
    create(out/'source.json',source_manifest)
    for r in rows:
        b=exp/r['archive'];create(b/'comparison.json',next(x for x in results if x['case']==r['case']))
    return read(out/'summary.json')

def freeze_run(exp,meta):
    if not (meta/'comparison/summary.json').exists() or len(read(meta/'migration_index.json'))!=20:raise ValueError('comparison and all20 migration receipts required')
    check(COPY,read(meta/'code_manifest.json'));check(COPY,read(meta/'immutable_workcopy_manifest.json'))
    if sha(exp/'current_prediction_index.json')!=sha(meta/'current_prediction_index.original.json'):raise ValueError('current index changed')
    files={str(p.relative_to(exp)):sha(p) for p in meta.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    for r in read(meta/'index.json')['cases']:
        b=verify_case(exp,r);create(b/'archive_freeze.json',{'files':manifest(b),'input_sha256':r['input_sha256'],'output_sha256':r['output_sha256'],'simulation_only':True})
        files.update({str(p.relative_to(exp)):sha(p) for p in b.rglob('*') if p.is_file()})
    create(meta/'campaign_freeze.json',{'files':files,'source_campaign_sha256':SOURCE_SHA,'variants':list(VARIANTS),'simulation_only':True,'current_index_unchanged':True})
    return {'campaign_sha256':sha(meta/'campaign_freeze.json'),'files':len(files)}

def verify(exp,meta,external):
    if not external or sha(meta/'campaign_freeze.json')!=external:raise ValueError('external campaign SHA mandatory/mismatch')
    before=sha(exp/'current_prediction_index.json');check(exp,read(meta/'campaign_freeze.json')['files'])
    check(COPY,read(meta/'immutable_workcopy_manifest.json'));check(COPY,read(meta/'code_manifest.json'))
    if before!=sha(meta/'current_prediction_index.original.json') or before!=sha(exp/'current_prediction_index.json'):raise ValueError('current index drift')
    return {'status':'PASS','read_only':True,'current_index_unchanged':True,'manifests_resigned':False,'files':len(read(meta/'campaign_freeze.json')['files'])}

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','analyze','replay','compare','freeze','verify']);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--freeze-sha256');a=p.parse_args()
    exp=a.output_root.resolve();meta=exp/'runs'/a.run_id
    if a.phase=='prepare':r=prepare(exp,meta,a.workers)
    elif a.phase=='analyze':r=analyze_all(exp,meta,a.workers)
    elif a.phase=='replay':r=replay(exp,meta,a.workers)
    elif a.phase=='compare':r=compare(exp,meta)
    elif a.phase=='freeze':r=freeze_run(exp,meta)
    else:r=verify(exp,meta,a.freeze_sha256)
    print(json.dumps(r,ensure_ascii=False),flush=True)
