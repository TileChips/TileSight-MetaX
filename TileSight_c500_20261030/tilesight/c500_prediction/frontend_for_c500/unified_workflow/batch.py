"""Explicit M2 stages, fresh attempts, read-only resumption, no publication.

Only a successful *current* attempt can freeze/analyze/replay. Failed material
is preserved. Old Program/prediction/current packages are never fallback data.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,shutil,subprocess,sys,tempfile
from .m1 import create,dump,sha,source_revision
from .validation_gate import validate_for_analysis


def selected(campaign,selection_name="case_selection.json"):
    if Path(selection_name).name!=selection_name:raise ValueError("selection filename must stay in campaign")
    data=json.loads((campaign/selection_name).read_text());rows=data['cases']
    if len(rows)!=378 or len({x['case'] for x in rows})!=378:raise ValueError('pinned 378 original identities required')
    if selection_name!='case_selection.json':
        original={r['case']:r for r in json.loads((campaign/'case_selection.json').read_text())['cases']}
        if {r['case'] for r in rows}!=set(original):raise ValueError('overlay changes original case set')
        for row in rows:
            old=original[row['case']]
            if {k:v for k,v in row.items() if k!='artifact_requests'}!={k:v for k,v in old.items() if k!='artifact_requests'}:raise ValueError('overlay changes selected original identity/hash anchors')
            admitted={a['id']:a for a in row['artifact_requests']}
            if len(admitted)!=len(row['artifact_requests']) or any(admitted.get(a['id'])!=a for a in old['artifact_requests']):raise ValueError('overlay removes/changes original evidence request')
            extras=[a for a in row['artifact_requests'] if a['id'] not in {x['id'] for x in old['artifact_requests']}]
            if any(a['role']!='frozen_source' or not a.get('pinned_sha256') for a in extras):raise ValueError('supplemental requests must be explicitly pinned static sources')
            overlay=(Path(campaign)/'evidence_overlays').resolve()
            for item in extras:
                path=Path(item['path'])
                if not path.is_absolute() or not path.resolve().is_relative_to(overlay) or path.suffix!='.py' or 'tileops' not in path.parts:
                    raise ValueError('supplemental static sources must stay in this campaign evidence_overlays/tileops tree')
    return rows


def run_stage(project,campaign,run_id,attempt,phase,cases=(),*,selection_name="case_selection.json",build_config=None,staging_root=None):
    root=Path(project).resolve();cam=Path(campaign).resolve();rows=selected(cam,selection_name);ids={r['case'] for r in rows}
    if cam.parent!=root/'run' or not cam.name.startswith('ts_c500_v1_m2_') or not run_id.startswith('v1_m2_') or '/' in run_id or '/' in attempt or not attempt:raise ValueError('invalid M2 campaign/run/attempt')
    if set(cases)-ids:raise ValueError('case outside pinned existing set')
    admission=json.loads((cam/'ATTEMPT_POLICY.json').read_text())
    if admission['active_attempt']!=attempt or attempt in admission.get('retired_attempts',()):raise ValueError('retired/noncurrent attempt cannot be consumed')
    revision=source_revision(root/'TileSight_c500_20261030')
    if admission['source_revision_sha256']!=revision:raise ValueError('live implementation differs from admitted cohort; prepare a new version/attempt')
    if staging_root is not None and phase!='prepare':raise ValueError('staging only applies to preparation; scientific phases require case-local target')
    wanted=[r for r in rows if not cases or r['case'] in cases]
    suffix=hashlib.sha256(json.dumps([phase,attempt,[r['case'] for r in wanted]]).encode()).hexdigest()[:12]
    logroot=cam/'commands'/phase/(attempt+'_'+suffix)
    if logroot.exists():raise FileExistsError('phase invocation already exists; no receipt overwrite')
    logroot.mkdir(parents=True)
    started=datetime.now(timezone.utc).isoformat();commands=[];out=[]
    if phase=='prepare':
        name='selection_'+attempt+'_'+suffix+'.json';dump(cam/name,{'cases':wanted})
        out=create(root,cam,run_id,selection_name=name,attempt_id=attempt,build_config=build_config,staging_root=staging_root)
    else:
        for row in wanted:
            base=root/'run/150Test_TS_predict_20261030'/row['operator']/row['case']/'runs'/run_id/'attempts'/attempt
            result={'case':row['case'],'path':str(base.relative_to(root)),'stage':phase,'status':'not_run'}
            try:
                current=json.loads((base/'stage_receipt.json').read_text())
                if current.get('source_revision_sha256')!=revision:raise ValueError('stale prepared source revision; no old success consumption')
                if current['status']!='prepared' or any(current[k]!='pass' for k in ('audit_evidence','audit_program','audit_export')):raise ValueError('current attempt three gates not pass')
                if phase=='freeze':
                    if (base/'input_freeze.json').exists():raise FileExistsError('input freeze already exists; verify without refresh')
                    validation=validate_for_analysis(cam,revision)
                    dump(base/'cpu_validation_receipt.json',validation)
                    if validation.get('schema')=='ts-c500.incremental-cpu-validation/1':
                        vd=base/'validation';vd.mkdir(exist_ok=False)
                        for key in ('inherited_baseline','directed_validation'):shutil.copy2(validation[key]['path'],vd/(key+'.json'))
                    for name in ('cpu_worker.py','verify_archive.py'):shutil.copy2(Path(__file__).with_name(name),base/name)
                    dump(base/'origin.json',{'attempt':str(base),'campaign':str(cam),'scope':'provenance only; replay denies original roots'})
                    dump(base/'report.json',{'case':row['case'],'scope':'same archived original core configuration','evidence':'new extraction/build and three audits','new_shape':'not_run','comparison':'not_run','calibration':'not_run','device_run':'not_run'})
                    argv=[sys.executable,str(base/'cpu_worker.py'),'--base',str(base),'--mode','freeze']
                elif phase=='analyze':
                    validate_for_analysis(cam,revision)
                    if any((base/f).exists() for f in ('analysis_result.json','prediction.json','perfetto.json','output_freeze.json')):raise FileExistsError('outputs exist; never refresh scientific attempt')
                    argv=[sys.executable,str(base/'cpu_worker.py'),'--base',str(base),'--mode','analyze']
                elif phase=='replay':
                    frozen=json.loads((base/'output_freeze.json').read_text())
                    if any(sha(base/rel)!=digest for rel,digest in frozen['files'].items()):raise ValueError('output freeze drift')
                    outside=Path(tempfile.mkdtemp(prefix='c500_v1_m2_',dir='/tmp'))/row['case']
                    argv=[sys.executable,str(Path(__file__).with_name('replay.py')),'--case',str(base),'--input-freeze-sha256',sha(base/'input_freeze.json'),'--external',str(outside),'--receipt',str(logroot/(row['case']+'.receipt.json'))]
                else:raise ValueError('unsupported explicit phase')
                before=datetime.now(timezone.utc).isoformat();r=subprocess.run(argv,capture_output=True,text=True);log=logroot/(row['case']+'.log');log.write_text(r.stdout+r.stderr)
                command={'case':row['case'],'argv':argv,'exit_code':r.returncode,'log':str(log.relative_to(root)),'started_at_utc':before,'finished_at_utc':datetime.now(timezone.utc).isoformat()};commands.append(command)
                if r.returncode:raise RuntimeError('subprocess failed: '+str(log))
                if phase=='analyze':
                    outputs=('analysis_result.json','prediction.json','perfetto.json','execution_receipt.json');dump(base/'output_freeze.json',{'schema':'ts-c500.m2.output-freeze/1','status':'frozen','case':row['case'],'created_at_utc':datetime.now(timezone.utc).isoformat(),'input_freeze_sha256':sha(base/'input_freeze.json'),'files':{n:sha(base/n) for n in outputs},'comparison':'not_run'});(base/'output_freeze.sha256').write_text(sha(base/'output_freeze.json')+'\n')
                elif phase=='replay':
                    rec=json.loads((logroot/(row['case']+'.receipt.json')).read_text());outside=Path(rec['external']);dest=base/'replay'
                    if dest.exists():raise FileExistsError('replay already exists; preserve first receipt')
                    dest.mkdir()
                    for n in ('analysis_result','prediction','program_snapshot','configuration','perfetto','execution_receipt'):shutil.copy2(outside/('replay_'+n+'.json'),dest/(n+'.json'))
                    dump(dest/'verification.json',rec)
                    # Both local and external inputs must remain pinned after execution.
                    original=json.loads((base/'input_freeze.json').read_text())
                    if any(sha(base/rel)!=v or sha(outside/rel)!=v for rel,v in original['files'].items()):raise ValueError('post-replay local/external input drift')
                result['status']='pass'
            except Exception as e:result.update(status='blocked',diagnostic=type(e).__name__+': '+str(e))
            out.append(result);dump(logroot/'stage_results.json',out);dump(logroot/'commands.json',commands)
            print(json.dumps(result),flush=True)
    dump(logroot/'stage_results.json',out);dump(logroot/'commands.json',commands);dump(logroot/'invocation.json',{'phase':phase,'run_id':run_id,'attempt':attempt,'case_selection_sha256':sha(cam/selection_name),'evidence_selection_name':selection_name,'requested_cases':[r['case'] for r in wanted],'started_at_utc':started,'finished_at_utc':datetime.now(timezone.utc).isoformat(),'not_run':['publication','comparison','new_shape','calibration','GPU/JIT/compilation']})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--attempt',required=True);p.add_argument('--phase',choices=('prepare','freeze','analyze','replay'),required=True);p.add_argument('--cases',nargs='*',default=[]);a=p.parse_args()
    r=run_stage(a.project,a.campaign,a.run_id,a.attempt,a.phase,a.cases);return 0 if all(x.get('status') in {'pass','prepared'} for x in r) else 2
if __name__=='__main__':raise SystemExit(main())
