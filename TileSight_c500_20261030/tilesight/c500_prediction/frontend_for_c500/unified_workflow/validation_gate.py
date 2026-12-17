"""Explicit incremental development admission, plus final whole-suite gate.

Baseline480 remains an old-version claim. A current directed run and its exact
code identity are required; no old success is relabelled as current testing.
"""
from pathlib import Path
import hashlib,json

def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def checked(path,expected):
    p=Path(path)
    if sha(p)!=expected:raise ValueError('CPU validation receipt hash drift: '+str(p))
    return json.loads(p.read_text())
def validate_incremental(test,revision):
    if test.get('schema')!='ts-c500.incremental-cpu-validation/1' or test.get('status')!='pass' or test.get('source_revision')!=revision:raise ValueError('incremental validation schema/status/current revision mismatch')
    base=test['inherited_baseline'];b=checked(base['path'],base['sha256']);dref=test['directed_validation'];d=checked(dref['path'],dref['sha256'])
    if b['status']!='pass' or b['source_revision']!=base['source_revision'] or b['tests_run']<480 or len(b['official_probes'])!=7 or any(b['guard'].values()):raise ValueError('inherited480/probes do not match a successful frozen baseline')
    if d['status']!='pass' or d['source_revision']!=revision or d['tests_run']<=0 or d['failures'] or d['errors'] or any(d['guards'].values()):raise ValueError('current directed verification failed/stale/guarded')
    records={r['test'] for r in d['records'] if r['status']=='pass'}
    if not test['required_tests'] or not set(test['required_tests'])<=records:raise ValueError('required current family/risk checks not actually run')
    if test['tests_run']!=d['tests_run'] or len(test['official_probes'])!=7 or not test['affected_scope'] or not test['change_basis']:raise ValueError('missing explicit incremental/probe/scope provenance')
    root=Path(test['project_root']).resolve()
    for name,h in d['test_source_hashes'].items():
        if sha(root/name)!=h:raise ValueError('directed test source changed: '+name)
    for name,h in test['source_files'].items():
        if sha(root/name)!=h:raise ValueError('incremental source changed: '+name)
    return test

def validate_for_analysis(campaign,revision):
    test=json.loads((Path(campaign)/'cpu_tests.json').read_text())
    if test.get('schema')=='ts-c500.incremental-cpu-validation/1':return validate_incremental(test,revision)
    if test.get('status')!='pass' or test.get('tests_run',0)<169 or len(test.get('official_probes',()))!=7:raise ValueError('preserved regressions/probes must pass first')
    if test.get('source_revision') and test['source_revision']!=revision:raise ValueError('whole-suite CPU receipt is a different revision')
    return test
