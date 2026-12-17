import json,hashlib,math
from pathlib import Path
A='stage2a_R1_20261030_f73293cc';ASHA='23e907934e9df2fd2af26ffce7083b8f6828308b4a9dab676945141ef136a905'
B='stage2b_20261030_0e85dd6b';BSHA='4ef187d6c1deafcc35740a3c155f74430cebe7da1505c2ae9e7184920ae04761';BCSHA='73d4736cdd230130580c74d63709987ddfc8f7baf7c24c4bde03ce144904b097'
# User authorization is exact. No index scan, operator-name wildcard, or --all option.
APPROVED=(('001_add_s1_d1',A),('001_add_s1_d2',A),('011_sqrt_s1_d1',A),('011_sqrt_s1_d2',A),('011_sqrt_s2_d1',A),('011_sqrt_s2_d2',A),('013_exp_s1_d1',A),('013_exp_s1_d2',A),('013_exp_s2_d1',A),('013_exp_s2_d2',A),('015_log_s1_d1',A),('015_log_s1_d2',A),('015_log_s2_d1',A),('015_log_s2_d2',A),('002_sub_s1_d1',B),('002_sub_s1_d2',B),('003_mul_s1_d1',B),('003_mul_s1_d2',B))
def authorize(case,source):
 if (case,source) not in APPROVED:raise ValueError('case/source not explicitly admitted: '+case+' / '+source)
 return True
def operator(case):return case.rsplit('_s',1)[0]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def manifest(root):return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
def check(root,files):
 for n,h in files.items():
  p=root/n
  if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):raise ValueError('unsafe manifest path '+n)
  if sha(p)!=h:raise ValueError('hash drift '+str(p))
def canonical(x):return json.loads(json.dumps(x))
def extract_duration(result,snapshot):
 if result['diagnostics']['unsupported']:raise ValueError('unsupported analysis: '+str(result['diagnostics']['unsupported']))
 if len(snapshot['launches'])!=1 or len(result['launches'])!=1:raise ValueError('admitted scope requires one core launch')
 name=snapshot['launches'][0]['name'];key,launch=result['launches'][0]
 if key!=name or launch['name']!=name:raise ValueError('Program/Launch identity mismatch')
 seconds=launch['kernel_body_s']
 if not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<=0:raise ValueError('nonfinite/nonpositive core prediction')
 if launch['launch_overhead_s']!=0 or launch['host_dispatch_s']!=0 or result['program']['inter_launch_gap_s']!=0:raise ValueError('unapproved overhead/gap')
 for total in [launch['total_s'],result['program']['total_s']]:
  if not math.isfinite(total) or not math.isclose(total,seconds,rel_tol=1e-12,abs_tol=1e-15):raise ValueError('full launch/program total != core body')
 ctas=math.prod(x['extent'] for x in snapshot['launches'][0]['work_axes'])
 if launch['physical_ctas']!=ctas:raise ValueError('wrong physical launch extent')
 return {'kernel_body_s':seconds,'kernel_body_us':seconds*1e6,'source_field':'AnalysisResult.launches[core_launch].kernel_body_s','core_launch':name,'Program':snapshot['name'],'scope':'full core kernel launch across all physical CTAs, NOT single CTA or region time','physical_ctas':ctas,'waves':launch['waves'],'residency':launch['residency'],'residency_source':launch['residency_source'],'program_total_s':result['program']['total_s'],'launch_total_s':launch['total_s'],'unit_check':'microseconds = seconds * 1e6; body == launch total == Program total for single launch with zero overhead/dispatch/gap'}
def validate_finite(x):
 if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite AnalysisResult field')
 if isinstance(x,dict):
  for v in x.values():validate_finite(v)
 elif isinstance(x,(list,tuple)):
  for v in x:validate_finite(v)
