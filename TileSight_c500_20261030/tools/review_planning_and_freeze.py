"""Review class changes separately from parameter differences; freeze static code."""
import sys,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.workflow import read,dump,sha
OUT=ROOT.parent/'run/150Test_TS_predict_20261030';RID=(OUT/'ACTIVE_STAGE1_RUN.txt').read_text().strip();RUN=OUT/'runs'/RID
rows=read(RUN/'extracted_index.json')['cases'];items=[]
for row in rows:
 if row['admission']=='excluded':continue
 b=OUT/row['archive'];p=b/'evidence/actual_configuration.json';a=read(p)
 planned=a.get('planned_configuration',{}).get('kernel');actual=[k.get('class') for k in a.get('kernels',[])]
 if planned and actual and planned not in actual:
  items.append({'case':row['case'],'value':{'planned_kernel':planned,'actual_kernels':actual},'source':str(p.relative_to(OUT)),'location':['/planned_configuration/kernel','/kernels'],'sha256':sha(p),'kind':'conflict','method':'compare_archived_planned_and_actual_class','scope':'planning difference; actual remains authoritative'})
dump(RUN/'planning_class_differences.json',{'items':items,'count':len(items),'parameter_difference_cases':sum(bool(r.get('summary',{}).get('planning_differences')) for r in rows),'total_disjoint_difference_cases':len({r['case'] for r in rows if r.get('summary',{}).get('planning_differences')} | {r['case'] for r in items})})
# Static code/artifact manifests are not prediction freezes.
manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='package_manifest.json'}
dump(ROOT/'provenance/package_manifest.json',manifest)
print(json.dumps({'class_differences':len(items),'package_files':len(manifest)}))
