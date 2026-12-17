"""Supplement immutable collected facts with structured AST/IR evidence."""
import sys,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.workflow import read,dump,sha,verify_case
from tilesight.c500_prediction.structured import extract_tir,extract_ir
OUT=ROOT.parent/'run/150Test_TS_predict_20261030';RID=(OUT/'ACTIVE_STAGE1_RUN.txt').read_text().strip();RUN=OUT/'runs'/RID
counts=Counter();before={}
for r in read(RUN/'extracted_index.json')['cases']:
 if r['admission']=='excluded':continue
 b=OUT/r['archive'];verify_case(b,RID);before[r['case']]=read(b/'artifact_manifest.json')
 facts=[];ir=[];includes=[]
 for p in sorted((b/'evidence/compilation').glob('jit_*/tir.py')):facts+=extract_tir(p,b)
 for p in sorted((b/'ir').glob('*/kernel.ll')):
  v=extract_ir(p,b);facts+=v['facts'];ir.append({'source':str(p.relative_to(b)),'sha256':sha(p),'opcode_sites':v['opcode_sites'],'scope':v['scope']})
 for p in sorted((b/'evidence/compilation').glob('compile_*/compile_input.maca')):
  for i,s in enumerate(p.read_text().splitlines(),1):
   if s.startswith('#include'):
    includes.append({'value':s,'source':str(p.relative_to(b)),'location':{'line':i},'sha256':sha(p),'method':'include_directive_lexical','kind':'static_parse','scope':'include directive only; historical header bytes/hash unresolved'})
 dump(b/'structured_static.json',{'facts':facts,'ir_opcode_sites':ir,'includes':includes,'complete_semantics':False,'parameter_to_public_tensor_binding':'Frozen invocation/input metadata and TIR/host handles retained; alias/reshape binding requires later review'})
 counts.update(f['name'] for f in facts)
 manifest={str(p.relative_to(b)):sha(p) for p in sorted(b.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'};dump(b/'artifact_manifest.json',manifest)
dump(RUN/'pre_structured_manifests.json',before);dump(RUN/'structured_statistics.json',dict(counts));print(json.dumps(dict(counts)))
