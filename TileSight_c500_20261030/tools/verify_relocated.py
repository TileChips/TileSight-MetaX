"""Copy package and complete evidence to a new CPU-only location and deny old TS."""
import sys, tempfile, shutil, subprocess, json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.workflow import read,dump,sha
OUT=ROOT.parent/'run/150Test_TS_predict_20261030';RID=(OUT/'ACTIVE_STAGE1_RUN.txt').read_text().strip();RUN=OUT/'runs'/RID
with tempfile.TemporaryDirectory(prefix='c500_evidence_relocated_') as t:
 base=Path(t);code=base/'TileSight_c500_20261030';output=base/'evidence'
 shutil.copytree(ROOT,code,copy_function=shutil.copy2)
 # Both current case packages and original run staging evidence are relocated.
 shutil.copytree(OUT,output,copy_function=shutil.copy2)
 command=[sys.executable,str(code/'tools/c500_workflow.py'),'verify','--stage','evidence','--output-root',str(output),'--run-id',RID,'--deny-original-ts']
 result=subprocess.run(command,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
 proof={'status':'PASS' if result.returncode==0 else 'FAIL','command':command,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'scope':'complete code + 380 evidence packages relocated; audit hook denies recorded original TS checkout; no raw measurement/old TS needed','temporary_copy_removed_on_exit':True}
 dump(RUN/'relocation_verification.json',proof)
 print(json.dumps(proof,ensure_ascii=False,indent=2))
 if result.returncode:raise SystemExit(result.returncode)
