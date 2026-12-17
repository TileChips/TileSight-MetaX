"""Scoped 150 s2 ablation using the official frozen TS implementation."""
from copy import deepcopy
import csv
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
INDEX = ROOT/"run/150Test_TS_predict_20261030/current_prediction_index.json"
FAMILY = INDEX.parent/"150_adaptive_max_pool2d"
CASES = ("150_adaptive_max_pool2d_s2_d1","150_adaptive_max_pool2d_s2_d2")
PREVIOUS = "pool_s2_calibration_20261122_0oJ0Yfo1_candidate"
STAGE = "stage_four_input_planes"
SHARED = ("read_adaptive_tap__chunk0","read_adaptive_tap__chunk1")
VARIANTS = (
    ("current", (), "combined"),
    ("drop_shared0", (SHARED[0],), None),
    ("drop_shared1", (SHARED[1],), None),
    ("stage_only", SHARED, "stage_copy"),
    ("drop_copy", (STAGE,), "shared_scan"),
    ("control", (*SHARED,STAGE), "control"),
)
SCIENCE = ("analysis_result.json","prediction.json","perfetto.json")

def official(case):
    return FAMILY/case/"prediction_current"

def prior(case):
    return FAMILY/case/"_version_anchors"/PREVIOUS/"frozen_candidate"

def archive(case):
    return FAMILY/case/"runs"/RUN.name.removeprefix("ts_c500_")

def read(path):
    return json.loads(path.read_bytes())

def encode(value):
    return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()

def write(path,value):
    with path.open("xb") as handle:
        handle.write(encode(value))

def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()

def timed_nodes(node, result):
    if node["type"] == "Sequence":
        for child in node["children"]:
            timed_nodes(child,result)
    elif node["type"] == "Loop":
        timed_nodes(node["body"],result)
    else:
        assert node["type"] in {"Load","Store","Compute","Sync"}, node["type"]
        if node.get("timing") is not None:
            result[node["op_id"]]=node

def prepare():
    protected = {str(INDEX):sha(INDEX)}
    batch = {}
    for case in CASES:
        base=official(case)
        dep=prior(case)
        frozen_manifest=dep/"archive_freeze.json"
        for path in (base/"program_snapshot.json",base/"analysis_result.json",base/"configuration.json",
                     base/"comparison.json",base/"static_evidence/evidence/compilation/compile_00/kernel.mcbin",
                     frozen_manifest,dep/"archive_freeze.sha256"):
            protected[str(path)]=sha(path)
        assert (dep/"archive_freeze.sha256").read_text().split()[0]==sha(frozen_manifest)
        model_files={rel:digest for rel,digest in read(frozen_manifest).items()
                     if rel.startswith("code/")}
        assert len([rel for rel in model_files if rel.startswith("code/ts/")])==182
        assert "code/configuration_reader.py" in model_files
        assert all(sha(dep/rel)==value for rel,value in model_files.items())
        a=archive(case)
        a.mkdir()
        folder=RUN/"cpu"/case
        folder.mkdir()
        program=read(base/"program_snapshot.json")
        config=read(base/"configuration.json")
        nodes={}
        timed_nodes(program["launches"][0]["body"],nodes)
        assert set(nodes)=={STAGE,*SHARED}
        assert config["options"]["throughput_fallback"]["explicit_capacities"]==[]
        assert all(x["op_class"]!="add" for x in config["context"]["latency_table"]["entries"])
        shutil.copy2(base/"configuration.json",a/"configuration.json")
        shutil.copy2(base/"program.py",a/"program.py")
        # Existing TS source and evidence are pinned to a case version anchor.
        (a/"code").symlink_to(os.path.relpath(dep/"code",a),target_is_directory=True)

        for name,dropped,frozen_variant in VARIANTS:
            p=deepcopy(program)
            changed={}
            timed_nodes(p["launches"][0]["body"],changed)
            for id in dropped:
                changed[id]["timing"]=None
            if frozen_variant:
                old=dep/"variants"/frozen_variant
                assert read(old/"configuration.json")==config
                assert read(old/"program_snapshot.json")==p,(case,name)
            exp=folder/name
            exp.mkdir()
            write(exp/"program_snapshot.json",p)
            batch[str(exp/"program_snapshot.json")] = sha(exp/"program_snapshot.json")
            if name=="stage_only":
                shutil.copy2(exp/"program_snapshot.json",a/"program_snapshot.json")

        write(a/"dependency_locations.json",{
            "stable_version_anchor":str(dep),
            "source_archive_freeze_sha256":sha(frozen_manifest),"verified_code_files":model_files,
            "compiler_and_measurement_anchor":str(dep.parent),
            "calibration_evidence":str(ROOT/"run/c500_pool_s2_calibration_20261122_0oJ0Yfo1/MEASUREMENT_SUMMARY.json"),
            "retained_timing":STAGE,"removed_overrides":list(SHARED),
        })
        write(a/"input_freeze.json",{
            "local":{n:sha(a/n) for n in ("program.py","program_snapshot.json","configuration.json","dependency_locations.json")},
            "read_only_dependency_archive":str(frozen_manifest),"dependency_archive_sha256":sha(frozen_manifest),
            "published_index_sha256":protected[str(INDEX)],
        })
        for name in ("program.py","program_snapshot.json","configuration.json","dependency_locations.json","input_freeze.json"):
            batch[str(a/name)] = sha(a/name)
    write(RUN/"PROTECTED_INPUTS.json",protected)
    write(RUN/"INPUT_FREEZE.json",batch)

def check_freeze():
    assert all(sha(Path(p))==v for p,v in read(RUN/"INPUT_FREEZE.json").items())
    assert all(sha(Path(p))==v for p,v in read(RUN/"PROTECTED_INPUTS.json").items())

def evaluate(case,trial):
    check_freeze()
    a=archive(case)
    dep=prior(case)
    proof=read(a/"dependency_locations.json")
    assert all(sha(dep/p)==h for p,h in proof["verified_code_files"].items())
    helper=runpy.run_path(str(dep/"code/configuration_reader.py"))
    sys.meta_path.insert(0,helper["CPUOnlyImports"]())
    sys.path.insert(0,str(dep/"code/ts"))
    import tilesight
    from tilesight import analyze, program_from_snapshot
    from tilesight.modeling.program import perfetto_trace
    assert Path(tilesight.__file__).resolve().is_relative_to((dep/"code/ts").resolve())
    arch,_=helper["load_module"](dep/"code/ts/tools/c500_profile.py","frozen_pool150_profile").load_c500()
    opt,ctx=helper["configuration"](read(a/"configuration.json"),arch)
    original=read(official(case)/"analysis_result.json")
    main0=original["launches"][0][1]
    for name,_,frozen_variant in VARIANTS:
        exp=RUN/"cpu"/case/name
        p=program_from_snapshot(read(exp/"program_snapshot.json"))
        result=analyze(p,arch,options=opt,context=ctx)
        snap=result.to_snapshot()
        main=snap["launches"][0][1]
        for k in ("active_sms","physical_ctas","residency","waves","traffic_total","tail_work_units"):
            assert main[k]==main0[k],(case,name,k)
        assert not snap["diagnostics"]["unsupported"]
        assert [(v["op_id"],v["count"],v["executed_flops"]) for _,v in snap["ops"]]==[
            (v["op_id"],v["count"],v["executed_flops"]) for _,v in original["ops"]]
        if frozen_variant:
            old=dep/"variants"/frozen_variant/"primary"
            assert encode(snap)==encode(read(old/"analysis_result.json")),(case,name)
            assert perfetto_trace(result)==read(old/"perfetto.json"),(case,name)
        out=exp/trial
        out.mkdir()
        write(out/"analysis_result.json",snap)
        write(out/"prediction.json",{"case":case,"variant":name,"kernel_body_us":main["kernel_body_s"]*1e6,
                                     "model":"official TS CPU analyze","target_timing_input":False})
        write(out/"perfetto.json",perfetto_trace(result))
        print(case,trial,name,round(main["kernel_body_s"]*1e6,9),flush=True)

def compare_and_archive():
    check_freeze()
    rows=[]
    audits={}
    for case in CASES:
        dep=prior(case)
        a=archive(case)
        expected=read(official(case)/"comparison.json")["measurement_core_P50_us"]
        def worktime(snap, op):
            inner=next(v for _,v in snap["ops"] if v["op_id"]==op)
            b,=inner["cost_groups"]
            return b["completion_latency_s"]*1e6*b["count"]/64
        by_variant={}
        for name,removed,frozen in VARIANTS:
            loc=RUN/"cpu"/case/name
            for f in SCIENCE:
                assert (loc/"primary"/f).read_bytes()==(loc/"replay"/f).read_bytes()
            estimate=read(loc/"primary/prediction.json")["kernel_body_us"]
            data={"case":case,"variant":name,"removed":list(removed),"predicted_us":estimate,
                  "measured_p50_us":expected,"ape_pct":abs(estimate/expected-1)*100}
            by_variant[name]=data
            rows.append(data)
        base=read(RUN/"cpu"/case/"current/primary/analysis_result.json")
        stage=read(RUN/"cpu"/case/"stage_only/primary/analysis_result.json")
        assert math.isclose(worktime(base,STAGE),2.688)
        assert math.isclose(sum(worktime(base,n)-worktime(stage,n) for n in SHARED),2*0.10666666666666667)
        for k,n in enumerate(SHARED):
            assert math.isclose(by_variant["current"]["predicted_us"]-by_variant[f"drop_shared{k}"]["predicted_us"],
                                worktime(base,n)-worktime(stage,n),abs_tol=1e-10)
        assert math.isclose(by_variant["drop_copy"]["predicted_us"]-by_variant["current"]["predicted_us"],3.478167067307693,
                            abs_tol=1e-10)
        assert math.isclose(by_variant["current"]["predicted_us"]-by_variant["stage_only"]["predicted_us"],
                            sum(worktime(base,n)-worktime(stage,n) for n in SHARED),abs_tol=1e-10)
        audits[case]={"stage_effect_us":by_variant["drop_copy"]["predicted_us"]-by_variant["current"]["predicted_us"],
                      "shared_effect_us":[worktime(base,n)-worktime(stage,n) for n in SHARED],
                      "current_ape_pct":by_variant["current"]["ape_pct"],
                      "stage_only_ape_pct":by_variant["stage_only"]["ape_pct"]}
        for filename in SCIENCE:
            shutil.copy2(RUN/"cpu"/case/"stage_only/primary"/filename,a/filename)
        write(a/"comparison.json",by_variant["stage_only"])
        write(a/"replay_receipt.json",{"replay_equal_pairs":len(VARIANTS)*len(SCIENCE),
                                        "case_stage_only_agrees_with_preexisting_variant":True})
        write(a/"output_freeze.json",{n:sha(a/n) for n in (*SCIENCE,"comparison.json","replay_receipt.json")})
    write(RUN/"COMPARISON.json",{"rows":rows,"cost_attribution":audits,"equal_full_replay_pairs":36,
                                 "preserved_index":sha(INDEX),"case_paths":{c:str(archive(c)) for c in CASES}})
    with (RUN/"COMPARISON.csv").open("x",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def worker(case,trial):
    env=os.environ.copy()
    env.update({"PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                "CUDA_VISIBLE_DEVICES":"","MACA_VISIBLE_DEVICES":"","HIP_VISIBLE_DEVICES":"","TMPDIR":str(RUN/"tmp")})
    cmd=[sys.executable,"-Bs",str(RUN/"ablate.py"),"worker",case,trial]
    subprocess.run(cmd,env=env,cwd=RUN,timeout=60,check=True)

if __name__=="__main__":
    if sys.argv[1:] in (["run"], ["finish"]):
        if sys.argv[1:] == ["run"]:
            prepare()
        for trial in ("primary","replay"):
            for case in CASES:
                worker(case,trial)
        compare_and_archive()
    else:
        assert len(sys.argv)==4 and sys.argv[1]=="worker"
        evaluate(sys.argv[2],sys.argv[3])
