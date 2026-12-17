from pathlib import Path
import hashlib,json,unittest
from dataclasses import asdict,replace
from tilesight.c500_prediction.compiler_frontend import *
from tilesight.c500_prediction.compiler_frontend.associations import select_launch
from tilesight.c500_prediction.compiler_frontend.reader import ArchiveError
ROOT=Path(__file__).resolve().parents[4]
DATA=json.loads(Path(__file__).with_name("real_archive_refs.json").read_text())

def real_ref(case):
    d=DATA[case];i=d["identity"]
    return EvidenceRef(EvidenceIdentity(i["case"],i["selected_evidence"],None,i["admission"]),str(ROOT/d["archive_root"]),
        tuple(str(ROOT/x) for x in d["allowed_roots"]),tuple(ManifestRef(str(ROOT/x["path"]),x["sha256"],str(ROOT/x["files_root"])) for x in d["manifests"]),
        tuple(LocationRef(str(ROOT/x["path"]),x["sha256"],str(ROOT/x["local_root"])) for x in d["locations"]),tuple(ArtifactRequest(**x) for x in d["artifacts"]))

def real_receipts():
    out={}
    for case in DATA:
        r=real_ref(case);b=read_evidence(r)
        out[case]={"status":b.status,"diagnostics":[asdict(x) for x in b.diagnostics],"artifacts":[{"id":x.id,"role":x.role,"receipt":asdict(x.receipt)} for x in b.artifacts],"reads":list(b.reads),"scope":"reader identity/format check; not automatic case semantic adaptation"}
        if b.status=="ready":
            try:out[case]["launch_selection"]=asdict(select_launch(b))
            except ArchiveError as error:out[case]["launch_selection"]={"status":"blocked","code":error.code,"message":str(error)}
    return out

class RealArchiveTests(unittest.TestCase):
    def test_no95_repaired_actual_input_not_generated(self):
        b=read_evidence(real_ref("095_group_norm_fwd_s2_d2"));self.assertEqual(b.status,"ready",b.diagnostics)
        self.assertIn("pack_maca_fix_20261029",b.identity.selected_evidence)
        a=b.artifact("compile_input");g=b.artifact("generated")
        self.assertIn("__pack_maca_bfloat162",a.payload);self.assertNotEqual(a.receipt.sha256,g.receipt.sha256)
        self.assertIn("GENERATED_DIFFERS",[d.code for d in b.diagnostics])
    def test_no131_core_ordinal_and_host_workspace_binding(self):
        b=read_evidence(real_ref("131_conv3d_s2_d1"));self.assertEqual(b.status,"ready",b.diagnostics)
        sel=select_launch(b);self.assertEqual(sel.core_ordinal,2);self.assertEqual(sel.grid,(1,49,1))
        self.assertEqual([x[0] for x in sel.host_bindings],["bias","out_flat","weight_flat","x_ndhwc"])
        self.assertEqual(len(sel.auxiliary_symbols),3);self.assertIn("kernel_3",sel.auxiliary_symbols[-1])
        self.assertEqual(sel.status,"ready");self.assertIn("not run",sel.audit_scope)
    def test_no133_existing_worker_conflict_explicitly_retained(self):
        b=read_evidence(real_ref("133_pointwise_conv2d_s2_d2"));self.assertEqual(b.status,"blocked")
        self.assertIn("SOURCE_HASH_CONFLICT",[d.code for d in b.diagnostics]);self.assertTrue(b.artifact("frozen_source").payload)
    def test_early_archive_without_overlay_partial_not_false_missing(self):
        b=read_evidence(real_ref("001_add_s1_d1"));self.assertEqual(b.status,"ready",b.diagnostics)
        s=select_launch(b);self.assertEqual(s.status,"partial");self.assertTrue(s.core_symbol)
    def test_real_flat_locations_and_scope_formats(self):
        d=DATA["001_add_s1_d1"]
        for record in d.get("format_checks",[]):
            p=ROOT/record["path"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),record["sha256"])
            entries=normalize_manifest(json.loads(p.read_text()));self.assertTrue(entries)
            self.assertTrue(any("source/" in x.path for x in entries))

    def test_real_artifact_locations_mapping_read(self):
        d=DATA["001_add_s1_d1"]["mapping_check"];base=ROOT/d["root"]
        mapping=json.loads((base/"artifact_locations.json").read_text())["mapping"]
        old=next(k for k,v in mapping.items() if v=="source/evidence/compilation/jit_00/tir.py")
        r=EvidenceRef(EvidenceIdentity("001_add_s1_d1","explicit-valid-entry",None,"candidate"),str(base),(str(base),),
            (ManifestRef(str(ROOT/d["manifest_path"]),d["manifest_sha256"],str(base)),),
            (LocationRef(str(base/"artifact_locations.json"),d["locations_sha256"],str(base)),),
            (ArtifactRequest("tir","tir",old),))
        bundle=read_evidence(r);self.assertEqual(bundle.status,"ready",bundle.diagnostics)
        self.assertEqual(bundle.artifact("tir").receipt.physical_path,str(base/"source/evidence/compilation/jit_00/tir.py"))
