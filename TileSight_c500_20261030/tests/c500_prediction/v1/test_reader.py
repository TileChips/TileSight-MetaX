import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch
from tilesight.c500_prediction.compiler_frontend import *
from tilesight.c500_prediction.compiler_frontend.reader import ArchiveError
from tilesight.c500_prediction.compiler_frontend.policy import project, POLICIES
from tilesight.c500_prediction.compiler_frontend.rules import *
from fixtures import refs

def sha(raw): return hashlib.sha256(raw).hexdigest()

class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="c500_m0_reader_")
        self.addCleanup(self.temp.cleanup); self.root=Path(self.temp.name)
        self.raw=b"raise RuntimeError('ARCHIVED TIR MUST NEVER EXECUTE')\n"
        (self.root/"tir.py").write_bytes(self.raw)
    def json_file(self,name,obj):
        p=self.root/name;p.write_text(json.dumps(obj));return str(p),sha(p.read_bytes())
    def ref(self, manifest=None, mappings=None, requests=None):
        manifest={"tir.py":sha(self.raw)} if manifest is None else manifest
        p,h=self.json_file("manifest.json",manifest)
        loc=()
        if mappings is not None:
            q,j=self.json_file("locations.json",mappings);loc=(LocationRef(q,j,str(self.root)),)
        return EvidenceRef(EvidenceIdentity("contract_case","explicit_selected_entry",None,"candidate"),str(self.root),(str(self.root),),
                           (ManifestRef(p,h,str(self.root)),),loc,requests or (ArtifactRequest("tir","tir","tir.py"),))
    def test_static_archive_not_executed_and_readonly(self):
        r=self.ref();before={p.name:p.read_bytes() for p in self.root.iterdir()};a=read_evidence(r)
        self.assertEqual(a.status,"ready");self.assertIn("MUST NEVER EXECUTE",a.artifact("tir").payload)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})
    def test_flat_nested_and_record_manifests(self):
        shapes=[{"files":{"tir.py":sha(self.raw)}},{"freeze_scope":{"files":[{"path":"tir.py","sha256":sha(self.raw)}]}},
                {"source_scope":{"files":{"tir.py":{"sha256":sha(self.raw),"size":1}}}},
                [{"path":"tir.py","sha256":sha(self.raw)}]]
        for x in shapes:
            with self.subTest(shape=x):self.assertEqual(read_evidence(self.ref(x)).status,"ready")
        self.assertEqual(normalize_manifest({"files":{"directory":{"tir.py":sha(self.raw)}}})[0].path,"directory/tir.py")
    def test_artifact_locations_mapping_list_and_dict(self):
        for mapping in [[{"original":"/old/project/tir.py","local":"tir.py","sha256":sha(self.raw)}],
                        {"mapping":{"/old/project/tir.py":{"local":"tir.py","sha256":sha(self.raw)}}}]:
            r=self.ref(mappings=mapping,requests=(ArtifactRequest("tir","tir","/old/project/tir.py"),))
            self.assertEqual(read_evidence(r).status,"ready")
    def test_explicit_relocation_preserves_logical_old_path(self):
        r=replace(self.ref({"/old/project/tir.py":sha(self.raw)},requests=(ArtifactRequest("tir","tir","/old/project/tir.py"),)),relocations=(("/old/project",str(self.root)),))
        a=read_evidence(r).artifact("tir");self.assertEqual(a.receipt.logical_path,"/old/project/tir.py")
        self.assertEqual(a.receipt.physical_path,str(self.root/"tir.py"))
    def test_hash_drift_rejected(self):
        r=self.ref();(self.root/"tir.py").write_text("changed")
        a=read_evidence(r);self.assertEqual(a.status,"blocked");self.assertEqual(a.diagnostics[0].code,"HASH_DRIFT")
    def test_manifest_drift_rejected(self):
        r=self.ref();Path(r.manifests[0].path).write_text("{}")
        self.assertEqual(read_evidence(r).diagnostics[0].code,"HASH_DRIFT")
    def test_missing_required_and_optional(self):
        r=self.ref();(self.root/"tir.py").unlink();self.assertEqual(read_evidence(r).diagnostics[0].code,"MISSING")
        r=replace(r,artifacts=(replace(r.artifacts[0],required=False),))
        a=read_evidence(r);self.assertEqual(a.status,"ready");self.assertEqual(a.diagnostics[0].severity,"warning")
    def test_ambiguous_mapping_even_equal_bytes(self):
        (self.root/"copy").mkdir();(self.root/"copy/tir.py").write_bytes(self.raw)
        r=self.ref(mappings={"mapping":[{"original":"/old/tir.py","local":"tir.py"},{"original":"/old/tir.py","local":"copy/tir.py"}]},
                   requests=(ArtifactRequest("tir","tir","/old/tir.py"),))
        self.assertEqual(read_evidence(r).diagnostics[0].code,"PATH_AMBIGUOUS")
    def test_conflicting_trusted_hashes_are_not_resolved_by_selection(self):
        r=self.ref({"files":[{"path":"tir.py","sha256":sha(self.raw)},{"path":"tir.py","sha256":"a"*64}]})
        self.assertEqual(read_evidence(r).diagnostics[0].code,"HASH_CONFLICT")
    def test_no_checkout_or_unpinned_fallback(self):
        r=self.ref({"other.py":"a"*64});self.assertEqual(read_evidence(r).diagnostics[0].code,"UNTRUSTED_HASH")
        r=self.ref(requests=(ArtifactRequest("tir","tir","/old/absent/tir.py"),))
        self.assertEqual(read_evidence(r).diagnostics[0].code,"PATH_ESCAPE")
    def test_path_traversal_and_symlink_escape(self):
        r=self.ref(requests=(ArtifactRequest("tir","tir","../tir.py"),));self.assertEqual(read_evidence(r).diagnostics[0].code,"PATH_ESCAPE")
        (self.root/"link").symlink_to("/etc",target_is_directory=True)
        r=self.ref(requests=(ArtifactRequest("tir","tir","link/tir.py"),));self.assertEqual(read_evidence(r).diagnostics[0].code,"PATH_ESCAPE")
    def test_forbidden_payloads_never_opened(self):
        for name,role in [("result.json","actual_config"),("prediction.json","compile_input"),("Program.snapshot.json","tir"),("inputs.pt","binary"),("params.pkl","binary"),("executable.so","binary")]:
            r=self.ref(requests=(ArtifactRequest("x",role,name),));a=read_evidence(r)
            self.assertEqual(a.diagnostics[0].code,"READ_NOT_ALLOWED");self.assertNotIn(str(self.root/name),a.reads)
    def test_mixed_index_latency_perturbation(self):
        a={"cases":[{"case":"x","selected_evidence":"entry","archive":"archive","admission":"candidate","prediction_us":1,"latency":3,"APE":2,"MAPE":4,"details":{"samples":[1]}}]}
        b=copy.deepcopy(a);b["cases"][0].update(prediction_us=9e99,latency=-5,APE="corrupt",MAPE=None,details={"samples":[9]})
        self.assertEqual(index_identities(a),index_identities(b));self.assertNotIn("latency",repr(index_identities(a)))
    def test_nested_target_fields_do_not_change_execution_evidence_or_rule(self):
        def run(t):
            d={"resources":{"grid_x":1,"duration_ns":t},"kernels":[{"class":"X","config":{"threads":128,"latency":t}}],"latency":t,"prediction":{"MAPE":t}}
            p,h=self.json_file("actual_configuration.json",d)
            r=self.ref({"actual_configuration.json":h},requests=(ArtifactRequest("config","actual_config","actual_configuration.json"),))
            return read_evidence(r)
        a=run(1);b=run(99)
        self.assertEqual(a.execution_evidence(),b.execution_evidence())
        self.assertNotEqual(a.artifact("config").receipt.sha256,b.artifact("config").receipt.sha256) # provenance correctly notices full bytes
        reg=RuleRegistry()
        reg.register(Rule("straightline-contract","1","family",SupportDomain("maca",("pinned",),("ptr,ptr",),("fp32",),("128",),("straightline",)),("ptr",),("ptr",),"elementwise", "load/store", "none", "N", "scalar_evaluations",refs(),"contract_only"))
        def features_of(bundle):
            threads=bundle.artifact("config").payload["kernels"][0]["config"]["threads"]
            return StructuralFeatures("maca","pinned","ptr,ptr","fp32",str(threads),("straightline",),refs())
        ma=reg.match(features_of(a),"family");mb=reg.match(features_of(b),"family")
        self.assertEqual(ma.status,"matched");self.assertEqual(ma,mb)
        self.assertNotIn("99",repr(b.execution_evidence()))
    def test_only_requested_files_opened(self):
        r=self.ref();original=Path.read_bytes;seen=[]
        def checked(p):
            seen.append(p.name)
            if p.name in {"result.json","samples.json","params.pkl"}:raise AssertionError("timing/pickle access")
            return original(p)
        with patch.object(Path,"read_bytes",checked):a=read_evidence(r)
        self.assertEqual(a.status,"ready");self.assertEqual(set(seen),{"tir.py","manifest.json"})
    def test_duplicate_role_and_ids_not_silently_last(self):
        r=self.ref(requests=(ArtifactRequest("a","tir","tir.py"),ArtifactRequest("b","tir","tir.py")))
        self.assertIn("ROLE_AMBIGUOUS",[x.code for x in read_evidence(r).diagnostics])
        r=replace(r,artifacts=(r.artifacts[0],r.artifacts[0]));self.assertEqual(read_evidence(r).diagnostics[0].code,"DUPLICATE_ARTIFACT")

    def test_control_file_cannot_smuggle_target_latency(self):
        p,h=self.json_file("result.json",{"latency":7})
        r=replace(self.ref(),manifests=(ManifestRef(p,h,str(self.root)),))
        a=read_evidence(r);self.assertEqual(a.diagnostics[0].code,"CONTROL_NOT_ALLOWED");self.assertNotIn(p,a.reads)
    def test_duplicate_json_key_rejected(self):
        p=self.root/"manifest.json";p.write_text('{"tir.py":"' + sha(self.raw) + '","tir.py":"' + 'a'*64 + '"}')
        r=EvidenceRef(EvidenceIdentity("x","entry",None,"candidate"),str(self.root),(str(self.root),),(ManifestRef(str(p),sha(p.read_bytes()),str(self.root)),),(),(ArtifactRequest("tir","tir","tir.py"),))
        self.assertEqual(read_evidence(r).diagnostics[0].code,"JSON_DUPLICATE_KEY")
    def test_real_source_hash_pairing_failure_is_explicit(self):
        (self.root/"compile_input.maca").write_bytes(b"source")
        p,h=self.json_file("compile_invocations.json",[{"folder":"compilation/compile_00","source_sha256":"a"*64,"binary_sha256":"b"*64}])
        r=self.ref({"compile_input.maca":sha(b"source"),"compile_invocations.json":h},requests=(ArtifactRequest("src","compile_input","compile_input.maca"),ArtifactRequest("records","compile_records","compile_invocations.json")))
        self.assertIn("COMPILE_ASSOCIATION",[d.code for d in read_evidence(r).diagnostics])

    def test_evidence_input_version_rejected(self):
        with self.assertRaisesRegex(ArchiveError,"unsupported evidence"):
            read_evidence(replace(self.ref(),schema="future"))
