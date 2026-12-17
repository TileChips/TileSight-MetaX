from dataclasses import replace
import unittest
from tilesight.c500_prediction.compiler_frontend.rules import *
from tilesight.c500_prediction.compiler_frontend.api import *
from tilesight.c500_prediction.program_builder.api import *
from tilesight.c500_prediction.unified_workflow.contracts import *
from fixtures import scan_fixture,refs,c

def rule(id="synthetic"):
    return Rule(id,"1","family",SupportDomain("maca",("pinned",),("ptr,ptr",),("fp32",),("128",),("prefix",)),
                ("ptr",),("ptr",),"synthetic prefix recurrence","shared exchange","two barriers per tile","tiles*2","barrier_rounds",refs(),"contract_only")
def features():return StructuralFeatures("maca","pinned","ptr,ptr","fp32","128",("prefix",),refs())

class ContractTests(unittest.TestCase):
    def test_registry_unsupported_and_typed_boundary(self):
        reg=RuleRegistry();self.assertEqual(reg.match(features(),"family").status,"unsupported")
        with self.assertRaises(TypeError):reg.match({"latency":1},"family")
    def test_registry_records_reason_and_rejects_wrong_target_version_dtype(self):
        reg=RuleRegistry();reg.register(rule());r=reg.match(features(),"family");self.assertEqual(r.status,"matched");self.assertIn("contract_only",r.reasons[0])
        for kw in [{"target":"cuda"},{"compiler_version":"unverified"},{"dtype":"bf16"},{"participation":"256"}]:
            self.assertEqual(reg.match(replace(features(),**kw),"family").status,"unsupported")
    def test_overlapping_rules_ambiguous_regardless_order(self):
        for seq in [(rule("a"),rule("b")),(rule("b"),rule("a"))]:
            reg=RuleRegistry()
            for r in seq:reg.register(r)
            self.assertEqual(reg.match(features(),"family").status,"ambiguous")
            self.assertEqual(reg.match(features(),"family").candidates,("a@1","b@1"))
    def test_macro_and_expanded_selection_exclusive(self):
        reg=RuleRegistry();reg.register(replace(rule("macro"),macro_group="helper",representation="macro"));reg.register(replace(rule("expanded"),macro_group="helper",representation="expanded"))
        with self.assertRaisesRegex(ValueError,"coverage conflict"):reg.validate_selection(("macro@1","expanded@1"))
        with self.assertRaisesRegex(ValueError,"unsupported"):reg.validate_selection(("unknown",))
    def test_incomplete_rule_rejected(self):
        with self.assertRaises(ValueError):RuleRegistry().register(replace(rule(),evidence=()))
    def test_build_not_fake_success_and_no_archive_config(self):
        with self.assertRaises(StageNotImplemented) as e:build(scan_fixture(),BuildConfig())
        self.assertEqual(e.exception.status,"not_implemented")
        with self.assertRaises(TypeError):BuildConfig(archive_root="run")
        with self.assertRaises(TypeError):build("run/a.json",BuildConfig())
    def test_extract_audits_export_explicitly_unimplemented(self):
        with self.assertRaises(StageNotImplemented):audit_evidence(None,scan_fixture(),())
        with self.assertRaises(StageNotImplemented):audit_program(scan_fixture(),None)
        with self.assertRaises(StageNotImplemented):export(None,ExportConfig())
    def test_audit_cannot_pass_unresolved_or_empty_coverage(self):
        line=AuditLine("barrier",refs(),"kernel","tile","sync",(),None,"independent static check","unknown","missing mapping")
        a=EvidenceAudit(AUDIT_VERSION,"pass","test/1","fixture-independent expectations",(line,),(),"not_run")
        with self.assertRaises(ValueError):validate_audit(a)
        self.assertEqual(validate_audit(replace(a,status="partial")).status,"partial")
        with self.assertRaises(ValueError):validate_audit(replace(a,lines=()))
    def test_parameter_formula_rejects_constant_guess(self):
        d=ParameterDomain((("N",4096),),(),"frozen-implementation","original_only")
        f=ParameterFormula("tiles","grid.x",c(32),("N",),"guessed_constant",refs(),None,d)
        with self.assertRaises(ValueError):validate_parameter_formula(f)
        f=replace(f,basis_kind="registered_implementation_rule",rule_id="ceil-div/1");self.assertEqual(validate_parameter_formula(f).audit_status,"not_run")
    def test_projection_requires_evidence_and_loss(self):
        p=Projection("early-break-full-bound","1",("search",),("main/search",),("bounded search",),"full work path",("actual iteration count",),c(4096),"scalar_evaluations",refs(),("search",))
        self.assertEqual(validate_projection(p,{"search"},{"main/search"}),p)
        with self.assertRaises(ValueError):validate_projection(replace(p,evidence=()),{"search"},{"main/search"})

    def test_versioned_evidence_linked_intrinsic_catalog(self):
        registry=load_contract_catalog()
        f=StructuralFeatures("maca/xcore1000","TileLang0.1.13+maca.gitee99db66/LLVM19.1.3/mxcc6477545d4d","void llvm.mxc.barrier()","void","cta128",("direct_call:llvm.mxc.barrier",),refs())
        result=registry.match(f,"intrinsic");self.assertEqual(result.status,"matched");self.assertIn("contract_only",result.reasons[0])
        self.assertEqual(registry.match(replace(f,compiler_version="future"),"intrinsic").status,"unsupported")
    def test_input_matrix_has_actionable_fields(self):
        import json
        from pathlib import Path
        import tilesight.c500_prediction.compiler_frontend as frontend
        matrix=json.loads(Path(frontend.__file__).with_name("input_matrix.json").read_text())
        required={"file","locator","purpose","consumer","required_when","source_type","hash_basis","association","missing_or_conflict","implementation_scope"}
        self.assertGreaterEqual(len(matrix["rows"]),25)
        for row in matrix["rows"]:self.assertTrue(required<=set(row));self.assertTrue(all(row[k] for k in required))
