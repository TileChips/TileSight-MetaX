import json
from dataclasses import replace
import unittest
from tilesight.c500_prediction.execution_ir import *
from fixtures import scan_fixture,arg_fixture,c,refs,work

class IRTests(unittest.TestCase):
    def fail_ir(self,ir,match):
        with self.assertRaisesRegex(IRValidationError,match):validate_ir(ir)
    def node(self,ir,name,**kw):return replace(ir,nodes=tuple(replace(n,**kw) if n.id==name else n for n in ir.nodes))
    def test_roundtrip_scan_and_arg(self):
        for ir in [scan_fixture(),arg_fixture()]:
            self.assertEqual(validate_ir(ir)["status"],"pass");self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir)
    def test_scan_contract_preserves_risks_not_automatic_claim(self):
        ir=scan_fixture();self.assertEqual(ir.fixture_kind,"manual_contract_fixture")
        self.assertEqual([(d.kind,d.extent.value) for d in ir.domains],[("serial",32),("threads",128),("serial",128)])
        self.assertEqual(len([n for n in ir.nodes if n.sync and n.sync.kind=="barrier"]),2)
        for n in ir.nodes:
            if n.sync:self.assertEqual(n.work.domains,("tiles",));self.assertEqual(n.sync.participants,("threads",))
        self.assertEqual({d.loop for d in ir.dependencies if d.kind=="carry"},{"prefix_loop","tile_loop"})
        self.assertEqual(len(ir.alignments[0].sources),3);self.assertEqual(len(ir.alignments[0].nodes),1)
        self.assertTrue(any(n.address and n.address.space=="shared" for n in ir.nodes))
    def test_early_break_condition_and_unknown_iterations(self):
        ir=arg_fixture();self.assertTrue(any(n.kind=="while" and n.condition.op=="lt" for n in ir.nodes))
        self.assertTrue(any(n.kind=="break" for n in ir.nodes));self.assertIsInstance(ir.nodes[-1].work.actual_executions,Unknown)
    def test_missing_buffer_reference(self):
        ir=scan_fixture();a=ir.nodes[5].address;self.fail_ir(self.node(ir,"exchange",address=replace(a,buffer="missing")),"buffer/space")
    def test_invalid_expr_dtype_without_explicit_cast(self):
        ir=scan_fixture();e=Expr("add","fp32",(c(1),c(2)));self.fail_ir(self.node(ir,"prefix_math",expression=e),"explicit cast")
    def test_symbol_scope_escape(self):
        ir=scan_fixture();self.fail_ir(self.node(ir,"carry_phi",expression=Expr("symbol","i64",symbol="i")),"out of scope")
    def test_unknown_reason_impact_and_no_zero_disguise(self):
        ir=arg_fixture();w=ir.nodes[-1].work
        self.fail_ir(self.node(ir,"advance",work=replace(w,actual_executions=Unknown("",""))),"reason and impact")
        stage=replace(ir.stages[0],grid=(Fact("unknown",0,"count",()),)*3)
        self.fail_ir(replace(ir,stages=(stage,)),"unknown must not be numeric")
    def test_roundtrip_rejects_unknown_fields_and_wrong_types(self):
        d=json.loads(scan_fixture().to_json());d["unrecognized"]=1
        with self.assertRaises(ValueError):ExecutionIR.from_json(json.dumps(d))
        d=json.loads(scan_fixture().to_json());d["nodes"][0]["work"]="not-work"
        with self.assertRaises(ValueError):ExecutionIR.from_json(json.dumps(d))
    def test_domain_double_multiplication(self):
        ir=scan_fixture();w=ir.nodes[6].work
        self.fail_ir(self.node(ir,"prefix_math",work=replace(w,incorporated_domains=("threads",))),"domain counted twice")
    def test_duplicate_physical_parallel_dimension(self):
        ir=scan_fixture();d=replace(ir.domains[1],id="logical_parallel");w=ir.nodes[6].work
        ir=replace(ir,domains=ir.domains+(d,));self.fail_ir(self.node(ir,"prefix_math",work=replace(w,domains=w.domains+(d.id,))),"physical dimension counted twice")
    def test_serial_parallel_domain_confusion(self):self.fail_ir(self.node(scan_fixture(),"prefix_loop",domain="threads"),"serial/parallel")
    def test_barrier_not_lane_count(self):
        ir=scan_fixture();w=ir.nodes[3].work;self.fail_ir(self.node(ir,"barrier_before",work=replace(w,unit="scalar_evaluations")),"barrier counted")
    def test_mask_requires_bool(self):
        ir=scan_fixture();self.fail_ir(self.node(ir,"exchange",address=replace(ir.nodes[5].address,mask=c(1))),"mask not bool")
    def test_missing_carry_loop(self):
        ir=scan_fixture();self.fail_ir(replace(ir,dependencies=(replace(ir.dependencies[0],loop="nonexistent"),)),"requires loop")
    def test_break_outside_while(self):
        ir=arg_fixture();ir=self.node(ir,"search",kind="sequence");self.fail_ir(ir,"break outside while")
    def test_alias_cycle(self):
        ir=scan_fixture();a=replace(ir.buffers[0],alias_of="shared",byte_offset=c(0));self.fail_ir(replace(ir,buffers=(a,ir.buffers[1])),"alias cycle")
    def test_macro_coverage_double_count(self):
        ir=scan_fixture();cov=Coverage("macro","prefix_math",("exchange",),"macro","contract-rule/1")
        ir=replace(ir,coverage=(cov,replace(cov,id="overlap",charging="expanded")));self.fail_ir(ir,"overlapping macro")
    def test_schema_pass_does_not_claim_compiler_coverage(self):self.assertIn("not semantic coverage",validate_ir(scan_fixture())["scope"])

    def test_negative_dynamic_count_rejected(self):
        ir=scan_fixture();w=ir.nodes[6].work;self.fail_ir(self.node(ir,"prefix_math",work=replace(w,actual_executions=c(-1))),"negative count")
    def test_carry_cannot_cross_unrelated_loop_scope(self):
        ir=scan_fixture();bad=replace(ir.dependencies[0],source="barrier_before")
        self.fail_ir(replace(ir,dependencies=(bad,)),"carry endpoint outside loop")
    def test_macro_keeps_real_work_but_rejects_double_billing(self):
        ir=scan_fixture();w=ir.nodes[5].work
        ir=self.node(ir,"exchange",work=replace(w,billed_amount=c(4),billing_unit="bytes",conversion_rule="identity/1"))
        cov=Coverage("coverage","prefix_math",("exchange",),"macro","contract/1")
        self.fail_ir(replace(ir,coverage=(cov,)),"billing overlap")
