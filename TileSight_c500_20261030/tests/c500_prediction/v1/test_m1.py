"""Real-evidence positive/negative CPU tests; no analyze or target runtime."""
import ast
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from tilesight import program_to_snapshot
from tilesight.c500_prediction.compiler_frontend.evidence import *
from tilesight.c500_prediction.compiler_frontend.api import *
from tilesight.c500_prediction.compiler_frontend.families.compiled import extract_compiled
from tilesight.c500_prediction.compiler_frontend.parsers.static import llvm_module,UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import *
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import *
from tilesight.c500_prediction.program_builder.lowering import POLICY,RULES
from tilesight.c500_prediction.unified_workflow.api import check_export,prepare,require_fresh_attempt
ROOT=Path(__file__).resolve().parents[4]
SELECTION=ROOT/'run/ts_c500_v1_m1_repair_20261102_cc4548a4/case_selection.json'

def real_bundle(row):
    root=ROOT/row['archive_root']
    return read_evidence(EvidenceRef(EvidenceIdentity(row['case'],row['selected_evidence'],None,row['admission']),str(root),(str(root),*row.get("additional_allowed_roots",[])),(ManifestRef(str(ROOT/row['manifest']),row['manifest_sha256'],str(root)),),(LocationRef(str(ROOT/row['locations']),row['locations_sha256'],str(root)),),tuple(ArtifactRequest(**r) for r in row['artifact_requests'])))

class M1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads(SELECTION.read_text())['cases'];cls.rows=rows
        cls.bundles=[real_bundle(row) for row in rows];cls.irs=[extract(b,FrontendConfig()).execution_ir for b in cls.bundles]
        cls.add=cls.irs[0];cls.build=build(cls.add,BuildConfig(projection_rules=RULES,cost_policy_version=POLICY))
    def rejected(self,ir,index=0):
        kept={n.id for n in ir.nodes}
        ir=replace(ir,alignments=tuple(replace(a,nodes=tuple(n for n in a.nodes if n in kept)) for a in ir.alignments))
        validate_ir(ir)
        self.assertNotEqual(audit_evidence(self.bundles[index],ir,ir.alignments).status,'pass')
    def node(self,ir,id,**fields):return replace(ir,nodes=tuple(replace(n,**fields) if n.id==id else n for n in ir.nodes))
    def test_four_real_extract_and_roundtrip(self):
        for b,ir in zip(self.bundles,self.irs):
            self.assertEqual(b.status,'ready');self.assertEqual(ir.fixture_kind,'compiler_extraction');self.assertTrue(ir.native_functions)
            self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir);validate_ir(ir)
    def test_wrong_but_typed_math(self):
        n=next(n for n in self.add.nodes if n.kind=='math');self.rejected(self.node(self.add,n.id,expression=replace(n.expression,op='mul')))
    def test_extra_typed_cast(self):
        n=next(n for n in self.add.nodes if n.kind=='math');self.rejected(self.node(self.add,n.id,expression=Expr('cast','fp16',(n.expression,))))
    def test_operand_binding_swap_to_same_operand(self):
        n=next(n for n in self.add.nodes if n.kind=='math');self.rejected(self.node(self.add,n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[0]))))
    def test_input_global_binding_swap(self):
        n=next(n for n in self.add.nodes if n.id=='load_a');self.rejected(self.node(self.add,n.id,address=replace(n.address,buffer='b')))
    def test_omitted_memory_copy(self):
        ir=self.node(self.add,'thread_region',children=('load_a','vector_lanes','store_y'));ir=replace(ir,nodes=tuple(n for n in ir.nodes if n.id!='load_b'));self.rejected(ir)
    def test_wrong_grid(self):
        stage=self.add.stages[0];grid=(replace(stage.grid[0],value=stage.grid[0].value*2),)+stage.grid[1:];self.rejected(replace(self.add,stages=(replace(stage,grid=grid),)))
    def test_wrong_host_position(self):
        stage=self.add.stages[0];bindings=list(stage.bindings);bindings[0],bindings[1]=replace(bindings[0],position=1),replace(bindings[1],position=0);self.rejected(replace(self.add,stages=(replace(stage,bindings=tuple(bindings)),)))
    def test_wrong_address_still_integer(self):
        n=next(n for n in self.add.nodes if n.id=='load_a');addr=replace(n.address,byte_offset=Expr('const','i64',value=0));self.rejected(self.node(self.add,n.id,address=addr))
    def test_wrong_count_self_consistent_ir(self):
        n=next(n for n in self.add.nodes if n.kind=='math');self.rejected(self.node(self.add,n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=2))))
    def test_source_hash_conflict(self):
        n=self.add.nodes[0];self.rejected(self.node(self.add,n.id,sources=(replace(n.sources[0],sha256='a'*64),)+n.sources[1:]))
    def test_native_graph_omission(self):
        f=self.add.native_functions[0];ir=replace(self.add,native_functions=(replace(f,instructions=f.instructions[:-1]),));self.rejected(ir)
    def test_scan_carry_omission(self):self.rejected(replace(self.irs[1],dependencies=()),1)
    def test_scan_barrier_omission(self):
        ir=self.irs[1];bar=next(n for n in ir.nodes if n.kind=='sync');ir=replace(ir,nodes=tuple(replace(n,children=tuple(c for c in n.children if c!=bar.id)) for n in ir.nodes if n.id!=bar.id));self.rejected(ir,1)
    def test_arg_has_real_breaks_and_unknown_paths(self):
        ir=self.irs[2];self.assertEqual(sum(n.kind=='break' for n in ir.nodes),2)
        self.assertTrue(any(n.work and isinstance(n.work.actual_executions,Unknown) for n in ir.nodes))
    def test_four_current_chains_pass_after_explicit_memory_repair(self):
        for i in (0,1,2,3):
            front,review,built,pau,exported,eau=prepare(self.bundles[i]);self.assertEqual(review.status,'pass');self.assertEqual(pau.status,'pass');self.assertEqual(eau['status'],'pass')
    def test_add_actual_official_build_and_audits(self):
        self.assertEqual(audit_evidence(self.bundles[0],self.add,self.add.alignments).status,'pass');self.assertEqual(audit_program(self.add,self.build).status,'pass')
        self.assertEqual([type(s.op).__name__ for s in self.build.program.op_sites()],['Load','Load','Compute','Store'])
    def test_export_rebuild_and_original_variant(self):
        source=export(self.build,ExportConfig()).source;self.assertEqual(check_export(source,self.build.program)['status'],'pass')
        self.assertNotIn('program_from_snapshot',source);self.assertNotIn('c500_prediction',source)
    def test_export_frontend_dependency_rejected(self):
        source=export(self.build,ExportConfig()).source
        with self.assertRaises(ValueError):check_export('from tilesight.c500_prediction.compiler_frontend.api import extract\n'+source,self.build.program)
    def test_export_raw_read_rejected(self):
        with self.assertRaises(ValueError):check_export(export(self.build,ExportConfig()).source+'\nopen("/tmp/IR")\n',self.build.program)
    def test_export_snapshot_loader_rejected(self):
        with self.assertRaises(ValueError):check_export(export(self.build,ExportConfig()).source+'\nx = tilesight.program_from_snapshot({})\n',self.build.program)
    def test_stale_attempt_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'attempt';require_fresh_attempt(p);(p/'old_success.json').write_text('{}')
            with self.assertRaises(FileExistsError):require_fresh_attempt(p)
    def test_destination_address_validation(self):
        n=next(n for n in self.add.nodes if n.kind=='read');ir=self.node(self.add,n.id,destination_address=replace(n.destination_address,buffer='absent'))
        with self.assertRaises(IRValidationError):validate_ir(ir)
    def test_builder_not_case_name_dispatched(self):
        altered=replace(self.add,case_id='not_an_operator_or_case');p=build(altered,BuildConfig(projection_rules=RULES,cost_policy_version=POLICY)).program
        self.assertEqual(program_to_snapshot(p),program_to_snapshot(self.build.program))
    def test_default_cost_policy_rejected(self):
        with self.assertRaises(NotImplementedError):build(self.add,BuildConfig())
    def test_indirect_llvm_call_rejected(self):
        with self.assertRaises(UnsupportedSyntax):llvm_module('target triple = "mxc-metax-macahca"\ndefine void @kernel(ptr %f) {\nentry:\n call void %f()\n ret void\n}\n','kernel')
    def test_native_dialect_unknown_rejected(self):
        b=self.bundles[0];a=next(a for a in b.artifacts if a.role=='llvm');a=replace(a,payload=a.payload.replace('llvm.mxc.thread.id.x','llvm.mxc.unsupported.id'))
        b=replace(b,artifacts=tuple(a if x.id==a.id else x for x in b.artifacts))
        with self.assertRaises(UnsupportedSyntax):extract(b,FrontendConfig())
    def test_wrong_rule_version_rejected(self):
        with self.assertRaises(ValueError):extract(self.bundles[0],FrontendConfig(rule_versions=('m1.fake/1',)))
    def test_builder_has_no_archive_import(self):
        folder=ROOT/'TileSight_c500_20261030/tilesight/c500_prediction/frontend_for_c500/program_builder'
        for path in folder.glob('*.py'):
            self.assertNotIn('compiler_frontend',path.read_text());self.assertNotIn('reduction_v2',path.read_text())
    def test_auditor_does_not_call_extract_build(self):
        path=ROOT/'TileSight_c500_20261030/tilesight/c500_prediction/frontend_for_c500/compiler_frontend/independent_audit.py'
        tree=ast.parse(path.read_text());self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {'extract','build','extract_compiled','models'} for n in ast.walk(tree)))

    def test_program_count_mutation_rejected(self):
        p=self.build.program;launch=p.launches[0];children=list(launch.body.children);op=children[2]
        children[2]=replace(op,spec=replace(op.spec,operations=(replace(op.spec.operations[0],count=1024.),)))
        modified=replace(p,launches=(replace(launch,body=replace(launch.body,children=tuple(children))),))
        self.assertNotEqual(audit_program(self.add,replace(self.build,program=modified)).status,'pass')
    def test_program_memory_bytes_mutation_rejected(self):
        p=self.build.program;launch=p.launches[0];children=list(launch.body.children);children[0]=replace(children[0],bytes=2048.)
        modified=replace(p,launches=(replace(launch,body=replace(launch.body,children=tuple(children))),))
        self.assertNotEqual(audit_program(self.add,replace(self.build,program=modified)).status,'pass')
    def test_synthetic_timing_payload_not_used_for_rules(self):
        # Post-reader mutation is a synthetic downstream boundary probe; raw
        # reader byte/path-whitelist isolation is independently covered in M0.
        bundle=self.bundles[0];artifacts=[]
        for a in bundle.artifacts:
            if a.role in {'actual_config','inputs','invocation'}:
                payload=copy.deepcopy(a.payload);payload['latency_us']=999999999;payload['APE']=0.;payload['MAPE']=-1.;a=replace(a,payload=payload)
            artifacts.append(a)
        altered=extract(replace(bundle,artifacts=tuple(artifacts)),FrontendConfig()).execution_ir
        self.assertEqual(altered,self.add)

    def test_nonlinear_address_cannot_pass_corner_checks(self):
        n=next(n for n in self.add.nodes if n.id=='load_a')
        bx=Expr('symbol','i64',symbol='bx');term=Expr('mul','i64',(bx,Expr('sub','i64',(bx,Expr('const','i64',value=self.add.stages[0].grid[0].value-1)))))
        address=replace(n.address,byte_offset=Expr('add','i64',(n.address.byte_offset,term)))
        self.rejected(self.node(self.add,n.id,address=address))
    def test_program_arithmetic_dtype_mutation_rejected(self):
        p=self.build.program;launch=p.launches[0];children=list(launch.body.children);op=children[2]
        children[2]=replace(op,spec=replace(op.spec,operations=(replace(op.spec.operations[0],dtype='fp32'),)))
        modified=replace(p,launches=(replace(launch,body=replace(launch.body,children=tuple(children))),))
        self.assertNotEqual(audit_program(self.add,replace(self.build,program=modified)).status,'pass')
