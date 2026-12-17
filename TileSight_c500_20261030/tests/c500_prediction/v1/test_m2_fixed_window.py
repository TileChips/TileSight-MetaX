"""Real window archives: independent storage, serial state and spatial risks."""
import json,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from test_m1 import ROOT,real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP,RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare
C=ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908'
class FixedWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((C/'window_selection.batch05.json').read_text())['cases'];cls.bundles=[real_bundle(r) for r in cls.rows];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_GROUP,projection_rules=RULES_GROUP);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
    def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
    def buffer(self,key,**kw):return replace(self.ir,buffers=tuple(replace(b,**kw) if b.id==key else b for b in self.ir.buffers))
    def rejected(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        self.assertNotEqual(audit_evidence(self.b,ir,ir.alignments).status,'pass')
    def source_rejected(self,**kw):
        for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'tir':'tir','cxx':'compile_input','llvm':'llvm'}[k]).payload)
        d=tempfile.TemporaryDirectory(prefix='c500_window_negative_',dir='/tmp');self.addCleanup(d.cleanup);b,_=repin(self.b,Path(d.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
        try:f,a,p,*_=prepare(b,self.front,self.config)
        except UnsupportedSyntax:return
        self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
    def test_both_original_configs_all_gates(self):
        for b in self.bundles:
            f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'));self.assertEqual(f.execution_ir.rule_versions,('m2.fixed_nan_max_window/1',));self.assertEqual(next(l for l in a.lines if l.id=='actual_three_source_values').status,'mapped')
    def test_true_loop_and_both_carries(self):
        self.assertEqual([(d.kind,d.loop,d.distance) for d in self.ir.dependencies],[('carry','window_loop',1)]*2);self.assertEqual(next(d for d in self.ir.domains if d.id=='window').extent.value,3);self.assertEqual(sum(n.kind=='math' for n in self.ir.nodes),6);self.assertEqual([s.op.op_id for s in self.built.program.op_sites()],['load_window_word','native_window_values','store_window_output'])
    def test_output_public_alias_rejected(self):self.rejected(self.buffer('out',alias_of='public_x',byte_offset=Expr('const','i64',value=0)))
    def test_public_view_offset_rejected(self):self.rejected(self.buffer('x',byte_offset=Expr('const','i64',value=2)))
    def test_public_input_shape_rejected(self):self.rejected(self.buffer('public_x',shape=(Expr('const','i64',value=10485760),),strides=(Expr('const','i64',value=1),)))
    def test_public_input_stride_rejected(self):self.rejected(self.buffer('public_x',strides=(Expr('const','i64',value=1),)*3))
    def test_maximum_state_dtype_rejected(self):self.rejected(self.buffer('max_val',storage_dtype='fp16'))
    def test_state_lifetime_rejected(self):self.rejected(self.buffer('has_nan',lifetime='across outputs without reset'))
    def test_source_global_load_address_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='load_window_word');a=n.address;self.rejected(self.node(n.id,address=replace(a,indices=(a.indices[0],Expr('const','i64',value=0)))))
    def test_wrong_input_bytes_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='load_window_word');self.rejected(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=6))))
    def test_private_nan_or_changed_to_and_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='update_nan');self.rejected(self.node(n.id,expression=replace(n.expression,op='and')))
    def test_maximum_changed_to_minimum_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='update_maximum');self.rejected(self.node(n.id,expression=replace(n.expression,op='min')))
    def test_missing_carry_rejected(self):self.rejected(replace(self.ir,dependencies=self.ir.dependencies[:1]))
    def test_changed_carry_distance_rejected(self):self.rejected(replace(self.ir,dependencies=tuple(replace(d,distance=2) for d in self.ir.dependencies)))
    def test_wrong_loop_extent_rejected(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=2)) if d.id=='window' else d for d in self.ir.domains)))
    def test_parallel_source_not_native_layout_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='store_window_output');a=n.destination_address;self.rejected(self.node(n.id,destination_address=replace(a,indices=(Expr('const','i64',value=0),))))
    def test_native_demand_double_count_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='native_window_values');self.rejected(self.node(n.id,primitive_work=tuple(replace(w,numerator=w.numerator*3) for w in n.primitive_work)))
    def test_native_group_billing_unit_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='native_window_values');self.rejected(self.node(n.id,work=replace(n.work,billing_unit='flops')))
    def test_native_group_serial_domain_count_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='native_window_values');self.rejected(self.node(n.id,work=replace(n.work,domains=n.work.domains+('window',))))
    def test_fresh_TIR_maximum_math_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('T.max(max_val[0], val)','T.min(max_val[0], val)'))
    def test_fresh_TIR_NaN_state_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('T.bitwise_or(has_nan[0], T.isnan(val))','T.bitwise_and(has_nan[0], T.isnan(val))'))
    def test_fresh_TIR_window_trip_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('range(3)','range(2)'))
    def test_fresh_C_window_trip_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('kw < 3','kw < 2'))
    def test_fresh_C_nonzero_thread_state_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('max(max_val, val)','max(max_val, val) + ((float)threadIdx.x)'))
    def test_fresh_C_private_value_math_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('max(max_val, val)','min(max_val, val)'))
    def test_program_actual_compute_engine_conflict(self):
        from tilesight.modeling.program.contract import Sequence,Loop
        def change(n):
            if getattr(n,'op_id',None)=='native_window_values':return replace(n,engine='tensor')
            if isinstance(n,Sequence):return replace(n,children=tuple(change(c) for c in n.children))
            if isinstance(n,Loop):return replace(n,body=change(n.body))
            return n
        p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')

    def test_fresh_TIR_unknown_executable_statement_rejected(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('T.reads()','raise RuntimeError("uncovered")'))
    def test_fresh_TIR_multi_argument_range_rejected(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('range(3)','range(3, 6)'))
    def test_fresh_TIR_hidden_loop_keyword_rejected(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('T.parallel(256)','T.parallel(256, annotations={"uncovered": 1})'))
    def test_fresh_TIR_private_alias_keyword_rejected(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('scope="local.var")','scope="local.var", data=x_handle)',1))

    def test_fresh_TIR_coordinate_binding_swap_rejected(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('thread="blockIdx.x"','thread="SWAP"').replace('thread="threadIdx.x"','thread="blockIdx.x"').replace('thread="SWAP"','thread="threadIdx.x"'))
    def test_fresh_TIR_float_let_shadows_live_address_let_rejected(self):
        import re
        self.source_rejected(tir=re.sub(r'\bval\b','idx',self.b.artifact('tir').payload))
    def test_fresh_TIR_consistent_coordinate_rename_is_legal(self):
        import re
        text=re.sub(r'\bbx\b','actual_cta',self.b.artifact('tir').payload);text=re.sub(r'\btx\b','actual_thread',text);d=tempfile.TemporaryDirectory(prefix='c500_window_rename_',dir='/tmp');self.addCleanup(d.cleanup);b,_=repin(self.b,Path(d.name),tir=text);self.assertEqual(b.status,'ready');f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'))
