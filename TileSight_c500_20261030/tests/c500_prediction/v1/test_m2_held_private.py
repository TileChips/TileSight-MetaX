"""Held/private source phases, lexical scope and real storage identity risks."""
import json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import real_bundle,ROOT
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
C=ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908'
class HeldPrivateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads((C/'continuation_selection.json').read_text())['cases'];raw=json.loads((C/'development/held_three_source_values_research_r04.json').read_text())['records'];cls.bundles=[real_bundle(next(r for r in rows if r['case']==x['case'])) for x in raw];cls.b=next(b for b in cls.bundles if b.identity.case_id=='032_maximum_s2_d1');cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.cfg=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir
    def node(self,id,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==id else n for n in self.ir.nodes))
    def buffer(self,id,**kw):return replace(self.ir,buffers=tuple(replace(b,**kw) if b.id==id else b for b in self.ir.buffers))
    def reject_ir(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        self.assertNotEqual(audit_evidence(self.b,ir,ir.alignments).status,'pass')
    def fresh(self,**change):
        for k,v in change.items():self.assertNotEqual(v,self.b.artifact({'tir':'tir','cxx':'compile_input','llvm':'llvm'}[k]).payload,'ineffective source mutation')
        d=tempfile.TemporaryDirectory(prefix='c500_held_conflict_',dir='/tmp');self.addCleanup(d.cleanup);b,_=repin(self.b,Path(d.name),**change);self.assertEqual(b.status,'ready',b.diagnostics);return b
    def reject_source(self,**change):
        b=self.fresh(**change)
        try:f,a,built,p,e,x=prepare(b,self.front,self.cfg)
        except UnsupportedSyntax:return
        self.assertNotEqual(a.status,'pass');self.assertIsNone(built);self.assertIsNone(e)
    def test_nine_original_configurations_three_gates(self):
        self.assertEqual(len(self.bundles),9)
        for b in self.bundles:
            f,a,built,p,e,x=prepare(b,self.front,self.cfg);self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'));self.assertEqual(f.execution_ir.rule_versions,('m2.held_private_map/1',));self.assertTrue(any(l.id=='held_source_phases' for l in a.lines));self.assertEqual(json.loads(next(l.fact_kind for l in a.lines if l.id=='actual_three_source_values'))['probes'],19)
    def test_actual_source_private_shape_not_CTA_aggregate(self):self.reject_ir(self.buffer('a_reg',shape=(Expr('const','i64',value=512),)))
    def test_source_private_identity_rejected(self):self.reject_ir(self.buffer('a_reg',identity='public_input'))
    def test_source_private_stride_rejected(self):self.reject_ir(self.buffer('a_reg',strides=(Expr('const','i64',value=2),)))
    def test_logical_native_view_requires_true_private_alias(self):self.reject_ir(self.buffer('direct_input_0',alias_of=None,byte_offset=None))
    def test_wrong_private_peer_alias_rejected(self):self.reject_ir(self.buffer('direct_input_0',alias_of='b_held'))
    def test_private_view_nonzero_offset_rejected(self):self.reject_ir(self.buffer('direct_input_1',byte_offset=Expr('const','i64',value=2)))
    def test_output_global_alias_to_input_rejected(self):self.reject_ir(self.buffer('y',alias_of='a',byte_offset=Expr('const','i64',value=0)))
    def test_private_output_view_alias_rejected(self):self.reject_ir(self.buffer('direct_output',alias_of='a_reg'))
    def test_math_load_held_slot_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='scalar_value')
        def bad(e):return replace(e,args=(Expr('symbol','i64',symbol='lane'),)) if e.op=='load' and e.buffer=='direct_input_1' else replace(e,args=tuple(bad(x) for x in e.args))
        self.reject_ir(self.node(n.id,expression=bad(n.expression)))
    def test_held_bytes_not_multiplied_by_lanes(self):
        n=next(n for n in self.ir.nodes if n.id=='load_view_1');self.reject_ir(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=8))))
    def test_work_source_sites_not_dynamic_lanes(self):
        n=next(n for n in self.ir.nodes if n.id=='load_view_0');self.reject_ir(self.node(n.id,work=replace(n.work,source_sites=4)))
    def test_fresh_first_scope_binding_not_last_scope(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('v: T.int32 = bx * 128 + i','v: T.int32 = bx * 128 + i + 1',1))
    def test_fresh_held_input_binding_not_unused_other_scope(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'b_base: T.int32 = (bx *' in l);self.reject_source(tir=text.replace(line,line[:len(line)-len(line.lstrip())]+'b_base: T.int32 = 0'))
    def test_unused_shadow_scope_let_is_legal_eliminated_control(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'b_base: T.int32 = v //' in l);b=self.fresh(tir=text.replace(line,line[:len(line)-len(line.lstrip())]+'b_base: T.int32 = 0'));f,a,built,p,e,x=prepare(b,self.front,self.cfg);self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'))
    def test_fresh_private_dtype_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('a_reg = T.sblock_alloc_buffer((512,), "float16"','a_reg = T.sblock_alloc_buffer((512,), "float32"'))
    def test_fresh_private_math_is_not_minimum(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('T.max(a_reg[k], b_held[i])','T.min(a_reg[k], b_held[i])'))
    def test_fresh_output_private_copy_address_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('= y_reg[i * 4 + j]','= y_reg[i * 4 + j + 1]'))
    def test_fresh_source_math_parallel_domain_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('for j in T.parallel(4):','for j in T.parallel(3):',1))
    def test_fresh_C_lane_loop_trip_conflict(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('i < 4','i < 3'))
    def test_fresh_C_nonzero_thread_private_condition(self):
        from tilesight.c500_prediction.compiler_frontend.direct_machine import MapCParser
        text=self.b.artifact('compile_input').payload.replace('if (','if ((((int)threadIdx.x) == 1) || ',1);MapCParser(text,'flat_main_kernel');self.reject_source(cxx=text)
    def test_fresh_C_actual_private_input_copy_root_conflict(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('*(uint2*)(a +','*(uint2*)(y +'))
