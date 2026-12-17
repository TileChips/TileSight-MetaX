"""Existing compiled FP16 multiply-prefix risk tests; no new shape/GPU/JIT.

Fresh source conflict packages preserve valid caller pins/compile association.
Their binary/bitcode remains unchanged deliberately; no new compilation claim.
"""
import json,re,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import real_bundle,ROOT
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.program_builder.api import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax

C=ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908'
class OrderedPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads((C/'continuation_selection.json').read_text())['cases']
        cls.bundles=[real_bundle(next(r for r in rows if r['case']==case)) for case in ('075_cumprod_s1_d1','075_cumprod_s2_d1')]
        cls.b=cls.bundles[0];cls.cfg=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.front=FrontendConfig(schema='ts-c500.frontend/2.0')
        cls.ir=extract(cls.b,cls.front).execution_ir
    def reject_ir(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        self.assertNotEqual(audit_evidence(self.b,ir,ir.alignments).status,'pass')
    def node(self,id,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==id else n for n in self.ir.nodes))
    def reject_source(self,**change):
        d=tempfile.TemporaryDirectory(prefix='c500_ordered_prefix_',dir='/tmp');self.addCleanup(d.cleanup);b,ref=repin(self.b,Path(d.name),**change);self.assertEqual(b.status,'ready',b.diagnostics)
        try:f,a,built,p,exp,e=prepare(b,self.front,self.cfg)
        except UnsupportedSyntax as gap:
            self.assertIn('prefix',str(gap));return
        self.assertNotEqual(a.status,'pass');self.assertIsNone(built);self.assertIsNone(exp);self.assertTrue(a.diagnostics)
    def test_both_real_original_configurations_pass_all_three_gates(self):
        for b in self.bundles:
            f,a,build,p,exp,e=prepare(b,self.front,self.cfg);self.assertEqual((a.status,p.status,e['status']),('pass','pass','pass'));self.assertEqual(f.execution_ir.rule_versions,('m2.ordered_prefix/1',));self.assertTrue(any(x.id=='cooperative_value_and_space_contract' for x in a.lines))
    def test_source_initial_identity_zero_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='init_carry');self.reject_ir(self.node(n.id,expression=replace(n.expression,value=0.)))
    def test_tile_phi_wrong_identity_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='tile_phi');self.reject_ir(self.node(n.id,expression=replace(n.expression,args=(replace(n.expression.args[0],value=0.),n.expression.args[1]))))
    def test_prefix_add_cannot_replace_product(self):
        n=next(n for n in self.ir.nodes if n.id=='prefix_update');self.reject_ir(self.node(n.id,expression=replace(n.expression,op='add')))
    def test_wrong_output_alias_rejected(self):
        self.reject_ir(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='y' else b for b in self.ir.buffers)))
    def test_serial_prefix_bound_rejected(self):self.reject_ir(replace(self.ir,domains=tuple(replace(d,extent=replace(d.extent,value=127)) if d.id=='prefix' else d for d in self.ir.domains)))
    def test_cross_tile_carry_removal_rejected(self):self.reject_ir(replace(self.ir,dependencies=tuple(d for d in self.ir.dependencies if d.id!='tile_recurrence')))
    def test_original_source_predicate_relations_cannot_disappear(self):self.reject_ir(replace(self.ir,alignments=tuple(a for a in self.ir.alignments if not a.id.startswith('copy_bound_'))))
    def test_barrier_thread_multiplier_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='shared_ready');self.reject_ir(self.node(n.id,work=replace(n.work,domains=n.work.domains+('threads',))))
    def test_input_global_stride_rejected(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,strides=(replace(b.strides[0],value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
    def test_native_representation_field_cannot_lie_behind_same_text(self):
        fn=self.ir.native_functions[0];i=next(i for i in fn.instructions if i.opcode=='fmul');self.reject_ir(replace(self.ir,native_functions=(replace(fn,instructions=tuple(replace(x,representation_type='i32') if x.id==i.id else x for x in fn.instructions)),)))
    def test_fresh_C_global_address_conflict(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('* 4096','* 4095'))
    def test_fresh_C_nonzero_thread_value_conflict(self):
        text=self.b.artifact('compile_input').payload;old='acc[0] = (acc[0] * tile_f32[j]);';self.assertIn(old,text);self.reject_source(cxx=text.replace(old,'acc[0] = (acc[0] * tile_f32[j]) + ((float)((int)threadIdx.x));'))
    def test_fresh_C_nonzero_CTA_value_conflict(self):
        text=self.b.artifact('compile_input').payload;old='acc[0] = (acc[0] * tile_f32[j]);';self.reject_source(cxx=text.replace(old,'acc[0] = (acc[0] * tile_f32[j]) + ((float)((int)blockIdx.x));'))
    def test_fresh_TIR_global_source_conflict(self):
        text=self.b.artifact('tir').payload;old='x[bx + i, tile_idx * 128 + j]';self.assertIn(old,text);self.reject_source(tir=text.replace(old,'x[bx + i, tile_idx * 128 + j + 1]'))
    def test_fresh_TIR_promote_factor_address_conflict(self):
        text=self.b.artifact('tir').payload;old='T.Cast("float32", shared_in[i, j])';self.assertIn(old,text);self.reject_source(tir=text.replace(old,'T.Cast("float32", shared_in[i, j + 1])'))
    def test_fresh_TIR_hidden_thread_condition_conflict(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'acc[i] = acc[i] *' in l);indent=line[:len(line)-len(line.lstrip())];self.reject_source(tir=text.replace(line,indent+'if tx == 0:\n    '+line))
    def test_fresh_LLVM_factor_word_shift_conflict(self):
        text=self.b.artifact('llvm').payload;m=re.search(r'lshr i64 %[\w.]+, 16',text);self.assertIsNotNone(m);self.reject_source(llvm=text[:m.start()]+m[0][:-2]+'0'+text[m.end():])
    def test_fresh_LLVM_tile_phi_identity_conflict(self):self.reject_source(llvm=self.b.artifact('llvm').payload.replace('phi float [ 1.000000e+00,','phi float [ 0.000000e+00,'))
    def test_fresh_LLVM_foreign_float_work_rejected(self):
        text=self.b.artifact('llvm').payload;needle='  %mul48.127 = fmul';line=next(x for x in text.splitlines() if x.startswith(needle));self.reject_source(llvm=text.replace(line,line+'\n  %unmapped_work = fadd float %mul48.127, 1.000000e+00'))
    def test_fresh_LLVM_RN_state_conflict(self):self.reject_source(llvm=self.b.artifact('llvm').payload.replace('@llvm.mxc.sethwreg(i32 2177, i32 0)','@llvm.mxc.sethwreg(i32 2177, i32 1)',1))
