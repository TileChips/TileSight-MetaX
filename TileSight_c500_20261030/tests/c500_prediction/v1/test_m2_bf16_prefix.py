"""BF16 archived prefix risks. Synthesized source conflicts are NOT compilations."""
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
class BF16PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads((C/'continuation_selection.json').read_text())['cases']
        cls.bundles=[real_bundle(next(r for r in rows if r['case']==c)) for c in ('074_cumsum_s1_d2','074_cumsum_s2_d2','075_cumprod_s1_d2','075_cumprod_s2_d2')]
        cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.cfg=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir
    def reject_ir(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        self.assertNotEqual(audit_evidence(self.b,ir,ir.alignments).status,'pass')
    def node(self,id,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==id else n for n in self.ir.nodes))
    def reject_source(self,**change):
        tmp=tempfile.TemporaryDirectory(prefix='c500_bf16_conflict_',dir='/tmp');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**change);self.assertEqual(b.status,'ready',b.diagnostics)
        try:f,a,build,p,exp,x=prepare(b,self.front,self.cfg)
        except UnsupportedSyntax:return
        self.assertNotEqual(a.status,'pass');self.assertIsNone(build);self.assertIsNone(exp)
    def test_real_four_original_configurations_three_gates(self):
        for b in self.bundles:
            f,a,build,p,e,x=prepare(b,self.front,self.cfg);self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'));self.assertEqual(f.execution_ir.rule_versions,('m2.bf16_prefix/1',));self.assertTrue(any(l.id=='BF16_native_format_work' for l in a.lines));self.assertEqual(len(f.rule_receipt.intrinsics),3)
    def test_fresh_RNE_bias_conflict(self):
        text=self.b.artifact('llvm').payload;self.assertIn(', 32767',text);self.reject_source(llvm=text.replace(', 32767',', 32768',1))
    def test_fresh_RNE_tie_bit_conflict(self):
        text=self.b.artifact('llvm').payload;m=re.search(r'and i32 %\S+, 1\b',text);self.assertIsNotNone(m);self.reject_source(llvm=text[:m.start()]+m[0][:-1]+'0'+text[m.end():])
    def test_fresh_nan_predicate_conflict(self):
        text=self.b.artifact('llvm').payload;m=re.search(r'fcmp(?: \w+)* uno float',text);self.assertIsNotNone(m);self.reject_source(llvm=text[:m.start()]+m[0].replace(' uno ',' oeq ')+text[m.end():])
    def test_fresh_nan_constant_conflict(self):self.reject_source(llvm=self.b.artifact('llvm').payload.replace('0x7FFFE00000000000','0.000000e+00',1))
    def test_fresh_input_word_conflict(self):
        text=self.b.artifact('llvm').payload;m=re.search(r'lshr i64 %[\w.]+, 32',text);self.assertIsNotNone(m);self.reject_source(llvm=text[:m.start()]+m[0][:-2]+'16'+text[m.end():])
    def test_fresh_tile_identity_conflict(self):self.reject_source(llvm=self.b.artifact('llvm').payload.replace('phi float [ 0.000000e+00,','phi float [ 1.000000e+00,'))
    def test_fresh_C_nonzero_thread_math_conflict(self):
        text=self.b.artifact('compile_input').payload;old='acc[0] = (acc[0] + tile_f32[j]);';self.assertIn(old,text);self.reject_source(cxx=text.replace(old,'acc[0] = (acc[0] + tile_f32[j]) + ((float)((int)threadIdx.x));'))
    def test_fresh_TIR_op_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('acc[i] = acc[i] + tile_f32[i, j]','acc[i] = acc[i] * tile_f32[i, j]'))
    def test_fresh_TIR_index_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('tile_idx * 128 + j]','tile_idx * 128 + j + 1]'))
    def test_fresh_TIR_hidden_call_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload+'\n                        T.evaluate(1)\n')
    def test_output_alias_conflict(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='y' else b for b in self.ir.buffers)))
    def test_storage_dtype_conflict(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,storage_dtype='fp16') if b.id=='tile_storage_view' else b for b in self.ir.buffers)))
    def test_duplicate_format_work_conflict(self):
        n=next(n for n in self.ir.nodes if n.id=='promote_tile');self.reject_ir(self.node(n.id,primitive_work=n.primitive_work+(replace(n.primitive_work[0],id='duplicate'),)))
    def test_missing_format_work_conflict(self):self.reject_ir(self.node('round_output',primitive_work=()))
    def test_native_format_count_conflict(self):
        n=next(n for n in self.ir.nodes if n.id=='round_output');self.reject_ir(self.node(n.id,primitive_work=(replace(n.primitive_work[0],numerator=1),)+n.primitive_work[1:]))
    def test_native_format_pricing_type_conflict(self):
        n=next(n for n in self.ir.nodes if n.id=='round_output');self.reject_ir(self.node(n.id,primitive_work=(replace(n.primitive_work[0],pricing_dtype='bf16'),)+n.primitive_work[1:]))
    def test_barrier_participant_conflict(self):
        n=next(n for n in self.ir.nodes if n.id=='shared_ready');self.reject_ir(self.node(n.id,work=replace(n.work,domains=n.work.domains+('threads',))))
    def test_carry_conflict(self):self.reject_ir(replace(self.ir,dependencies=tuple(d for d in self.ir.dependencies if d.id!='tile_recurrence')))
    def test_source_predicate_loss_conflict(self):self.reject_ir(replace(self.ir,alignments=tuple(a for a in self.ir.alignments if not a.id.startswith('copy_bound_'))))
    def test_fresh_TIR_extra_parallel_work_conflict(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'acc[i] = acc[i] +' in l);indent=line[:len(line)-len(line.lstrip())];self.reject_source(tir=text.replace(line,indent+'for duplicate in T.parallel(2):\n    '+line))
