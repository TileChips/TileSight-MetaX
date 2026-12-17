"""Original 1x1 Conv archives, native CSE and corruption controls."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT,BUILD
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.pointwise_contract import model
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.compiler_frontend.parsers.stage_selection import select
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.unified_workflow.api import prepare
CAMPAIGN=ROOT/'run/ts_c500_v1_m2_remaining30_pointwise_20261105_c91f6a20'
class PointwiseConvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((CAMPAIGN/'case_selection.json').read_text())['cases'];cls.bundles=[bundle(r) for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bundles];cls.b=cls.bundles[0];cls.ir=cls.irs[0]
    def reject(self,ir,b=None):
        result=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(result.status,'failed',result);self.assertTrue(result.diagnostics)
    def node(self,key,**kwargs):return replace(self.ir,nodes=tuple(replace(n,**kwargs) if n.id==key else n for n in self.ir.nodes))
    def test_four_actual_original_static_chains(self):
        for b in self.bundles:
            f,a,built,pa,exp,ea=prepare(b,FRONT,BUILD);self.assertEqual(a.status,'pass',a.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(ea['status'],'pass');self.assertIn('def build_variant',exp.source)
    def test_native_bias_CSE_and_K_barrier_units_differ_by_profile(self):
        for b,ir in zip(self.bundles,self.irs):
            data,p=model(b);expected=4 if p['channels']==64 else 8
            self.assertEqual(p['bias_plan']['scalar_loads_per_thread'],expected)
            self.assertEqual(sum(n.id.startswith('load_bias_g') for n in ir.nodes),expected)
            self.assertEqual(sum(n.id.startswith('promote_bias_g') for n in ir.nodes),expected)
            self.assertEqual(sum(n.id.startswith('add_bias_g') for n in ir.nodes),8)
            self.assertEqual(next(n for n in ir.nodes if n.id=='matrix_contract').work.domains,('kk_domain','ki_domain'))
            self.assertEqual(next(n for n in ir.nodes if n.id=='operands_ready').work.domains,('kk_domain',))
    def test_output_root_and_weight_view_corruptions_rejected(self):
        for ident,kw in [('out',{'alias_of':'x','byte_offset':Expr('const','i64',value=0)}),('out_flat',{'alias_of':'x'}),('weight',{'alias_of':'bias'}),('public_weight',{'strides':(Expr('const','i64',value=1),)*4})]:
            self.reject(replace(self.ir,buffers=tuple(replace(b,**kw) if b.id==ident else b for b in self.ir.buffers)))
    def test_FP32_math_accumulation_and_result_precision_must_remain_true(self):
        n=next(n for n in self.ir.nodes if n.id=='matrix_contract');self.reject(self.node(n.id,matrix=replace(n.matrix,accumulation_dtype='fp16')))
        n=next(n for n in self.ir.nodes if n.id=='add_bias_g0');self.reject(self.node(n.id,types=replace(n.types,mathematical='fp16')));self.reject(self.node(n.id,expression=replace(n.expression,op='sub')))
    def test_conditional_counts_address_and_thread_repetition_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='load_input_tile');self.reject(self.node(n.id,address=replace(n.address,indices=(Expr('const','i64',value=0),)*3)))
        self.reject(self.node(n.id,work=replace(n.work,actual_executions=Expr('const','i64',value=512))))
        self.reject(self.node('input_tail_guard',condition=Expr('const','bool',value=True)))
        n=next(n for n in self.ir.nodes if n.id=='shared_B_fragment');self.reject(self.node(n.id,work=replace(n.work,domains=('kk_domain','ki_domain'))))
    def test_barriers_never_multiply_CTA_rounds_by_threads(self):
        n=next(n for n in self.ir.nodes if n.id=='operands_ready');self.reject(self.node(n.id,work=replace(n.work,domains=('kk_domain','threads'))))
    def test_codec_cannot_add_math_drop_owned_SSA_or_hide_work(self):
        n=next(n for n in self.ir.nodes if n.id=='rounding_support');self.reject(self.node(n.id,native_support=replace(n.native_support,instruction_ids=n.native_support.instruction_ids[:-1])))
        self.reject(self.node(n.id,expression=Expr('const','fp32',value=1)))
        extra=next(n for n in self.ir.nodes if n.id=='add_bias_g0');self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(extra,id='unmapped_compute'),)))
    def test_conflicting_TIR_C_LLVM_host_and_wrapper_are_rejected(self):
        changes={'tir':('out_local[i, j] +','out_local[i, j] -'),'compile_input':('(i_1 * 1024)','(i_1 * 1023)'),'llvm':('fadd contract float','fsub contract float'),'host':('void* out_flat = (((DLTensor*)out_handle)[0].data);','void* out_flat = (((DLTensor*)x_handle)[0].data);'),'conv_impl':('weight.view(self.c_out, self.c_in).contiguous()','weight.view(self.c_in, self.c_out).contiguous()')}
        for key,(old,new) in changes.items():
            raw=self.b.artifact(key);self.assertIn(old,raw.payload);changed=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1)) if a.id==key else a for a in self.b.artifacts))
            with self.assertRaises(UnsupportedSyntax):model(changed)
            self.reject(self.ir,changed)
    def test_No133_core_only_keeps_full_worker_conflict_separate(self):
        notes=json.loads((CAMPAIGN/'SOURCE_SCOPE_NOTES.json').read_text())[0];full=bundle(notes['original_full_source_selection']);self.assertEqual(full.status,'blocked')
        self.assertTrue(any('HASH_CONFLICT' in d.code for d in full.diagnostics));core=self.bundles[-1];self.assertEqual(core.status,'ready');self.assertFalse(any(a.id=='frozen_source' for a in core.artifacts));self.assertIn(':core_compile_evidence_only',core.identity.selected_evidence)
    def test_stage_selector_requires_recorded_launch_and_unambiguous_data_root(self):
        raw=self.b.artifact('actual_config');payload={**raw.payload,'resources':{**raw.payload['resources'],'grid_x':50}}
        changed=replace(self.b,artifacts=tuple(replace(a,payload=payload) if a.id==raw.id else a for a in self.b.artifacts))
        with self.assertRaises(UnsupportedSyntax):select(changed)
    def test_program_memory_engine_and_extra_compute_rejected(self):
        from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
        built=build(self.ir,BUILD)
        def walk(node,mode):
            if isinstance(node,Sequence):
                children=tuple(walk(c,mode) for c in node.children)
                if mode=='extra':children+=tuple(replace(c,op_id=c.op_id+'_extra') for c in children if isinstance(c,Compute))
                return replace(node,children=children)
            if isinstance(node,Loop):return replace(node,body=walk(node.body,mode))
            if isinstance(node,Load) and mode=='engine':return replace(node,engine='tma')
            return node
        for mode in ('engine','extra'):
            p=replace(built.program,launches=tuple(replace(l,body=walk(l.body,mode)) for l in built.program.launches));self.assertEqual(audit_program(self.ir,replace(built,program=p)).status,'failed')
if __name__=='__main__':unittest.main()
