"""Actual W4 archives and half/metadata/decode/counter corruption controls."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT,BUILD
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.w4_contract import model
from tilesight.c500_prediction.compiler_frontend.native_loop_domains import prove_loop_domains
from tilesight.c500_prediction.compiler_frontend.native_two_pass import prove_two_pass
from tilesight.c500_prediction.compiler_frontend.literal_native_demands import function
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.unified_workflow.api import prepare
CAMPAIGN=ROOT/'run/ts_c500_v1_m2_remaining30_w4_20261106_c91f6a20'
class W4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((CAMPAIGN/'case_selection.json').read_text())['cases'];cls.bundles=[bundle(r) for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bundles];cls.b=cls.bundles[0];cls.ir=cls.irs[0]
    def reject(self,ir,b=None):
        result=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(result.status,'failed',result);self.assertTrue(result.diagnostics)
    def node(self,key,**kwargs):return replace(self.ir,nodes=tuple(replace(n,**kwargs) if n.id==key else n for n in self.ir.nodes))
    def test_both_original_full_static_chains(self):
        for b in self.bundles:
            f,a,built,pa,exp,ea=prepare(b,FRONT,BUILD);self.assertEqual(a.status,'pass',a.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(ea['status'],'pass');self.assertIn('def build_variant',exp.source)
    def test_real_unsigned_half_FP32_layers_and_exact_native_normalization(self):
        for ir in self.irs:
            bs={b.id:b for b in ir.buffers};self.assertEqual(bs['packed_weight'].storage_dtype,'u8');self.assertEqual(bs['weight_zero'].storage_dtype,'u8');self.assertEqual(bs['weight_scale'].storage_dtype,'fp32')
            ns={n.id:n for n in ir.nodes};self.assertEqual(ns['subtract_zero'].expression.dtype,'fp16');self.assertEqual(ns['scale_weight'].types.llvm_representation,'half');self.assertEqual(ns['matrix_contract'].matrix.accumulation_dtype,'fp32')
            self.assertEqual([(p.numerator,p.denominator,p.execution_dtype,p.pricing_dtype) for p in ns['extract_unsigned_nibble'].primitive_work],[(7,8,'i32','fp32'),(7,8,'i32','fp32')]);self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir)
    def test_source_half_math_cannot_be_changed_to_float_or_reverse_subtraction(self):
        n=next(n for n in self.ir.nodes if n.id=='subtract_zero');self.reject(self.node(n.id,expression=replace(n.expression,dtype='fp32')));self.reject(self.node(n.id,expression=replace(n.expression,args=tuple(reversed(n.expression.args)))));self.reject(self.node(n.id,types=replace(n.types,execution_work='fp32')))
    def test_packed_bit_order_scale_zero_and_shared_exchange_addresses_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='extract_unsigned_nibble');self.reject(self.node(n.id,expression=replace(n.expression,op='bit_or')))
        for key in ('read_scale','read_zero','read_packed_word','write_decoded_weights','read_B_fragment'):
            n=next(n for n in self.ir.nodes if n.id==key);self.reject(self.node(key,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
    def test_uint8_scale_output_alias_and_dtype_corruptions_rejected(self):
        for ident,kw in [('packed_weight',{'storage_dtype':'fp16'}),('weight_scale',{'storage_dtype':'fp16'}),('weight_zero',{'alias_of':'packed_weight','byte_offset':Expr('const','i64',value=0)}),('output',{'alias_of':'activation','byte_offset':Expr('const','i64',value=0)})]:self.reject(replace(self.ir,buffers=tuple(replace(b,**kw) if b.id==ident else b for b in self.ir.buffers)))
    def test_metadata_subset_and_serial_vector_domains_cannot_be_multiplied(self):
        n=next(n for n in self.ir.nodes if n.id=='load_weight_scale');self.reject(self.node(n.id,work=replace(n.work,domains=('kk_domain','threads'))));self.reject(self.node('metadata_leaders',condition=Expr('const','bool',value=True)))
        self.reject(replace(self.ir,domains=tuple(replace(d,kind='vector') if d.id=='chunk_domain' else d for d in self.ir.domains)))
    def test_unpacked_native_primitives_have_unique_count_and_source_ownership(self):
        n=next(n for n in self.ir.nodes if n.id=='extract_unsigned_nibble');self.reject(self.node(n.id,primitive_work=tuple(replace(w,numerator=8) for w in n.primitive_work)));self.reject(self.node(n.id,primitive_work=(n.primitive_work[0],n.primitive_work[0])))
        n=next(n for n in self.ir.nodes if n.id=='scale_weight');self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='unmapped_compute'),)))
    def test_matrix_carry_and_barrier_rounds_mandatory(self):
        self.reject(replace(self.ir,dependencies=self.ir.dependencies[:1]));n=next(n for n in self.ir.nodes if n.id=='metadata_ready');self.reject(self.node(n.id,work=replace(n.work,domains=('kk_domain','threads'))));n=next(n for n in self.ir.nodes if n.id=='matrix_contract');self.reject(self.node(n.id,matrix=replace(n.matrix,transpose_b=False)))
    def test_TIR_C_LLVM_host_byte_order_and_source_conflicts_rejected(self):
        changes={'tir':('T.uint8(15)','T.uint8(7)'),'compile_input':('(uchar)15','(uchar)7'),'llvm':('fsub contract half','fsub contract float'),'host':('void* weight_zero = (((DLTensor*)weight_zero_handle)[0].data);','void* weight_zero = (((DLTensor*)packed_weight_handle)[0].data);')}
        for key,(old,new) in changes.items():
            raw=self.b.artifact(key);self.assertIn(old,raw.payload);changed=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1)) if a.id==key else a for a in self.b.artifacts));self.reject(self.ir,changed)
            with self.assertRaises((UnsupportedSyntax,ValueError)):model(changed)
        raw=self.b.artifact('llvm');changed=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace('target datalayout = "e-','target datalayout = "E-',1)) if a.id=='llvm' else a for a in self.b.artifacts));self.reject(self.ir,changed)
    def test_two_pass_boolean_phi_proof_is_narrow_and_does_not_change_integer_rule(self):
        data,p=model(self.bundles[1]);by,t,m,h,ll,r=data;fn=function(by,ll['reachable'][0]);self.assertTrue(prove_loop_domains(fn).diagnostics);proved=prove_two_pass(fn);self.assertEqual(proved.loops[0].iterations_per_entry,2)
        phi=next(i for i in fn.instructions if i.opcode=='phi' and i.representation_type=='i1');iv=next(i for i in fn.instructions if 'phi i64 [ 0,' in i.expression_syntax)
        corruptions=[(phi.id,phi.expression_syntax.replace('[ false,','[ true,')),(phi.id,phi.expression_syntax.replace('[ true,','[ false,')),(iv.id,iv.expression_syntax.replace('[ 1,','[ 2,'))]
        for key,text in corruptions:
            changed=replace(fn,instructions=tuple(replace(i,expression_syntax=text) if i.id==key else i for i in fn.instructions))
            with self.assertRaises(ValueError):prove_two_pass(changed)
        latch=next(i for i in fn.instructions if i.block==proved.loops[0].latch and i.opcode=='br');changed=replace(fn,instructions=tuple(replace(i,successors=tuple(reversed(i.successors)),expression_syntax=i.expression_syntax.replace('label %for.body, label %for.cond.cleanup','label %for.cond.cleanup, label %for.body')) if i.id==latch.id else i for i in fn.instructions))
        with self.assertRaises((ValueError,StopIteration)):prove_two_pass(changed)
    def test_program_memory_and_matrix_engine_corruptions_rejected(self):
        from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
        built=build(self.ir,BUILD)
        def walk(n,mode):
            if isinstance(n,Sequence):return replace(n,children=tuple(walk(c,mode) for c in n.children))
            if isinstance(n,Loop):return replace(n,body=walk(n.body,mode))
            if mode=='memory' and isinstance(n,Load):return replace(n,engine='tma')
            if mode=='matrix' and isinstance(n,Compute) and n.op_id=='matrix_contract':return replace(n,engine='cuda')
            return n
        for mode in ('memory','matrix'):
            p=replace(built.program,launches=tuple(replace(l,body=walk(l.body,mode)) for l in built.program.launches));self.assertEqual(audit_program(self.ir,replace(built,program=p)).status,'failed')
if __name__=='__main__':unittest.main()
