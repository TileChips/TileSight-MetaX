"""Real depthwise archives and independent semantic corruption controls."""
import json
import unittest
from dataclasses import replace
from pathlib import Path
from test_m1 import ROOT
from tilesight.c500_prediction.compiler_frontend.evidence import ArtifactRequest,EvidenceIdentity,EvidenceRef,ManifestRef,LocationRef
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.depthwise_contract import model
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import RULES_M2,POLICY_M2
from tilesight.c500_prediction.unified_workflow.api import prepare

CAMPAIGN=ROOT/'run/ts_c500_v1_m2_remaining30_static_20261105_c91f6a20'
FRONT=FrontendConfig(schema='ts-c500.frontend/2.0')
BUILD=BuildConfig(projection_rules=RULES_M2,cost_policy_version=POLICY_M2)

def bundle(row):
    s=ROOT/row['archive_root']
    return read_evidence(EvidenceRef(EvidenceIdentity(row['case'],row['selected_evidence'],None,row['admission']),str(s),(str(s),*row['additional_allowed_roots']),(ManifestRef(str(ROOT/row['manifest']),row['manifest_sha256'],str(s)),),(LocationRef(str(ROOT/row['locations']),row['locations_sha256'],str(s)),),tuple(ArtifactRequest(**r) for r in row['artifact_requests'])))

class DepthwiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((CAMPAIGN/'depthwise_selection_r01.json').read_text())['cases']
        cls.bundles=[bundle(r) for r in cls.rows]
        cls.irs=[extract(b,FRONT).execution_ir for b in cls.bundles]
        cls.ir=cls.irs[0];cls.b=cls.bundles[0]
    def reject(self,ir,b=None):
        result=audit_evidence(b or self.b,ir,ir.alignments)
        self.assertEqual(result.status,'failed',result);self.assertTrue(result.diagnostics)
    def change(self,ident,**kwargs):
        return replace(self.ir,nodes=tuple(replace(n,**kwargs) if n.id==ident else n for n in self.ir.nodes))
    def test_both_true_original_archives_complete_static_chain(self):
        for b in self.bundles:
            self.assertEqual(b.status,'ready')
            f,a,built,pa,exp,ea=prepare(b,FRONT,BUILD)
            self.assertEqual(a.status,'pass',a.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(ea['status'],'pass')
            self.assertEqual(f.execution_ir.fixture_kind,'compiler_extraction');self.assertIn('def build_variant',exp.source)
    def test_output_alias_and_input_alias_mutations_rejected(self):
        for key,alias in [('out','x'),('out_flat','x'),('out_flat','weight'),('x','out')]:
            self.reject(replace(self.ir,buffers=tuple(replace(b,alias_of=alias,byte_offset=Expr('const','i64',value=0)) if b.id==key else b for b in self.ir.buffers)))
    def test_shape_stride_and_offset_must_match_public_ABI(self):
        for kw in ({'shape':(Expr('const','i64',value=1),)*4},{'strides':(Expr('const','i64',value=1),)*4},{'byte_offset':Expr('const','i64',value=2)}):
            self.reject(replace(self.ir,buffers=tuple(replace(b,**kw) if b.id=='out' else b for b in self.ir.buffers)))
    def test_math_result_precision_cannot_be_relabeled_as_storage_dtype(self):
        n=next(n for n in self.ir.nodes if n.id=='accumulate')
        self.reject(self.change(n.id,types=replace(n.types,mathematical='fp16')))
        self.reject(self.change(n.id,expression=replace(n.expression,op='sub')))
    def test_condition_and_nonzero_thread_address_mutations_rejected(self):
        self.reject(self.change('valid_tap',condition=Expr('const','bool',value=True)))
        n=next(n for n in self.ir.nodes if n.id=='read_input')
        self.reject(self.change(n.id,address=replace(n.address,indices=(Expr('const','i64',value=0),)*4)))
    def test_serial_domain_and_carry_are_mandatory(self):
        self.reject(replace(self.ir,domains=tuple(replace(d,kind='parallel_group') if d.id=='kw_domain' else d for d in self.ir.domains)))
        self.reject(replace(self.ir,dependencies=self.ir.dependencies[:1]))
    def test_masked_counts_cannot_be_claimed_known_full_execution(self):
        n=next(n for n in self.ir.nodes if n.id=='read_weight')
        self.reject(self.change(n.id,work=replace(n.work,actual_executions=Expr('const','i64',value=128*9))))
    def test_native_graph_and_extra_unmapped_math_rejected(self):
        f=self.ir.native_functions[0];i=f.instructions[-1]
        self.reject(replace(self.ir,native_functions=(replace(f,instructions=f.instructions[:-1]+(replace(i,expression_syntax='ret i32 0'),)),)))
        n=next(n for n in self.ir.nodes if n.id=='multiply_tap')
        self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='unowned_compute'),)))
    def test_TIR_C_LLVM_host_and_helper_corruptions_fail_closed(self):
        changes={'tir':('out_local[i, j] +','out_local[i, j] -'),'compile_input':('(kh * 56)','(kh * 55)'), 'llvm':('fmul contract float','fadd contract float'),'host':('void* out_flat = (((DLTensor*)out_handle)[0].data);','void* out_flat = (((DLTensor*)x_handle)[0].data);'),'tl_swizzle_header':('panel_width * gridDim.x','panel_width + gridDim.x')}
        for key,(a,z) in changes.items():
            raw=self.b.artifact(key);self.assertIn(a,raw.payload)
            changed=replace(self.b,artifacts=tuple(replace(v,payload=v.payload.replace(a,z,1)) if v.id==key else v for v in self.b.artifacts))
            with self.assertRaises(UnsupportedSyntax):model(changed)
            self.reject(self.ir,changed)
    def test_roundtrip_retains_native_CTA_map_and_fp32_carry(self):
        for ir in self.irs:
            self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir)
            self.assertEqual([d.extent.value for d in ir.domains],[128,3,3])
            self.assertEqual(next(n for n in ir.nodes if n.id=='accumulate').expression.dtype,'fp32')
            self.assertTrue(any(a.id=='native_swizzle' for a in ir.alignments))
    def test_official_program_engine_and_unmapped_compute_rejected(self):
        from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
        built=build(self.ir,BUILD)
        def walk(node,mode):
            if isinstance(node,Sequence):
                xs=tuple(walk(c,mode) for c in node.children)
                if mode=='extra':xs+=tuple(replace(c,op_id=c.op_id+'_unmapped') for c in xs if isinstance(c,Compute))
                return replace(node,children=xs)
            if isinstance(node,Loop):return replace(node,body=walk(node.body,mode))
            if isinstance(node,Load) and mode=='engine':return replace(node,engine='tma')
            return node
        for mode in ('engine','extra'):
            p=replace(built.program,launches=tuple(replace(l,body=walk(l.body,mode)) for l in built.program.launches))
            self.assertEqual(audit_program(self.ir,replace(built,program=p)).status,'failed')

if __name__=='__main__':unittest.main()
