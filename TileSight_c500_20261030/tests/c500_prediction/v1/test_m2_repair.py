"""Independent risks for R1/R2, with real and fresh caller-pinned archives.

Synthetic mutations are labelled; no original scientific file is changed.
"""
import ast,copy,hashlib,json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
import test_m2 as m2
from test_m1 import ROOT
from tilesight.c500_prediction.compiler_frontend.api import *
from tilesight.c500_prediction.compiler_frontend.evidence import *
from tilesight.c500_prediction.compiler_frontend.parsers.static import tir_model,llvm_module
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.compiler_frontend.maca_value_audit import CParser,CValues
from tilesight.c500_prediction.compiler_frontend.llvm_value_audit import LLVMValues
from tilesight.c500_prediction.compiler_frontend.value_machine import *

class M2RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(m2.M2Tests,'bundles'):m2.M2Tests.setUpClass()
        cls.bundle=m2.M2Tests.bundles['001_add_s1_d1'];cls.ir=m2.M2Tests.irs['001_add_s1_d1']
    def mutated_buffer(self,ident,**fields):return replace(self.ir,buffers=tuple(replace(b,**fields) if b.id==ident else b for b in self.ir.buffers))
    def reject(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        result=audit_evidence(self.bundle,ir,ir.alignments);self.assertNotEqual(result.status,'pass');self.assertTrue(result.diagnostics)
    def test_output_alias_a(self):self.reject(self.mutated_buffer('y',alias_of='a',byte_offset=Expr('const','i64',value=0)))
    def test_output_alias_b(self):self.reject(self.mutated_buffer('y',alias_of='b',byte_offset=Expr('const','i64',value=0)))
    def test_output_alias_chain_to_public(self):self.reject(self.mutated_buffer('y',alias_of=next(b for b in self.ir.buffers if b.id=='a').alias_of,byte_offset=Expr('const','i64',value=0)))
    def test_output_root_byte_offset(self):self.reject(self.mutated_buffer('y',byte_offset=Expr('const','i64',value=2)))
    def test_private_offset(self):self.reject(self.mutated_buffer('a_reg',byte_offset=Expr('const','i64',value=2)))
    def test_private_alias(self):self.reject(self.mutated_buffer('y_reg',alias_of='a_reg',byte_offset=Expr('const','i64',value=0)))
    def test_input_backing_offset(self):self.reject(self.mutated_buffer(next(b for b in self.ir.buffers if b.id=='a').alias_of,byte_offset=Expr('const','i64',value=2)))
    def test_wrong_output_identity(self):self.reject(self.mutated_buffer('y',identity='public_input'))
    def test_wrong_output_lifetime(self):self.reject(self.mutated_buffer('y',lifetime='reuses a storage'))
    def test_proven_input_flat_views_remain_legal(self):
        self.assertTrue(any(b.alias_of for b in self.ir.buffers));self.assertEqual(audit_evidence(self.bundle,self.ir,self.ir.alignments).status,'pass')
    def fresh(self,bundle,change):
        """Official reader on a newly pinned archive, not a hash bypass."""
        temp=tempfile.TemporaryDirectory(prefix='c500_r2_pinned_',dir='/tmp');self.addCleanup(temp.cleanup);root=Path(temp.name);requests=[];files=[]
        for a in bundle.artifacts:
            logical=a.receipt.logical_path
            if Path(logical).is_absolute():logical='evidence_headers/tilelang/maca/'+a.id+'/'+Path(logical).name
            p=root/logical;p.parent.mkdir(parents=True,exist_ok=True)
            raw=change(a).encode() if a.id=='tir' else Path(a.receipt.physical_path).read_bytes();p.write_bytes(raw)
            files.append({'path':logical,'sha256':hashlib.sha256(raw).hexdigest()});requests.append(ArtifactRequest(a.id,a.role,logical))
        manifest=root/'synthetic_manifest.json';manifest.write_text(json.dumps({'files':files})+'\n')
        ref=EvidenceRef(bundle.identity,str(root),(str(root),),(ManifestRef(str(manifest),hashlib.sha256(manifest.read_bytes()).hexdigest(),str(root)),),(),tuple(requests));result=read_evidence(ref)
        self.assertEqual(result.status,'ready',result.diagnostics);self.assertEqual(result.artifact('compile_input').receipt.sha256,bundle.artifact('compile_input').receipt.sha256);self.assertEqual(result.artifact('binary').receipt.sha256,bundle.artifact('binary').receipt.sha256);return result
    def change_store(self,bundle,fn):
        text=bundle.artifact('tir').payload;store=tir_model(text)['stores'][0];node=copy.deepcopy(store.value);node=fn(node);old=ast.get_source_segment(text,store.value);self.assertEqual(text.count(old),1);return self.fresh(bundle,lambda a:text.replace(old,ast.unparse(node)))
    def reject_bundle(self,b):
        front,audit,built,pau,exported,eau=prepare(b,FrontendConfig(schema='ts-c500.frontend/2.0'),m2.M2Tests.cfg)
        self.assertNotEqual(audit.status,'pass');self.assertIsNone(built);self.assertIsNone(exported);self.assertTrue(any('value conflict' in d.message for d in audit.diagnostics),audit.diagnostics)
    def test_fresh_reader_ready_sub_tir_add_binary(self):
        self.reject_bundle(self.change_store(self.bundle,lambda n:ast.BinOp(left=n.left,op=ast.Sub(),right=n.right)))
    def test_fresh_reader_ready_mul_tir_add_binary(self):
        self.reject_bundle(self.change_store(self.bundle,lambda n:ast.BinOp(left=n.left,op=ast.Mult(),right=n.right)))
    def test_fresh_reader_ready_duplicated_operand(self):
        self.reject_bundle(self.change_store(self.bundle,lambda n:ast.BinOp(left=n.left,op=n.op,right=copy.deepcopy(n.left))))
    def test_fresh_reader_ready_changed_scalar_constant(self):
        b=m2.M2Tests.bundles['051_lerp_s1_d1']
        class Change(ast.NodeTransformer):
            def visit_Constant(self,n):return ast.Constant(value=.5) if n.value==.25 else n
        self.reject_bundle(self.change_store(b,lambda n:Change().visit(n)))
    def test_fresh_reader_ready_changed_condition(self):
        b=m2.M2Tests.bundles['052_where_s1_d1']
        def change(n):n.args[0]=ast.UnaryOp(op=ast.Not(),operand=n.args[0]);return n
        self.reject_bundle(self.change_store(b,change))
    def test_actual_C_math_must_agree_even_when_TIR_and_LLVM_agree(self):
        a=self.bundle.artifact('compile_input');mut=replace(a,payload=a.payload.replace('a_reg[i] + b_reg[i]','a_reg[i] - b_reg[i]'));b=replace(self.bundle,artifacts=tuple(mut if x.id==a.id else x for x in self.bundle.artifacts));ir=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
        self.assertNotEqual(audit_evidence(b,ir,ir.alignments).status,'pass')
    def test_actual_LLVM_operands_must_agree(self):
        a=self.bundle.artifact('llvm');text=a.payload.replace('fadd contract <2 x half> %2, %3','fadd contract <2 x half> %2, %2');self.assertNotEqual(text,a.payload);mut=replace(a,payload=text);b=replace(self.bundle,artifacts=tuple(mut if x.id==a.id else x for x in self.bundle.artifacts));ir=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
        result=audit_evidence(b,ir,ir.alignments);self.assertNotEqual(result.status,'pass');self.assertTrue(any('MACA/LLVM value conflict' in d.message for d in result.diagnostics))
    def test_C_helper_constant_and_conversion_actual_value(self):
        text='extern "C" __global__ void __launch_bounds__(1, 1) k(const half_t* __restrict__ x, half_t* __restrict__ y) { half_t a[2]; *(uint1*)(a + 0) = *(uint1*)(x + 0); for (int i = 0; i < 2; ++i) { y[i] = (half_t)(((float)a[i]) + 0.25f); } }'
        m=CValues(CParser(text,'k').tree,('x','y'),[('x','half',[1.,-2.]),('y','half',[0.,0.])]).run();self.assertEqual(m.mem.load(Ptr('y',0,'half')).data,1.25);self.assertEqual(m.mem.load(Ptr('y',2,'half')).data,-1.75)
    def test_C_unknown_helper_in_unvisited_branch_rejected(self):
        text='__launch_bounds__(1, 1) k() { if (0) { float v = mystery(1.0f); } }'
        with self.assertRaisesRegex(ValueError,'unproved actual C helper'):CParser(text,'k')
    def test_closed_lowering_control_preserves_full_graph(self):
        b=m2.M2Tests.bundles['042_softplus_s1_d1'];ir=m2.M2Tests.irs['042_softplus_s1_d1'];a=audit_evidence(b,ir,ir.alignments);self.assertEqual(a.status,'pass');line=next(l for l in a.lines if l.id=='cross_layer_values');self.assertIn('llvm19.xcore1000.expf.closed/1',line.method)
    def test_closed_lowering_constant_mutation_rejected(self):
        b=m2.M2Tests.bundles['042_softplus_s1_d1'];a=b.artifact('llvm');text=a.payload.replace('2.520000e+02','2.510000e+02');self.assertNotEqual(text,a.payload);fn=llvm_module(text,'main_kernel')['reachable'][0]
        with self.assertRaisesRegex(ValueError,'closed expf constant'):LLVMValues(fn,[('x','half',[.25]*4),('y','half',[0.]*4)])
    def test_unsupported_intrinsic_in_untaken_block_rejected(self):
        fn={'parameters':(), 'blocks':['entry','unused'], 'instructions':[{'result':None,'id':'ret','opcode':'ret','callees':(),'block':'entry','text':'ret void'},{'result':'bad','id':'bad','opcode':'call','callees':('llvm.mxc.kindof.f32.i32',),'block':'unused','text':'%bad = call i1 @llvm.mxc.kindof.f32.i32(float 0.0, i32 608)'}]}
        with self.assertRaisesRegex(ValueError,'all paths'):LLVMValues(fn,[])
    def test_exact_byte_views_preserve_rounding_and_lane_order(self):
        raw=pack(cast((1.,-2.),'<2 x half>'));word=bitcast(cast((1.,-2.),'<2 x half>'),'i32');self.assertEqual(word.data,0xc0003c00);self.assertEqual(pack(word),raw);self.assertEqual(bitcast(word,'<2 x half>').data,(1.,-2.))

    def test_existing_shared_alias_is_retained_and_wrong_root_rejected(self):
        import test_m1 as ref
        if not hasattr(ref.M1Tests,'irs'):ref.M1Tests.setUpClass()
        ir=ref.M1Tests.irs[2];bundle=ref.M1Tests.bundles[2];workspace=next(b for b in ir.buffers if b.id=='workspace')
        self.assertEqual(workspace.alias_of,'shared_buf');self.assertEqual(audit_evidence(bundle,ir,ir.alignments).status,'pass')
        changed=replace(ir,buffers=tuple(replace(b,alias_of='x_f32',byte_offset=Expr('const','i64',value=0)) if b.id=='workspace' else b for b in ir.buffers))
        self.assertNotEqual(audit_evidence(bundle,changed,changed.alignments).status,'pass')
