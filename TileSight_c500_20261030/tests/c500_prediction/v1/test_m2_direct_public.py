"""Direct/broadcast/gated source correspondence and previously closed P1 risks."""
import json,tempfile,unittest,re
from pathlib import Path
from dataclasses import replace
from test_m1 import real_bundle,ROOT
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig,build,audit_program
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.compiler_frontend.direct_address import *
from tilesight.c500_prediction.compiler_frontend.direct_machine import MapCParser
from tilesight.modeling.program.contract import Sequence,Loop
C=ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908'
class DirectPublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads((C/'continuation_selection.json').read_text())['cases'];passing=json.loads((C/'development/direct_three_source_value_research_r02.json').read_text())['records'];cls.bundles=[real_bundle(next(r for r in rows if r['case']==x['case'])) for x in passing if x['status']=='pass'];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.cfg=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir
    def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
    def reject_ir(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        self.assertNotEqual(audit_evidence(self.b,ir,ir.alignments).status,'pass')
    def reject_source(self,b=None,**change):
        b=b or self.b
        for k,v in change.items():self.assertNotEqual(v,b.artifact({'tir':'tir','llvm':'llvm','cxx':'compile_input'}[k]).payload,'ineffective mutation')
        tmp=tempfile.TemporaryDirectory(prefix='c500_direct_conflict_',dir='/tmp');self.addCleanup(tmp.cleanup);other,ref=repin(b,Path(tmp.name),**change);self.assertEqual(other.status,'ready',other.diagnostics)
        try:f,a,built,p,export,x=prepare(other,self.front,self.cfg)
        except UnsupportedSyntax:return
        self.assertNotEqual(a.status,'pass');self.assertIsNone(built);self.assertIsNone(export)
    def test_all_nineteen_original_configurations_three_gates(self):
        self.assertEqual(len(self.bundles),19)
        for b in self.bundles:
            f,a,built,p,e,x=prepare(b,self.front,self.cfg);self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'));self.assertEqual(f.execution_ir.rule_versions,('m2.direct_public_map/1',));self.assertTrue(any(l.id=='complete_spatial' for l in a.lines))
    def test_wrong_y_alias_input_rejected(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,alias_of='a',byte_offset=Expr('const','i64',value=0)) if b.id=='y' else b for b in self.ir.buffers)))
    def test_wrong_input_public_alias_rejected(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,alias_of='public_other') if b.id=='a' else b for b in self.ir.buffers)))
    def test_held_input_shape_rejected(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,shape=(Expr('const','i64',value=4),)) if b.id=='direct_input_1' else b for b in self.ir.buffers)))
    def test_stride_rejected(self):self.reject_ir(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=2),)) if b.id=='b' else b for b in self.ir.buffers)))
    def test_held_b_read_bytes_not_multiplied_by_lanes(self):
        n=next(n for n in self.ir.nodes if n.id=='load_view_1');self.reject_ir(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=8))))
    def test_transfer_lane_domain_duplicate_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='load_view_0');self.reject_ir(self.node(n.id,work=replace(n.work,domains=('threads','lanes'))))
    def test_math_duplicate_threads_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='scalar_value');self.reject_ir(self.node(n.id,work=replace(n.work,actual_executions=Expr('const','i64',value=1))))
    def test_actual_copy_space_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='load_view_0');self.reject_ir(self.node(n.id,address=replace(n.address,space='shared')))
    def test_wrong_value_load_lane_for_held_input(self):
        n=next(n for n in self.ir.nodes if n.id=='scalar_value');bad=replace(n.expression.args[1],args=(Expr('symbol','i64',symbol='lane'),));self.reject_ir(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],bad))))
    def test_extra_math_node_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='scalar_value');self.reject_ir(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='unmapped_work'),)))
    def test_native_work_count_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='scalar_value');self.reject_ir(self.node(n.id,primitive_work=(replace(n.primitive_work[0],numerator=n.primitive_work[0].numerator+1),)+n.primitive_work[1:]))
    def test_native_typed_field_rejected(self):
        f=self.ir.native_functions[0];i=next(i for i in f.instructions if i.opcode=='fadd');self.reject_ir(replace(self.ir,native_functions=(replace(f,instructions=tuple(replace(x,representation_type='i32') if x.id==i.id else x for x in f.instructions)),)))
    def test_fresh_TIR_subtraction_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace(' + b[b_base]',' - b[b_base]'))
    def test_fresh_TIR_extra_parallel_work(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'y[by *' in l);indent=line[:len(line)-len(line.lstrip())];self.reject_source(tir=text.replace(line,indent+'for duplicate in T.parallel(2):\n    '+line))
    def test_fresh_TIR_broadcast_period_conflict(self):self.reject_source(tir=self.b.artifact('tir').payload.replace('b_base: T.int32 = by * 3136 % 802816 // 3136','b_base: T.int32 = by * 3136 % 802816 // 3072'))
    def test_fresh_C_nonzero_thread_math_origin_unchanged(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('__pack_half2(b[','__pack_half2(((half_t)((int)threadIdx.x)) + b['))
    def test_fresh_C_address_thread_stride(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('threadIdx.x) * 4','threadIdx.x) * 3'))
    def test_fresh_C_broadcast_period(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('% 1568','% 1567'))
    def test_fresh_C_output_input_alias(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('*(uint2*)(y +','*(uint2*)(a +'))
    def test_fresh_LLVM_broadcast_divisor(self):self.reject_source(llvm=self.b.artifact('llvm').payload.replace('udiv i32 %add9, 49','udiv i32 %add9, 50'))
    def test_fresh_LLVM_nonzero_thread_value(self):
        text=self.b.artifact('llvm').payload;old='%shl.i82 = shl nuw i32 %conv.i80, 16';self.assertIn(old,text);self.reject_source(llvm=text.replace(old,'%coordinate_value = add i32 %conv.i80, %1\n  %shl.i82 = shl nuw i32 %coordinate_value, 16'))
    def test_complete_residue_proof_detects_noncorner_mismatch(self):
        domain={'bx':(0,25087),'tx':(0,127),'lane':(0,3)};a=modulo(divide(plus(scale(var('bx'),128),var('tx')),784),256);b=divide(plus(scale(modulo(var('bx'),1568),8),divide(var('tx'),16)),49);receipt=prove_equal(a,b,domain);self.assertEqual(receipt['residues'],1568*128)
        with self.assertRaises(Gap):prove_equal(a,divide(plus(scale(modulo(var('bx'),1567),8),divide(var('tx'),16)),49),domain)
    def test_singleton_coordinate_elimination_is_domain_limited(self):
        self.assertEqual(prove_equal(var('by'),const(0),{'by':(0,0)})['status'],'pass')
        with self.assertRaises(Gap):prove_equal(var('by'),const(0),{'by':(0,1)})
    def test_unknown_address_is_not_zero(self):
        with self.assertRaises(Gap):from_ast(__import__('ast').parse('missing',mode='eval').body,{'bx':(0,1)},{'bx':'bx'})
    def test_source_integer_overflow_is_not_simplified_away(self):
        with self.assertRaises(Gap):from_ast(__import__('ast').parse('bx*2147483647-bx*2147483647',mode='eval').body,{'bx':(0,2)},{'bx':'bx'})
    def test_pure_constructor_arity_rejected(self):
        with self.assertRaises(ValueError):MapCParser(self.b.artifact('compile_input').payload.replace('make_uint2(','make_uint1('),'flat_main_kernel')
    def program_mutation(self,change):
        built=build(self.ir,self.cfg);first=next(s.op for s in built.program.op_sites() if s.op.__class__.__name__=='Load')
        def visit(n):
            if isinstance(n,Sequence):return replace(n,children=tuple(visit(x) for x in n.children))
            if isinstance(n,Loop):return replace(n,body=visit(n.body))
            return change(n) if getattr(n,'op_id',None)==first.op_id else n
        mutated=replace(built.program,launches=tuple(replace(l,body=visit(l.body)) for l in built.program.launches));self.assertNotEqual(audit_program(self.ir,replace(built,program=mutated)).status,'pass')
    def test_actual_Program_memory_space_rejected(self):self.program_mutation(lambda n:replace(n,source='smem'))
    def test_actual_Program_memory_engine_rejected(self):self.program_mutation(lambda n:replace(n,engine='tma'))
    def test_equivalent_divisor_change_accepted_over_complete_original_domain(self):
        text=self.b.artifact('tir').payload.replace('% 802816 // 3136','% 802816 // 3135');self.assertNotEqual(text,self.b.artifact('tir').payload)
        tmp=tempfile.TemporaryDirectory(prefix='c500_direct_equivalent_',dir='/tmp');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),tir=text);self.assertEqual(b.status,'ready');f,a,built,p,e,x=prepare(b,self.front,self.cfg);self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'))
        self.assertTrue(all((k*3136)//3135==k for k in range(256)))
    def test_leaf_hidden_execution_domain_rejected(self):self.reject_ir(self.node('load_view_0',domain='lanes'))
    def test_source_site_count_not_execution_or_billed_amount(self):
        n=next(n for n in self.ir.nodes if n.id=='load_view_1');self.reject_ir(self.node(n.id,work=replace(n.work,source_sites=4)))
    def test_fresh_LLVM_selected_poison_not_replaced_by_zero(self):
        b=next(b for b in self.bundles if b.identity.case_id=='003_mul_s2_d1');text=b.artifact('llvm').payload;needle='<4 x i32> zeroinitializer';self.assertIn(needle,text);self.reject_source(b=b,llvm=text.replace(needle,'<4 x i32> <i32 4, i32 0, i32 0, i32 0>',1))
    def test_fresh_unknown_C_helper_is_explicitly_unsupported(self):self.reject_source(cxx=self.b.artifact('compile_input').payload.replace('__pack_half2(','__unknown_pack2('))
    def test_fresh_untyped_source_value_rebinding_rejected(self):
        b=next(b for b in self.bundles if b.identity.case_id=='047_swiglu_s2_d1');text=b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'y[by, col] =' in l);indent=line[:len(line)-len(line.lstrip())];self.reject_source(b=b,tir=text.replace(line,indent+'gate = T.float16(0.0)\n'+line))
    def test_fresh_duplicate_typed_binding_rejected(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'v: T.int32 =' in l);self.reject_source(tir=text.replace(line,line+'\n'+line))
    def test_fresh_post_store_binding_cannot_replace_earlier_value(self):
        text=self.b.artifact('tir').payload;line=next(l for l in text.splitlines() if 'y[by *' in l);indent=line[:len(line)-len(line.lstrip())];self.reject_source(tir=text.replace(line,line+'\n'+indent+'b_base: T.int32 = 0'))
    def test_fresh_gated_let_precision_rejected(self):
        b=next(b for b in self.bundles if b.identity.case_id=='047_swiglu_s2_d1');self.reject_source(b=b,tir=b.artifact('tir').payload.replace('gate: T.float16','gate: T.float32'))
