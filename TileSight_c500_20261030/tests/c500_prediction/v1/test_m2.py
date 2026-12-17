"""Real-archive M2 gates; no analyze, runtimes or target latency inputs."""
import json,unittest,ast
from pathlib import Path
from dataclasses import replace
from collections import Counter
import test_m1 as refs
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR,Unknown
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig,export,ExportConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import check_export,prepare,require_fresh_attempt
from tilesight.modeling.program.contract import Compute,Sequence,Loop
C=refs.ROOT/'run/ts_c500_v1_m2_20261103_6542bfeb'

class M2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=json.loads((C/'case_selection.json').read_text())['cases'];cls.bundles={};cls.irs={}
        for case in ('001_add_s1_d1','001_add_s1_d2','004_div_s1_d1','034_relu_s1_d1','034_relu_s1_d2','010_reciprocal_s1_d1','042_softplus_s1_d1','051_lerp_s1_d1','052_where_s1_d1','053_masked_fill_s1_d1'):
            row=next(r for r in rows if r['case']==case);b=refs.real_bundle(row);cls.bundles[case]=b;cls.irs[case]=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
        cls.case='001_add_s1_d1';cls.ir=cls.irs[cls.case];cls.bundle=cls.bundles[cls.case]
        cls.cfg=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2)
    def node(self,ident,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==ident else n for n in self.ir.nodes))
    def reject(self,ir):
        try:validate_ir(ir)
        except IRValidationError:return
        self.assertNotEqual(audit_evidence(self.bundle,ir,ir.alignments).status,'pass')
    def primitive(self,**kw):
        n=next(n for n in self.ir.nodes if n.primitive_work);work=(replace(n.primitive_work[0],**kw),)+n.primitive_work[1:];return self.node(n.id,primitive_work=work)
    def test_real_register_full_chain_gates(self):
        for c in self.irs:
            f,a,b,p,e,x=prepare(self.bundles[c],FrontendConfig(schema='ts-c500.frontend/2.0'),self.cfg)
            self.assertEqual((a.status,p.status,x['status']),('pass','pass','pass'));self.assertEqual(ExecutionIR.from_json(f.execution_ir.to_json()),f.execution_ir)
    def test_bf16_math_not_storage_dtype(self):
        n=next(n for n in self.irs['001_add_s1_d2'].nodes if n.primitive_work)
        self.assertEqual(n.types.storage,'bf16');self.assertTrue(any(w.execution_dtype=='fp32' and w.pricing_dtype=='fp32' for w in n.primitive_work))
    def test_native_lane_denominator(self):self.reject(self.primitive(denominator=2))
    def test_native_lane_numerator(self):self.reject(self.primitive(numerator=999))
    def test_native_execution_dtype(self):self.reject(self.primitive(execution_dtype='fp32'))
    def test_native_pricing_dtype(self):self.reject(self.primitive(pricing_dtype='fp32'))
    def test_native_engine(self):self.reject(self.primitive(engine='sfu'))
    def test_native_category(self):self.reject(self.primitive(op_class='fma'))
    def test_native_flops(self):self.reject(self.primitive(semantic_flops_per_op=2.))
    def test_native_source_omission(self):
        n=next(n for n in self.ir.nodes if n.primitive_work);w=n.primitive_work[0];self.reject(self.primitive(source_instructions=w.source_instructions[:-1]))
    def test_native_duplicate_work(self):
        n=next(n for n in self.ir.nodes if n.primitive_work);self.reject(self.node(n.id,primitive_work=n.primitive_work+(replace(n.primitive_work[0],id='duplicate'),)))
    def test_source_domain_extra_serial(self):
        n=next(n for n in self.ir.nodes if n.primitive_work);self.reject(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=2))))
    def test_wrong_public_alias(self):self.reject(replace(self.ir,buffers=tuple(replace(b,alias_of='public_other') if b.id=='a' else b for b in self.ir.buffers)))
    def test_wrong_public_shape(self):self.reject(replace(self.ir,buffers=tuple(replace(b,shape=(Expr('const','i64',value=1),)) if b.id=='a' else b for b in self.ir.buffers)))
    def test_wrong_public_stride(self):self.reject(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=2),)) if b.id=='a' else b for b in self.ir.buffers)))
    def test_private_copy_offset(self):
        n=next(n for n in self.ir.nodes if n.kind=='read');a=n.destination_address;self.reject(self.node(n.id,destination_address=replace(a,indices=(Expr('const','i64',value=1),),byte_offset=Expr('const','i64',value=2))))
    def test_copy_mask(self):
        n=next(n for n in self.ir.nodes if n.kind=='read');self.reject(self.node(n.id,address=replace(n.address,mask=Expr('const','bool',value=False))))
    def test_same_operand_value(self):
        n=next(n for n in self.ir.nodes if n.kind=='math');self.reject(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[0]))))
    def test_wrong_math_structure(self):
        n=next(n for n in self.ir.nodes if n.kind=='math');self.reject(self.node(n.id,expression=replace(n.expression,op='mul')))
    def test_missing_lane_subtree(self):self.reject(self.node('thread_region',children=tuple(x for x in next(n for n in self.ir.nodes if n.id=='thread_region').children if x!='scalar_lanes')))
    def test_native_result_type_not_syntax_only(self):
        fn=self.ir.native_functions[0];ins=next(i for i in fn.instructions if i.result);changed=replace(fn,instructions=tuple(replace(i,representation_type='i64') if i.id==ins.id else i for i in fn.instructions));self.reject(replace(self.ir,native_functions=(changed,)))
    def test_native_opcode_not_syntax_only(self):
        fn=self.ir.native_functions[0];ins=next(i for i in fn.instructions if i.opcode=='fadd');changed=replace(fn,instructions=tuple(replace(i,opcode='fmul') if i.id==ins.id else i for i in fn.instructions));self.reject(replace(self.ir,native_functions=(changed,)))
    def test_register_policy_refuses_defined_helper_domain(self):
        from tilesight.c500_prediction.compiler_frontend.value_work_audit import check_native_work
        from tilesight.c500_prediction.compiler_frontend.parsers.static import llvm_module
        by={a.role:a for a in self.bundle.artifacts};ll=llvm_module(by['llvm'].payload,'main_kernel');fn=dict(ll['reachable'][0]);fn['instructions']=[dict(i) for i in fn['instructions']];first=fn['instructions'][0];first['successors']=(first['block'],)
        n=next(n for n in self.ir.nodes if n.primitive_work)
        with self.assertRaisesRegex(ValueError,'cyclic'):check_native_work(by,{'reachable':[fn]},n,4)
    def test_vector_component_is_not_global_buffer(self):
        from tilesight.c500_prediction.compiler_frontend.parsers.copy_sites import public_copies
        self.assertEqual(public_copies('  *(uint1*)(&(__2.y)) = something;',{'x','y'}),())
    def test_negated_min_reduction_cannot_reuse_max_family(self):
        rows=json.loads((C/'case_selection.json').read_text())['cases'];row=next(r for r in rows if r['case']=='067_argmin_s2_d1');b=refs.real_bundle(row)
        with self.assertRaisesRegex(Exception,'unnegated|transformed-min'):extract(b,FrontendConfig(schema='ts-c500.frontend/2.0'))
    def test_masked_same_name_is_still_public_flat_view(self):
        ir=self.irs['053_masked_fill_s1_d1'];b=next(b for b in ir.buffers if b.id=='mask');self.assertEqual(b.alias_of,'public_mask');self.assertEqual(b.storage_dtype,'u8');self.assertEqual(next(b for b in ir.buffers if b.id=='public_mask').storage_dtype,'bool')
    def test_same_shape_nary_byte_view_actual_program(self):
        for case in ('052_where_s1_d1','053_masked_fill_s1_d1'):
            ir=self.irs[case];a=audit_evidence(self.bundles[case],ir,ir.alignments);self.assertEqual(a.status,'pass');b=build(ir,self.cfg);self.assertEqual(audit_program(ir,b).status,'pass');self.assertEqual(check_export(export(b,ExportConfig()).source,b.program)['status'],'pass')
    def test_signature_rename_and_transparent_super(self):
        for c in ('010_reciprocal_s1_d1','051_lerp_s1_d1'):
            a=audit_evidence(self.bundles[c],self.irs[c],self.irs[c].alignments);self.assertEqual(a.status,'pass')
    def test_coherent_wrong_storage_not_metadata_only(self):
        alias=next(b for b in self.ir.buffers if b.id=='a').alias_of
        buffers=tuple(replace(b,space='shared') if b.id in {'a',alias} else b for b in self.ir.buffers)
        nodes=tuple(replace(n,address=replace(n.address,space='shared')) if n.address and n.address.buffer=='a' else n for n in self.ir.nodes);self.reject(replace(self.ir,buffers=buffers,nodes=nodes))
    def test_inactive_threads_rejected(self):self.reject(replace(self.ir,domains=tuple(replace(d,active=Expr('const','bool',value=False)) if d.id=='threads' else d for d in self.ir.domains)))
    def test_wrong_thread_iterator_rejected(self):self.reject(replace(self.ir,domains=tuple(replace(d,iterator='lane') if d.id=='threads' else d for d in self.ir.domains)))
    def test_wrong_lane_iterator_rejected(self):self.reject(replace(self.ir,domains=tuple(replace(d,iterator='tx') if d.id=='lanes' else d for d in self.ir.domains)))
    def test_private_storage_coherently_changed(self):
        ident='a_reg';buffers=tuple(replace(b,space='shared') if b.id==ident else b for b in self.ir.buffers);nodes=tuple(replace(n,destination_address=replace(n.destination_address,space='shared')) if n.destination_address and n.destination_address.buffer==ident else n for n in self.ir.nodes);self.reject(replace(self.ir,buffers=buffers,nodes=nodes))
    def test_matrix_nonlinear_address_not_proved_by_corners(self):
        if not hasattr(refs.M1Tests,'irs'):refs.M1Tests.setUpClass()
        ir=refs.M1Tests.irs[3];node=next(n for n in ir.nodes if n.id=='shared_fragment_a');x=Expr('symbol','i64',symbol='bx');end=Expr('const','i64',value=ir.stages[0].grid[0].value-1);delta=Expr('mul','i64',(x,Expr('sub','i64',(x,end))));address=replace(node.address,byte_offset=Expr('add','i64',(node.address.byte_offset,delta)));changed=replace(ir,nodes=tuple(replace(n,address=address) if n.id==node.id else n for n in ir.nodes));validate_ir(changed);self.assertNotEqual(audit_evidence(refs.M1Tests.bundles[3],changed,changed.alignments).status,'pass')
    def test_original_policy_cannot_price_new_native_work(self):
        from tilesight.c500_prediction.program_builder.lowering import POLICY,RULES
        with self.assertRaises(ValueError):build(self.ir,BuildConfig(cost_policy_version=POLICY,projection_rules=RULES))
    def test_native_sfu_explicit_work(self):
        ir=self.irs['004_div_s1_d1'];b=build(ir,self.cfg);self.assertEqual(audit_program(ir,b).status,'pass');self.assertTrue(any(w.engine=='sfu' for n in ir.nodes for w in n.primitive_work))
    def test_raw16_both_precisions_and_all_codes(self):
        for c in ('034_relu_s1_d1','034_relu_s1_d2'):
            ir=self.irs[c];a=audit_evidence(self.bundles[c],ir,ir.alignments);self.assertEqual(a.status,'pass');line=next(l for l in a.lines if l.id=='ordered_raw16');self.assertIn('65536',line.method)
    def test_conditional_work_cannot_claim_actual_path(self):
        # A data-dependent native branch can have no known original path.
        ir=self.irs['004_div_s1_d1'];n=next(n for n in ir.nodes if n.primitive_work)
        if any(isinstance(w.actual_count,Unknown) for w in n.primitive_work):self.assertTrue(all(w.path_policy=='reachable-path envelope' for w in n.primitive_work))
        else:self.assertTrue(all(w.actual_count.value==w.numerator for w in n.primitive_work))
    def test_unsupported_native_signature(self):
        from tilesight.c500_prediction.compiler_frontend.parsers.value_work import demands
        from tilesight.c500_prediction.compiler_frontend.parsers.static import llvm_module
        b=self.bundles['004_div_s1_d1'];by={a.role:a for a in b.artifacts};ll=by['llvm'];changed=replace(ll,payload=ll.payload.replace('declare float @llvm.mxc.rcp.f32(float)','declare float @llvm.mxc.rcp.f32(i32)'));by['llvm']=changed
        with self.assertRaises(Exception):demands(by,llvm_module(changed.payload,'main_kernel'),4)
    def test_actual_program_engine_and_extra_compute(self):
        b=build(self.ir,self.cfg)
        def visit(n,extra):
            if isinstance(n,Sequence):return replace(n,children=tuple(visit(c,extra) for c in n.children)+(tuple(replace(c,op_id='extra') for c in n.children if isinstance(c,Compute)) if extra else ()))
            if isinstance(n,Loop):return replace(n,body=visit(n.body,extra))
            return replace(n,engine='tensor') if isinstance(n,Compute) and not extra else n
        for extra in (False,True):
            p=replace(b.program,launches=tuple(replace(l,body=visit(l.body,extra)) for l in b.program.launches));self.assertNotEqual(audit_program(self.ir,replace(b,program=p)).status,'pass')

    def test_batch_rejects_retired_attempt_before_any_read(self):
        from unittest.mock import patch
        from tilesight.c500_prediction.unified_workflow.batch import run_stage
        actual=Path.read_text
        def fake(path,*a,**kw):
            if path.name=='ATTEMPT_POLICY.json':return json.dumps({'active_attempt':'a03','retired_attempts':['a01'],'source_revision_sha256':'0'*64})
            return actual(path,*a,**kw)
        with patch.object(Path,'read_text',fake):
            with self.assertRaisesRegex(ValueError,'retired'):run_stage(refs.ROOT,C,'v1_m2_20261103_6542bfeb','a01','freeze',('001_add_s1_d1',))
    def test_batch_rejects_stale_source_version(self):
        from unittest.mock import patch
        from tilesight.c500_prediction.unified_workflow.batch import run_stage
        actual=Path.read_text
        def fake(path,*a,**kw):
            if path.name=='ATTEMPT_POLICY.json':return json.dumps({'active_attempt':'a03','retired_attempts':['a01'],'source_revision_sha256':'0'*64})
            return actual(path,*a,**kw)
        with patch.object(Path,'read_text',fake):
            with self.assertRaisesRegex(ValueError,'implementation'):run_stage(refs.ROOT,C,'v1_m2_20261103_6542bfeb','a03','freeze',('001_add_s1_d1',))
