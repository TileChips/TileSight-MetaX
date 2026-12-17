"""Four real product archives and pinned cross-layer/candidate counterexamples.

Synthetic source mutations retain unchanged binary/bitcode explicitly; these
are audit conflicts, never new compilations or scientific input tensors.
"""
import json,re,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,PrimitiveWork
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
class CooperativeProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows['063_reduce_prod_'+s+'_'+d]) for s in ('s1','s2') for d in ('d1','d2')];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.b=cls.bundles[0];cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
    def ir_rejected(self,ir,bundle=None):
        try:validate_ir(ir)
        except IRValidationError:return
        a=audit_evidence(bundle or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
    def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
    def source_rejected(self,**kw):
        for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
        tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_product_negative_');self.addCleanup(tmp.cleanup);b,ref=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
        try:f,a,p,*_=prepare(b,self.front,self.config)
        except UnsupportedSyntax:return
        self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
    def test_four_real_configurations_all_gates(self):
        for b in self.bundles:
            f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'));self.assertEqual(f.execution_ir.rule_versions,('m2.cooperative_product/1',));self.assertEqual(next(x for x in a.lines if x.id=='actual_IR_values').status,'mapped')
    def test_known_dynamic_multiply_and_barrier_counts(self):
        for b in self.bundles:
            f=extract(b,self.front);a=audit_evidence(b,f.execution_ir,f.source_alignment);line=next(x for x in a.lines if x.id=='counts');self.assertEqual(line.status,'mapped');text=str(line)
            self.assertIn('35599' if 's2_' in b.identity.case_id else '4879',text);self.assertIn("'barrier': 33" if 's2_' in b.identity.case_id else "'barrier': 1",text)
    def test_source_dtype_is_preserved_for_BF16(self):self.assertEqual(next(b.storage_dtype for b in extract(self.bundles[1],self.front).execution_ir.buffers if b.id=='x'),'bf16')
    def test_output_alias_to_input_rejected(self):self.ir_rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
    def test_input_stride_rejected(self):self.ir_rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
    def test_input_shape_rejected(self):self.ir_rejected(replace(self.ir,buffers=tuple(replace(b,shape=(b.shape[0],Expr('const','i64',value=8192))) if b.id=='x' else b for b in self.ir.buffers)))
    def test_wrong_math_not_hidden_by_valid_schema(self):self.ir_rejected(self.node('slot_accumulate',expression=replace(next(n for n in self.ir.nodes if n.id=='slot_accumulate').expression,op='add')))
    def test_wrong_operand_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='slot_accumulate');self.ir_rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[0]))))
    def test_math_pricing_dtype_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='slot_accumulate');self.ir_rejected(self.node(n.id,types=replace(n.types,program_pricing='fp16')))
    def test_shuffle_leader_domain_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='shuffle_multiply_4');self.ir_rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
    def test_barrier_thread_multiplier_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='partial_reduction_ready');self.ir_rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
    def test_wrong_private_fold_trip_rejected(self):self.ir_rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=8)) if d.id=='private_fold' else d for d in self.ir.domains)))
    def test_missing_carry_rejected(self):self.ir_rejected(replace(self.ir,dependencies=self.ir.dependencies[1:]))
    def test_carry_distance_rejected(self):self.ir_rejected(replace(self.ir,dependencies=tuple(replace(d,distance=2) for d in self.ir.dependencies)))
    def test_exchange_partner_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='shuffle_round_0');self.ir_rejected(self.node(n.id,exchange=replace(n.exchange,lane_index=Expr('symbol','i64',symbol='tx'))))
    def test_leader_condition_rejected(self):self.ir_rejected(self.node('leader_partials',condition=Expr('const','bool',value=True)))
    def test_global_row_address_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='first_tile_load');a=replace(n.address,indices=(Expr('const','i64',value=0),n.address.indices[1]));self.ir_rejected(self.node(n.id,address=a))
    def test_actual_copy_target_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='first_tile_load');b=next(b for b in self.ir.buffers if b.id=='slots');a=replace(n.destination_address,buffer='slots');self.ir_rejected(self.node(n.id,destination_address=a,buffer_writes=('slots',)))
    def test_fresh_TIR_product_changed_to_sum(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('slots[c] * T.Cast','slots[c] + T.Cast'))
    def test_fresh_TIR_extra_thread_math(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('running[0] = slots[0]','running[0] = slots[0] + T.Cast("float32", tx)'))
    def test_fresh_C_extra_nonzero_thread_math(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('running[0] = slots[0];','running[0] = slots[0] + ((float)threadIdx.x);'))
    def test_fresh_C_extra_nonzero_CTA_math(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('running[0] = slots[0];','running[0] = slots[0] + ((float)blockIdx.x);'))
    def test_fresh_C_bad_global_stride(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('* 4096','* 4095'))
    def test_fresh_C_leader_changed(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace(') % 32) == 0',') % 32) == 1'))
    def test_fresh_LLVM_wrong_multiply(self):
        text=self.b.artifact('llvm').payload;self.source_rejected(llvm=text.replace(' = fmul ',' = fadd ',1))
    def test_fresh_LLVM_extra_compute(self):
        text=self.b.artifact('llvm').payload;m=re.search(r'^  (%[\w.$-]+) = fmul[^\n]*?float .*$',text,re.M);self.assertIsNotNone(m);self.source_rejected(llvm=text.replace(m[0],m[0]+'\n  %hidden_work = fadd float '+m[1]+', 1.000000e+00'))
    def test_fresh_LLVM_operand_order_dataflow_change(self):
        text=self.b.artifact('llvm').payload;m=re.search(r'fmul[^\n]*?float (%[\w.$-]+), (%[\w.$-]+)',text);self.assertIsNotNone(m);self.source_rejected(llvm=text[:m.start()]+m[0].replace(m[2],m[1])+text[m.end():])
    def test_staged_alias_cannot_disappear(self):
        ir=extract(self.bundles[2],self.front).execution_ir;ir=replace(ir,buffers=tuple(replace(b,alias_of=None) if b.id=='warp_prod' else b for b in ir.buffers));self.ir_rejected(ir,self.bundles[2])
    def test_program_storage_engine_mutation_rejected(self):
        from tilesight.modeling.program.contract import Sequence,Loop
        def change(n):
            if getattr(n,'op_id',None)=='first_tile_load':return replace(n,engine='tma')
            if isinstance(n,Sequence):return replace(n,children=tuple(change(c) for c in n.children))
            if isinstance(n,Loop):return replace(n,body=change(n.body))
            return n
        p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')
