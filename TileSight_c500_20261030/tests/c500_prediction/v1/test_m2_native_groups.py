"""Manually constructed cost-coverage contract fixtures, NOT extraction results.

Actual archived Add supplies a typed storage/control skeleton only. Artificial
native demand/coverage below is not asserted to describe that compiler output
and is never frozen/analyzed as a case prediction.
"""
import json,unittest
from dataclasses import replace
from pathlib import Path
from test_m1 import ROOT,real_bundle,SELECTION
from tilesight.c500_prediction.compiler_frontend.api import extract,FrontendConfig
from tilesight.c500_prediction.execution_ir.schema import *
from tilesight.c500_prediction.execution_ir.native_groups import RULE,ROLE
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP,RULES_GROUP,POLICY_M2,RULES_M2
class NativeGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        row=json.loads(SELECTION.read_text())['cases'][0];ir=extract(real_bundle(row),FrontendConfig()).execution_ir
        math=next(n for n in ir.nodes if n.kind=='math');cls.math_id=math.id
        member=replace(math,work=replace(math.work,billed_amount=Expr('const','i64',value=0),billing_unit='included_native_group',conversion_rule=RULE))
        demand=PrimitiveWork('contract_fixture_add','add','fp16','fp16','cuda',1,1,'scalar_instruction_equivalent',math.sources,'contract fixture only','loop-free',Expr('const','i64',value=1),1.)
        owner=Node('fixture_native_owner','macro',math.scope,math.sources,buffer_reads=math.buffer_reads,buffer_writes=math.buffer_writes,work=replace(math.work,billed_amount=Expr('const','i64',value=1),billing_unit='native_lane_equivalents',conversion_rule=RULE),primitive_work=(demand,),semantic_role=ROLE)
        nodes=[]
        for n in ir.nodes:
            n=member if n.id==math.id else n
            if math.id in n.children:
                children=[]
                for c in n.children:
                    children.append(c)
                    if c==math.id:children.append(owner.id)
                n=replace(n,children=tuple(children))
            nodes.append(n)
        nodes.append(owner)
        cls.ir=replace(ir,nodes=tuple(nodes),coverage=ir.coverage+(Coverage('fixture_coverage',owner.id,(math.id,),'macro',RULE),),diagnostics=ir.diagnostics+(Diagnostic('CONTRACT_FIXTURE','warning','Manually changed cost ownership; NOT automatically extracted or semantically certified'),))
        cls.config=BuildConfig(cost_policy_version=POLICY_GROUP,projection_rules=RULES_GROUP)
        validate_ir(cls.ir);cls.built=build(cls.ir,cls.config)
    def node(self,id,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==id else n for n in self.ir.nodes))
    def reject(self,ir):
        with self.assertRaises((IRValidationError,ValueError)):validate_ir(ir);build(ir,self.config)
    def test_one_charge_owner_two_value_mappings(self):
        self.assertEqual(audit_program(self.ir,self.built).status,'pass');ids=[s.op.op_id for s in self.built.program.op_sites()];self.assertIn('fixture_native_owner',ids);self.assertNotIn(self.math_id,ids);self.assertIn(self.math_id,{m.ir_nodes[0] for m in self.built.node_mapping})
    def test_expanded_value_preserved(self):
        n=next(n for n in self.ir.nodes if n.id==self.math_id);self.assertIsNotNone(n.expression);self.assertGreater(n.work.per_invocation.value,0)
    def test_old_cost_policy_cannot_hide_group(self):
        with self.assertRaises(ValueError):build(self.ir,BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2))
    def test_missing_coverage(self):self.reject(replace(self.ir,coverage=()))
    def test_duplicate_coverage(self):self.reject(replace(self.ir,coverage=self.ir.coverage+self.ir.coverage))
    def test_expanded_billed_positive(self):
        n=next(n for n in self.ir.nodes if n.id==self.math_id);self.reject(self.node(n.id,work=replace(n.work,billed_amount=Expr('const','i64',value=1))))
    def test_expanded_unknown_not_inclusion(self):
        n=next(n for n in self.ir.nodes if n.id==self.math_id);self.reject(self.node(n.id,work=replace(n.work,billed_amount=Unknown('unknown','not covered'))))
    def test_owner_zero_forbidden(self):
        n=next(n for n in self.ir.nodes if n.id=='fixture_native_owner');self.reject(self.node(n.id,work=replace(n.work,billed_amount=Expr('const','i64',value=0))))
    def test_owner_must_have_positive_native_work(self):self.reject(self.node('fixture_native_owner',primitive_work=()))
    def test_owner_cannot_execute_math(self):self.reject(self.node('fixture_native_owner',expression=Expr('const','fp16',value=1)))
    def test_wrong_read_union(self):self.reject(self.node('fixture_native_owner',buffer_reads=()))
    def test_wrong_vector_domain(self):
        n=next(n for n in self.ir.nodes if n.id=='fixture_native_owner');self.reject(self.node(n.id,work=replace(n.work,domains=())))
    def test_owner_before_expanded_value_rejected(self):
        p=next(n for n in self.ir.nodes if self.math_id in n.children);self.reject(self.node(p.id,children=tuple(reversed(p.children))))
    def test_wrong_inclusion_rule(self):
        n=next(n for n in self.ir.nodes if n.id==self.math_id);self.reject(self.node(n.id,work=replace(n.work,conversion_rule='guessed')))
    def test_missing_noncharging_mapping_rejected(self):
        b=replace(self.built,node_mapping=tuple(m for m in self.built.node_mapping if m.ir_nodes!=(self.math_id,)));self.assertEqual(audit_program(self.ir,b).status,'failed')
    def test_duplicate_noncharging_mapping_rejected(self):
        m=next(m for m in self.built.node_mapping if m.ir_nodes==(self.math_id,));self.assertEqual(audit_program(self.ir,replace(self.built,node_mapping=self.built.node_mapping+(m,))).status,'failed')
    def test_wrong_actual_native_count_rejected(self):
        from tilesight.modeling.program.contract import Sequence
        p=self.built.program
        def change(n):
            if getattr(n,'op_id',None)=='fixture_native_owner':return replace(n,spec=replace(n.spec,operations=tuple(replace(w,count=w.count*2) for w in n.spec.operations)))
            if isinstance(n,Sequence):return replace(n,children=tuple(change(c) for c in n.children))
            return n
        p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')

    def test_duplicate_primitive_source_in_one_owner_rejected(self):
        n=next(n for n in self.ir.nodes if n.id=='fixture_native_owner');self.reject(self.node(n.id,primitive_work=n.primitive_work+(replace(n.primitive_work[0],id='second-charge'),)))
    def test_native_group_cannot_hide_matrix_engine(self):
        n=next(n for n in self.ir.nodes if n.id=='fixture_native_owner');self.reject(self.node(n.id,primitive_work=tuple(replace(w,engine='tensor') for w in n.primitive_work)))
    def test_native_owner_cannot_write_numerical_destination(self):
        n=next(n for n in self.ir.nodes if n.id==self.math_id);self.reject(self.node('fixture_native_owner',destination_address=n.destination_address))
    def test_native_group_cannot_cover_transfer(self):
        c=self.ir.coverage[0];self.reject(replace(self.ir,coverage=(replace(c,expanded=c.expanded+('load_a',)),)))
    def test_native_owner_cannot_replay_source_serial_domain(self):
        n=next(n for n in self.ir.nodes if n.id=='fixture_native_owner');self.reject(self.node(n.id,work=replace(n.work,incorporated_domains=('lanes',))))
