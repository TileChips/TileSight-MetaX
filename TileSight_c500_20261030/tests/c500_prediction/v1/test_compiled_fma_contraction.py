"""Semantic gates and negative controls for actual compiled contraction."""
from pathlib import Path
from dataclasses import replace
import copy,json,unittest
from tilesight.c500_prediction.execution_ir.schema import ExecutionIR
from tilesight.c500_prediction.compiler_frontend.contracted_math import make_contract
from tilesight.c500_prediction.program_builder.contracted_math import project
from tilesight.c500_prediction.program_builder.contracted_math_audit import audit

R=Path(__file__).resolve().parents[4]
C=R/'run/ts_c500_elementwise_gt50_20261107_9ea14c62'

class CompiledContractionTests(unittest.TestCase):
    def fixture(self,name='026_erf_s1_d1'):
        row=next(x for x in json.loads((C/'STRUCTURAL_SCOPE.json').read_text())['cases']if x['case']==name)
        ir=ExecutionIR.from_json((Path(row['current_package'])/'execution_ir.json').read_text())
        asm=(C/'machine'/name/'kernel.s').read_text()
        proof=json.loads((C/'machine'/name/'AUDIT.json').read_text())
        return ir,asm,proof,make_contract(ir,asm,proof)

    def test_all_qualified_contracts(self):
        rows=json.loads((C/'CONTRACTION_QUALIFICATION48.json').read_text())['cases']
        for r in rows:
            if r['status']=='qualified':
                with self.subTest(case=r['case']):
                    ir,asm,_,c=self.fixture(r['case'])
                    self.assertEqual(audit(ir,project(ir,c),c,asm)['status'],'pass')

    def test_fp16_vector_lanes(self):
        ir,asm,_,c=self.fixture('051_lerp_s1_d1')
        self.assertEqual(len(c['pairs']),2);self.assertEqual(c['fused_scalar_lanes'],4)
        self.assertEqual(audit(ir,project(ir,c),c,asm)['native_FMA_counts'],{'fp16':4})

    def test_unsupported_division_expansion(self):
        self.assertEqual(self.fixture('040_silu_s2_d1')[3]['status'],'not_applicable')

    def test_bf16_rounding_is_not_bypassed(self):
        self.assertEqual(self.fixture('051_lerp_s1_d2')[3]['status'],'not_applicable')

    def test_control_flow_is_not_collapsed(self):
        self.assertEqual(self.fixture('018_sin_s1_d1')[3]['status'],'not_applicable')

    def test_missing_actual_binary_proof(self):
        ir,asm,p,_=self.fixture();p['executable_sections_direct_bytes_equal']=False
        with self.assertRaises(ValueError):make_contract(ir,asm,p)

    def test_missing_contraction_permission(self):
        ir,asm,p,_=self.fixture();p['commands'][0]['argv'].remove('-ffp-contract=fast')
        with self.assertRaises(ValueError):make_contract(ir,asm,p)

    def test_assembly_byte_drift(self):
        ir,asm,p,c=self.fixture()
        with self.assertRaises(ValueError):make_contract(ir,asm+'\n',p)
        self.assertEqual(audit(ir,project(ir,c),c,asm+'\n')['status'],'failed')

    def test_wrong_ir_identity(self):
        ir,_,_,c=self.fixture();c['execution_ir_sha256']='0'*64
        with self.assertRaises(ValueError):project(ir,c)

    def test_duplicate_pair(self):
        ir,_,_,c=self.fixture();c['pairs'].append(copy.deepcopy(c['pairs'][0]))
        with self.assertRaises(ValueError):project(ir,c)

    def test_pair_width_mutation(self):
        ir,asm,_,c=self.fixture();projected=project(ir,c);c['pairs'][0]['width']+=1
        self.assertEqual(audit(ir,projected,c,asm)['status'],'failed')

    def test_pair_source_mutation(self):
        ir,asm,_,c=self.fixture();projected=project(ir,c)
        c['pairs'][0]['mul_line']=c['pairs'][0]['add_line']
        self.assertEqual(audit(ir,projected,c,asm)['status'],'failed')

    def test_other_work_cannot_be_deleted(self):
        ir,asm,_,c=self.fixture();projected=project(ir,c)
        node=next(n for n in projected.nodes if n.primitive_work)
        changed=replace(node,primitive_work=node.primitive_work[1:])
        projected=replace(projected,nodes=tuple(changed if n.id==node.id else n for n in projected.nodes))
        self.assertEqual(audit(ir,projected,c,asm)['status'],'failed')

    def test_parameter_or_launch_change_rejected(self):
        ir,asm,_,c=self.fixture();p=project(ir,c)
        p=replace(p,resources=p.resources[:-1])
        self.assertEqual(audit(ir,p,c,asm)['status'],'failed')

    def test_original_source_graph_unchanged(self):
        ir,asm,_,c=self.fixture();before=ir.to_json();p=project(ir,c)
        self.assertEqual(ir.to_json(),before);self.assertEqual(ir.native_functions,p.native_functions)
        self.assertEqual(ir.stages,p.stages);self.assertEqual(ir.buffers,p.buffers)

if __name__=='__main__':unittest.main()
