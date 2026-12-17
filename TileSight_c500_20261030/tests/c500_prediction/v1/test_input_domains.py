"""Real-source domain proofs and counterexamples, with no analyze or GPU."""
import copy
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path('/data/c500/c500_learning')
sys.path.insert(0, str(ROOT/'TileSight_c500_20261030'))
from tilesight import program_to_snapshot
from tilesight.c500_prediction.compiler_frontend.evidence import *
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.compiler_frontend.api import extract, audit_evidence, FrontendConfig
from tilesight.c500_prediction.compiler_frontend.input_domains import create_input_domain, audit_input_domain
from tilesight.c500_prediction.execution_ir.input_domains import prove, ir_digest
from tilesight.c500_prediction.program_builder.input_domains import build_domain_program
from tilesight.c500_prediction.program_builder.input_domain_audit import audit_domain_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import RULES_M2


class InputDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = json.loads((ROOT/'run/150Test_TS_predict_20261030/current_prediction_index.json').read_text())['cases']
        cls.items = {}
        for case in ('005_pow_s1_d1', '005_pow_s1_d2', '005_pow_s2_d2', '018_sin_s1_d1', '018_sin_s1_d2', '026_erf_s2_d2'):
            row = next(v for v in rows if v['case'] == case)
            base = ROOT/'run/150Test_TS_predict_20261030'/row['current_package']
            s = json.loads((base/'local_evidence_selection.json').read_text())
            ref = EvidenceRef(EvidenceIdentity(case,s['selected_evidence'],None,s['admission']),str(base),(str(base),),
                (ManifestRef(str(base/s['manifest']),s['manifest_sha256'],str(base)),),
                (LocationRef(str(base/s['locations']),s['locations_sha256'],str(base)),),tuple(ArtifactRequest(**v)for v in s['artifact_requests']))
            b = read_evidence(ref); ir = extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
            c = create_input_domain(b,ir); cfg = BuildConfig(cost_policy_version='c500.m2.fixed/1',projection_rules=RULES_M2)
            result = build_domain_program(ir,cfg,c)
            cls.items[case] = (b,ir,c,cfg,result,base)

    def test_real_source_static_programs_and_full_original_IR(self):
        for b,ir,c,cfg,result,base in self.items.values():
            self.assertEqual(audit_evidence(b,ir,ir.alignments).status,'pass')
            self.assertEqual(audit_input_domain(b,ir,c)['status'],'pass')
            self.assertEqual(audit_domain_program(ir,result)['status'],'pass')
            self.assertEqual(json.loads(ir.to_json()),json.loads((base/'execution_ir.json').read_text()))

    def test_no_domain_preserves_original_program_exactly(self):
        for b,ir,c,cfg,result,base in self.items.values():
            conservative = build_domain_program(ir,cfg)
            self.assertEqual(json.loads(json.dumps(program_to_snapshot(conservative.built.program))),json.loads((base/'program_snapshot.json').read_text()))

    def test_fp16_bf16_and_packed_i64_positive_sign_proofs(self):
        for case in ('005_pow_s1_d1','005_pow_s1_d2','005_pow_s2_d2'):
            b,ir,c,cfg,result,base = self.items[case]
            self.assertEqual(len(result.proof['gates']),4)
            self.assertTrue(all(not v['condition_value'] for v in result.proof['gates']))
            self.assertEqual(sum(v['disposition']=='domain_unreachable'for v in result.receipt['native_source_dispositions']),428)
            self.assertNotIn('fmod_while',{n.id for n in result.billing_ir.nodes})
            self.assertIn('fmod_while',{n.id for n in ir.nodes})
            self.assertEqual(len(ir.dependencies),3)

    def test_trig_large_reduction_but_not_quadrant_is_excluded(self):
        for case,count in (('018_sin_s1_d1',240),('018_sin_s1_d2',238)):
            b,ir,c,cfg,result,base=self.items[case]
            self.assertEqual(len(result.proof['gates']),4)
            self.assertEqual(sum(v['disposition']=='domain_unreachable'for v in result.receipt['native_source_dispositions']),count)
            self.assertTrue(any(i.opcode=='br'and len(i.successors)==2 and i.source.locator not in {v['branch_line']for v in result.proof['gates']}for i in ir.native_functions[0].instructions))

    def test_straightline_erf_is_unchanged_not_replaced_by_SFU(self):
        b,ir,c,cfg,result,base=self.items['026_erf_s2_d2']
        self.assertFalse(result.receipt['applied'])
        self.assertEqual(result.billing_ir,ir)
        self.assertEqual(json.loads(json.dumps(program_to_snapshot(result.built.program))),json.loads((base/'program_snapshot.json').read_text()))

    def test_shared_entry_work_cannot_be_discarded(self):
        b,ir,c,cfg,result,base=self.items['005_pow_s1_d1']
        head=next(n for n in result.billing_ir.nodes if n.id=='fmod_initial_work')
        self.assertEqual(sum(len(w.source_instructions)for w in head.primitive_work),11)
        badhead=replace(head,primitive_work=head.primitive_work[:-1])
        view=replace(result.billing_ir,nodes=tuple(badhead if n.id==head.id else n for n in result.billing_ir.nodes))
        receipt=copy.deepcopy(result.receipt);receipt['billing_view_sha256']=ir_digest(view)
        self.assertEqual(audit_domain_program(ir,replace(result,billing_ir=view,receipt=receipt))['status'],'failed')

    def test_range_forgery_and_wide_or_negative_domain_not_silently_specialized(self):
        for case,bounds in (('005_pow_s1_d1',(-1.,1.)),('018_sin_s1_d2',(-2097152.,2097152.))):
            b,ir,c,cfg,result,base=self.items[case]
            changed=copy.deepcopy(c);changed['ranges'][0]['lower'],changed['ranges'][0]['upper']=bounds
            self.assertEqual(audit_input_domain(b,ir,changed)['status'],'failed')
            self.assertFalse(prove(ir,changed)['gates'])

    def test_nan_infinite_unrounded_and_missing_contract_fields_rejected(self):
        b,ir,c,cfg,result,base=self.items['018_sin_s1_d1']
        for value in (float('nan'),float('inf'),1.0001):
            bad=copy.deepcopy(c);bad['ranges'][0]['upper']=value
            with self.assertRaises(ValueError):prove(ir,bad)
        for key in ('source_pins','ranges','execution_ir_sha256'):
            bad=copy.deepcopy(c);bad.pop(key)
            with self.assertRaises(ValueError):prove(ir,bad)

    def test_worker_revision_or_source_mutation_rejected(self):
        b,ir,c,cfg,result,base=self.items['005_pow_s1_d1']
        w=b.artifact('frozen_source')
        bad=replace(b,artifacts=tuple(replace(a,payload=a.payload.replace('lo,hi=.5,1.5','lo,hi=-.5,1.5',1))if a.id==w.id else a for a in b.artifacts))
        with self.assertRaises(ValueError):create_input_domain(bad,ir)
        forged=copy.deepcopy(c);forged['source_pins']['llvm']='0'*64
        with self.assertRaises(ValueError):prove(ir,forged)

    def test_reversed_branch_or_fake_omission_receipt_rejected(self):
        b,ir,c,cfg,result,base=self.items['018_sin_s1_d1']
        bad=copy.deepcopy(result.proof);bad['gates'][0]['condition_value']=True
        self.assertEqual(audit_domain_program(ir,replace(result,proof=bad))['status'],'failed')
        bad=copy.deepcopy(result.receipt);bad['native_source_dispositions'][0]['disposition']='domain_unreachable'
        self.assertEqual(audit_domain_program(ir,replace(result,receipt=bad))['status'],'failed')

    def test_actual_program_work_or_metadata_change_rejected(self):
        b,ir,c,cfg,result,base=self.items['018_sin_s1_d1']
        launch=result.built.program.launches[0]
        p=replace(result.built.program,launches=(replace(launch,metadata={k:v for k,v in dict(launch.metadata).items()if not k.startswith('input_domain_')}),))
        self.assertEqual(audit_domain_program(ir,replace(result,built=replace(result.built,program=p)))['status'],'failed')
        p=replace(result.built.program,launches=(replace(launch,threads=64),))
        self.assertEqual(audit_domain_program(ir,replace(result,built=replace(result.built,program=p)))['status'],'failed')

    def test_condition_carry_or_native_SSA_mutation_not_hidden(self):
        b,ir,c,cfg,result,base=self.items['005_pow_s1_d1']
        for bad in (replace(ir,dependencies=()),replace(ir,native_functions=(replace(ir.native_functions[0],instructions=ir.native_functions[0].instructions[:-1]),))):
            with self.assertRaises(ValueError):build_domain_program(bad,cfg,c)
            self.assertEqual(audit_evidence(b,bad,bad.alignments).status,'failed')


if __name__=='__main__':
    unittest.main()
