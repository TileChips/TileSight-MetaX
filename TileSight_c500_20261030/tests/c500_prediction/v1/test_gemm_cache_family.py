"""All nine source fixtures and adversarial staged cache mapping tests."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from dataclasses import asdict,replace
from functools import lru_cache
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Load,Store,Loop,Sequence
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.gemm_cache_family import make_cache_plan
from tilesight.c500_prediction.compiler_frontend.gemm_cache_family_audit import audit_cache_sources,audit_cache_program
from tilesight.c500_prediction.program_builder.gemm_cache_family import export_cache_program
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
from tilesight.c500_prediction.unified_workflow.api import check_export
R=Path('/data/c500/c500_learning');E=R/'run/150Test_TS_predict_20261030'
ROWS={r['case']:r for r in json.loads((E/'current_prediction_index.json').read_text())['cases']}
CASES=['109_gemm_s1_d2','109_gemm_s2_d1','109_gemm_s2_d2']+[f'114_batched_gemm_s{s}_d{d}'for s in(1,2)for d in(1,2)]+['120_gemm_w4a16_s1_d1','120_gemm_w4a16_s2_d1']
def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@lru_cache(None)
def fixture(case):
    b=E/ROWS[case]['current_package'];ir=decode(json.loads((b/'execution_ir.json').read_text()));plan=make_cache_plan(ir)
    maca=next((b/'static_evidence').rglob('compile_input.maca')).read_text();source=export_cache_program((b/'program.py').read_text(),plan)
    ns={};exec(compile(source,'<gemm_cache_family>','exec'),ns);old=module(b/'program.py','base_'+case).build_program();return b,ir,plan,maca,source,old,ns['build_program']()
class GemmCacheFamily(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ts=Path(__import__('tilesight').__file__).resolve().parents[1];cls.arch,_=module(ts/'tools/c500_profile.py','family_canonical_c500').load_c500()
    def test_01_nine_actual_source_and_program_gates(self):
        for case in CASES:
            with self.subTest(case=case):
                b,ir,p,maca,source,old,new=fixture(case)
                self.assertEqual(audit_cache_sources(maca,ir,p)['status'],'pass')
                self.assertEqual(audit_cache_program(old,new,p)['status'],'pass')
                self.assertEqual(check_export(source,new)['status'],'pass')
    def test_02_nine_defaults_and_only_global_overrides_removed(self):
        for case in CASES:
            with self.subTest(case=case):
                b,ir,p,_,_,old,new=fixture(case);a,c=configuration(old,self.arch);o,ctx=configuration(new,self.arch)
                frozen=json.loads((b/'configuration.json').read_text());self.assertEqual(json.loads(json.dumps(asdict(a))),frozen['options']);self.assertEqual(json.loads(json.dumps(asdict(c))),frozen['context'])
                self.assertEqual(replace(o,cache='none'),a);self.assertEqual(ctx.latency_table,c.latency_table)
                keep=tuple((path,t)for path,t in c.traffic_assumptions if not any(path.endswith('/'+ident)for ident in p['accesses']))
                self.assertEqual(ctx.traffic_assumptions,keep)
    def test_03_published_v1_control_config_unchanged(self):
        b=E/ROWS['109_gemm_s1_d1']['current_package'];p=module(b/'program.py','published_cache_v1').build_program();o,c=configuration(p,self.arch);f=json.loads((b/'configuration.json').read_text())
        self.assertEqual(json.loads(json.dumps(asdict(o))),f['options']);self.assertEqual(json.loads(json.dumps(asdict(c))),f['context'])
    def bad(self,case,edit):
        _,ir,p,m,_,_,_=fixture(case);p=copy.deepcopy(p);edit(p)
        with self.assertRaises(ValueError):audit_cache_sources(m,ir,p)
    def test_04_batch_axis_missing(self):self.bad('114_batched_gemm_s2_d1',lambda p:p['accesses']['load_matrix_b_next'].update(work_axes=['bx','k_loop']))
    def test_05_initial_and_next_keys_cannot_alias(self):self.bad('114_batched_gemm_s1_d1',lambda p:p['accesses']['load_matrix_a_next'].update(work_axes=['bz','by']))
    def test_06_next_k_count_tamper(self):self.bad('114_batched_gemm_s2_d2',lambda p:p['accesses']['load_matrix_a_next'].update(repetitions=16))
    def test_07_wrong_b_orientation(self):self.bad('114_batched_gemm_s2_d1',lambda p:p['accesses']['load_matrix_b_next'].update(tile_shape=[1,128,64],valid_shape=[1,128,64]))
    def test_08_w4_packed_is_uint8(self):self.bad('120_gemm_w4a16_s2_d1',lambda p:p['accesses']['load_packed_weight'].update(element_bytes=2.))
    def test_09_w4_scale_is_float32(self):self.bad('120_gemm_w4a16_s1_d1',lambda p:p['accesses']['load_weight_scale'].update(element_bytes=2.))
    def test_10_w4_metadata_not_all128_threads(self):self.bad('120_gemm_w4a16_s2_d1',lambda p:p['accesses']['load_weight_zero'].update(enumeration_domains=[{'iterator':'tx','extent':128}]))
    def test_11_w4_wrong_leader_mask(self):
        _,ir,p,m,_,_,_=fixture('120_gemm_w4a16_s2_d1')
        with self.assertRaises(ValueError):audit_cache_sources(m.replace('threadIdx.x) < 32','threadIdx.x) < 64'),ir,p)
    def test_12_wrong_dense_projection(self):self.bad('109_gemm_s2_d2',lambda p:p['accesses']['load_matrix_b'].update(work_axes=['by','k_loop']))
    def test_13_wrong_allocation(self):self.bad('109_gemm_s1_d2',lambda p:p['accesses']['load_matrix_a'].update(allocation_bytes=4096.))
    def test_14_stale_ir(self):self.bad('109_gemm_s1_d2',lambda p:p.update(source_ir_sha256='0'*64))
    def test_15_stage_origin_tamper(self):
        _,ir,p,m,_,_,_=fixture('114_batched_gemm_s2_d1')
        with self.assertRaises(ValueError):audit_cache_sources(m.replace(' + 65536));',' + 0));'),ir,p)
    def test_16_math_or_shared_cost_change_rejected(self):
        _,_,p,_,_,old,new=fixture('114_batched_gemm_s1_d1')
        def visit(n):
            if isinstance(n,Load)and n.source=='smem':return replace(n,bytes=n.bytes+8)
            if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
            if isinstance(n,Loop):return replace(n,body=visit(n.body),prologue=visit(n.prologue),epilogue=visit(n.epilogue))
            return n
        bad=replace(new,launches=(replace(new.launches[0],body=visit(new.launches[0].body)),))
        with self.assertRaises(ValueError):audit_cache_program(old,bad,p)
    def test_17_grouped_data_mapping_not_silently_dense(self):
        for case in ['117_grouped_gemm_s1_d1','117_grouped_gemm_s1_d2']:
            ir=decode(json.loads((E/ROWS[case]['current_package']/'execution_ir.json').read_text()))
            with self.assertRaises(ValueError):make_cache_plan(ir)
    def test_18_wrong_global_site_set(self):self.bad('114_batched_gemm_s1_d2',lambda p:p['accesses'].pop('load_matrix_b_initial'))
    def test_19_wrong_phase_provenance(self):self.bad('114_batched_gemm_s2_d1',lambda p:p['accesses']['load_matrix_a_next'].update(phase='initial'))
if __name__=='__main__':unittest.main()
