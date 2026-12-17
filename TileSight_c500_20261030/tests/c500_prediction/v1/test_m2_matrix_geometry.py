"""Closed source-only matrix geometry, NOT full compilation/IR admission."""
import ast,json,re,unittest
from dataclasses import asdict
from test_m1 import ROOT,real_bundle
from tilesight.c500_prediction.compiler_frontend.parsers.static import tir_model,UnsupportedSyntax
from tilesight.c500_prediction.compiler_frontend.parsers.matrix_geometry import describe_batched_nn
C=ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908'
class MatrixGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows={r['case']:r for r in json.loads((C/'case_selection.json').read_text())['cases']};cls.names=['114_batched_gemm_'+s+'_'+d for s in ('s1','s2') for d in ('d1','d2')];cls.bundles=[real_bundle(rows[n]) for n in cls.names];cls.text=cls.bundles[0].artifact('tir').payload;cls.g=describe_batched_nn(tir_model(cls.text))
    def reject(self,text):
        self.assertNotEqual(text,self.text)
        with self.assertRaises(UnsupportedSyntax):describe_batched_nn(tir_model(text))
    def test_four_real_source_contracts(self):
        for b in self.bundles:
            g=describe_batched_nn(tir_model(b.artifact('tir').payload));self.assertEqual((g.batches,g.tile_m,g.tile_n,g.tile_k),(8,64,128,64));self.assertEqual(g.accumulation_dtype,'float32');self.assertEqual(g.swizzle_kind,'rasterization2DRow');self.assertTrue(g.missing_downstream);self.assertIn('TIR-only',g.scope)
    def test_source_k_counts_come_from_actual_shape(self):
        counts=[describe_batched_nn(tir_model(b.artifact('tir').payload)).source_k_iterations for b in self.bundles];self.assertEqual(counts,[2,2,16,16])
    def test_nn_orientation_is_explicit(self):self.assertEqual((self.g.m,self.g.n,self.g.k),(128,128,128));self.assertEqual((self.g.input_a,self.g.input_b,self.g.output),('a','b','c'))
    def test_storage_not_llvm_representation(self):
        gs=[describe_batched_nn(tir_model(b.artifact('tir').payload)) for b in self.bundles[:2]];self.assertEqual([g.storage_dtype for g in gs],['float16','bfloat16']);self.assertFalse(any('llvm' in k for k in asdict(gs[1])))
    def test_full_source_extra_math_statement_rejected(self):self.reject(self.text.replace('T.reads()','T.reads()\n                                hidden: T.float32 = T.float32(1)'))
    def test_source_start_offset_rejected(self):self.reject(self.text.replace('m_start: T.int32 = by * 64','m_start: T.int32 = by * 64 + 1'))
    def test_source_k_offset_rejected(self):self.reject(self.text.replace('k_start: T.int32 = ki * 64','k_start: T.int32 = ki * 64 + 1'))
    def test_source_math_clear_accumulator_flag_rejected(self):self.reject(self.text.replace('64, 128, 64, 1, T.bool(False)','64, 128, 64, 1, T.bool(True)'))
    def test_source_transpose_flag_rejected(self):self.reject(self.text.replace('T.bool(False), T.bool(False), 64','T.bool(False), T.bool(True), 64'))
    def test_source_copy_wrong_batch_rejected(self):self.reject(self.text.replace('T.region(a[bz,','T.region(a[0,'))
    def test_source_copy_wrong_stride_role_rejected(self):self.reject(self.text.replace('T.region(b[bz, k_start, n_start]','T.region(b[bz, n_start, k_start]'))
    def test_source_shared_alias_rejected(self):self.reject(self.text.replace('data=a_smem','data=b_smem'))
    def test_source_output_wrong_batch_rejected(self):self.reject(self.text.replace('c[bz, m_start + i,','c[0, m_start + i,'))
    def test_source_output_wrong_cast_rejected(self):self.reject(self.text.replace('T.Cast("float16", c_local','T.Cast("float32", c_local'))
    def test_source_output_operand_changed_rejected(self):self.reject(self.text.replace('T.Cast("float16", c_local[i, j])','T.Cast("float16", c_local[i, j] + T.float32(1))'))
    def test_source_output_mask_changed_rejected(self):self.reject(self.text.replace('m_start + i < 128','m_start + i < 127'))
    def test_source_zero_init_changed_rejected(self):self.reject(self.text.replace('T.region(c_local[0, 0], 2, 64, 128), 0)','T.region(c_local[0, 0], 2, 64, 128), 1)'))
    def test_source_num_stages_changed_rejected(self):self.reject(self.text.replace('"num_stages": 1','"num_stages": 2'))
    def test_source_swizzle_not_ignored(self):
        changed=self.text.replace('"rasterization2DRow", 10','"rasterization2DRow", 7');g=describe_batched_nn(tir_model(changed));self.assertEqual(g.swizzle_factor,7);self.assertNotEqual(g.swizzle_factor,self.g.swizzle_factor)
    def test_source_unknown_swizzle_rejected(self):self.reject(self.text.replace('rasterization2DRow','unregistered_layout'))
    def test_source_consistent_axis_renaming_legal(self):
        text=re.sub(r'\bbx\b','hardware_column',self.text);text=re.sub(r'\bby\b','hardware_row',text);text=re.sub(r'\bbz\b','hardware_batch',text);g=describe_batched_nn(tir_model(text));self.assertEqual((g.m,g.n,g.k,g.batches),(128,128,128,8))
    def test_source_axis_binder_swap_rejected(self):self.reject(self.text.replace('for bx in','for saved_axis in').replace('for by in','for bx in').replace('for saved_axis in','for by in'))
    def test_source_name_shadowing_rejected(self):self.reject(re.sub(r'\bk_start\b','m_start',self.text))
    def test_source_public_offset_keyword_rejected(self):self.reject(self.text.replace('strides=(16384, 128, 1))','strides=(16384, 128, 1), elem_offset=1)',1))
    def test_source_prefix_unowned_statement_rejected(self):self.reject(self.text.replace('    # with T.sblock','    unknown = T.int32(1)\n    # with T.sblock'))
    def test_report_serialization_and_scope_limits(self):
        data=asdict(self.g);self.assertIn('actual host/public/core binding',data['missing_downstream']);self.assertIn('matrix-source-geometry',json.dumps(data))

    def test_zero_batch_not_silently_supported(self):self.reject(self.text.replace('(8, 128, 128)','(0, 128, 128)'))

    def test_malformed_copy_reports_unsupported(self):self.reject(self.text.replace('T.copy(T.region(a[bz, m_start, k_start], 1, 1, 64, 64), T.region(a_smem_1[0, 0], 2, 64, 64))','T.copy()'))
