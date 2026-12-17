"""Matrix precision and BF16 codec proofs over hash-pinned compiler archives.

These are static/CPU contract checks only. No target runtime, analyzer,
prediction, latency payload, or archived binary is loaded.
"""
import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path

import test_m1 as refs
from tilesight.c500_prediction.compiler_frontend.api import (
    FrontendConfig, audit_evidence, extract,
)
from tilesight.c500_prediction.compiler_frontend.independent_audit import audit as independent_audit
from tilesight.c500_prediction.compiler_frontend.m1_value_alignment import check_sources
from tilesight.c500_prediction.compiler_frontend.parsers.static import (
    llvm_module, maca_model, tir_model,
)
from tilesight.c500_prediction.compiler_frontend.rich_audit import check_bf16_codec
from tilesight.c500_prediction.program_builder.api import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare

ROOT = refs.ROOT
TASK = ROOT / 'run/ts_c500_v1_m2_remaining44_static_20261105_49059f13'
CFG = BuildConfig(projection_rules=RULES_M2, cost_policy_version=POLICY_M2)


def selected_bundle(case):
    rows = json.loads((TASK / 'selection_base.json').read_text())['cases']
    return refs.real_bundle(next(row for row in rows if row['case'] == case))


class MatrixPrecisionBF16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(refs.M1Tests, 'bundles'):
            refs.M1Tests.setUpClass()
        cls.fp16_bundle = refs.M1Tests.bundles[3]
        cls.bf16_bundles = [selected_bundle(x) for x in ('109_gemm_s1_d2', '109_gemm_s2_d2')]
        cls.bundles = [cls.fp16_bundle, *cls.bf16_bundles]
        cls.irs = [extract(b, FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir for b in cls.bundles]

    def assert_precision_contract(self, bundle, ir, storage):
        result = audit_evidence(bundle, ir, ir.alignments)
        self.assertEqual(result.status, 'pass', [x for x in result.lines if x.status != 'mapped'])
        line = next(x for x in result.lines if x.id == 'matrix_precision_contract')
        self.assertEqual(line.status, 'mapped')
        macro = next(n for n in ir.nodes if n.matrix)
        self.assertEqual((macro.expression.dtype, macro.types.mathematical, macro.types.storage,
                          macro.types.program_pricing, macro.matrix.compute_dtype,
                          macro.matrix.accumulation_dtype),
                         ('fp32', 'fp32', 'fp32', storage, storage, 'fp32'))

    def test_fp16_is_a_legal_control_and_program_domain(self):
        bundle, ir = self.bundles[0], self.irs[0]
        self.assert_precision_contract(bundle, ir, 'fp16')

    def test_bf16_archives_complete_static_prepare_and_program_audit(self):
        for bundle, ir in zip(self.bf16_bundles, self.irs[1:]):
            self.assert_precision_contract(bundle, ir, 'bf16')
            result = prepare(bundle, FrontendConfig(schema='ts-c500.frontend/2.0'), CFG)
            self.assertEqual((result[1].status, result[3].status, result[5]['status']),
                             ('pass', 'pass', 'pass'))

    def test_fp16_or_bf16_mathematical_annotation_is_rejected(self):
        bundle, ir = self.bundles[0], self.irs[0]
        macro = next(n for n in ir.nodes if n.matrix)
        for wrong in ('fp16', 'bf16'):
            changed = replace(ir, nodes=tuple(
                replace(n, types=replace(n.types, mathematical=wrong)) if n.id == macro.id else n
                for n in ir.nodes))
            result = independent_audit(bundle, changed, changed.alignments)
            line = next(x for x in result.lines if x.id == 'matrix_precision_contract')
            self.assertEqual(line.status, 'conflict', (wrong, line))

    def test_matrix_storage_carrier_and_price_fields_are_independent(self):
        bundle, ir = self.bundles[0], self.irs[0]
        macro = next(n for n in ir.nodes if n.matrix)
        mutations = (
            {'storage': 'fp16'},
            {'llvm_representation': '<4 x half>'},
            {'program_pricing': 'bf16'},
        )
        for fields in mutations:
            changed = replace(ir, nodes=tuple(
                replace(n, types=replace(n.types, **fields)) if n.id == macro.id else n
                for n in ir.nodes))
            result = independent_audit(bundle, changed, changed.alignments)
            self.assertEqual(next(x for x in result.lines if x.id == 'matrix_precision_contract').status,
                             'conflict', fields)

    def test_bf16_C_fragment_codec_and_target_symbol_are_archived_facts(self):
        bundle = self.bf16_bundles[0]
        by = {a.role: a for a in bundle.artifacts}
        text = by['compile_input'].payload
        tir = tir_model(by['tir'].payload)
        maca = maca_model(text)
        llvm = llvm_module(by['llvm'].payload, maca['symbol'])
        result = check_sources(by, tir, maca, llvm, 'matrix')
        self.assertEqual(result['storage_dtype'], 'bfloat16')
        self.assertEqual(result['llvm_mma_symbol'], 'llvm.mxc.mma.f32.16x16x2bf16')

        bad_sources = (
            text.replace('bfloat16x4_vec', 'float16x4', 1),
            text.replace('__float22bfloat162_rn', '__float22half2_rn', 1),
            text.replace('__builtin_mxc_mma_16x16x16bf16', '__builtin_mxc_mma_16x16x16f16', 1),
        )
        for bad in bad_sources:
            mutated = dict(by)
            mutated['compile_input'] = replace(by['compile_input'], payload=bad)
            with self.assertRaises(ValueError):
                check_sources(mutated, tir, maca, llvm, 'matrix')

    def test_bf16_codec_covers_each_accumulator_lane_and_rejects_RNE_mutation(self):
        bundle, ir = self.bf16_bundles[0], self.irs[1]
        by = {a.role: a for a in bundle.artifacts}
        maca = maca_model(by['compile_input'].payload)
        native = [i for f in llvm_module(by['llvm'].payload, maca['symbol'])['reachable']
                  for i in f['instructions']]
        support = next(n for n in ir.nodes if n.native_support and n.native_support.kind == 'bf16_rn_round_pack')
        self.assertIn('8 source FP32 accumulator lanes', support.native_support.count_basis)
        receipt = check_bf16_codec(native, ir, 8)
        self.assertEqual(receipt['scalar_roots'], 8)
        self.assertEqual(receipt['packed_stores'], 2)
        self.assertTrue(all(sorted(slots) == [0, 16, 32, 48] for slots in receipt['slot_positions'].values()))

        mutations = (
            (lambda x: x['opcode'] == 'add' and '32767' in x['text'], '32767', '32766'),
            (lambda x: x['opcode'] == 'select' and '0x7FFFE00000000000' in x['text'],
             '0x7FFFE00000000000', '0x7FFFC00000000000'),
            (lambda x: x['opcode'] == 'and' and x['text'].rsplit(',', 1)[-1].strip() == '1',
             ', 1', ', 0'),
        )
        for predicate, old, new in mutations:
            changed = copy.deepcopy(native)
            index = next(i for i, item in enumerate(changed) if predicate(item))
            changed[index]['text'] = changed[index]['text'].replace(old, new, 1)
            with self.assertRaises(ValueError):
                check_bf16_codec(changed, ir, 8)


if __name__ == '__main__':
    unittest.main()
