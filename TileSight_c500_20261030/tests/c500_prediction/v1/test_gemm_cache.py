"""Actual archived GEMM source and adversarial cache-channel checks (CPU only)."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import unittest
from dataclasses import asdict, replace
from tilesight import program_to_snapshot
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.gemm_cache import make_cache_plan
from tilesight.c500_prediction.compiler_frontend.gemm_cache_audit import audit_cache_sources, audit_cache_program
from tilesight.c500_prediction.program_builder.gemm_cache import export_cache_program
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
from tilesight.modeling.program.contract import Load, Store, Sequence, Loop, move_executed_bytes

R = Path('/data/c500/c500_learning')
B = R/'run/150Test_TS_predict_20261030/109_gemm/109_gemm_s1_d1/prediction_current'


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def mutate(program, fn):
    def visit(n):
        n = fn(n)
        if isinstance(n, Sequence):
            return replace(n, children=tuple(visit(c) for c in n.children))
        if isinstance(n, Loop):
            return replace(n, body=visit(n.body), prologue=visit(n.prologue), epilogue=visit(n.epilogue))
        return n
    return replace(program, launches=tuple(replace(l, body=visit(l.body)) for l in program.launches))


class GemmCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ir = decode(json.loads((B/'execution_ir.json').read_text()))
        cls.plan = make_cache_plan(cls.ir)
        cls.maca = (B/'static_evidence/evidence/compilation/compile_00/compile_input.maca').read_text()
        cls.old = module(B/'program.py', 'cache_test_original').build_program()
        cls.source = export_cache_program((B/'program.py').read_text(), cls.plan)
        cls.namespace = {}; exec(compile(cls.source, '<cache_example>', 'exec'), cls.namespace)
        cls.new = cls.namespace['build_program']()
        ts = Path(__import__('tilesight').__file__).resolve().parents[1]
        cls.arch, _ = module(ts/'tools/c500_profile.py', 'cache_test_canonical_loader').load_c500()

    def test_01_actual_vector_addresses_and_masks(self):
        p = audit_cache_sources(self.maca, self.ir, self.plan)
        self.assertEqual(p['status'], 'pass')
        self.assertEqual([a['unique_elements_per_request'] for a in p['accesses']], [4096, 2048, 2048])

    def test_02_only_access_and_tag_change(self):
        self.assertEqual(audit_cache_program(self.old, self.new, self.plan)['status'], 'pass')

    def test_03_all_three_global_operations_addressed(self):
        a = [s.op for s in self.new.op_sites() if isinstance(s.op, (Load, Store)) and 'global' in (s.op.source, s.op.destination)]
        self.assertEqual({o.access.tensor for o in a}, {'a', 'b', 'c'})
        self.assertEqual(sum(move_executed_bytes(o) for o in a), 16384)

    def test_04_default_configuration_unchanged(self):
        o, c = configuration(self.old, self.arch)
        expected = json.loads((B/'configuration.json').read_text())
        self.assertEqual(json.loads(json.dumps(asdict(o))), expected['options'])
        self.assertEqual(json.loads(json.dumps(asdict(c))), expected['context'])
        self.assertEqual(json.loads(json.dumps(vars(self.arch))), expected['architecture'])

    def test_05_opt_in_removes_only_global_overrides(self):
        old_o, old_c = configuration(self.old, self.arch); o, c = configuration(self.new, self.arch)
        self.assertEqual(replace(o, cache='none'), old_o)
        self.assertEqual(len(old_c.traffic_assumptions)-len(c.traffic_assumptions), 3)
        self.assertEqual(c.latency_table, old_c.latency_table)
        self.assertEqual(len(c.traffic_assumptions), 1)
        self.assertIn('matrix_contract__operand_phase', c.traffic_assumptions[0][0])
        self.assertEqual(c.traffic_assumptions[0], old_c.traffic_assumptions[2])

    def test_06_fixed_and_original_variant_equal(self):
        self.assertEqual(program_to_snapshot(self.new), program_to_snapshot(self.namespace['build_variant'](**self.namespace['ORIGINAL_PARAMETERS'])))
        with self.assertRaises(ValueError):
            self.namespace['build_variant'](grid=(67, 2, 1))

    def check_bad_plan(self, mutate_plan):
        p = copy.deepcopy(self.plan); mutate_plan(p)
        with self.assertRaises(ValueError):
            audit_cache_sources(self.maca, self.ir, p)

    def test_07_missing_k_axis_rejected(self):
        self.check_bad_plan(lambda p: p['accesses']['load_matrix_a'].update(work_axes=['by']))

    def test_08_wrong_reuse_axis_rejected(self):
        self.check_bad_plan(lambda p: p['accesses']['load_matrix_b'].update(work_axes=['by', 'k_loop']))

    def test_09_aliasing_a_b_rejected(self):
        self.check_bad_plan(lambda p: p['accesses']['load_matrix_b'].update(tensor='a'))

    def test_10_mask_rejected(self):
        self.check_bad_plan(lambda p: p['accesses']['load_matrix_a'].update(valid_shape=[32, 64]))

    def test_11_transaction_undercharge_rejected(self):
        self.check_bad_plan(lambda p: p['accesses']['load_matrix_a'].update(transaction_bytes=4096))

    def test_12_allocation_tuning_rejected(self):
        self.check_bad_plan(lambda p: p['accesses']['store_matrix'].update(allocation_bytes=8192))

    def test_13_stale_ir_pin_rejected(self):
        self.check_bad_plan(lambda p: p.update(source_ir_sha256='0'*64))

    def test_14_launch_domain_rejected(self):
        self.check_bad_plan(lambda p: p.update(grid=[65, 2, 1]))

    def test_15_changed_raw_address_rejected(self):
        with self.assertRaises(ValueError):
            audit_cache_sources(self.maca.replace('458752', '458753'), self.ir, self.plan)

    def test_16_unproved_source_mask_rejected(self):
        with self.assertRaises(ValueError):
            audit_cache_sources(self.maca.replace('if (((bool)1 & (bool)1))', 'if (threadIdx.x < 128)', 1), self.ir, self.plan)

    def test_17_non_cache_cost_change_rejected(self):
        bad = mutate(self.new, lambda n: replace(n, bytes=n.bytes+16) if isinstance(n, Load) and n.source=='smem' else n)
        with self.assertRaises(ValueError):
            audit_cache_program(self.old, bad, self.plan)

    def test_18_missing_access_rejected_by_config(self):
        bad = mutate(self.new, lambda n: replace(n, access=None, bytes=n.access.executed_bytes) if isinstance(n, Store) and n.destination=='global' else n)
        with self.assertRaises(ValueError):
            configuration(bad, self.arch)

    def test_19_unknown_opt_in_rejected(self):
        l = self.new.launches[0]; bad = replace(self.new, launches=(replace(l, metadata={**dict(l.metadata), 'cache_channel': 'unknown'}),))
        with self.assertRaises(ValueError):
            configuration(bad, self.arch)

    def test_20_duplicate_or_missing_global_sites_rejected(self):
        p = copy.deepcopy(self.plan); p['accesses'].pop('store_matrix')
        with self.assertRaises(ValueError):
            export_cache_program((B/'program.py').read_text(), p)
            # Export is construction-only; build must reject incomplete sites.
            ns = {}; exec(export_cache_program((B/'program.py').read_text(), p), ns); ns['build_program']()


if __name__ == '__main__':
    unittest.main()
