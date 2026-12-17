"""Direction 2 coverage for the C500 table and the TS scheduler input."""

from copy import copy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools.c500_bandwidth_util import DEFAULT_BANDWIDTH_TABLE, load_bandwidth_table
from tools.c500_profile import load_c500


class C500BandwidthUtilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arch, _ = load_c500()
        import tilesight

        cls.ts = tilesight
        cls.table = load_bandwidth_table()
        cls.payload = json.loads(DEFAULT_BANDWIDTH_TABLE.read_text())
        cls.rows = {
            (row["active_AP"], row["threads_per_CTA"]): row for row in cls.payload["groups"]
        }
        cls.options = tilesight.Options(
            cache="none", missing_traffic_policy="assume_miss", resident_sharing="equal_share"
        )

    def explicit_context(self, context, arch, active_sms, threads):
        row = self.rows[active_sms, threads]
        media_caps = {
            "ddr": row["DDR_GBps"] * 1e9 / arch.ddr_bandwidth,
            "l2": row["L2_hot_GBps"] * 1e9 / arch.l2_bandwidth,
        }
        return replace(context, max_util={**dict(context.max_util), **media_caps})

    def launch(self, name, work_units, threads):
        return self.ts.Launch(
            name,
            self.ts.Load("read", "global", "smem", "unbound", bytes=4096, actor="reader"),
            (self.ts.WorkAxis("cta", work_units),),
            threads=threads,
        )

    def test_total_throughput_uses_supplied_arch_and_preserves_context(self):
        arch = SimpleNamespace(ddr_bandwidth=2e12, l2_bandwidth=5e12)
        context = self.ts.Context(
            max_util={"ddr": 0.5, "l2": 0.6, "smem": 0.7},
            clock_overrides={"sm": 1e9},
            engine_throughput_bytes_per_s={"tma": 5e10},
            residency_overrides={"main": 2},
            label="explicit",
        )
        for threads in (128, 256):
            with self.subTest(threads=threads):
                calibrated = self.table.apply(context, arch, active_sms=49, threads_per_cta=threads)
                self.assertEqual(calibrated, self.explicit_context(context, arch, 49, threads))
        self.assertEqual(dict(context.max_util), {"ddr": 0.5, "l2": 0.6, "smem": 0.7})

    def test_loader_requires_certified_unique_keys_and_positive_throughput(self):
        row = self.rows[4, 128]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "table.json"
            for groups in ([row, row], [{**row, "DDR_GBps": 0}], [{**row, "status": "incomplete"}]):
                with self.subTest(groups=groups):
                    path.write_text(json.dumps({**self.payload, "groups": groups}))
                    with self.assertRaises(ValueError):
                        load_bandwidth_table(path)

    def test_scheduler_applies_lookup_before_pricing_using_active_sms(self):
        program = self.ts.Program((self.launch("main", 8, 128),))
        context = self.ts.Context(residency_overrides={"main": 2}, max_util={"ddr": 0.5, "smem": 0.7})
        manual = self.ts.analyze(
            program, self.arch, options=self.options,
            context=self.explicit_context(context, self.arch, 4, 128),
        )
        automatic = self.ts.analyze(
            program, self.arch, options=self.options, context=context,
            context_for_launch=self.table.context_for_launch,
        )
        launch = automatic.launch("main")
        self.assertEqual((launch.work_units, launch.active_sms, launch.residency), (8, 4, 2))
        self.assertEqual(automatic.to_snapshot(), manual.to_snapshot())
        group = automatic.op("main/read").cost_groups[0]
        for level, total_gbps, traffic in (
            ("ddr", self.rows[4, 128]["DDR_GBps"], group.traffic_per_execution.ddr_read_bytes),
            ("l2", self.rows[4, 128]["L2_hot_GBps"], group.traffic_per_execution.l2_read_request_bytes),
        ):
            expected = traffic / (total_gbps * 1e9 / (launch.active_sms * launch.residency))
            self.assertAlmostEqual(dict(group.service_s)[level] / expected, 1.0, places=13)

    def test_each_launch_uses_its_own_threads_at_the_same_active_sms(self):
        launches = (self.launch("first", 4, 128), self.launch("second", 4, 256))
        context = self.ts.Context(max_util={"smem": 0.7})
        result = self.ts.analyze(
            self.ts.Program(launches), self.arch, options=self.options, context=context,
            context_for_launch=self.table.context_for_launch,
        )
        self.assertIn("launch_contexts", dict(result.diagnostics.provenance))
        for launch in launches:
            expected = self.ts.analyze(
                self.ts.Program((launch,)), self.arch, options=self.options,
                context=self.explicit_context(context, self.arch, 4, launch.threads),
            )
            self.assertEqual(result.launch(launch.name), expected.launch(launch.name))
            op_name = f"{launch.name}/read"
            self.assertEqual(result.op(op_name).cost_groups, expected.op(op_name).cost_groups)

    def test_tail_costing_inherits_launch_budget_and_uses_tail_active_sms(self):
        arch = copy(self.arch)
        arch.sm_count = 8
        program = self.ts.Program((self.launch("main", 11, 128),))
        options = replace(self.options, tail_policy="tail_active_sms")
        context = self.ts.Context()
        manual = self.ts.analyze(
            program, arch, options=options, context=self.explicit_context(context, arch, 8, 128)
        )
        automatic = self.ts.analyze(
            program, arch, options=options, context=context,
            context_for_launch=self.table.context_for_launch,
        )
        self.assertEqual(automatic.launch("main").tail_work_units, 3)
        self.assertEqual(automatic.to_snapshot(), manual.to_snapshot())
        groups = {group.key.wave_kind: group for group in automatic.op("main/read").cost_groups}
        tail_service = dict(groups["tail"].service_s)["ddr"]
        full_service = dict(groups["full"].service_s)["ddr"]
        self.assertAlmostEqual(tail_service / full_service, 3 / 8, places=13)

    def test_sparse_table_is_opt_in_and_requires_an_exact_match(self):
        program = self.ts.Program((self.launch("main", 3, 128),))
        result = self.ts.analyze(program, self.arch, options=self.options)
        self.assertEqual(result.launch("main").active_sms, 3)
        self.assertNotIn("launch_contexts", dict(result.diagnostics.provenance))
        with self.assertRaises(KeyError):
            self.ts.analyze(
                program, self.arch, options=self.options, context_for_launch=self.table.context_for_launch
            )


if __name__ == "__main__":
    unittest.main()
