"""Import compatibility for C500 frontend development and frozen V1 callers."""
from importlib import import_module
from pathlib import Path
import unittest


class FrontendLayoutTests(unittest.TestCase):
    def test_shared_module_identities(self):
        base = 'tilesight.c500_prediction.'
        for name in ('compiler_frontend.api', 'execution_ir.schema', 'program_builder.api',
                     'unified_workflow.api', 'compiler_frontend.parsers.static'):
            with self.subTest(name=name):
                new = import_module(base + 'frontend_for_c500.' + name)
                self.assertIs(new, import_module(base + name))
                self.assertIn('frontend_for_c500', Path(new.__file__).parts)

    def test_contract_root(self):
        from tilesight.c500_prediction.frontend_for_c500.compiler_frontend.contract_paths import CONTRACTS_DIR
        root = Path(__file__).resolve().parents[4]
        self.assertEqual(CONTRACTS_DIR, root / 'Tilesight_c500_compiler_frontend' / 'contracts')
