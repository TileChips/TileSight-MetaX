"""Admission, failure isolation and CPU-only replay boundary regression tests."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tilesight.c500_prediction.reduction_v2 import worker


class Boundaries(unittest.TestCase):
    def test_exact20_admission(self):
        self.assertEqual(len(set(worker.ADMITTED)), 20)
        for case in ('001_add_s1_d1', '118_gemm_fp8_s1_d1', '063_reduce_prod_s3_d1'):
            with self.assertRaisesRegex(ValueError, 'outside authorized20'):
                worker.family(case)

    def test_external_sha_mandatory_before_any_source_access(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base/'input_freeze.json').write_text('{}')
            for anchor in (None, '0'*64):
                with self.assertRaisesRegex(ValueError, 'external input SHA'):
                    worker.validate(base, anchor)

    def test_failure_cannot_consume_previous_result(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base/'input_freeze.json').write_text('{}')
            old = base/'old_success'; old.mkdir()
            (old/'prediction.json').write_text('{"kernel_body_us": 1}')
            with self.assertRaisesRegex(ValueError, 'fresh external output'):
                worker.predict(base, old, '0'*64, {})
            self.assertEqual(json.loads((old/'prediction.json').read_text())['kernel_body_us'], 1)
            with self.assertRaisesRegex(ValueError, 'external input SHA'):
                worker.predict(base, Path(directory).parent/'unused_output', '0'*64, {})

    def test_guard_blocks_target_timing_and_original_roots(self):
        script = '''import sys,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from tilesight.c500_prediction.reduction_v2.guard import install
with tempfile.TemporaryDirectory() as d:
 e=install([d+'/original'])
 for f in ('result.json','samples.csv','params.pkl','executable.so','original/file'):
  try:open(d+'/'+f,'rb')
  except PermissionError:pass
  else:raise AssertionError(f)
 assert e['forbidden_timing_files_attempts']==4
 print('PASS')
'''
        result = subprocess.run([sys.executable, '-c', script, str(ROOT)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('PASS', result.stdout)


if __name__ == '__main__':
    unittest.main()
