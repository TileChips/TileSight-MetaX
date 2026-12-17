import unittest
from official_probes import run_probes
PROBE_RESULTS=[]
class OfficialTests(unittest.TestCase):
    def test_official_cpu_contract_probes(self):
        PROBE_RESULTS.extend(run_probes());self.assertEqual(len(PROBE_RESULTS),7);self.assertTrue(all(x["status"]=="pass" for x in PROBE_RESULTS))
