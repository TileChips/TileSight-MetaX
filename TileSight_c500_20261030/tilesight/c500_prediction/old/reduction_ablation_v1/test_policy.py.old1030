import subprocess,sys,tempfile,unittest
from pathlib import Path
from tilesight import Context
from tilesight.modeling.program.options import LatencyEntry,LatencyTable
from .policy import VARIANTS,apply_variant

def context():
    entries=(LatencyEntry(arch='*',kind='sync',latency=16.000488,unit='cycle',measured_quantity='completion_latency'),
             LatencyEntry(arch='*',kind='compute',latency=1,unit='cycle',measured_quantity='completion_latency'),
             LatencyEntry(arch='*',kind='load',source='smem',destination='register',latency=60,unit='cycle',measured_quantity='completion_latency'),
             LatencyEntry(arch='*',kind='store',destination='smem',latency=1,unit='cycle',measured_quantity='completion_latency'))
    return Context(latency_table=LatencyTable(entries),max_util=(('ddr',.75),),residency_overrides=(('test',1),))

class DeletionOnly(unittest.TestCase):
    def test_orthogonal_deletions(self):
        c=context()
        expected={'baseline':4,'drop_smem60':3,'drop_compute1':3,'drop_both':2,'drop_both_and_store1':1}
        for name in VARIANTS:
            n,proof=apply_variant(c,name)
            self.assertEqual(len(n.latency_table.entries),expected[name])
            self.assertEqual(n.max_util,c.max_util);self.assertEqual(n.residency_overrides,c.residency_overrides)
            self.assertTrue(all(e in c.latency_table.entries for e in n.latency_table.entries))
            self.assertIn(c.latency_table.entries[0],n.latency_table.entries)
        self.assertEqual(c.latency_table.entries,context().latency_table.entries)

    def test_primary_both_preserves_separate_store_floor(self):
        n,_=apply_variant(context(),'drop_both')
        self.assertEqual([e.kind for e in n.latency_table.entries],['sync','store'])
        clocks={'sm':1.125e9}
        self.assertEqual(n.latency_table.lookup({'kind':'compute'},clocks),(0.0,None))
        self.assertEqual(n.latency_table.lookup({'kind':'load','source':'smem','destination':'register'},clocks),(0.0,None))
        self.assertAlmostEqual(n.latency_table.lookup({'kind':'store','destination':'smem'},clocks)[0],1/1.125e9)

    def test_ambiguous_or_wrong_source_table_rejected(self):
        from dataclasses import replace
        c=context()
        for entries in [c.latency_table.entries+(c.latency_table.entries[1],),
                        tuple(replace(e,latency=2) if e.kind=='compute' else e for e in c.latency_table.entries)]:
            with self.assertRaises(ValueError):apply_variant(replace(c,latency_table=LatencyTable(entries)),'drop_both')
        with self.assertRaises(ValueError):apply_variant(c,'choose_best_APE')

    def test_guard_denies_targets_before_comparison(self):
        code=Path(__file__).resolve().parents[3]
        script='''import sys,tempfile
sys.path.insert(0,sys.argv[1])
from tilesight.c500_prediction.reduction_ablation_v1.guard import install
e=install()
for f in ('result.json','samples.csv','mcpti_activity.json','comparison/summary.json','measurement_evidence/data.json'):
 try:open('/tmp/'+f)
 except PermissionError:pass
 else:raise AssertionError(f)
assert e['forbidden_attempts']==5
'''
        p=subprocess.run([sys.executable,'-c',script,str(code)],text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)

if __name__=='__main__':unittest.main()
