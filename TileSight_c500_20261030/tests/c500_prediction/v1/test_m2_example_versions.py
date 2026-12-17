import os,stat,tempfile,unittest
from pathlib import Path
from tilesight.c500_prediction.unified_workflow.example_versions import install
class ExampleVersionsTests(unittest.TestCase):
 def test_preserves_bytes_inode_mode_mtime(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.py';p.write_text('old');p.chmod(0o640);os.utime(p,ns=(1234567000000000,1234567000000000));before=p.stat();r=install(p,Path(d)/'history','new');old=Path(r['preserved_path']);after=old.stat();self.assertEqual(old.read_text(),'old');self.assertEqual((after.st_ino,after.st_dev,after.st_mode,after.st_mtime_ns),(before.st_ino,before.st_dev,before.st_mode,before.st_mtime_ns));self.assertNotEqual(p.stat().st_ino,before.st_ino);self.assertEqual(p.read_text(),'new')
 def test_same_export_does_not_touch_inode(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.py';p.write_text('same');before=p.stat();self.assertIsNone(install(p,Path(d)/'history','same'));self.assertEqual(p.stat().st_ino,before.st_ino)
 def test_history_collision_rejected(self):
  import hashlib
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.py';p.write_text('old');h=Path(d)/'history';h.mkdir();(h/('example.'+hashlib.sha256(b'old').hexdigest()+'.py')).write_text('old')
   with self.assertRaises(ValueError):install(p,h,'new')
   self.assertEqual(p.read_text(),'old')
