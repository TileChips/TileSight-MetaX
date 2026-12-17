"""New staging cannot overwrite or escape; readonly CPU guard is unchanged."""
import json,uuid,unittest
from pathlib import Path
from test_m1 import ROOT
from tilesight.c500_prediction.unified_workflow.m1 import create
class PreparationStagingTests(unittest.TestCase):
 def test_staging_must_stay_in_unique_campaign_attempt(self):
  cam=ROOT/'run/ts_c500_v1_m2_full_20261104_04910626';row=json.loads((cam/'case_selection.json').read_text())['cases'][0];name='staging_contract_'+uuid.uuid4().hex+'.json';(cam/name).write_text(json.dumps({'cases':[row]}));attempt='test_'+uuid.uuid4().hex
  with self.assertRaisesRegex(ValueError,'staging must stay'):create(ROOT,cam,'v1_m2_staging_contract',selection_name=name,attempt_id=attempt,staging_root=Path('/tmp')/attempt)
 def test_staging_name_must_match_attempt(self):
  cam=ROOT/'run/ts_c500_v1_m2_full_20261104_04910626';row=json.loads((cam/'case_selection.json').read_text())['cases'][0];name='staging_contract_'+uuid.uuid4().hex+'.json';(cam/name).write_text(json.dumps({'cases':[row]}));attempt='test_'+uuid.uuid4().hex
  with self.assertRaisesRegex(ValueError,'staging must stay'):create(ROOT,cam,'v1_m2_staging_contract',selection_name=name,attempt_id=attempt,staging_root=cam/'prepared_staging'/('wrong_'+attempt))
