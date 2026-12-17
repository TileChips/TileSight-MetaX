"""Complete public sqrtf macro is accepted; individual kindof is never guessed."""
import json,re,unittest
from copy import deepcopy
from test_m1 import ROOT,real_bundle
from tilesight.c500_prediction.compiler_frontend.contract_paths import CONTRACTS_DIR
from tilesight.c500_prediction.compiler_frontend.closed_sqrt import match_helpers,PATTERN
from tilesight.c500_prediction.compiler_frontend.parsers.static import llvm_module,maca_model
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig
from tilesight.c500_prediction.program_builder.api import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
class ClosedSqrtTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows['011_sqrt_'+s+'_'+d]) for s in ('s1','s2') for d in ('d1','d2')];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.text=cls.bundles[0].artifact('llvm').payload;cls.symbol=maca_model(cls.bundles[0].artifact('compile_input').payload)['symbol'];cls.native=llvm_module(cls.text,cls.symbol)['reachable'][0]
 def parse(self,text):return llvm_module(text,self.symbol)['reachable'][0]
 def rejected(self,text):
  self.assertNotEqual(text,self.text)
  with self.assertRaises(ValueError):match_helpers(self.parse(text))
 def test_four_actual_archives_all_gates(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertTrue(any(n.primitive_work for n in f.execution_ir.nodes),'native expansion work must remain present')
 def test_full_native_graph_matches(self):self.assertEqual(len(match_helpers(self.native)),4)
 def test_public_SDK_reference_matches_authored_graph(self):
  ref=json.loads((CONTRACTS_DIR / "public_sqrtf.json").read_text())['helper_function_text'];text='target triple = "mxc-metax-macahca"\n'+re.sub(r'^define.*?@mc_math_func_sqrtf', 'define protected metaxgpu_kernel float @sqrt_reference',ref);fn=llvm_module(text,'sqrt_reference')['reachable'][0];m=match_helpers(fn);self.assertEqual(len(m),1);self.assertEqual(len(m[0]['covered_ssa']),21)

 def test_kindof_mask_cannot_change(self):self.rejected(self.text.replace('i32 608','i32 504'))
 def test_scaling_constant_cannot_change(self):self.rejected(self.text.replace('0x41F0000000000000','0x41E0000000000000'))
 def test_result_rescale_cannot_change(self):self.rejected(self.text.replace('0x3EF0000000000000','0x3EE0000000000000'))
 def test_negative_predicate_cannot_change(self):self.rejected(self.text.replace('fcmp contract olt float','fcmp contract ogt float',1))
 def test_rounding_adjustment_cannot_change(self):
  covered={v for macro in match_helpers(self.native) for v in macro['covered_ssa']};ins=next(i for i in self.native['instructions'] if i['result'] in covered and ' = add nsw i32' in i['text']);self.rejected(self.text.replace(ins['text'],ins['text'].replace(' = add nsw i32',' = sub nsw i32'),1))
 def test_FMA_cannot_be_unfused(self):self.rejected(self.text.replace('@llvm.fma.f32','@llvm.fake_fma.f32'))
 def test_internal_value_escape_rejected(self):
  macro=match_helpers(self.native)[0];hidden=next(v for v in macro['covered_ssa'] if v!=macro['output']);i=next(i for i in self.native['instructions'] if i['result']==hidden);self.rejected(self.text.replace(i['text'],i['text']+'\n  %hidden_escape = freeze i32 %'+hidden,1))
 def test_uncovered_kindof_rejected(self):
  first=next(i for i in self.native['instructions'] if 'llvm.mxc.kindof.f32.i32' in i['callees']);line=first['text'];new=re.sub(r'^%[\w.$-]+ =','%uncovered_kind =',line);self.rejected(self.text.replace(line,line+'\n  '+new,1))
 def test_fast_math_claim_not_alpha_renaming(self):self.rejected(self.text.replace('fcmp contract olt float','fcmp nnan olt float',1))
