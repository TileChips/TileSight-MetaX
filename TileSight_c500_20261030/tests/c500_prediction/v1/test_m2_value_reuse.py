"""No persistent acceptance bypass: pure same-process exact-input reuse only."""
import unittest
from dataclasses import replace
from tilesight.c500_prediction.compiler_frontend import rich_audit as A
from fixtures import scan_fixture
class ValueReuseTests(unittest.TestCase):
 def setUp(self):
  self.saved=(A._BOUNDED_CACHE_CONTEXT,dict(A._BOUNDED_CACHE),dict(A._BOUNDED_CACHE_STATS));A.configure_bounded_cache('a'*64);A._BOUNDED_CACHE.clear();A._BOUNDED_CACHE_STATS.update(hits=0,misses=0);self.ir=scan_fixture()
 def tearDown(self):A._BOUNDED_CACHE_CONTEXT=self.saved[0];A._BOUNDED_CACHE.clear();A._BOUNDED_CACHE.update(self.saved[1]);A._BOUNDED_CACHE_STATS.clear();A._BOUNDED_CACHE_STATS.update(self.saved[2])
 def test_exact_IR_args_function_epoch_hit(self):
  calls=[]
  def f(ir,n):calls.append(n);return {'status':'pass','n':n}
  self.assertEqual(A.bounded(f,self.ir,7),A.bounded(f,self.ir,7));self.assertEqual(calls,[7]);self.assertEqual(A.bounded_cache_stats()['hits'],1)
 def test_changed_IR_misses(self):
  calls=[]
  def f(ir):calls.append(ir.case_id);return {'status':'pass'}
  A.bounded(f,self.ir);A.bounded(f,replace(self.ir,case_id='other'));self.assertEqual(len(calls),2)
 def test_changed_arguments_miss(self):
  calls=[]
  def f(ir,n):calls.append(n);return {'status':'pass'}
  A.bounded(f,self.ir,1);A.bounded(f,self.ir,2);self.assertEqual(calls,[1,2])
 def test_changed_dependency_epoch_misses(self):
  calls=[]
  def f(ir):calls.append(1);return {'status':'pass'}
  A.bounded(f,self.ir);A.configure_bounded_cache('b'*64);A.bounded(f,self.ir);self.assertEqual(len(calls),2)
 def test_same_named_other_function_misses(self):
  def make(value):
   def f(ir):return {'status':'pass','value':value}
   return f
  self.assertEqual(A.bounded(make(1),self.ir)['value'],1);self.assertEqual(A.bounded(make(2),self.ir)['value'],2)
 def test_returned_mutation_cannot_poison_cache(self):
  def f(ir):return {'status':'pass','rows':[1,2]}
  r=A.bounded(f,self.ir);r['rows'].append(9);self.assertEqual(A.bounded(f,self.ir)['rows'],[1,2]);r=A.bounded(f,self.ir);r['rows'].append(8);self.assertEqual(A.bounded(f,self.ir)['rows'],[1,2])
 def test_partial_never_cached_as_acceptance(self):
  calls=[]
  def f(ir):calls.append(1);return {'status':'partial'}
  A.bounded(f,self.ir);A.bounded(f,self.ir);self.assertEqual(len(calls),2);self.assertEqual(A.bounded_cache_stats()['entries'],0)
 def test_exception_never_cached(self):
  calls=[]
  def f(ir):calls.append(1);raise ValueError('missing proof')
  for _ in range(2):
   with self.assertRaises(ValueError):A.bounded(f,self.ir)
  self.assertEqual(len(calls),2)
 def test_rejects_unknown_dependency_pin(self):
  with self.assertRaises(ValueError):A.configure_bounded_cache('current')
 def test_separately_parsed_identical_AST_reuses(self):
  import ast
  calls=[]
  def f(ir,tree):calls.append(ast.dump(tree));return {'status':'pass'}
  A.bounded(f,self.ir,ast.parse('x = a + b'));A.bounded(f,self.ir,ast.parse('x = a + b'));self.assertEqual(len(calls),1)
 def test_changed_AST_math_misses(self):
  import ast
  calls=[]
  def f(ir,tree):calls.append(ast.dump(tree));return {'status':'pass'}
  A.bounded(f,self.ir,ast.parse('x = a + b'));A.bounded(f,self.ir,ast.parse('x = a - b'));self.assertEqual(len(calls),2)
 def test_AST_locations_not_discarded(self):
  import ast
  calls=[]
  def f(ir,tree):calls.append(1);return {'status':'pass'}
  A.bounded(f,self.ir,ast.parse('x = a + b'));A.bounded(f,self.ir,ast.parse('\nx = a + b'));self.assertEqual(len(calls),2)
 def test_matrix_context_includes_threads_and_all_fields(self):
  calls=[]
  def f(ir,t,m,source):calls.append(m['threads']);return {'status':'pass'}
  A.bounded(f,self.ir,{'buffers':{}},{'loops':[],'threads':128},'');A.bounded(f,self.ir,{'buffers':{}},{'loops':[],'threads':256},'');self.assertEqual(calls,[128,256])
 def test_opaque_same_repr_cannot_reuse(self):
  calls=[]
  class Opaque:
   def __init__(self,v):self.value=v
   def __repr__(self):return 'identical'
  def f(ir,o):calls.append(o.value);return {'status':'pass'}
  A.bounded(f,self.ir,Opaque(1));A.bounded(f,self.ir,Opaque(2));self.assertEqual(calls,[1,2]);self.assertEqual(A.bounded_cache_stats()['entries'],0)
 def test_float_signed_zero_misses(self):
  calls=[]
  def f(ir,v):calls.append(v);return {'status':'pass'}
  A.bounded(f,self.ir,0.);A.bounded(f,self.ir,-0.);self.assertEqual(len(calls),2)
 def test_list_and_tuple_types_do_not_alias(self):
  calls=[]
  def f(ir,v):calls.append(type(v));return {'status':'pass'}
  A.bounded(f,self.ir,[1,2]);A.bounded(f,self.ir,(1,2));self.assertEqual(calls,[list,tuple])
 def test_no_dependency_epoch_no_reuse(self):
  calls=[];A._BOUNDED_CACHE_CONTEXT=None
  def f(ir,v):calls.append(v);return {'status':'pass'}
  A.bounded(f,self.ir,1);A.bounded(f,self.ir,1);self.assertEqual(calls,[1,1]);self.assertEqual(A.bounded_cache_stats()['entries'],0)
 def test_actual_matrix_tag_cannot_drop_threads(self):
  from unittest.mock import patch
  calls=[]
  def f(ir,t,m,source):calls.append(m['threads']);return {'status':'pass'}
  with patch.object(A,'check_matrix',f):
   A.bounded(f,self.ir,{'buffers':{}},{'loops':[],'threads':128},'source');A.bounded(f,self.ir,{'buffers':{}},{'loops':[],'threads':256},'source')
  self.assertEqual(calls,[128,256])
