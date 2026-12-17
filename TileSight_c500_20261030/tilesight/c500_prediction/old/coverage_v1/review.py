"""Evidence-to-snapshot review. Never calls any Program builder/constructor adapter."""
import ast,math,json,collections
from .common import *
from .policy import all_ops

def audit(base):
 source=base/'source';snap=read(base/'Program.snapshot.json');tir=source/'evidence/compilation/jit_00/tir.py';tree=ast.parse(tir.read_text());sites=collections.defaultdict(set)
 for n in ast.walk(tree):
  if hasattr(n,'lineno'):sites[(n.lineno,n.col_offset)].add(ast.unparse(n))
 support=read(base/'model_support.json')
 # All AST forms sharing a source coordinate are retained (Assign vs target Name).
 result={'case':read(base/'admission_review.json')['case'],'snapshot_sha256':sha(base/'Program.snapshot.json'),'TIR_sha256':sha(tir),'independent_of_builder':True,'physical_cost_verified':False}
 if support['adapter']=='frozen-candidate-reuse':
  if (source/'source_expression_DAG.json').exists():
   from ..stage2b_v1.review import audit as independent,numeric
   s=read(source/'builder_input.json');r=independent(source,s,snap,read(source/'source_execution_graph.json'));num=numeric(source,s,snap);result.update(symbolic=r['status'],numerical=num,work=r['dynamic_work'],scope=r['proof_scope'])
  elif (source/'independent_audit.json').exists():
   r=read(source/'independent_audit.json');assert r['status'].startswith('PASS');result.update(symbolic='retained_hash_matched_R1_independent_evidence',work='retained_R1_dynamic_work',scope='raw-bit ordered compare/select; new pricing is an explicit independent assumption')
  else:result.update(symbolic='retained_dense_MMA_structure',work='actual tile m,n,k and K source loop; positive sync proxy',scope='bounded dense contraction/reference receipts retained, not full fragment numeric execution')
 else:
  model=read(base/'source_execution_model.json');assert model['source_TIR_sha256']==sha(tir)
  launch=snap['launches'][0];resources=model['resources'];assert launch['threads']==resources['threads'],'wrong threads';assert math.prod(a['extent'] for a in launch['work_axes'])==math.prod(resources.get(k,1) for k in ('grid_x','grid_y','grid_z')),'wrong actual grid'
  events={e['id']:e for e in model['events']};ops={o['op_id']:o for o in all_ops(snap)}
  for ident,e in events.items():
   assert e['expression'] in sites[(e['line'],e['column'])],'source expression drift'
   assert ident in ops,'missing actual source stage'
   op=ops[ident]
   expectedreads={'dependency_'+x for x in e['reads']+e['writes']}
   assert set(op['reads'])==expectedreads,'wrong dependency edges'
   if e['kind'] in ('load','store'):
    assert op['type']==e['kind'].capitalize();assert op['access'] is None;assert op['bytes']==e['bytes'];assert op['metadata']['real_tensor_identity']==e['access']['buffer'];assert json.loads(op['metadata']['native_access_expression'])==e['access'];assert json.loads(op['metadata']['real_tensor_schema'])==model['buffers'][e['access']['buffer']]
   elif e['kind']=='compute':
    assert op['type']=='Compute';spec=op['spec'];assert spec['attrs']['source_expression']==e['expression'];assert json.loads(spec['attrs']['source_stage_json'])==e;actual=spec['operations'];expected=[w for w in e['work'] if w['op_class']!='shuffle']
    if expected:
     assert len(actual)==len(expected),'wrong scalar count list'
     for w,q in zip(actual,expected):
      assert (w['op_class'],w['count'],w['engine'])==(q['op_class'],q['count'],q['engine']),'wrong operation/dynamic work'
      assert w['dtype']==(q['dtype'] if q['dtype'] not in ('int16','uint16','uint32','uint64') else 'int32'),'wrong pricing normalization'
      assert w['attrs']['issue_unit']==('sfu_op' if q['engine']=='sfu' else 'cuda_instruction'),'wrong unit'
      if q.get('arithmetic_role')!='data':assert w['semantic_flops_per_op']==0,'index/control counted as data FLOPs'
   elif e['kind']=='gemm':
    spec=op['spec'];assert [spec[k] for k in ('m','n','k')]==e['mnk'];assert spec['batch']==e['dynamic_multiplier_per_CTA'];assert spec['a_storage_dtype']==e['a_dtype'];assert spec['b_storage_dtype']==e['b_dtype'];assert spec['accumulation_dtype']=='fp32'
   elif e['kind']=='sync':assert op['type']=='Sync'
  result.update(symbolic='PASS_source_expression_buffer_and_dependency_mapping',work='PASS_source_stage_work_units_no_placeholder_move_compute_double_count',source_events=len(events),Program_operations=len(ops),scope='typed source-stage/count policy and exact source expressions; branches/source work are registry assumptions, not final SSA or device bits',numerical='retained bounded source CPU/reference receipts; full macro graph numeric execution not claimed')
 result['status']='PASS_basic_evidence_to_Program_with_declared_assumptions';return result
