"""Independent evidence-to-Program graph/count review. NEVER calls builder/plan."""
import ast,collections,re
from .common import operations
from tilesight import program_from_snapshot,program_to_snapshot

def expected_expression(e):
 d=e['dtype'];leaf=lambda n:('load',n,d);c=lambda x,t:('convert',t,x);x=leaf('x');zero=('literal',d,0)
 if e['kind']=='add':return ('add',d,leaf('a'),leaf('b')) if d=='fp16' else c(('add','fp32',c(leaf('a'),'fp32'),c(leaf('b'),'fp32')),d)
 if e['kind']=='relu':
  comparison=('ordered_gt',x,('literal','fp16',0)) if d=='fp16' else ('ordered_gt',c(x,'fp32'),c(zero,'fp32'))
  return ('raw_select',comparison,x,zero)
 return c((e['kind'],'fp32',c(x,'fp32')),d)

def independent_audit(snapshot,e):
 if e['broadcast']:raise ValueError('blocked_address: no complete candidate can be certified')
 p=program_from_snapshot(snapshot);assert program_to_snapshot(p)==snapshot
 launch=snapshot['launches'][0];assert len(snapshot['launches'])==1 and launch['threads']==e['threads'];assert launch['work_axes']==[{'name':'bx','extent':e['grid']}]
 assert not any(x.get('type') in ['Loop','Pipeline'] for x in _dicts(snapshot)), 'aggregate tile must not duplicate thread loop'
 env={};mapping=[];counts=collections.Counter();load_names=[];out=None
 def ssa_refs(ids):return [x for x in e['ssa'] if x['id'] in ids]
 for op in operations(snapshot):
  if op['type']=='Load':
   a=op['access'];tensor=a['tensor'];assert tensor in ('a','b') if e['kind']=='add' else tensor=='x';load_names.append(tensor)
   assert a['tile_shape']==[e['tile']] and a['tensor_shape']==[e['N']] and a['index_map']=={'kind':'projection','work_axes':['bx']}
   env[op['writes'][0]]=('load',tensor,e['dtype']);refs=[v for v in e['ssa'] if v['text'].startswith('load ') and e['SSA_origins'].get(v['id'])==[tensor]];role='global_load';amount=e['tile'];tir_expr=tensor
  elif op['type']=='Store':
   assert out is None;assert op['access']['tensor']=='y' and op['access']['tile_shape']==[e['tile']] and op['access']['tensor_shape']==[e['N']];assert op['access']['index_map']=={'kind':'projection','work_axes':['bx']}
   out=env[op['reads'][0]];refs=e['stores'];role='global_store';amount=e['tile'];tir_expr='store '+e['store']['value']['target']
  elif op['type']=='Compute':
   spec=op['spec'];w=spec['operations'];assert len(w)==1;w=w[0];attr=spec['attrs'];cls=w['op_class'];d=spec['result']['storage_dtype'] if 'storage_dtype' in spec['result'] else spec['result']['dtype'];names=[x['name'] for x in spec['operands']] if op['reads'] else []
   assert set(names)==set(op['reads']);ins=[env[n] for n in names];assert op['writes']==[spec['result']['name']];refs=[]
   if cls=='convert':
    if not ins:
     assert attr['constant']==0 and d=='bf16' and e['zero_sharing'];expr=('literal',d,0);refs=[e['zero_sharing']['zero_definition']];role='shared_zero_conversion';amount=e['zero_sharing']['zero_dynamic_per_CTA'];tir_expr='T.bfloat16(0.0)'
    else:
     assert len(ins)==1;expr=('convert',d,ins[0])
     if ins[0][0]=='literal':
      assert e['zero_sharing'];refs=[e['zero_sharing']['zero_promote_definition']];amount=e['zero_sharing']['zero_promote_dynamic_per_CTA'];role='shared_zero_promotion';tir_expr='zero comparison promotion'
     elif ins[0][0]=='load':
      tensor=ins[0][1];refs=[v for v in e['promotes'] if e['SSA_origins'][v['id']]==[tensor]];amount=len(refs)*e['threads'];role='input_promotion';tir_expr='load '+tensor+' -> FP32'
     else:refs=e['rounders'];amount=len(refs)*e['threads'];role='output_rounding';tir_expr='round into '+e['dtype']
    assert w['dtype']=='fp32' and w['engine']=='cuda'
   elif cls in ['add','sqrt','exp','log']:
    assert cls==e['kind'];assert len(ins)==(2 if cls=='add' else 1);expr=tuple([cls,spec['compute_dtype']]+ins);amount=e['tile'];refs=e['math'];role='logical_math';tir_expr=e['store']['value']['rhs']
    assert w['dtype']==('fp16' if cls=='add' and e['dtype']=='fp16' else 'fp32');assert w['engine']==('cuda' if cls=='add' else 'sfu')
   elif cls=='compare':
    assert e['kind']=='relu' and attr['predicate']=='ordered_gt';right=ins[attr['right_input']] if attr['right_input'] is not None else ('literal',e['dtype'],attr['right_literal']);expr=('ordered_gt',ins[attr['left_input']],right);amount=len(e['comparisons'])*e['threads'];refs=e['comparisons'];role='ordered_compare';tir_expr='x > positive zero'
    assert spec['compute_dtype']==w['dtype']==('fp16' if e['dtype']=='fp16' else 'fp32')
   elif cls=='select':
    assert e['kind']=='relu' and attr['execution']=='raw_bits_select';false=ins[attr['false_input']] if attr['false_input'] is not None else ('literal',e['dtype'],attr['false_literal_bits']);expr=('raw_select',ins[attr['predicate_input']],ins[attr['true_input']],false);amount=len(e['selects'])*e['threads'];refs=e['selects'];role='original_bits_selection';tir_expr=e['store']['value']['rhs']
    assert spec['compute_dtype']==e['dtype'] and w['dtype']=='int32';assert w['attrs']['pricing_mapping']=='unvalidated_int32_proxy_not_LLVM_or_hardware_type'
   else:raise ValueError('unsupported Program semantic class '+cls)
   assert amount>0 and w['count']==amount,('independent work count',op['op_id'],amount,w['count'])
   assert w['attrs']['issue_unit']==('sfu_op' if w['engine']=='sfu' else 'cuda_instruction');assert w['semantic_flops_per_op']==(1 if cls=='add' else 0);assert w['issue_equivalent_flops_per_op']==1
   env[spec['result']['name']]=expr;counts[(role,cls)]+=amount
  else:raise ValueError('unexpected communication or primitive')
  assert refs,('missing target SSA mapping',op['op_id'])
  sites=[site for site in e['expression_sites'] if site['category']=='data_expression']
  relevant=[site for site in sites if (role=='ordered_compare' and site['AST_type']=='Compare') or (role=='original_bits_selection' and site['expression'].startswith('T.if_then_else')) or (role.startswith('shared_zero') and site['expression'].startswith('T.bfloat16(0')) or (role=='input_promotion' and site['AST_type']=='Subscript' and site['expression'].startswith(tensor+'_reg[')) or (role=='logical_math' and (site['AST_type']=='BinOp' if e['kind']=='add' else site['expression'].startswith('T.'+{'log':'__log'}.get(e['kind'],e['kind'])+'('))) or (role=='output_rounding' and site['expression'].startswith("T.Cast('"+('float16' if e['dtype']=='fp16' else 'bfloat16')+"'"))]
  mapping.append({'TIR_subexpression_spans':relevant,'conversion_scope':'explicit TIR Cast or implicit storage/lowering conversion supported by the listed SSA; not physical instruction count','Program_node':op['op_id'],'role':role,'TIR_expression':tir_expr,'TIR_source':e['store']['source'],'TIR_line':e['store']['line'],'target_SSA':refs,'SSA_dependencies':{r.get('id','store'):r.get('uses',[]) for r in refs},'dynamic_per_CTA':amount,'dynamic_whole_launch':amount*e['grid'],'count_derivation':'TIR parallel product checked against live straight-line target SSA scalar lane count; shared definitions counted once per thread','physical_instruction_cost':'not verified'})
 # Independently validate the entire candidate cost graph, including unused nodes.
 ops=operations(snapshot);writer={w:o for o in ops for w in o['writes']};live=set()
 def follow(var):
  node=writer[var]
  if node['op_id'] in live:return
  live.add(node['op_id'])
  for operand in node['reads']:follow(operand)
 for node in ops:
  if node['type']=='Store':
   for var in node['reads']:follow(var)
 assert all(o['op_id'] in live for o in ops if o['type'] in ['Load','Compute']), 'unused load/compute has no native output justification'
 actual=collections.Counter()
 for node in ops:
  if node['type']=='Compute':
   for item in node['spec']['operations']:actual[item['op_class']]+=item['count']
 expected=collections.Counter()
 if e['kind']=='add':expected['add']=e['tile']
 elif e['kind']=='relu':expected['compare']=len(e['comparisons'])*e['threads'];expected['select']=len(e['selects'])*e['threads']
 else:expected[e['kind']]=len(e['math'])*e['threads']
 conversions=(len(e['promotes'])+len(e['rounders']))*e['threads']
 if e['zero_sharing']:conversions+=e['zero_sharing']['zero_dynamic_per_CTA']+e['zero_sharing']['zero_promote_dynamic_per_CTA']
 if conversions:expected['convert']=conversions
 assert actual==expected, ('aggregate dynamic work differs from native evidence',actual,expected)
 assert sorted(load_names)==(['a','b'] if e['kind']=='add' else ['x']);assert out==expected_expression(e),('Program dataflow differs from source',out,expected_expression(e))
 return {'status':'PASS','source_analysis':'independent TIR + actual kernel only SSA','Program_dataflow':'PASS','dynamic_counts_units':'PASS','snapshot_roundtrip':'PASS','depends_on_builder_plan':False,'observed_expression':out,'aggregate_work_actual':dict(actual),'aggregate_work_from_evidence':dict(expected),'all_cost_nodes_native_output_live':True,'node_mapping':mapping,'cost_mapping':'ReLU int32 proxy unvalidated; independent physical rate unknown' if e['kind']=='relu' else 'normalized macro work; physical mapping not certified'}

def _dicts(x):
 if isinstance(x,dict):
  yield x
  for v in x.values():yield from _dicts(v)
 elif isinstance(x,list):
  for v in x:yield from _dicts(v)
