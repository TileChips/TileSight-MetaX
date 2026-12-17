"""Independent generic contract/dataflow/unit invariants for each candidate graph."""
import json,math
from .common import *
def audit(base,snapshot,facts):
 from tilesight import program_from_snapshot,program_to_snapshot
 if json.loads(json.dumps(program_to_snapshot(program_from_snapshot(snapshot))))!=json.loads(json.dumps(snapshot)):raise ValueError('official roundtrip')
 l=snapshot['launches'][0];buffers={b['name']:b for b in l['buffers']};assert l['threads']==facts['threads'];assert math.prod(x['extent'] for x in l['work_axes'])==math.prod(facts['grid'].values())
 assert any(b['storage']=='smem' for b in buffers.values()),'native shared absent'
 assert any(math.prod(b['shape'])>1 and b['storage']=='register' for b in buffers.values()),'scalar dependency token graph not accepted'
 ops=list(walk_ops(snapshot));assert len({o['op_id'] for o,L in ops})==len(ops);moves=0;workitems=0
 for o,L in ops:
  assert all(x['trip_count']>0 for x in L)
  if o['type'] in ('Load','Store'):
   moves+=1;m=o['metadata'];src=m['physical_source'];dst=m['physical_destination'];sg=o['source']=='global';dg=o['destination']=='global'
   assert o['reads']==([] if sg else [src]),'move source binding inconsistent'
   assert o['writes']==([] if dg else [dst]),'move destination binding inconsistent'
   if not sg:assert buffers[src]['storage']==o['source'] and buffers[src]['shape']==json.loads(m['source_shape_json']) and buffers[src]['dtype']==m['source_dtype']
   if not dg:assert buffers[dst]['storage']==o['destination'] and buffers[dst]['shape']==json.loads(m['destination_shape_json']) and buffers[dst]['dtype']==m['destination_dtype']
   assert math.isfinite(o['bytes']) and o['bytes']>0
   assert m['source_dtype']==m['destination_dtype'],'memory move cannot hide cast'
   assert json.loads(m['native_mapping_json']),'native address evidence absent'
  elif o['type']=='Compute':
   spec=o['spec'];ev=json.loads(spec['attrs']['execution_evidence_json']);expected_binding=ev.get('operand_views',{k:v for k,v in ev.items() if k!='result_view'})
   assert set(o['reads'])=={a['name'] for a in spec['operands']} or not o['reads'],'actual compute inputs differ from semantic operands'
   assert spec['result']['name'] in o['writes'] or not o['writes'],'actual compute result differs from write binding'
   for a in spec['operands']:
    assert a['name'] in buffers and a['storage_dtype']==buffers[a['name']]['dtype']
    if a['access']=='affine':
     ix=a['index_map'];assert tuple(ix['physical_allocation_shape'])==tuple(buffers[a['name']]['shape']);assert tuple(ix['logical_active_shape'])==tuple(a['shape']);assert json.loads(ix['native_index_binding_json'])==expected_binding,'semantic affine view and evidence differ'
   for w in spec['operations']:
    workitems+=1;assert w['issue_equivalent_flops_per_op']==1.,'issue normalization factor drift'
    assert w['attrs']['issue_unit']==('sfu_op' if w['engine']=='sfu' else 'cuda_instruction'),'work unit drift'
    assert math.isfinite(w['count']) and w['count']>=0
    if w['dtype'] not in ('fp16','bf16','fp32','fp64') or ev.get('arithmetic_role')=='index':assert w['semantic_flops_per_op']==0,'integer/index counted as semantic FLOPs'
  elif o['type']=='Sync':assert o['sync_kind']=='barrier'
 assert any(o['type']=='Load' and o['source']=='smem' for o,L in ops),'native onchip reads missing'
 assert any(o['type']=='Store' and o['destination']=='global' for o,L in ops),'core output missing'
 return {'status':'PASS','official_contract':'PASS','real_buffer_memory_and_dtype_invariants':'PASS','physical_vs_logical_view_bindings':'PASS_metadata_crosscheck_not_general_affine_execution_proof','work_units_and_no_integer_FLOPs':'PASS','nodes':len(ops),'moves':moves,'scalar_work_items':workitems,'scope':'generic necessary invariants; native shape/index/CFG semantics independently checked by family auditor'}
