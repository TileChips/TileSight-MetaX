"""Independent complete Program comparison: only explicit hypothesis switch."""
import copy
from tilesight import program_to_snapshot

def audit(previous,candidate):
    old=program_to_snapshot(previous);new=copy.deepcopy(program_to_snapshot(candidate));seen=[]
    if len(new['launches'])!=1:raise ValueError('one launch required')
    meta=new['launches'][0]['metadata']
    if meta.get('model_hypothesis')!='c500.whole-tile-three-stage-pipeline/1':raise ValueError('explicit new hypothesis missing')
    meta['model_hypothesis']='c500.ideal-streaming-lower-bound/1'
    def walk(n,loops):
        if n['type']=='Sequence':
            if n.get('execution_model')=='whole_tile_three_stage_pipeline':
                if n.get('name')!='whole_tile_pipeline_ab'or loops!=('k_loop',)or [c.get('op_id')for c in n['children']]!=['load_matrix_a','load_matrix_b']:raise ValueError('hypothesis outside exact source A/B pair')
                n['execution_model']='ideal_streaming_lower_bound';n['name']='ideal_streaming_ab';seen.append(1)
            for c in n['children']:walk(c,loops)
        if n['type']=='Loop':
            for k in('body','prologue','epilogue'):
                if n[k] is not None:walk(n[k],loops+(n['loop_id'],))
    walk(new['launches'][0]['body'],())
    if len(seen)!=1 or new!=old:raise ValueError('unexplained Program change outside model selector')
    if [(s.path,s.chain,s.op)for s in previous.op_sites()]!=[(s.path,s.chain,s.op)for s in candidate.op_sites()]:raise ValueError('leaf cost/work/cache semantics changed')
    return {'status':'pass','whole_Program_equal_after_only_model_selector_restoration':True,'same_all_leaf_nodes_paths_loops_barriers_resources_cache':True,'model_hypothesis_not_compiler_fact':True,'formula':'aDDR+max(aL2+aSMEM,aL2+bL2,bDDR+bL2)+bSMEM','LDST':'SMEM port proxy retained, not a fourth stage','per_case_original_services':True,'fixed_388ns':False}
