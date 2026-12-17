"""Independent whole-snapshot check of the declared two-load model exception."""
import copy
from tilesight import program_to_snapshot

def audit(original,candidate):
    old=program_to_snapshot(original);new=copy.deepcopy(program_to_snapshot(candidate))
    if len(new['launches'])!=1:raise ValueError('one launch required')
    meta=new['launches'][0]['metadata']
    if meta.pop('model_hypothesis',None)!='c500.ideal-streaming-lower-bound/1':raise ValueError('explicit hypothesis declaration missing')
    seen=[]
    def restore(node,loops):
        if node['type']=='Sequence':
            if node.get('execution_model','serial')=='ideal_streaming_lower_bound':
                pair=node['children']
                if node['name']!='ideal_streaming_ab'or loops!=('k_loop',)or len(pair)!=2 or [c.get('op_id')for c in pair]!=['load_matrix_a','load_matrix_b']or not all(c['type']=='Load'and c['source']=='global'and c['destination']=='smem'for c in pair):raise ValueError('hypothesis applied beyond the two source k-loop A/B moves')
                seen.append(1);return pair
            children=[]
            for c in node['children']:children.extend(restore(c,loops))
            node['children']=children;return[node]
        if node['type']=='Loop':
            for part in('body','prologue','epilogue'):
                if node[part] is not None:
                    values=restore(node[part],loops+(node['loop_id'],))
                    if len(values)!=1:raise ValueError('hypothesis replaced a loop boundary')
                    node[part]=values[0]
        return[node]
    new['launches'][0]['body']=restore(new['launches'][0]['body'],())[0]
    if len(seen)!=1 or new!=old:raise ValueError('unexplained Program change outside model hypothesis')
    if [(s.path,s.chain,s.op)for s in candidate.op_sites()]!=[(s.path,s.chain,s.op)for s in original.op_sites()]:raise ValueError('op path, work, dependence, cache access or source facts changed')
    return {'status':'pass','whole_Program_equal_after_only_declared_model_region_removal':True,'model_assumption_not_compiler_fact':True,'same_all_leaf_nodes_and_paths':True,'same_all_loops_barriers_resources_cache_accesses':True,'hypothesis':'max(max_r(service_A,r+service_B,r), completion_A, completion_B)','scope':'original-only109 four cases; no target fit'}
