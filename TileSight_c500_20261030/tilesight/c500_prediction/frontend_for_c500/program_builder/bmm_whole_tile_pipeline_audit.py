"""Independent complete snapshot restoration for BMM's two source pairs."""
import copy
from tilesight import program_to_snapshot
RULE='c500.whole-tile-three-stage-pipeline/1'

def audit(previous,candidate):
    old=program_to_snapshot(previous);new=copy.deepcopy(program_to_snapshot(candidate))
    if len(new['launches'])!=1 or new['launches'][0]['name']!='_bmm_main_kernel':raise ValueError('one BMM launch required')
    meta=new['launches'][0]['metadata']
    if meta.pop('model_hypothesis',None)!=RULE:raise ValueError('explicit model hypothesis declaration required')
    if meta.get('bmm_source_mapping')!='rasterization2DRow10/1'or meta.get('bmm_operand_policy')!='source_separate_operand_groups/1':raise ValueError('corrected source contract missing')
    expected={'whole_tile_pipeline_bmm_initial':((),['load_matrix_a_initial','load_matrix_b_initial']),'whole_tile_pipeline_bmm_next':(('k_loop',),['load_matrix_a_next','load_matrix_b_next'])};seen=[]
    def restore(n,loops=()):
        if n['type']=='Sequence':
            if n.get('execution_model','serial')!='serial':raise ValueError('unexpected hypothesis outside exact pair')
            out=[]
            for child in n['children']:
                if child.get('type')=='Sequence'and child.get('execution_model')=='whole_tile_three_stage_pipeline':
                    name=child.get('name')
                    if name not in expected or name in seen:raise ValueError('unknown or duplicated hypothesis region')
                    scope,ids=expected[name];ops=child['children']
                    if loops!=scope or [c.get('op_id')for c in ops]!=ids or not all(c['type']=='Load'and c['source']=='global'and c['destination']=='smem'for c in ops):raise ValueError('wrong preload order/scope')
                    seen.append(name);out.extend(ops)
                else:out.append(restore(child,loops))
            n['children']=out
        elif n['type']=='Loop':
            for key in('body','prologue','epilogue'):
                if n[key]is not None:n[key]=restore(n[key],loops+(n['loop_id'],))
        return n
    new['launches'][0]['body']=restore(new['launches'][0]['body'])
    if set(seen)!=set(expected)or new!=old:raise ValueError('unexplained Program change outside exact hypotheses')
    if [(s.path,s.chain,s.op)for s in previous.op_sites()]!=[(s.path,s.chain,s.op)for s in candidate.op_sites()]:raise ValueError('leaf/path/access/loop/bytes/cost changed')
    return {'status':'pass','only_two_exact_source_preload_regions_changed':True,'same_all_leaves_paths_loop_barrier_resource_and_TileAccess':True,'model_hypothesis_not_compiler_fact':True,'engine':'unchanged existing native_executor.whole_tile_three_stage_time','recurrence':'C[i,r]=max(C[i-1,r],C[i,r-1])+S[i,r]','scope':'initial once, next per k_loop; no inter-K/barrier/MMA overlap','LDST':'unchanged SMEM proxy, no fourth stage'}
