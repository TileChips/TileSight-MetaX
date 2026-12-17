"""Independent full-Program restoration of the single W4 hypothetical window."""
import copy
from tilesight import program_to_snapshot

def audit(previous,candidate):
    old=program_to_snapshot(previous);new=copy.deepcopy(program_to_snapshot(candidate));seen=[]
    if len(new['launches'])!=1 or new['launches'][0]['name']!='main_kernel':raise ValueError('one W4 launch required')
    meta=new['launches'][0]['metadata']
    if meta.pop('model_hypothesis',None)!='c500.whole-tile-three-stage-pipeline/1'or meta.pop('w4_pipeline_scope',None)!='activation then packed weight only; scale/zero/decode/MMA and K/barrier boundaries unchanged':raise ValueError('explicit W4 model hypothesis declaration missing')
    def restore(n,loops=()):
        if n is None:return None
        if n['type']=='Loop':
            for k in('body','prologue','epilogue'):n[k]=restore(n[k],loops+(n['loop_id'],))
        if n['type']=='Sequence':
            if n.get('execution_model','serial')!='serial':raise ValueError('unexpected model region')
            out=[]
            for child in n['children']:
                if child.get('execution_model')=='whole_tile_three_stage_pipeline':
                    ops=child['children']
                    if loops!=('K128_loop',)or child.get('name')!='whole_tile_pipeline_w4_activation_packed'or seen or [o.get('op_id')for o in ops]!=['load_activation','load_packed_weight']or not all(o['type']=='Load'and o['source']=='global'and o['destination']=='smem'for o in ops):raise ValueError('wrong W4 source window/order/scope')
                    seen.append(1);out.extend(ops)
                else:out.append(restore(child,loops))
            n['children']=out
        return n
    new['launches'][0]['body']=restore(new['launches'][0]['body'])
    if len(seen)!=1 or new!=old:raise ValueError('unexplained Program change outside W4 model window')
    if [(s.path,s.chain,s.op)for s in previous.op_sites()]!=[(s.path,s.chain,s.op)for s in candidate.op_sites()]:raise ValueError('leaf/path/loop/cache/work/cost semantics changed')
    return {'status':'pass','whole_Program_equal_after_only_model_window_restoration':True,'same_all_leaves_paths_loops_barriers_resources_and_TileAccess':True,'model_hypothesis_not_compiler_fact':True,'source_order':['load_activation','load_packed_weight'],'scope':'once per K128, no metadata/decode/MMA/barrier/inter-K overlap','engine':'unchanged native_executor.whole_tile_three_stage_time','recurrence':'C[i,r]=max(C[i-1,r],C[i,r-1])+S[i,r]','LDST':'original SMEM port proxy, not fourth stage'}
