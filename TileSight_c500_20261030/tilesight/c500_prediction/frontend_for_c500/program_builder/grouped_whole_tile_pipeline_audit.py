"""Independent whole-snapshot restoration and source-order/guard verification."""
import copy
from tilesight import program_to_snapshot

def audit(previous,candidate):
    old=program_to_snapshot(previous);new=copy.deepcopy(program_to_snapshot(candidate));seen=[]
    if len(new['launches'])!=1 or new['launches'][0]['name']!='_grouped_gemm_main_kernel':raise ValueError('one Grouped launch required')
    meta=new['launches'][0]['metadata']
    if meta.pop('model_hypothesis',None)!='c500.whole-tile-three-stage-pipeline/1'or meta.pop('grouped_pipeline_order',None)!='B[k+1] then A[k]; B0/A127 standalone; no cross-K overlap':raise ValueError('missing model assumption/order declaration')
    def restore(n,loops=()):
        if n is None:return None
        if n['type']=='Loop':
            for k in('body','prologue','epilogue'):n[k]=restore(n[k],loops+(n['loop_id'],))
        if n['type']=='Sequence':
            if n.get('execution_model','serial')!='serial':raise ValueError('unexpected model region')
            children=n['children'];out=[];i=0
            while i<len(children):
                c=children[i]
                if c.get('execution_model')=='whole_tile_three_stage_pipeline':
                    if loops!=('source_matrix_gate','pipeline_main_loop')or c.get('name')!='whole_tile_pipeline_grouped_nextB_currentA'or seen:raise ValueError('wrong model scope')
                    ops=c['children'];zs=children[i+1:i+3]
                    if [o.get('op_id')for o in ops]!=['prefetch_B_next','load_A_0']or not all(o['type']=='Load'and o['source']=='global'and o['destination']=='smem'for o in ops):raise ValueError('wrong source pair/order')
                    if [z.get('loop_id')for z in zs]!=['source_false_prefetch_B_next_zero','source_false_prefetch_B_next_zero_store']or not all(z['type']=='Loop'and z['trip_count']==0 for z in zs):raise ValueError('crossed a live/missing source branch')
                    out.extend([ops[0],*zs,ops[1]]);i+=3;seen.append(1)
                else:out.append(restore(c,loops));i+=1
            n['children']=out
        return n
    new['launches'][0]['body']=restore(new['launches'][0]['body'])
    if len(seen)!=1 or new!=old:raise ValueError('unexplained Program change outside registered model window')
    before={s.op.op_id:(s.path,s.chain,s.op)for s in previous.op_sites()};after={s.op.op_id:(s.path,s.chain,s.op)for s in candidate.op_sites()}
    if before!=after:raise ValueError('leaf/path/loop/cache/resource cost changed')
    return {'status':'pass','whole_Program_equal_after_only_model_window_restoration':True,'same_all_leaves_paths_loops_barriers_resources_and_TileAccess':True,'source_order':'B[k+1] before A[k]','region_executions_per_active_CTA':127,'standalone':'B0 initial and A127 final unchanged','zero_branch_placeholders':'preserved exactly; only commute across source-proved zero-trip nodes','engine':'unchanged native_executor.whole_tile_three_stage_time','model_hypothesis_not_compiler_fact':True,'recurrence':'C[i,r]=max(C[i-1,r],C[i,r-1])+S[i,r]','LDST':'same SMEM proxy; no fourth stage'}
