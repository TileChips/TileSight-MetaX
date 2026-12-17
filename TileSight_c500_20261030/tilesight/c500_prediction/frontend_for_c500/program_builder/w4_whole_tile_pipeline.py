"""W4A16 operand load window using the unchanged two-job three-stage engine."""
import ast
HELPER='''
def _w4_whole_tile_pipeline(program):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Sequence,Loop,Load
    if len(program.launches)!=1 or program.launches[0].name!='main_kernel':raise ValueError('one original W4 launch required')
    launch=program.launches[0];meta=dict(launch.metadata)
    if meta.get('cache_channel')!='c500.gemm.tile-cache/2' or 'model_hypothesis'in meta:raise ValueError('unmodified W4 cache Program required')
    ids={s.op.op_id for s in program.op_sites()}
    if not {'load_weight_scale','load_weight_zero','extract_unsigned_nibble','subtract_zero','scale_weight'}<=ids:raise ValueError('W4 source decode contract required')
    seen=[]
    def visit(n,loops=()):
        if n is None:return None
        if isinstance(n,Loop):return replace(n,body=visit(n.body,loops+(n.loop_id,)),prologue=visit(n.prologue,loops+(n.loop_id,)),epilogue=visit(n.epilogue,loops+(n.loop_id,)))
        if not isinstance(n,Sequence):return n
        if n.execution_model!='serial':raise ValueError('only original serial regions admitted')
        children=tuple(visit(c,loops)for c in n.children);out=[];i=0
        while i<len(children):
            if tuple(getattr(x,'op_id',None)for x in children[i:i+2])==('load_activation','load_packed_weight'):
                a,b=children[i:i+2]
                if loops!=('K128_loop',)or seen:raise ValueError('one original K128 source load window required')
                if not all(isinstance(o,Load)and o.source=='global'and o.destination=='smem'and o.access is not None for o in(a,b))or a.writes!=('activation_shared_1',)or b.writes!=('packed_weight_shared',):raise ValueError('independent original activation/packed global-shared leaves required')
                out.append(Sequence((a,b),name='whole_tile_pipeline_w4_activation_packed',execution_model='whole_tile_three_stage_pipeline'));seen.append(1);i+=2
            else:out.append(children[i]);i+=1
        return replace(n,children=tuple(out))
    body=visit(launch.body)
    if len(seen)!=1:raise ValueError('exact W4 load window missing')
    meta['model_hypothesis']='c500.whole-tile-three-stage-pipeline/1'
    meta['w4_pipeline_scope']='activation then packed weight only; scale/zero/decode/MMA and K/barrier boundaries unchanged'
    return replace(program,launches=(replace(launch,body=body,metadata=meta),))
'''

def export_program(source):
    tree=ast.parse(source);seen=[]
    if any(isinstance(n,ast.FunctionDef)and n.name=='_w4_whole_tile_pipeline'for n in tree.body):raise ValueError('already exported')
    for fn in tree.body:
        if isinstance(fn,ast.FunctionDef)and fn.name=='_build':
            for n in fn.body:
                if isinstance(n,ast.Return):n.value=ast.Call(ast.Name('_w4_whole_tile_pipeline',ast.Load()),[n.value],[]);seen.append(1)
    if len(seen)!=1:raise ValueError('one original explicit builder return required')
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'+HELPER
