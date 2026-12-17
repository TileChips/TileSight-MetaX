"""Explicit Grouped B-next/A-current window for the unchanged three-stage engine.

B0 and A127 stay standalone. Nothing crosses a barrier, MMA, or K iteration.
Whole-tile stages are a model assumption, not a compiler scheduling witness.
"""
import ast
HELPER='''
def _grouped_whole_tile_pipeline(program):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Sequence, Loop, Load
    if len(program.launches)!=1 or program.launches[0].name!='_grouped_gemm_main_kernel':
        raise ValueError('one source-bound Grouped launch required')
    launch=program.launches[0];meta=dict(launch.metadata)
    if meta.get('grouped_binding')!='c500.grouped.bound-input/1' or meta.get('cache_channel')!='c500.grouped.tile-cache/1' or 'model_hypothesis' in meta:
        raise ValueError('original bound-input cache Program required')
    seen=[]
    def visit(n,loops=()):
        if n is None:return None
        if isinstance(n,Loop):
            return replace(n,body=visit(n.body,loops+(n.loop_id,)),prologue=visit(n.prologue,loops+(n.loop_id,)),epilogue=visit(n.epilogue,loops+(n.loop_id,)))
        if not isinstance(n,Sequence):return n
        if n.execution_model!='serial':raise ValueError('only original serial regions admitted')
        children=tuple(visit(c,loops)for c in n.children)
        if loops==('source_matrix_gate','pipeline_main_loop'):
            ids=tuple(getattr(c,'op_id',getattr(c,'loop_id',None))for c in children)
            expected=('prefetch_B_next','source_false_prefetch_B_next_zero','source_false_prefetch_B_next_zero_store','load_A_0')
            starts=[i for i in range(len(children)-3)if ids[i:i+4]==expected]
            if len(starts)!=1:raise ValueError('exact B-next/A-current source window required')
            i=starts[0];b,z1,z2,a=children[i:i+4]
            if not all(isinstance(z,Loop)and z.trip_count==0 for z in(z1,z2)):
                raise ValueError('cannot cross a live conditional path')
            if not all(isinstance(o,Load)and o.source=='global'and o.destination=='smem'and o.access is not None for o in(b,a)) or b.writes!=('B_shared',)or a.writes!=('A_shared',):
                raise ValueError('independent source B/A global-shared leaves required')
            region=Sequence((b,a),name='whole_tile_pipeline_grouped_nextB_currentA',execution_model='whole_tile_three_stage_pipeline')
            # The two zero-trip source branch placeholders remain in the tree.
            # Moving A across them changes no executed operation or dependency.
            children=children[:i]+(region,z1,z2)+children[i+4:];seen.append(1)
        return replace(n,children=children)
    body=visit(launch.body)
    if len(seen)!=1:raise ValueError('exactly one Grouped main-loop window required')
    meta['model_hypothesis']='c500.whole-tile-three-stage-pipeline/1'
    meta['grouped_pipeline_order']='B[k+1] then A[k]; B0/A127 standalone; no cross-K overlap'
    return replace(program,launches=(replace(launch,body=body,metadata=meta),))
'''

def export_program(source):
    tree=ast.parse(source);seen=[]
    if any(isinstance(n,ast.FunctionDef)and n.name=='_grouped_whole_tile_pipeline'for n in tree.body):raise ValueError('already exported')
    for fn in tree.body:
        if isinstance(fn,ast.FunctionDef)and fn.name=='_build':
            for n in fn.body:
                if isinstance(n,ast.Return):n.value=ast.Call(ast.Name('_grouped_whole_tile_pipeline',ast.Load()),[n.value],[]);seen.append(1)
    if len(seen)!=1:raise ValueError('one explicit build return required')
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'+HELPER
