"""BMM source-paired opt-in to the existing whole-tile three-stage engine.

Only the initial preload and each source next-K preload are grouped. No
barrier, MMA, shared operand acquisition or K boundary is crossed.
"""
import ast
RULE='c500.whole-tile-three-stage-pipeline/1'
HELPER='''
def _bmm_whole_tile_pipeline(program):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Sequence, Loop, Load
    if len(program.launches) != 1 or program.launches[0].name != '_bmm_main_kernel':
        raise ValueError('one original BMM launch required')
    launch=program.launches[0];metadata=dict(launch.metadata)
    if metadata.get('bmm_source_mapping') != 'rasterization2DRow10/1' or metadata.get('bmm_operand_policy') != 'source_separate_operand_groups/1':
        raise ValueError('source-corrected BMM mapping and operand groups required')
    if 'model_hypothesis' in metadata:
        raise ValueError('hypothesis already selected')
    wanted={('load_matrix_a_initial','load_matrix_b_initial'):(),('load_matrix_a_next','load_matrix_b_next'):('k_loop',)}
    seen=set()
    def visit(node,loops=()):
        if node is None:return None
        if isinstance(node,Sequence):
            if node.execution_model != 'serial':raise ValueError('only original serial regions admitted')
            children=tuple(visit(c,loops)for c in node.children);out=[];i=0
            while i<len(children):
                pair=tuple(getattr(c,'op_id',None)for c in children[i:i+2])
                if pair in wanted:
                    if loops != wanted[pair] or pair in seen:raise ValueError('wrong or repeated preload scope')
                    ops=children[i:i+2]
                    if not all(isinstance(o,Load)and o.source=='global'and o.destination=='smem' for o in ops):raise ValueError('global to shared source pair required')
                    seen.add(pair);phase='initial'if not loops else'next'
                    out.append(Sequence(ops,name='whole_tile_pipeline_bmm_'+phase,execution_model='whole_tile_three_stage_pipeline'));i+=2
                else:out.append(children[i]);i+=1
            return replace(node,children=tuple(out))
        if isinstance(node,Loop):
            return replace(node,body=visit(node.body,loops+(node.loop_id,)),prologue=visit(node.prologue,loops+(node.loop_id,)),epilogue=visit(node.epilogue,loops+(node.loop_id,)))
        return node
    body=visit(launch.body)
    if seen != set(wanted):raise ValueError('exactly initial and next source A/B pairs required')
    metadata['model_hypothesis']='c500.whole-tile-three-stage-pipeline/1'
    return replace(program,launches=(replace(launch,body=body,metadata=metadata),))
'''

def export_program(source):
    tree=ast.parse(source)
    if any(isinstance(n,ast.FunctionDef)and n.name=='_bmm_whole_tile_pipeline'for n in tree.body):raise ValueError('already exported')
    seen=[]
    for fn in tree.body:
        if isinstance(fn,ast.FunctionDef)and fn.name=='_build':
            for n in fn.body:
                if isinstance(n,ast.Return):n.value=ast.Call(ast.Name('_bmm_whole_tile_pipeline',ast.Load()),[n.value],[]);seen.append(1)
    if len(seen)!=1:raise ValueError('one original build return required')
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'+HELPER
