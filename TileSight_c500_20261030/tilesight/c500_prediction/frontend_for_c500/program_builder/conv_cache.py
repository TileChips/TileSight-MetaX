"""Explicit source-site cache attachment and narrowly legal timing hypothesis."""
import ast,inspect

def _conv_source_packets(program,specs):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Load,Store,Sequence,Loop,TileAccess,Projection,move_executed_bytes
    seen=set()
    def visit(n):
        if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
        if isinstance(n,Loop):return replace(n,prologue=visit(n.prologue),body=visit(n.body),epilogue=visit(n.epilogue))
        if isinstance(n,(Load,Store))and n.op_id in specs:
            s=specs[n.op_id]
            if n.access is not None or move_executed_bytes(n)!=s['transaction_bytes']:raise ValueError('source byte/access drift')
            seen.add(n.op_id);a=TileAccess(tensor=s['tensor'],index_map=Projection(tuple(s['work_axes'])),tile_shape=tuple(s['tile_shape']),element_bytes=s['element_bytes'],transaction_bytes=s['transaction_bytes'],allocation_bytes=s['allocation_bytes'],access_id=s['access_id'])
            return replace(n,bytes=None,access=a)
        return n
    if len(program.launches)!=1:raise ValueError('one core launch required')
    l=program.launches[0];body=visit(l.body);md=dict(l.metadata)
    if seen!=set(specs)or 'cache_channel'in md:raise ValueError('incomplete/new cache channel required')
    md.update(cache_channel='c500.conv.source-packet-cache/1',conv_cache_scope='source_site_atoms_original_activity_envelope')
    return replace(program,launches=(replace(l,body=body,metadata=md),))

def _conv_direct_pair(program):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Load,Sequence,Loop
    count=0
    def visit(n):
        nonlocal count
        if isinstance(n,Loop):return replace(n,prologue=visit(n.prologue),body=visit(n.body),epilogue=visit(n.epilogue))
        if isinstance(n,Sequence):
            cs=[visit(c)for c in n.children];out=[];i=0
            while i<len(cs):
                pair=cs[i:i+2]
                if len(pair)==2 and all(isinstance(x,Load)and x.source=='global'and x.destination=='smem'for x in pair):
                    if tuple(x.op_id for x in pair)!=('load_weight_tile','load_input_tile'):raise ValueError('unregistered direct-pair source order')
                    out.append(Sequence(tuple(pair),name='conv_weight_input_three_stage',execution_model='whole_tile_three_stage_pipeline'));count+=1;i+=2
                else:out.append(cs[i]);i+=1
            return replace(n,children=tuple(out))
        return n
    l=program.launches[0];body=visit(l.body)
    if count!=1:raise ValueError('exactly one qualified adjacent direct-global-to-SMEM pair required; register staging is not eligible')
    md=dict(l.metadata);md.update(model_hypothesis='c500.whole-tile-three-stage-pipeline/1',conv_pipeline_order='weight_then_input; unchanged source loop; no register-gather fusion')
    return replace(program,launches=(replace(l,body=body,metadata=md),))

def export_program(source,plan,pipeline=False):
    tree=ast.parse(source);fs=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_build']
    if len(fs)!=1:raise ValueError('one explicit official builder export required')
    rs=[n for n in ast.walk(fs[0])if isinstance(n,ast.Return)]
    if len(rs)!=1:raise ValueError('one build return required')
    specs={k:{a:v for a,v in s.items()if a in('tensor','work_axes','tile_shape','element_bytes','transaction_bytes','allocation_bytes','access_id')}for k,s in plan['accesses'].items()}
    rs[0].value=ast.Call(ast.Name('_conv_source_packets',ast.Load()),[rs[0].value,ast.parse(repr(specs),mode='eval').body],[])
    if pipeline:rs[0].value=ast.Call(ast.Name('_conv_direct_pair',ast.Load()),[rs[0].value],[])
    ast.fix_missing_locations(tree);return ast.unparse(tree)+'\n\n'+inspect.getsource(_conv_source_packets)+'\n'+(inspect.getsource(_conv_direct_pair)if pipeline else'')

def audit_pipeline(before,after):
    from dataclasses import replace
    from tilesight import program_to_snapshot
    from tilesight.modeling.program.contract import Sequence,Loop
    count=0
    def flatten(n):
        nonlocal count
        if isinstance(n,Loop):return replace(n,prologue=flatten(n.prologue),body=flatten(n.body),epilogue=flatten(n.epilogue))
        if isinstance(n,Sequence):
            cs=[]
            for child in n.children:
                if isinstance(child,Sequence)and child.execution_model=='whole_tile_three_stage_pipeline':
                    if tuple(x.op_id for x in child.children)!=('load_weight_tile','load_input_tile'):raise ValueError('source pair identity/order changed')
                    count+=1;cs.extend(child.children)
                else:cs.append(flatten(child))
            return replace(n,children=tuple(cs))
        return n
    l=after.launches[0];md=dict(l.metadata);md.pop('model_hypothesis');md.pop('conv_pipeline_order');restored=replace(after,launches=(replace(l,body=flatten(l.body),metadata=md),))
    if count!=1 or program_to_snapshot(restored)!=program_to_snapshot(before):raise ValueError('unrelated work/dependency/sync/traffic changed')
    return {'status':'pass','pairs':count,'existing_engine':'whole_tile_three_stage_pipeline','first_job':'weight','second_job':'input','scope':'whole-tile timing hypothesis, not compiler fact; all original leaves/loops/zero envelopes/barriers retained'}
