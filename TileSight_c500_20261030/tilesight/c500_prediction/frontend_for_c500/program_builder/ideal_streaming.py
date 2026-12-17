"""Opt-in execution-model hypothesis; source IR and every leaf stay unchanged."""
import ast
HELPER='''
def _ideal_streaming(program):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Sequence, Loop, Load
    if len(program.launches) != 1:
        raise ValueError('one Dense GEMM launch required')
    seen = []
    def visit(node):
        if isinstance(node, Sequence):
            children = tuple(visit(c) for c in node.children)
            matches = [i for i in range(len(children)-1) if getattr(children[i], 'op_id', None) == 'load_matrix_a' and getattr(children[i+1], 'op_id', None) == 'load_matrix_b']
            if matches:
                if len(matches) != 1 or node.execution_model != 'serial':
                    raise ValueError('one original serial pair required')
                i = matches[0]; pair = children[i:i+2]
                if not all(isinstance(c, Load) and c.source == 'global' and c.destination == 'smem' for c in pair):
                    raise ValueError('global to shared A/B required')
                seen.append(1)
                children = children[:i] + (Sequence(pair, name='ideal_streaming_ab', execution_model='ideal_streaming_lower_bound'),) + children[i+2:]
            return replace(node, children=children)
        if isinstance(node, Loop):
            return replace(node, body=visit(node.body), prologue=visit(node.prologue), epilogue=visit(node.epilogue))
        return node
    launch = program.launches[0]
    body = visit(launch.body)
    if len(seen) != 1:
        raise ValueError('exactly one source A/B pair required')
    metadata = dict(launch.metadata)
    if 'model_hypothesis' in metadata:
        raise ValueError('hypothesis already selected')
    metadata['model_hypothesis'] = 'c500.ideal-streaming-lower-bound/1'
    return replace(program, launches=(replace(launch, body=body, metadata=metadata),))
'''
def export_program(source):
    tree=ast.parse(source);count=[]
    class Wrap(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            if node.name!='_build':return node
            for value in node.body:
                if isinstance(value,ast.Return):
                    value.value=ast.Call(func=ast.Name(id='_ideal_streaming',ctx=ast.Load()),args=[value.value],keywords=[]);count.append(1)
            return node
    tree=Wrap().visit(tree);ast.fix_missing_locations(tree)
    if len(count)!=1:raise ValueError('one explicit original _build return required')
    return ast.unparse(tree)+'\n'+HELPER
