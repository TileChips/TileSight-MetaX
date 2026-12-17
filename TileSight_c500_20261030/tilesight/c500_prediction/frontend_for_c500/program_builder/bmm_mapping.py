"""Explicit archived rasterization2DRow<10> mapping, not a timing policy."""
import ast
HELPER='''
def _source_bmm_mapping(program, order, physical_grid):
    from dataclasses import replace
    from tilesight.modeling.program.contract import ExplicitOrder
    if len(program.launches) != 1:
        raise ValueError('one BMM launch required')
    launch = program.launches[0]
    if launch.work_axis_names != ('bz', 'by', 'bx'):
        raise ValueError('explicit batch/M/N axes required')
    metadata = dict(launch.metadata)
    metadata['bmm_source_mapping'] = 'rasterization2DRow10/1'
    return replace(program, launches=(replace(launch, grid=tuple(physical_grid), dispatch_order=ExplicitOrder(tuple(tuple(c) for c in order), 'source_rasterization2DRow10'), metadata=metadata),))
'''
def export_program(source,plan):
 tree=ast.parse(source);seen=[]
 for fn in tree.body:
  if not isinstance(fn,ast.FunctionDef)or fn.name!='_build':continue
  for n in fn.body:
   if isinstance(n,ast.Return):n.value=ast.Call(ast.Name('_source_bmm_mapping',ast.Load()),[n.value,ast.parse(repr(plan['coordinates']),mode='eval').body,ast.parse(repr(plan['grid']),mode='eval').body],[]);seen.append(1)
 if len(seen)!=1:raise ValueError('one original _build return required')
 return ast.unparse(ast.fix_missing_locations(tree))+'\n'+HELPER
