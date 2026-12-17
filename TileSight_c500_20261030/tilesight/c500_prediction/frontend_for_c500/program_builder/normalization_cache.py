"""Attach audited row/channel identities without changing any other Program node."""
import ast,inspect
RULE='c500.normalization.tile-cache/1'
def _attach_normalization_cache(program,specs):
 from dataclasses import replace
 from tilesight.modeling.program.contract import Load,Store,Sequence,Loop,TileAccess,Projection
 if len(program.launches)!=1:raise ValueError('one launch required')
 seen=set()
 def visit(node):
  if isinstance(node,(Load,Store))and'global'in(node.source,node.destination):
   if node.op_id not in specs or node.op_id in seen or node.access is not None:raise ValueError('ambiguous global site')
   s=specs[node.op_id]
   if float(node.bytes)!=s['transaction_bytes']:raise ValueError('request bytes changed')
   access=TileAccess(tensor=s['tensor'],index_map=Projection(tuple(s['work_axes'])),tile_shape=tuple(s['tile_shape']),
    element_bytes=s['element_bytes'],valid_shape=tuple(s['valid_shape']),tensor_shape=tuple(s['tensor_shape']),
    transaction_bytes=s['transaction_bytes'],allocation_bytes=s['allocation_bytes'],access_id=s['access_id'])
   seen.add(node.op_id);return replace(node,access=access,bytes=None)
  if isinstance(node,Sequence):return replace(node,children=tuple(visit(c)for c in node.children))
  if isinstance(node,Loop):return replace(node,body=visit(node.body),prologue=visit(node.prologue),epilogue=visit(node.epilogue))
  return node
 launch=program.launches[0];body=visit(launch.body)
 if seen!=set(specs):raise ValueError('missing global site')
 metadata=dict(launch.metadata)
 if 'cache_channel'in metadata:raise ValueError('already cached')
 metadata['cache_channel']='c500.normalization.tile-cache/1'
 return replace(program,launches=(replace(launch,body=body,metadata=metadata),))
def export_cache_program(source,plan):
 if plan['schema']!=RULE or not plan['original_only']:raise ValueError('unsupported cache plan')
 specs={k:{a:b for a,b in v.items()if a not in('address','sources','work')}for k,v in plan['accesses'].items()}
 tree=ast.parse(source);fn=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_build']
 if len(fn)!=1:raise ValueError('one explicit build required')
 returns=[n for n in ast.walk(fn[0])if isinstance(n,ast.Return)]
 if len(returns)!=1:raise ValueError('one build return required')
 ret=returns[0];ret.value=ast.Call(func=ast.Name(id='_attach_normalization_cache',ctx=ast.Load()),args=[ret.value,ast.parse(repr(specs),mode='eval').body],keywords=[])
 ast.fix_missing_locations(tree)
 return ast.unparse(tree)+'\n\n'+inspect.getsource(_attach_normalization_cache)+'\n'
