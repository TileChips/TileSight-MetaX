"""Explicit uniform source operand groups, not shape-selected completion fusion."""
import ast
from tilesight import program_to_snapshot
from .api import build
from .contracts import BuildConfig
from .lowering import RULES_M2

def operand_specs(ir):
 raw=build(ir,BuildConfig(projection_rules=RULES_M2,cost_policy_version='c500.m2.fixed/1')).program
 names={'shared_fragment_a_'+s for s in('loop','final')}|{'shared_fragment_b_'+s for s in('loop','final')}
 def collect(n):
  if n.get('op_id')in names:yield n
  for c in n.get('children',[]):yield from collect(c)
  if n['type']=='Loop':yield from collect(n['body'])
 specs={n['op_id']:n for n in collect(program_to_snapshot(raw)['launches'][0]['body'])}
 if set(specs)!=names:raise ValueError('four source A/B groups required')
 return specs
HELPER='''
def _source_operand_groups(program, specs):
    from dataclasses import replace
    from tilesight.modeling.program.contract import Sequence, Loop, Load
    if len(program.launches) != 1 or program.launches[0].name != '_bmm_main_kernel':
        raise ValueError('original BMM only')
    seen = set()
    def make(ident):
        s = specs[ident]
        return Load(op_id=ident, source=s['source'], destination=s['destination'], engine=s['engine'], bytes=s['bytes'], actor=s['actor'], reads=tuple(s['reads']), writes=tuple(s['writes']), timing=None, latency_extra_s=s['latency_extra_s'], metadata=s['metadata'])
    def visit(n):
        ident = getattr(n, 'op_id', None)
        if ident in specs:
            if n != make(ident):
                raise ValueError('existing operand node differs from source IR')
            seen.add(ident); return (n,)
        if ident in ('matrix_contract_loop__operand_phase', 'matrix_contract_final__operand_phase'):
            suffix = 'loop' if '_loop__' in ident else 'final'
            if not isinstance(n, Load) or n.source != 'smem' or n.destination != 'register' or n.bytes != 18432.:
                raise ValueError('only exact old A+B phase may be unmerged')
            a = 'shared_fragment_a_'+suffix; b = 'shared_fragment_b_'+suffix
            seen.update((a,b)); return (make(a),make(b))
        if isinstance(n, Sequence):
            return (replace(n,children=tuple(v for c in n.children for v in visit(c))),)
        if isinstance(n, Loop):
            body=visit(n.body)
            if len(body)!=1:raise ValueError('cannot replace loop boundary')
            return (replace(n,body=body[0]),)
        return (n,)
    launch=program.launches[0];body=visit(launch.body)
    if seen != set(specs):raise ValueError('source A/B operand coverage missing')
    metadata=dict(launch.metadata);metadata['bmm_operand_policy']='source_separate_operand_groups/1'
    return replace(program,launches=(replace(launch,body=body[0],metadata=metadata),))
'''
def export_program(source,ir):
 specs=operand_specs(ir);tree=ast.parse(source);seen=[]
 for fn in tree.body:
  if isinstance(fn,ast.FunctionDef)and fn.name=='_build':
   for n in fn.body:
    if isinstance(n,ast.Return):n.value=ast.Call(ast.Name('_source_operand_groups',ast.Load()),[n.value,ast.parse(repr(specs),mode='eval').body],[]);seen.append(1)
 if len(seen)!=1:raise ValueError('one original _build return required')
 return ast.unparse(ast.fix_missing_locations(tree))+'\n'+HELPER
