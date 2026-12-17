"""Independent native-group declarations -> a structural-only audit view.

The real candidate is validated first. Only AFTER exact coverage, pure owner,
known weighted billing, participating domains and all expanded inclusion fields
are checked may the existing full-structure checker omit cost-only owners.
The original IR/CFG/value math is never modified or exported from this view.
"""
from dataclasses import replace
import math
from .additive_audit import C
from ..execution_ir.schema import Unknown
from ..execution_ir.native_groups import groups,RULE,ROLE

def structural_view(ir,declarations,check):
 owners,included=groups(ir);nodes={n.id:n for n in ir.nodes};ds={d.id:d for d in ir.domains};expected={k:tuple(v['expanded']) for k,v in declarations.items()};check('native_group_inventory',set(owners)==set(expected),'all and only independently declared native cost groups')
 for key,decl in declarations.items():
  n=nodes[key];coverage=owners.get(key);count=math.prod(ds[k].extent.value for k in decl['domains']);bill=sum(v.numerator/v.denominator for v in n.primitive_work)*count
  check(key+'_coverage',coverage is not None and coverage.expanded==expected[key] and all(included.get(k)==key for k in expected[key]),'exact true expanded math membership; no implicit/overlapping elimination')
  check(key+'_owner',n.kind=='macro' and n.scope=='root' and n.semantic_role==ROLE and n.types is None and n.work is not None and n.work.source_sites==0 and n.work.per_invocation==C(1) and n.work.unit=='scalar_evaluations' and n.work.domains==decl['domains'] and n.work.incorporated_domains==() and n.work.actual_executions==C(count) and n.work.billed_amount==C(bill,'fp64') and n.work.billing_unit=='native_lane_equivalents' and n.work.conversion_rule==RULE,'pure end-of-value-region owner, unique retained native count, thread/serial factors applied once')
 def node(n):
  if n.id in included:return replace(n,work=replace(n.work,billed_amount=Unknown('audit structural view only','exact native inclusion checked before normalization'),billing_unit='unbound',conversion_rule=Unknown('audit structural view only','not exported or used for prediction')))
  return replace(n,children=tuple(k for k in n.children if k not in declarations))
 return replace(ir,nodes=tuple(node(n) for n in ir.nodes if n.id not in declarations),coverage=())
