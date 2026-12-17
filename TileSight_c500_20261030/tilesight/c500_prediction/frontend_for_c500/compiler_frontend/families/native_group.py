"""Existing versioned cost-group emission, preserving full expanded numeric IR."""
from dataclasses import replace
from .compiled import c
from ...execution_ir.schema import Coverage
from ...execution_ir.native_groups import RULE,ROLE

def close(a,name,expanded,children,primitive,domains=('threads',)):
 if not expanded or not primitive:raise ValueError('positive native group and true expanded math required')
 actual=[n for n in a.nodes if n.id in expanded]
 if len(actual)!=len(set(expanded)):raise ValueError('duplicate/missing expanded math member')
 for k,n in enumerate(a.nodes):
  if n.id in expanded:a.nodes[k]=replace(n,work=replace(n.work,billed_amount=c(0),billing_unit='included_native_group',conversion_rule=RULE))
 reads=tuple(sorted({b for n in actual for b in n.buffer_reads}));writes=tuple(sorted({b for n in actual for b in n.buffer_writes}));work=a.work(1,domains=domains);work=replace(work,source_sites=0,billed_amount=c(sum(w.numerator/w.denominator for w in primitive)*work.actual_executions.value,'fp64'),billing_unit='native_lane_equivalents',conversion_rule=RULE);owner=a.node(name,'macro',buffer_reads=reads,buffer_writes=writes,primitive_work=primitive,work=work,semantic_role=ROLE);a.coverage.append(Coverage(name+'_coverage',owner,tuple(expanded),'macro',RULE));return a.node(name+'_region','sequence',children=tuple(children)+(owner,))
