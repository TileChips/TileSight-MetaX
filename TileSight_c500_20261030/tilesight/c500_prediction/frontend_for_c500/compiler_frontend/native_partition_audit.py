"""Independent partitioned primitive audit, retaining complete native CFG in IR.

The caller independently derives semantic ownership from raw admitted SSA.
This checker checks weighted units/types/category/bijection for each owner and
rejects overlaps. It never calls the producer's native-demands constructor.
"""
from dataclasses import replace
from .value_work_audit import check_native_work,representation
from .native_loop_domains import prove_loop_domains
from .literal_native_demands import POLICY
from .additive_audit import C
from ..execution_ir.schema import Unknown

def check_partitions(by,ll,ir,partitions,check,conditional_branches=()):
 nodes={n.id:n for n in ir.nodes};fn=ll['reachable'][0];report=prove_loop_domains(ir.native_functions[0]);weights=dict(report.block_multiplicity_envelope);latches={v.latch for v in report.loops}
 branch_sites={i['id'] for i in fn['instructions'] if len(i['successors'])>1 and i['block'] not in latches}
 check('native_literal_activity',not report.diagnostics and all(type(v)==int and v>0 for v in weights.values()) and branch_sites==set(conditional_branches),'all native activity literal-positive; only independently matched source-derived coordinate branches may use an explicit reachable-block envelope')
 result={};seen=set()
 for key,(instructions,denominator) in partitions.items():
  byline={str(i['line']):i for i in instructions};static=[]
  for work in nodes[key].primitive_work:
   loc=[v.locator for v in work.source_instructions]
   check(key+'_'+work.id+'_unique',not seen.intersection(loc) and len(set(loc))==len(loc),'each native primitive instruction has exactly one phase owner');seen.update(loc)
   weighted=sum(representation(byline[v]['text'])[1]*weights[byline[v]['block']] for v in loc);count=sum(representation(byline[v]['text'])[1] for v in loc)
   actual_ok=isinstance(work.actual_count,Unknown) and bool(work.actual_count.reason) and bool(work.actual_count.impact) if conditional_branches else work.actual_count==C(weighted)
   expected_policy='reachable-path envelope' if conditional_branches else POLICY
   check(key+'_'+work.id+'_multiplicity',work.numerator==weighted and actual_ok and work.path_policy==expected_policy,'unique scalar/vector native lanes x proved block executions, with exact thread guards retained and explicit envelope for the verified conditional blocks')
   static.append(replace(work,numerator=count,actual_count=Unknown('conditional compiler blocks; exact active native count is not value-simulated','reachable conditional-block envelope is charged by the registered fixed policy') if conditional_branches else C(count),path_policy='reachable-path envelope' if conditional_branches else 'loop-free native static lane count / logical output lanes'))
  out=check_native_work(by,{**ll,'reachable':[{**fn,'instructions':[i for i in instructions if i['opcode']!='br']}]},replace(nodes[key],primitive_work=tuple(static)),denominator,bool(conditional_branches))
  check(key+'_native_work',out['status']=='pass',str(out));result[key]=nodes[key].primitive_work
 return result
