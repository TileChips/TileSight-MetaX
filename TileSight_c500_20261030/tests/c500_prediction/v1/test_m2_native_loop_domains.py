"""Manual LLVM contract fixtures plus actual archived native counters.

These are counter/CFG tests, not automatic operator IR extraction or predicted
cases. Independent scalar recurrence execution checks the closed-form result.
"""
import unittest,json
from dataclasses import replace,asdict
from pathlib import Path
from test_m1 import ROOT,real_bundle
from tilesight.c500_prediction.compiler_frontend.parsers.static import llvm_module,maca_model
from tilesight.c500_prediction.compiler_frontend.native_loop_domains import prove_loop_domains
from tilesight.c500_prediction.execution_ir.schema import NativeFunction,NativeInstruction,SourceRef,Unknown

C=ROOT/'run/ts_c500_v1_m2_continuation_20261103_e3a1b908'
def typed(parsed,digest='f'*64,root='k'):
    return NativeFunction(parsed['symbol'],parsed['parameters'],tuple(parsed['blocks']),tuple(NativeInstruction(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],SourceRef('manual_counter_contract_fixture',digest,'llvm',str(i['line']),'manual_or_explicit_archived_counter_scope')) for i in parsed['instructions']),root)
def parse(text):
    module='target triple = "mxc-metax-macahca"\n'+text
    return typed(llvm_module(module,'k')['reachable'][0])
def fixture(start=0,step=1,limit=8,predicate='ne',bits=64,flags='',operand='next',true_back=True):
    first,second=('loop','exit') if true_back else ('exit','loop')
    return parse(f'''define protected metaxgpu_kernel void @k() {{
entry:
 br label %loop
loop:
 %i = phi i{bits} [ {start}, %entry ], [ %next, %loop ]
 %next = add{flags} i{bits} %i, {step}
 %cmp = icmp {predicate} i{bits} %{operand}, {limit}
 br i1 %cmp, label %{first}, label %{second}
exit:
 ret void
}}
''')

def reference(start,step,limit,predicate,operand='next',true_back=True):
    # Direct scalar recurrence, distinct from production interval formula.
    val=start
    for count in range(1,4097):
        after=val+step;x=after if operand=='next' else val
        cond={'ne':x!=limit,'eq':x==limit,'slt':x<limit,'sle':x<=limit,'sgt':x>limit,'sge':x>=limit,'ult':x<limit,'ule':x<=limit,'ugt':x>limit,'uge':x>=limit}[predicate]
        if not (cond if true_back else not cond):return count
        val=after
    raise ValueError('manual reference fixture not terminating within test bound')

class NativeLoopTests(unittest.TestCase):
    def count(self,fn):
        r=prove_loop_domains(fn);self.assertEqual(r.status,'counter_domains_proved',r.diagnostics);self.assertEqual(len(r.loops),1);return r.loops[0].iterations_per_entry
    def reject(self,fn):
        r=prove_loop_domains(fn);self.assertEqual(r.status,'partial');self.assertTrue(r.diagnostics);self.assertTrue(any(isinstance(x,Unknown) for _,x in r.block_multiplicity_envelope) or any(isinstance(l.iterations_per_entry,Unknown) for l in r.loops))
    def test_unroll_four_is_four_bodies_not_sixteen_sites(self):self.assertEqual(self.count(fixture(step=4,limit=16,flags=' nuw nsw')),4)
    def test_unroll_two_is_eight_bodies(self):self.assertEqual(self.count(fixture(step=2,limit=16)),8)
    def test_nonzero_start(self):self.assertEqual(self.count(fixture(start=1,limit=16)),15)
    def test_old_phi_latch_is_not_increment_latch(self):self.assertEqual(self.count(fixture(limit=8,predicate='slt',operand='i')),9)
    def test_positive_counter_against_independent_execution(self):
        for step in (1,2,4):
            for limit in (7,8,16):
                for pred in ('slt','sle','ult','ule'):
                    fn=fixture(step=step,limit=limit,predicate=pred);self.assertEqual(self.count(fn),reference(0,step,limit,pred))
    def test_decreasing_counter_against_independent_execution(self):
        for step in (-1,-2,-3):
            for pred in ('sgt','sge'):
                self.assertEqual(self.count(fixture(start=20,step=step,limit=4,predicate=pred)),reference(20,step,4,pred))
    def test_unsigned_negative_literal_is_bitpattern(self):self.assertEqual(self.count(fixture(start=-3,step=1,limit=-1,predicate='ult',bits=32,flags=' nuw nsw')),2)
    def test_exit_on_true_branch(self):self.assertEqual(self.count(fixture(limit=8,predicate='eq',true_back=False)),8)
    def test_zero_progress_rejected(self):self.reject(fixture(step=0))
    def test_equality_exit_not_on_progression_rejected(self):self.reject(fixture(step=3,limit=8))
    def test_negative_direction_wrong_exit_rejected(self):self.reject(fixture(start=0,step=-1,limit=8))
    def test_integer_wrap_required_rejected(self):self.reject(fixture(start=2147483647,step=1,limit=-2147483648,bits=32))
    def test_nuw_negative_add_poison_rejected(self):self.reject(fixture(start=4,step=-1,limit=0,bits=32,flags=' nuw'))
    def test_plain_negative_add_is_legal(self):self.assertEqual(self.count(fixture(start=4,step=-1,limit=0,bits=32)),4)
    def test_nsw_unsigned_sign_crossing_rejected(self):self.reject(fixture(start=2147483646,limit=2147483649,predicate='ult',bits=32,flags=' nsw'))
    def test_plain_unsigned_sign_crossing_is_legal(self):self.assertEqual(self.count(fixture(start=2147483646,limit=2147483649,predicate='ult',bits=32)),3)
    def test_dynamic_bound_requires_another_proof(self):
        fn=fixture();fn=replace(fn,instructions=tuple(replace(i,expression_syntax=i.expression_syntax.replace(', 8',', %runtime_limit')) if i.opcode=='icmp' else i for i in fn.instructions));self.reject(fn)
    def test_result_type_conflict_rejected(self):
        fn=fixture();self.reject(replace(fn,instructions=tuple(replace(i,representation_type='float') if i.result=='i' else i for i in fn.instructions)))
    def test_counter_condition_after_use_rejected(self):
        fn=fixture();xs=list(fn.instructions);a=next(i for i,n in enumerate(xs) if n.result=='next');b=next(i for i,n in enumerate(xs) if n.result=='cmp');xs[a],xs[b]=xs[b],xs[a];self.reject(replace(fn,instructions=tuple(xs)))
    def test_counter_phi_wrong_predecessor_rejected(self):
        fn=fixture();self.reject(replace(fn,instructions=tuple(replace(i,expression_syntax=i.expression_syntax.replace('%entry','%exit')) if i.opcode=='phi' else i for i in fn.instructions)))
    def test_cfg_branch_text_conflict_rejected(self):
        fn=fixture();self.reject(replace(fn,instructions=tuple(replace(i,successors=tuple(reversed(i.successors))) if i.block=='loop' and i.opcode=='br' else i for i in fn.instructions)))
    def test_unreachable_loop_is_not_free_work(self):
        fn=fixture();self.reject(replace(fn,instructions=tuple(replace(i,expression_syntax='br label %exit',successors=('exit',)) if i.block=='entry' else i for i in fn.instructions)))
    def test_nonlatch_early_exit_rejected(self):
        fn=parse('''define protected metaxgpu_kernel void @k(i1 %data) {
entry:
 br label %loop
loop:
 %i = phi i64 [ 0, %entry ], [ %next, %latch ]
 br i1 %data, label %exit, label %latch
latch:
 %next = add i64 %i, 1
 %cmp = icmp ne i64 %next, 8
 br i1 %cmp, label %loop, label %exit
exit:
 ret void
}
''');self.reject(fn)
    def test_irreducible_cycle_rejected(self):
        fn=parse('''define protected metaxgpu_kernel void @k(i1 %data) {
entry:
 br i1 %data, label %a, label %b
a:
 br label %b
b:
 br i1 %data, label %a, label %exit
exit:
 ret void
}
''');self.reject(fn)
    def test_actual_entry_count_remains_unknown(self):
        r=prove_loop_domains(fixture());self.assertIsInstance(r.loops[0].actual_entry_activity,Unknown);self.assertIn('not',r.loops[0].actual_entry_activity.reason)
    def test_serializable_typed_report(self):self.assertIn('counter_domains_proved',json.dumps(asdict(prove_loop_domains(fixture()))))
    def test_real_prod_dtypes_have_different_unroll(self):
        rows={r['case']:r for r in json.loads((C/'case_selection.json').read_text())['cases']};records=[]
        for case,expected,step in [('063_reduce_prod_s2_d1',4,4),('063_reduce_prod_s2_d2',8,2)]:
            b=real_bundle(rows[case]);by={a.role:a for a in b.artifacts};m=maca_model(by['compile_input'].payload);fn=llvm_module(by['llvm'].payload,m['symbol'])['reachable'][0];report=prove_loop_domains(typed(fn,by['llvm'].receipt.sha256,m['symbol']));self.assertEqual(report.status,'counter_domains_proved',report.diagnostics);self.assertEqual(len(report.loops),1);self.assertEqual((report.loops[0].iterations_per_entry,report.loops[0].step),(expected,step));records.append(report)
        self.assertNotEqual(records[0].loops[0].step,records[1].loops[0].step)

    def test_phi_after_nonphi_rejected(self):
        fn=fixture();xs=list(fn.instructions);index=next(i for i,n in enumerate(xs) if n.result=='i');nonphi=replace(xs[index],id='padding',result='padding',opcode='add',representation_type='i64',expression_syntax='%padding = add i64 1, 2',operands=());xs.insert(index,nonphi);self.reject(replace(fn,instructions=tuple(xs)))
    def test_hidden_terminal_before_latch_rejected(self):
        fn=fixture();xs=list(fn.instructions);index=next(i for i,n in enumerate(xs) if n.result=='next');hidden=replace(xs[index],id='premature_ret',result=None,opcode='ret',representation_type='void',expression_syntax='ret void',operands=(),successors=());xs.insert(index,hidden);self.reject(replace(fn,instructions=tuple(xs)))

    def test_sub_nuw_decrement_is_legal(self):
        fn=fixture(start=4,step=-1,limit=0,bits=32);fn=replace(fn,instructions=tuple(replace(i,opcode='sub',expression_syntax='%next = sub nuw nsw i32 %i, 1') if i.result=='next' else i for i in fn.instructions));self.assertEqual(self.count(fn),4)
    def test_sub_nuw_negative_constant_poison_rejected(self):
        fn=fixture(limit=8,bits=32);fn=replace(fn,instructions=tuple(replace(i,opcode='sub',expression_syntax='%next = sub nuw i32 %i, -1') if i.result=='next' else i for i in fn.instructions));self.reject(fn)
