"""Source/native qualified lowering of single-tile private accumulator names.

The source zero seed and both ordered folds remain numerical IR operations.
A registered native group owns their real surviving fadds, so a seed encoded
as a native operand is not also billed as a separate instruction.
"""
from dataclasses import replace
from ..execution_ir.schema import Node,Coverage,Alignment,Expr
from ..execution_ir.native_groups import RULE,ROLE,groups
from ..execution_ir.validation import validate_ir
from .parsers.value_work import demands

def c(value):return Expr('const','i64',value=value)
def refine(ir,native,by,ll):
    if any(native['parts'][k]for k in ('row1','row2')):raise ValueError('single-tile direct helper results must have no extra row-add SSA')
    nodes={n.id:n for n in ir.nodes};gone={'initialize_row','initialize_variance_row','p1_row_carry','p1_row_leader','p2_row_carry','p2_row_leader'}
    if not gone<=set(nodes):raise ValueError('source single-tile accumulator state signature')
    extra=[];coverage=list(ir.coverage);regions={};fn=ll['reachable'][0]
    for phase in (1,2):
        prefix='p'+str(phase)+'_';seed=nodes[prefix+'initialize_private'];fold=nodes[prefix+'private_add'];loop=nodes[prefix+'fold_loop'];owner=prefix+'native_fold_work';region=prefix+'private_value_region'
        if seed.expression.op!='const'or seed.expression.value!=0 or seed.buffer_writes!=('acc',)or fold.expression.op!='add':raise ValueError('native group requires actual zero seed and ordered source fadd')
        instructions=native['parts']['private'+str(phase)]
        expected=16 if phase==1 else 15
        if len(instructions)!=expected or any(i['opcode']!='fadd'for i in instructions):raise ValueError('closed native fadd fold required:16 first pass,15 nonnegative-square pass')
        work,_=demands(by,{**ll,'reachable':[{**fn,'instructions':instructions}]},1)
        if sum(w.numerator/w.denominator for w in work)!=expected:raise ValueError('native fold ownership count')
        for node in (seed,fold):nodes[node.id]=replace(node,work=replace(node.work,billed_amount=c(0),billing_unit='included_native_group',conversion_rule=RULE))
        union_reads=tuple(sorted(set(seed.buffer_reads)|set(fold.buffer_reads)));union_writes=tuple(sorted(set(seed.buffer_writes)|set(fold.buffer_writes)))
        cost=Node(owner,'macro','root',fold.sources,types=fold.types,work=replace(seed.work,source_sites=expected,per_invocation=c(1),actual_executions=c(256),billed_amount=c(expected*256),billing_unit='native_lane_equivalents',conversion_rule=RULE),buffer_reads=union_reads,buffer_writes=union_writes,primitive_work=tuple(work),semantic_role=ROLE)
        container=Node(region,'sequence','root',fold.sources,children=(seed.id,loop.id,owner))
        extra.extend((cost,container));coverage.append(Coverage(prefix+'seed_fold_coverage',owner,(seed.id,fold.id),'macro',RULE));regions[seed.id]=region
    root=nodes['thread_region'];children=[]
    for key in root.children:
        if key in gone or key in ('p1_fold_loop','p2_fold_loop'):continue
        children.append(regions.get(key,key))
    nodes[root.id]=replace(root,children=tuple(children));divide=nodes['variance_divide'];nodes[divide.id]=replace(divide,expression=replace(divide.expression,args=(replace(divide.expression.args[0],buffer='acc'),divide.expression.args[1])),buffer_reads=('acc',),semantic_role='native thread0 helper result directly supplies actual FP32 fdiv N-1; source accumulator renamed acc')
    ordered=tuple(nodes[n.id]for n in ir.nodes if n.id not in gone)+tuple(extra)
    alignments=tuple(replace(a,nodes=tuple(x for x in a.nodes if x not in gone))for a in ir.alignments)
    alignments+=(Alignment('single_tile_direct_accumulator','compiler_optimized_state',divide.sources,('mean_value','variance_divide'),'complete native row1/row2 slices contain no extra merge fadd; source row_sum/var_sum names lower to the two temporal acc values; two source zero seeds are operands of the16/15 native fadds, not extra materialization instructions'),Alignment('single_tile_staged_read_phase','independent_request_phase',divide.sources,('p1_read_staged_0','p1_read_staged_1'),'same straight-line promotion phase; disjoint private destinations; no intervening dependence/sync/control; aggregate logical requests retain both source address segments'))
    result=replace(ir,nodes=ordered,coverage=tuple(coverage),alignments=alignments);validate_ir(result);groups(result);return result
