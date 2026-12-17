"""Independent native/IR accumulator-state and native-group accounting audit."""
from ..execution_ir.native_groups import groups,RULE
from .value_work_audit import check_native_work

def check_states(by,ll,ir,native):
    ns={n.id:n for n in ir.nodes};out=[]
    def add(k,ok,detail):out.append((k,bool(ok),detail))
    forbidden={'initialize_row','initialize_variance_row','p1_row_carry','p1_row_leader','p2_row_carry','p2_row_leader'}
    add('direct_scalar_result',not forbidden&set(ns)and not native['parts']['row1']and not native['parts']['row2']and ns['variance_divide'].expression.args[0].buffer=='acc'and ns['variance_divide'].buffer_reads==('acc',),'native source has no row-merge fadd for one tile; variance divisor consumes final native helper value directly')
    try:
        owners,included=groups(ir)
        add('coverage',set(owners)=={'p1_native_fold_work','p2_native_fold_work'}and set(included)=={'p1_initialize_private','p1_private_add','p2_initialize_private','p2_private_add'},'only two real zero seeds and two ordered source folds are included; no memory, barrier or exchange work can hide in a numerical group')
        for phase in (1,2):
            p='p'+str(phase)+'_';seed=ns[p+'initialize_private'];fold=ns[p+'private_add'];macro=ns[p+'native_fold_work'];region=ns[p+'private_value_region'];part={**ll['reachable'][0],'instructions':native['parts']['private'+str(phase)]};proof=check_native_work(by,{**ll,'reachable':[part]},macro,1)
            add(p+'unique_native_cost',proof['status']=='pass'and len(part['instructions'])==(16 if phase==1 else 15) and all(i['opcode']=='fadd'for i in part['instructions'])and macro.work.domains==('threads',)and macro.work.per_invocation.value==1,'each actual16/15-fadd native chain has one owner,256 participants once, and no replay by source16 trips: '+str(proof))
            add(p+'seed_and_carry',seed.expression.op=='const'and seed.expression.value==0 and seed.buffer_writes==('acc',)and fold.buffer_reads[0]=='acc'and region.children==(seed.id,p+'fold_loop',macro.id)and seed.work.conversion_rule==fold.work.conversion_rule==RULE,'source zero seed, ordered16-step loop and carry remain executable numerical IR; native owner adds no value effect')
    except Exception as ex:add('coverage',False,type(ex).__name__+': '+str(ex))
    return out
