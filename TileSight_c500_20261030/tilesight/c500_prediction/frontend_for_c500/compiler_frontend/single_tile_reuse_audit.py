"""Independent source-qualified single-tile retained-input accounting checks.

No producer, Builder, prediction, target time, or APE imports. Complete C/native
macro qualification is performed by the calling variance/moments audit first.
"""
from .value_work_audit import check_native_work

def _eval(e,env):
    if e.op=='const':return e.value
    if e.op=='symbol':return env[e.symbol]
    a=[_eval(v,env)for v in e.args]
    if e.op=='add':return a[0]+a[1]
    if e.op=='mul':return a[0]*a[1]
    if e.op=='bit_and':return a[0]&a[1]
    if e.op=='shift_right':return a[0]>>a[1]
    raise ValueError('unqualified address/fold operator '+e.op)

def check_reuse(by,ll,ir,native):
    nodes={n.id:n for n in ir.nodes};buffers={b.id:b for b in ir.buffers};checks=[]
    def check(k,b,why):checks.append((k,bool(b),why))
    fn=ll['reachable'][0];ins=fn['instructions'];body=lambda i:i['text'].split(' = ',1)[-1]
    copies=[i for i in ins if 'llvm.memcpy.p3.p4.i64'in i['callees']]
    packed=[i for i in ins if i['opcode']=='load'and body(i).startswith('load i64,')and'ptr addrspace(3)'in body(i)]
    check('native_input_inventory',len(copies)==2 and all('i64 16, i1 false'in i['text']for i in copies) and len(packed)==4 and not native['parts']['input2'],'complete closed C/LLVM macro: two16B global-to-shared copies, four8B shared loads per thread; no second-pass input chain')
    check('no_second_load',not any(k in nodes for k in ('p2_load_input','p2_cast_input','p2_cast_vector')),'second centered-square phase consumes retained x_f32, never reloads x or repeats promotion')
    inp=nodes.get('p1_cast_input');square=nodes.get('p2_centered_square');root=nodes.get('thread_region')
    check('input_value_chain',inp and inp.buffer_reads==('input_bits',)and inp.buffer_writes==('x_f32',)and inp.expression.op=='cast'and inp.expression.args[0].buffer=='input_bits'and square and square.buffer_reads==('x_f32','mean_val'),'explicit shared-to-packed-private->FP32 chain; second pass reads first-pass FP32 values and mean')
    check('input_storage_view','input_bits'in buffers and buffers['input_bits'].space=='private'and buffers['input_bits'].storage_dtype==buffers['x'].storage_dtype and tuple(x.value for x in buffers['input_bits'].shape)==(16,),'logical concatenation of two source8-element packed temporaries; no physical register allocation inferred')
    global_moves=[n for n in ir.nodes if n.kind in ('read','write')and n.address and n.address.buffer=='x']
    staged=[n for n in ir.nodes if n.kind in ('read','write')and n.address and n.address.buffer=='shared_buf']
    check('unique_input_moves',{n.id for n in global_moves}=={'p1_load_input_0','p1_load_input_1'} and {n.id for n in staged}=={'p1_read_staged_0','p1_read_staged_1'},'one source traversal only; helper workspace loads have distinct typed identities')
    correct=True
    for chunk in range(2):
        first=nodes.get('p1_load_input_'+str(chunk));second=nodes.get('p1_read_staged_'+str(chunk))
        if first is None or second is None:correct=False;continue
        correct &= first.buffer_reads==('x',)and first.buffer_writes==('shared_buf',)and second.buffer_reads==('shared_buf',)and second.buffer_writes==('input_bits',)
        for n in (first,second):correct &= n.work.unit=='bytes'and n.work.per_invocation.value==16 and n.work.domains==('threads',)and not n.work.incorporated_domains
        for tx in range(256):
            env={'tx':tx,'bx':7};at=chunk*2048+tx*8
            correct &= tuple(_eval(v,env)for v in first.address.indices)==(7,at) and tuple(_eval(v,env)for v in first.destination_address.indices)==(0,at)
            correct &= tuple(_eval(v,env)for v in second.address.indices)==(0,at) and tuple(_eval(v,env)for v in second.destination_address.indices)==(chunk*8,)
            correct &= _eval(first.address.byte_offset,env)==(7*4096+at)*2 and _eval(first.destination_address.byte_offset,env)==at*2
            correct &= _eval(second.address.byte_offset,env)==at*2 and _eval(second.destination_address.byte_offset,env)==chunk*16
        correct &= all(a.mask.op=='const'and a.mask.value is True for n in(first,second)for a in(n.address,n.destination_address))
    check('whole_thread_spatial_domain',correct,'all256 thread addresses and complete byte offsets: bx*4096+tx*8+chunk*2048, then private offset chunk*8; neither tx*16 nor duplicated CTA bytes')
    ordered=True
    for phase in (1,2):
        node=nodes.get('p'+str(phase)+'_private_add');load=node.expression.args[1]if node and node.expression else None
        ordered &= load is not None and load.op=='load'
        if load:
            ordered &= [_eval(load.args[0],{'p'+str(phase)+'_rv':i})for i in range(16)]==[0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15]
    check('fold_order',ordered,'both ordered16-value RV carries follow compiled (rv&1)*8+(rv>>1), retaining source FP32 summation order')
    if root and inp and square:
        order=list(root.children);writes=[n.id for n in ir.nodes if'x_f32'in n.buffer_writes]
        ok=writes==['p1_cast_input']and 'p1_cast_vector'in order and'p2_square_vector'in order and order.index('p1_cast_vector')<order.index('p2_square_vector')
    else:ok=False
    check('retained_value_lifetime',ok,'only first-pass promotion defines x_f32; no workspace alias reuse or second write clobbers it before phase2')
    for label,key,node in [('first_promote','input1',inp),('centered_square','square',square)]:
        try:
            part={**fn,'instructions':[i for i in native['parts'][key]if i['opcode']!='br']};proof=check_native_work(by,{**ll,'reachable':[part]},node,16)
            passed=proof.get('status')=='pass'and bool(node.primitive_work)
            why=str(proof)
        except Exception as ex:passed=False;why=type(ex).__name__+': '+str(ex)
        check('native_'+label,passed,'unique typed LLVM primitive ownership normalized by16 per-thread values: '+why)
    check('unchanged_collectives',sum(bool(n.sync and n.sync.kind=='barrier')for n in ir.nodes)==10 and sum(bool(n.exchange)for n in ir.nodes)==14,'ten CTA barriers and14 exchange rounds preserved; no thread multiplication or synchronization removal')
    return checks
