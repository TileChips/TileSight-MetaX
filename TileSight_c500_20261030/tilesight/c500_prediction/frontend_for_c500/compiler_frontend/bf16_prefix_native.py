"""Independent BF16 prefix source/control/address/native-value contracts."""
import ast,re
from .parsers.static import name,split_args
from .llvm_value_audit import syntax_typed,FLAGS
from .prefix_native_contract import PrefixPointers
from .bf16_prefix_bits import trace
from .value_machine import size

def source_control(t,m,update,rounding,identity):
    from .register_audit import linear_ast
    allowed_calls={'T.prim_func','T.match_buffer','T.thread_binding','T.sblock','T.reads','T.writes','T.sblock_alloc_buffer','T.parallel','T.float32','T.Cast','range'}
    if any(isinstance(n,(ast.While,ast.Break,ast.Continue,ast.Return)) or isinstance(n,ast.Call) and name(n.func) not in allowed_calls for n in ast.walk(t['function'])):raise ValueError('BF16 prefix unowned TIR control/call')
    conditions=[n for n in ast.walk(t['function']) if isinstance(n,ast.If)]
    globals_={k:v for k,v in t['buffers'].items() if v['scope']=='global'}
    bx=next(l['variable'] for l in t['loops'] if l.get('binding')=='blockIdx.x');facts=[]
    public_order=list(globals_)
    serial=[l for l in t['loops'] if l['kind']=='range' and l['extent']>1]
    if len(serial)!=2 or any(not(l['line']<update.lineno<=l['end_line']) for l in serial):raise ValueError('prefix extra serial work domain')
    serial.sort(key=lambda l:l['line']);tile,width=serial[0],serial[1]['extent']
    def indices(n):
        if not isinstance(n,ast.Subscript):raise ValueError('prefix source expected buffer access')
        units={l['variable']:ast.Constant(value=0) for l in t['loops'] if l['extent']==1 and l['line']<n.lineno<=l['end_line']}
        lanes=[l for l in t['loops'] if l['line']<n.lineno<=l['end_line'] and l['extent']==width and l is not tile and l['kind'] in ('T.parallel','range')]
        if len(lanes)>1:raise ValueError('prefix ambiguous source lane domain')
        rename={bx:'bx',tile['variable']:'tile'}
        if lanes:rename[lanes[0]['variable']]='lane'
        slices=n.slice.elts if isinstance(n.slice,ast.Tuple) else (n.slice,)
        return tuple({rename.get(k,k):v for k,v in linear_ast(s,units).items()} for s in slices)
    if len(conditions)!=2:raise ValueError('prefix unproved TIR enclosing condition/work path')
    for n in conditions:
        if n.orelse or len(n.body)!=1 or not isinstance(n.body[0],ast.Assign):raise ValueError('prefix unknown TIR conditional work')
        st=n.body[0]
        if not isinstance(st.targets[0],ast.Subscript) or not isinstance(st.value,ast.Subscript):raise ValueError('prefix conditional statement not a scalar copy')
        a,b=name(st.targets[0].value),name(st.value.value)
        if len(set((a,b))&set(globals_))!=1:raise ValueError('prefix TIR predicate does not guard one public copy')
        public=globals_[a if a in globals_ else b];row=public['shape'][0]
        global_access=st.targets[0] if a in globals_ else st.value;shared_access=st.value if a in globals_ else st.targets[0]
        if (a in globals_ and a!=public_order[1]) or (b in globals_ and b!=public_order[0]):raise ValueError('prefix TIR public copy role/binding differs')
        if indices(global_access)!=({'bx':1},{'tile':width,'lane':1}) or indices(shared_access)!=({},{'lane':1}):raise ValueError('prefix TIR public/shared address differs from lowered copy')
        units={l['variable']:ast.Constant(value=0) for l in t['loops'] if l['extent']==1 and l['line']<n.lineno<=l['end_line']}
        c=n.test
        if not (isinstance(c,ast.Compare) and len(c.ops)==1 and isinstance(c.ops[0],ast.Lt) and isinstance(c.comparators[0],ast.Constant) and c.comparators[0].value==row and linear_ast(c.left,units)=={bx:1} and t['grid'][0]==row):raise ValueError('prefix TIR copy predicate not proved true over actual grid')
        facts.append({'line':n.lineno,'predicate':ast.unparse(c),'unit_loops':sorted(units),'actual_bx_range':[0,row-1],'proof':'bx + eliminated unit parallel index is strictly below row extent for every actual CTA; guard removed by lowering'})
    if len(t['stores'])!=7:raise ValueError('prefix TIR store inventory outside admitted seven source phases')
    bindings=[l for l in t['loops'] if l.get('binding')]
    if len(bindings)!=4 or {l['binding'] for l in bindings}!={'blockIdx.x','threadIdx.x','threadIdx.y','threadIdx.z'}:raise ValueError('BF16 prefix unproved execution binding multiplicity')
    for st in t['stores']:
        enclosed=[l for l in t['loops'] if l['line']<st.lineno<=l['end_line'] and not l.get('binding')]
        serial_here=[l['extent'] for l in enclosed if l['kind']=='range']
        parallel_here=[l['extent'] for l in enclosed if l['kind']=='T.parallel']
        prefix_phase=st is update or isinstance(st.value,ast.Subscript) and name(st.value.value)==name(update.targets[0].value) and name(st.targets[0].value)!=name(update.targets[0].value)
        init_phase=isinstance(st.value,ast.Call) and name(st.value.func)=='T.float32'
        expected_serial=[] if init_phase else [tile['extent'],width] if prefix_phase else [tile['extent']]
        expected_parallel=[1] if init_phase or prefix_phase else [1,width]
        if serial_here!=expected_serial or parallel_here!=expected_parallel or len(enclosed)!=len(serial_here)+len(parallel_here):raise ValueError('BF16 prefix per-statement serial/parallel execution domain differs')
    acc=name(update.targets[0].value);private=name(update.value.right.value)
    promote=next(st for st in t['stores'] if name(st.targets[0].value)==private and isinstance(st.value,ast.Call))
    copy=next(st for st in t['stores'] if isinstance(st.value,ast.Subscript) and name(st.value.value)==acc and name(st.targets[0].value)!=acc)
    initial=next(st for st in t['stores'] if name(st.targets[0].value)==acc and isinstance(st.value,ast.Call))
    if indices(initial.targets[0])!=({},) or name(initial.value.func)!='T.float32' or initial.value.args[0].value!=identity:raise ValueError('prefix TIR initialization differs')
    if indices(update.targets[0])!=({},) or indices(update.value.left)!=({},) or indices(update.value.right)!=({},{'lane':1}):raise ValueError('prefix TIR recurrence indices differ')
    if name(promote.value.func)!='T.Cast' or promote.value.args[0].value!='float32' or indices(promote.targets[0])!=({},{'lane':1}) or indices(promote.value.args[1])!=({},{'lane':1}):raise ValueError('prefix TIR promote/copy lanes differ')
    if indices(copy.targets[0])!=({},{'lane':1}) or indices(copy.value)!=({},):raise ValueError('prefix TIR per-prefix destination differs')
    if name(rounding.value.func)!='T.Cast' or rounding.value.args[0].value!='bfloat16' or indices(rounding.targets[0])!=({},{'lane':1}) or indices(rounding.value.args[1])!=({},{'lane':1}):raise ValueError('prefix TIR rounding lane differs')
    return {'source_copy_predicates':facts,'source_phase_indices':'all seven initial/copy/promote/ordered-update/prefix-write/round/global-write statements independently checked','lowering':'proved-true copy bounds removed; actual MACA/LLVM leader predicate independently checked and retained in IR','prefix_outside_TIR_condition':True}

def verify_native(by,t,m,ll,operations,phi,tiles,width,input_name,output_name,shared_in,shared_out):
    if len(ll['reachable'])!=1:raise ValueError('prefix native helper multiplicity unproved')
    fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};raw=by['compile_input'].payload
    allowed_calls={'llvm.mxc.block.id.x','llvm.mxc.thread.id.x','llvm.mxc.barrier'}
    if any(c not in allowed_calls and not c.startswith('llvm.lifetime.') for i in ins for c in i['callees']):raise ValueError('prefix native unsupported helper/side effect')
    from .production_rules import SIGNATURES
    for i in ins:
        for symbol in i['callees']:
            if symbol not in SIGNATURES:continue
            match=re.search(r'call\b(.*?)@'+re.escape(symbol)+r'\((.*)\)',i['text'])
            ret,args=SIGNATURES[symbol]
            if match is None or not re.search(r'\b'+re.escape(ret)+r'\s*$',match[1]) or tuple(syntax_typed(a)[0] for a in split_args(match[2]) if a.strip())!=args:raise ValueError('prefix target intrinsic typed signature differs '+symbol)
    shared_names=re.findall(r'extern\s+__shared__\s+__align__\(\d+\)\s+uchar\s+(\w+)\[\];',raw)
    if len(shared_names)!=1:raise ValueError('prefix native/C shared backing not unique')
    shared=shared_names[0];offsets={x['buffer']:x['byte_offset'] for x in m['shared']};incoming=offsets[shared_in];outgoing=offsets[shared_out]
    ivs=[i for i in ins if i['opcode']=='phi' and 'phi i64 [ 0,' in i['text']]
    if len(ivs)!=1:raise ValueError('prefix native tile induction not unique')
    iv=ivs[0];increments=[i for i in ins if i['opcode']=='add' and iv['result'] in i['operands'] and re.search(r', 1(?:,|$)',i['text'])]
    if len(increments)!=1:raise ValueError('prefix native tile increment not one')
    inc=increments[0];latch=[i for i in ins if i['opcode']=='icmp' and inc['result'] in i['operands'] and re.search(r'icmp eq i64 %'+re.escape(inc['result'])+r', '+str(tiles)+r'(?:,|$)',i['text'])]
    if len(latch)!=1:raise ValueError('prefix native tile termination differs from source')
    pointer=PrefixPointers(fn,m['parameters'],{}, {'blockIdx.x':(0,t['grid'][0]-1),'threadIdx.x':(0,m['threads']-1),'tile':(0,tiles-1)},m['threads'],width,by['llvm'].payload,iv['result'],shared)
    def body(i):return FLAGS.sub('',i['text'].split(' = ',1)[-1])
    def typed(x):return syntax_typed(x)
    def memory(i):
        args=split_args(body(i)[len(i['opcode'])+1:]);typ=args[0] if i['opcode']=='load' else typed(args[0])[0];_,p=typed(args[1]);return pointer.pointer(p),size(typ),args
    flow=trace(fn,shared,incoming,outgoing,operations[0]['opcode'])
    if flow['prefix_width']!=width or not flow['input_output_sites_disjoint']:raise ValueError('BF16 bitflow width/ownership mismatch')
    factor_loads=[defs[k] for k in flow['factor_sites'] if defs[k]['opcode']=='load']
    output_store_ids=set(flow['output_shared_store_sites'])
    expected_global={'blockIdx.x':t['buffers'][input_name]['shape'][1]*2,'tile':width*2,'threadIdx.x':2};public=[];shared_stores=[];input_shared_stores=[];observed_words=set()
    for i in ins:
        if i['opcode'] not in ('load','store'):continue
        p,w,args=memory(i)
        if p is None:raise ValueError('prefix unknown memory root '+i['id'])
        root,offset=p
        if root in (input_name,output_name):
            if root!=(input_name if i['opcode']=='load' else output_name) or w!=2 or offset!=expected_global:raise ValueError('prefix native public root/direction/address differs '+i['text'])
            public.append(i)
        elif root=='dynamic_shared' and i['opcode']=='store':
            if offset=={'threadIdx.x':2,**({'':incoming} if incoming else {})}:
                _,v=typed(args[0]);source=defs.get(v.removeprefix('%'))
                if source is None or source['opcode']!='load' or memory(source)[0]!=(input_name,expected_global):raise ValueError('prefix native global->shared data mismatch')
                input_shared_stores.append(i)
            elif set(offset)<={''}:
                if i['id'] not in output_store_ids:raise ValueError('BF16 unproved output shared write')
                base=offset.get('',0);slots=set(range((base-outgoing)//2,(base-outgoing+w)//2))
                if slots&observed_words:raise ValueError('BF16 duplicate output words')
                observed_words|=slots;shared_stores.append(i)
            else:raise ValueError('prefix foreign shared write '+i['text'])
        elif root=='dynamic_shared':pass # factor origins and global-output load checked separately
        else:raise ValueError('prefix memory outside admitted shared/public roots')
    if len(public)!=2 or observed_words!=set(range(width)):raise ValueError('prefix complete public/output memory coverage not proved')
    out=next(i for i in public if i['opcode']=='store');_,v=typed(memory(out)[2][0]);load=defs.get(v.removeprefix('%'))
    if load is None or load['opcode']!='load' or memory(load)[0]!=('dynamic_shared',{'':outgoing,'threadIdx.x':2}):raise ValueError('prefix native shared->global data mismatch')
    # Entire reachable CFG: outer loop and leader path, no hidden work branch.
    header=phi['block'];leader=shared_stores[0]['block'];join=out['block']
    conditions=[i for i in ins if i['opcode']=='br' and len(i['successors'])==2]
    tid=next(i['result'] for i in ins if 'llvm.mxc.thread.id.x' in i['callees'])
    cmp=next((i for i in ins if i['opcode']=='icmp' and re.search(r'icmp eq i32 %'+re.escape(tid)+r', 0(?:,|$)',i['text'])),None)
    if len(fn['blocks'])!=5 or len(conditions)!=2 or cmp is None:raise ValueError('prefix CFG outside full closed loop/leader contract')
    lead=next((i for i in conditions if i['operands'][0]==cmp['result']),None);term=next((i for i in conditions if i['operands'][0]==latch[0]['result']),None)
    if lead is None or lead['block']!=header or tuple(lead['successors'])!=(leader,join) or term is None or term['block']!=join:raise ValueError('prefix native leader/tile branch mismatch')
    if any(i['block']!=header for i in operations+[defs[i['operands'][1]] for i in operations]) or any(i['block']!=leader for i in shared_stores):raise ValueError('prefix participation differs across native paths')
    barriers=[i for i in ins if 'llvm.mxc.barrier' in i['callees']]
    if len(barriers)!=2 or barriers[0]['block']!=header or barriers[1]['block']!=join:raise ValueError('prefix two synchronization phases differ')
    fences=[i for i in ins if i['opcode']=='fence']
    if len(fences)!=4:raise ValueError('prefix native fence coverage differs')
    for barrier in barriers:
        pos=ins.index(barrier)
        if not ('fence syncscope("block") release' in ins[pos-1]['text'] and 'fence syncscope("block") acquire' in ins[pos+1]['text']):raise ValueError('prefix barrier release/acquire ordering differs')
    memory_covered={i['id'] for i in public+shared_stores+input_shared_stores+factor_loads+[load]}
    if len(input_shared_stores)!=1 or any(i['id'] not in memory_covered for i in ins if i['opcode'] in ('load','store')):raise ValueError('prefix unmapped/duplicate native memory work')
    owned=set(flow['factor_sites'])|set(flow['round_and_pack_sites'])|set(pointer.affine_cache)|set(pointer.ptr_cache)|{i['result'] for i in operations+[phi,iv,inc,latch[0],cmp,load] if i['result']}
    unowned=[]
    for i in ins:
        if i['opcode'] in ('br','ret','fence') or i['id'] in memory_covered:continue
        if i['callees'] and all(c in allowed_calls or c.startswith('llvm.lifetime.') for c in i['callees']):continue
        if i['result'] not in owned:unowned.append(i['text'])
    if unowned:raise ValueError('prefix unowned native execution sites: '+repr(unowned[:4]))
    return {'schema':'ts-c500.bf16-prefix-native/1','status':'pass','bitflow':flow,'source_shared_offsets':offsets,'public_byte_coefficients':expected_global,'native_blocks':fn['blocks'],'leader_condition':cmp['text'],'actual_tile_bound':tiles,'prefix_steps':width,'scope':'BF16 exact word extension, IEEE FP32 ordered prefix and full RNE/canonical-NaN/packing source graph plus five-block cooperative CFG; not all-input/final ISA/FTZ certification'}

