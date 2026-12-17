"""Independent LLVM19 FP16 ordered-prefix def-use/byte/CFG proof.

Every factor is traced bit-for-bit to its shared tile word; every rounded
prefix is traced bit-for-bit into its exact shared output slot. No numerical
classification guesses, case names, extractor/IR facts or latency inputs.
"""
import ast,re
from .parsers.static import name,split_args
from .spatial_value_audit import LLVMSpatial,plus,scale
from .llvm_value_audit import syntax_typed,FLAGS
from .value_machine import size


def source_control(t,m,update,rounding):
    from .register_audit import linear_ast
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
    acc=name(update.targets[0].value);private=name(update.value.right.value)
    promote=next(st for st in t['stores'] if name(st.targets[0].value)==private and isinstance(st.value,ast.Call))
    copy=next(st for st in t['stores'] if isinstance(st.value,ast.Subscript) and name(st.value.value)==acc and name(st.targets[0].value)!=acc)
    initial=next(st for st in t['stores'] if name(st.targets[0].value)==acc and isinstance(st.value,ast.Call))
    if indices(initial.targets[0])!=({},) or name(initial.value.func)!='T.float32' or initial.value.args[0].value!=1.:raise ValueError('prefix TIR initialization differs')
    if indices(update.targets[0])!=({},) or indices(update.value.left)!=({},) or indices(update.value.right)!=({},{'lane':1}):raise ValueError('prefix TIR recurrence indices differ')
    if name(promote.value.func)!='T.Cast' or promote.value.args[0].value!='float32' or indices(promote.targets[0])!=({},{'lane':1}) or indices(promote.value.args[1])!=({},{'lane':1}):raise ValueError('prefix TIR promote/copy lanes differ')
    if indices(copy.targets[0])!=({},{'lane':1}) or indices(copy.value)!=({},):raise ValueError('prefix TIR per-prefix destination differs')
    if name(rounding.value.func)!='T.Cast' or rounding.value.args[0].value!='float16' or indices(rounding.targets[0])!=({},{'lane':1}) or indices(rounding.value.args[1])!=({},{'lane':1}):raise ValueError('prefix TIR rounding lane differs')
    return {'source_copy_predicates':facts,'source_phase_indices':'all seven initial/copy/promote/ordered-update/prefix-write/round/global-write statements independently checked','lowering':'proved-true copy bounds removed; actual MACA/LLVM leader predicate independently checked and retained in IR','prefix_outside_TIR_condition':True}


class PrefixPointers(LLVMSpatial):
    def __init__(self,fn,parameters,globals_,domain,threads,lanes,text,iv,shared):
        super().__init__(fn,parameters,globals_,domain,threads,lanes,text);self.iv=iv;self.shared=shared
    def affine(self,token,seen=()):
        if token.removeprefix('%')==self.iv:return {'tile':1}
        return super().affine(token,seen)
    def pointer(self,token,seen=()):
        token=token.strip()
        if token=='@'+self.shared:return 'dynamic_shared',{}
        if token.startswith('getelementptr inbounds ('):
            args=split_args(token[len('getelementptr inbounds ('):-1]);_,p=syntax_typed(args[1]);root,offset=self.pointer(p,seen);_,v=syntax_typed(args[2]);return root,plus(offset,scale(self.affine(v),self.typed_size(args[0])))
        return super().pointer(token,seen)


def verify_native(by,t,m,ll,operations,conversions,phi,tiles,width,input_name,output_name,shared_in,shared_out):
    if len(ll['reachable'])!=1:raise ValueError('prefix native helper multiplicity unproved')
    fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};raw=by['compile_input'].payload
    allowed_calls={'llvm.mxc.block.id.x','llvm.mxc.thread.id.x','llvm.mxc.barrier','llvm.convert.from.fp16.f32','llvm.mxc.gethwreg','llvm.mxc.sethwreg'}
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
    # Factor words after native integer extraction of scalarized vector loads.
    bits_cache={}
    def origin(token):
        token=token.removeprefix('%')
        if token in bits_cache:return bits_cache[token]
        if token not in defs:raise ValueError('prefix factor literal/unproved operand '+token)
        i=defs[token];b=body(i);op=i['opcode']
        if op=='load':
            p,w,_=memory(i)
            if p is None or p[0]!='dynamic_shared' or set(p[1])-{''}:raise ValueError('prefix factor not uniform shared tile')
            result=(p[1].get('',0)*8,w*8)
        elif op=='trunc':
            src,dst=b[len(op)+1:].rsplit(' to ',1);_,v=typed(src);start,n=origin(v);new=int(dst[1:])
            if new>n:raise ValueError('prefix invalid bit truncation')
            result=(start,new)
        elif op=='lshr':
            args=split_args(b[len(op)+1:]);_,v=typed(args[0]);start,n=origin(v);shift=int(args[1]);
            if not 0<=shift<n:raise ValueError('prefix factor shift exceeds word')
            result=(start+shift,n-shift)
        else:raise ValueError('prefix factor producer outside bit-extraction contract: '+i['text'])
        bits_cache[token]=result;return result
    factor_receipts=[]
    for j,conv in enumerate(conversions):
        args=split_args(re.search(r'@llvm\.convert\.from\.fp16\.f32\((.*)\)',body(conv))[1]);typ,v=typed(args[0]);observed=origin(v)
        if typ!='i16' or observed!=(incoming*8+j*16,16):raise ValueError('prefix native converted factor slot mismatch '+str(j)+' '+repr(observed))
        factor_receipts.append({'convert':conv['result'],'source_bit':observed[0],'bits':16,'prefix_operation':operations[j]['result']})
    # Packed output word provenance: labels for each bit, zeros from zext.
    rounded={};packed_cache={}
    for i in ins:
        if i['opcode']=='fptrunc':
            src,dst=body(i)[len('fptrunc '):].rsplit(' to ',1);typ,v=typed(src)
            if typ!='float' or dst!='half' or v.removeprefix('%') not in {x['result'] for x in operations}:raise ValueError('prefix extra/foreign rounding')
            rounded[i['result']]=next(j for j,x in enumerate(operations) if x['result']==v.removeprefix('%'))
    if len(rounded)!=width or set(rounded.values())!=set(range(width)):raise ValueError('prefix rounded results not bijective')
    for ident in rounded:
        pos=ins.index(defs[ident])
        if pos<2 or pos+1>=len(ins):raise ValueError('prefix rounding state frame absent')
        save,set_mode,restore=ins[pos-2],ins[pos-1],ins[pos+1]
        if tuple(save['callees'])!=('llvm.mxc.gethwreg',) or not re.search(r'@llvm\.mxc\.gethwreg\(i32 2177\)',save['text']) or not re.search(r'@llvm\.mxc\.sethwreg\(i32 2177, i32 0\)',set_mode['text']) or not re.search(r'@llvm\.mxc\.sethwreg\(i32 2177, i32 %'+re.escape(save['result'])+r'\)',restore['text']):raise ValueError('prefix native RN/save/restore frame differs')
    def packed(token):
        token=token.removeprefix('%')
        if token in packed_cache:return packed_cache[token]
        if token in rounded:result=tuple((rounded[token],k) for k in range(16))
        else:
            if token not in defs:raise ValueError('prefix packed literal not proved')
            i=defs[token];b=body(i);op=i['opcode']
            if op in ('bitcast','zext'):
                src,dst=b[len(op)+1:].rsplit(' to ',1);_,v=typed(src);a=packed(v);new=size(dst)*8
                if len(a)>new or op=='bitcast' and len(a)!=new:raise ValueError('prefix packed cast width')
                result=a+(None,)*(new-len(a))
            elif op in ('shl','or'):
                args=split_args(b[len(op)+1:]);_,v=typed(args[0]);a=packed(v)
                if op=='shl':
                    shift=int(args[1]);result=((None,)*shift+a)[:len(a)]
                else:
                    other=packed(args[1].strip())
                    if len(other)!=len(a) or any(x is not None and y is not None for x,y in zip(a,other)):raise ValueError('prefix overlapping output packing')
                    result=tuple(x if x is not None else y for x,y in zip(a,other))
            else:raise ValueError('prefix unsupported output data producer '+i['text'])
        packed_cache[token]=result;return result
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
                base=offset.get('',0);_,v=typed(args[0]);word=packed(v)
                if len(word)!=w*8 or (base-outgoing)%2:raise ValueError('prefix output packing byte alignment')
                expected=tuple(((base-outgoing)//2+k//16,k%16) for k in range(w*8))
                if word!=expected:raise ValueError('prefix native packed output slot differs '+str(base))
                slots=set(range((base-outgoing)//2,(base-outgoing+w)//2))
                if slots&observed_words:raise ValueError('prefix duplicate output words')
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
    if any(i['block']!=header for i in operations+conversions) or any(i['block']!=leader for i in shared_stores):raise ValueError('prefix participation differs across native paths')
    barriers=[i for i in ins if 'llvm.mxc.barrier' in i['callees']]
    if len(barriers)!=2 or barriers[0]['block']!=header or barriers[1]['block']!=join:raise ValueError('prefix two synchronization phases differ')
    fences=[i for i in ins if i['opcode']=='fence']
    if len(fences)!=4:raise ValueError('prefix native fence coverage differs')
    for barrier in barriers:
        pos=ins.index(barrier)
        if not ('fence syncscope("block") release' in ins[pos-1]['text'] and 'fence syncscope("block") acquire' in ins[pos+1]['text']):raise ValueError('prefix barrier release/acquire ordering differs')
    factor_loads=[defs[k] for k in bits_cache if defs[k]['opcode']=='load']
    memory_covered={i['id'] for i in public+shared_stores+input_shared_stores+factor_loads+[load]}
    if len(input_shared_stores)!=1 or any(i['id'] not in memory_covered for i in ins if i['opcode'] in ('load','store')):raise ValueError('prefix unmapped/duplicate native memory work')
    owned=set(bits_cache)|set(packed_cache)|set(pointer.affine_cache)|set(pointer.ptr_cache)|{i['result'] for i in operations+conversions+[phi,iv,inc,latch[0],cmp,load] if i['result']}
    from .parsers.native_support import codec_slice
    codec_ids={i['id'] for i in codec_slice(ins)}
    unowned=[]
    for i in ins:
        if i['opcode'] in ('br','ret','fence') or i['id'] in memory_covered:continue
        if i['callees'] and all(c in {'llvm.mxc.block.id.x','llvm.mxc.thread.id.x','llvm.mxc.barrier','llvm.convert.from.fp16.f32'} or c.startswith('llvm.lifetime.') for c in i['callees']):continue
        if i['id'] in codec_ids:continue
        if i['result'] not in owned:unowned.append(i['text'])
    if unowned:raise ValueError('prefix unowned native execution sites: '+repr(unowned[:4]))
    return {'schema':'ts-c500.ordered-prefix-native/1','status':'pass','factor_word_mapping':factor_receipts,'rounded_output_words':len(observed_words),'source_shared_offsets':offsets,'public_byte_coefficients':expected_global,'native_blocks':fn['blocks'],'leader_condition':cmp['text'],'actual_tile_bound':tiles,'prefix_steps':width,'scope':'closed FP16 conversion/FP32 FMUL carry/half packing graph and complete five-block loop/leader CFG; not arbitrary ISA behavior'}
