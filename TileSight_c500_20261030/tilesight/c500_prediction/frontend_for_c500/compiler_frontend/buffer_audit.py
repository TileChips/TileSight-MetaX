"""Independent source-to-buffer contract; no extractor or builder imports."""
import ast
import math
from .parsers.static import name,literal,call

DT={'bfloat16':'bf16','float16':'fp16','float32':'fp32','int64':'i64','int32':'i32','bool':'bool'}
CT={'bfloat16_t':'bf16','half_t':'fp16','float':'fp32','int64_t':'i64','int':'i32'}
def contiguous(shape):return tuple(math.prod(shape[i+1:]) for i in range(len(shape)))
def constants(values):
    if any(x.op!='const' for x in values):raise ValueError('buffer shape/stride not literal in bounded support domain')
    return tuple(x.value for x in values)

def expected_buffers(by,t,m):
    result={}
    arrays={x['buffer']:x for x in m['private_arrays']}
    for ident,b in t['buffers'].items():
        shape=b['shape'];space='global' if b['scope']=='global' else 'shared' if b['scope'].startswith('shared') else 'private'
        if space=='private' and ident in arrays:
            shape=(arrays[ident]['elements'],)
            if CT[arrays[ident]['ctype']]!=DT[b['dtype']]:raise ValueError('source private lowering dtype conflict')
        result[ident]={'shape':shape,'strides':b['strides'] or contiguous(shape),'dtype':DT[b['dtype']],'space':space,'alias':None,'offset':None}
    for ident,array in arrays.items():
        if ident not in result:result[ident]={'shape':(array['elements'],),'strides':(1,),'dtype':CT[array['ctype']],'space':'private','alias':None,'offset':None,'optional_source_temporary':True}
    tensors=by['inputs'].payload['tensors'];public={k:b for k,b in t['buffers'].items() if b['scope']=='global'}
    if all(x['name'] in public for x in tensors):
        for tensor in tensors:
            b=public[tensor['name']]
            if tuple(tensor['shape'])!=b['shape'] or tuple(tensor['stride'])!=(b['strides'] or contiguous(b['shape'])):raise ValueError('public tensor shape/stride conflict')
        return result
    # Independently follow actual operand expressions through both frozen
    # wrapper functions, including nested _flat arguments and contiguous calls.
    wrappers={x.id:x for x in by.values()}
    trees={key:ast.parse(wrappers[key].payload) for key in ('wrapper_operator','wrapper_kernel','wrapper_flat')}
    op=[fn for fn in ast.walk(trees['wrapper_operator']) if isinstance(fn,ast.FunctionDef) and [a.arg for a in fn.args.args]==['self','input','other'] and any(isinstance(c,ast.Call) and name(c.func)=='kernel' and len(c.args)==2 for c in ast.walk(fn))]
    k=[fn for fn in ast.walk(trees['wrapper_kernel']) if isinstance(fn,ast.FunctionDef) and [a.arg for a in fn.args.args]==['self','a','b'] and any(isinstance(c,ast.Call) and name(c.func)=='self._compiled_fn' for c in ast.walk(fn))]
    flat=[fn for fn in ast.walk(trees['wrapper_flat']) if isinstance(fn,ast.FunctionDef) and fn.name=='_flat']
    if len(op)!=1 or len(k)!=1 or len(flat)!=1:raise ValueError('ambiguous frozen public wrapper')
    if not any(isinstance(x,ast.Return) and call(x.value,'reshape') and name(x.value.func)=='t.reshape' and literal(x.value.args[0])==-1 for x in ast.walk(flat[0])):raise ValueError('unproved contiguous flatten')
    opcall=next(c for c in ast.walk(op[0]) if isinstance(c,ast.Call) and name(c.func)=='kernel' and len(c.args)==2)
    opmap=dict(zip([a.arg for a in k[0].args.args[1:]],[name(a) for a in opcall.args]))
    for public_name in opmap.values():
        if not any(isinstance(x,ast.Assign) and name(x.targets[0])==public_name and call(x.value,'contiguous') and name(x.value.func)==public_name+'.contiguous' for x in ast.walk(op[0])):raise ValueError('public contiguous relation missing')
    native=next(c for c in ast.walk(k[0]) if isinstance(c,ast.Call) and name(c.func)=='self._compiled_fn')
    order=[]
    for argument in native.args:
        if not call(argument,'_flat') or len(argument.args)!=1:raise ValueError('compiled operand not explicit flatten')
        order.append(opmap[name(argument.args[0])])
    formals=[next(ident for ident,b in public.items() if b['handle']==handle) for handle in t['args']][:len(order)]
    if by['invocation'].payload.get('constructor',{}).get('alpha')!=1:raise ValueError('pure-add wrapper alpha domain')
    for kernel_name,public_name in zip(formals,order):
        tensor=next(x for x in tensors if x['name']==public_name);shape=tuple(tensor['shape']);stride=tuple(tensor['stride'])
        if stride!=contiguous(shape) or math.prod(shape)!=math.prod(result[kernel_name]['shape']):raise ValueError('flattened shape or contiguous stride conflict')
        root='public_'+public_name
        result[root]={'shape':shape,'strides':stride,'dtype':DT[tensor['dtype']],'space':'global','alias':None,'offset':None,'public_backing':True}
        result[kernel_name]['alias']=root;result[kernel_name]['offset']=0
    return result

def check_buffers(by,t,m,ir):
    expected=expected_buffers(by,t,m);expected.update(derived_buffers(by,t,m));actual={b.id:b for b in ir.buffers};errors=[]
    for ident,b in expected.items():
        a=actual.get(ident)
        if a is None:
            if not b.get('optional_source_temporary'):errors.append(ident+':missing')
            continue
        if constants(a.shape)!=tuple(b['shape']):errors.append(ident+':shape')
        if constants(a.strides)!=tuple(b['strides']):errors.append(ident+':stride')
        if a.storage_dtype!=b['dtype'] or a.space!=b['space']:errors.append(ident+':dtype/space')
        if a.scope!='root':errors.append(ident+':allocation scope')
        # Every source allocation is a root unless a frozen view establishes
        # an alias. Includes outputs/private/workspace, not just public inputs.
        if a.alias_of!=b['alias']:errors.append(ident+':source allocation alias')
        if (b['space']!='shared' or b.get('derived_logical')) and (a.byte_offset.value if a.byte_offset else None)!=b['offset']:errors.append(ident+':allocation/view offset')
        inputs={v['name'] for v in by['inputs'].payload['tensors']}
        identity='kernel_view' if b['alias'] else 'public_input' if ident in inputs or b.get('public_backing') else 'public_output' if b['space']=='global' else 'workspace'
        if b.get('derived_logical'):identity='workspace'
        if a.identity!=identity:errors.append(ident+':allocation identity')
        lifetime='thread-private logical array, not physical register allocation' if ident in t['buffers'] and ident in {v['buffer'] for v in m['private_arrays']} else ''
        if a.lifetime!=lifetime:errors.append(ident+':allocation lifetime')
        if (b['space']!='shared' or b.get('derived_logical')) and (not isinstance(a.layout,str) or not a.layout.startswith('row_major logical view')):errors.append(ident+':layout')
        if b['space']=='shared':
            physical=next((name(kw.value) for kw in t['buffers'].get(ident,{}).get('node',ast.Constant()).value.keywords if kw.arg=='data'),ident) if ident in t['buffers'] else ident
            offset=next((x['byte_offset'] for x in m['shared'] if x['buffer']==physical),None)
            if offset is not None and (a.byte_offset is None or a.byte_offset.value!=offset):errors.append(ident+':shared base offset')
    if set(actual)-set(expected):errors.append('unproved extra allocations '+repr(sorted(set(actual)-set(expected))))
    return errors,expected


def derived_buffers(by,t,m):
    """Canonical logical SSA/staging views from independently read sources.

    These are NOT extra physical allocations. Detailed scan/arg/matrix audits
    independently establish the source macro and lifetime ordering. This table
    closes root/type/shape contracts for their logical expanded temporaries.
    No candidate IR node supplies an expected buffer identity.
    """
    from .parsers.static import llvm_module
    ll=llvm_module(by['llvm'].payload,m['symbol']);native=[i for f in ll['reachable'] for i in f['instructions']];result={}
    def add(ident,dtype,length,space='private',alias=None,offset=None):
        result[ident]={'shape':(length,),'strides':(1,),'dtype':dtype,'space':space,'alias':alias,'offset':offset,'derived_logical':True}
    matrix=any(call(x,'gemm') for x in t['calls']);arg=any(call(x,'loop_break') for x in t['calls'])
    updates=[st for st in t['stores'] if isinstance(st.value,ast.BinOp) and isinstance(st.value.op,ast.Add) and isinstance(st.value.left,ast.Subscript) and name(st.targets[0].value)==name(st.value.left.value)]
    if not updates and not matrix and not arg:
        # New multiply prefix: derive the two scalarized staging views from
        # raw source domains, never from candidate names or its family claim.
        products=[st for st in t['stores'] if isinstance(st.value,ast.BinOp) and isinstance(st.value.op,ast.Mult) and isinstance(st.value.left,ast.Subscript) and name(st.targets[0].value)==name(st.value.left.value)]
        if len(products)==1:
            enclosing=[l for l in t['loops'] if l['kind']=='range' and l['line']<products[0].lineno<=l['end_line']]
            if len(enclosing)==2 and enclosing[-1]['extent']==m['threads'] and sum(i['opcode']=='fmul' for i in native)==m['threads'] and len({b['dtype'] for b in t['buffers'].values() if b['scope']=='global'})==1 and all(b['dtype'] in ('float16','bfloat16') for b in t['buffers'].values() if b['scope']=='global'):
                updates=products
    if not matrix and not arg and updates:
        update=updates[0];loops=sorted([l for l in t['loops'] if l['kind']=='range' and l['line']<update.lineno<=l['end_line']],key=lambda x:x['line'])
        if len(loops)!=2:raise ValueError('unproved scan staging lifetime')
        width=loops[-1]['extent'];bf16=all(b['dtype']=='bfloat16' for b in t['buffers'].values() if b['scope']=='global')
        if bf16 and (width!=m['threads'] or sum(i['opcode'] in ('fadd','fmul') for i in native)!=width):raise ValueError('unproved BF16 prefix staging')
        add('tile_storage_view' if bf16 else 'tile_half_view','bf16' if bf16 else 'fp16',width);add('round_storage_view' if bf16 else 'round_half_view','bf16' if bf16 else 'fp16',width)
    if arg:
        for prefix in ('nan_search','match_search'):
            add(prefix+'_value','fp32',1);add(prefix+'_flag','bool',1);add(prefix+'_index','i64',1)
        add('chosen_index','i64',1);add('sanitize_value','fp32',1);add('workspace_peer','fp32',1)
        copies=[x for x in t['calls'] if call(x,'copy')];source_inputs={v['name'] for v in by['inputs'].payload['tensors']};destinations=[name(x.args[1].args[0].value) for x in copies if name(x.args[0].args[0].value) in source_inputs]
        if len(destinations)!=1:raise ValueError('arg shared staging root not unique')
        root=destinations[0];offsets={x['buffer']:x['byte_offset'] for x in m['shared']}
        if 'workspace' not in offsets or offsets['workspace']!=offsets.get(root):raise ValueError('unproved allreduce shared lifetime reuse')
        add('workspace','fp32',m['threads'],'shared',root,offsets['workspace'])
        exchanges=[i for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}]
        for ordinal,_ in enumerate(exchanges):add('exchange_value_'+str(ordinal),'fp32',1)
        if any(set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'} for i in native):add('lane_identity_token','i32',1)
    if any('llvm.mxc.gethwreg' in i['callees'] for i in native) and not arg:add('rounding_state_token','i32',1)
    # The BF16 closed RNE/NaN/pack helper is inlined and has no CSR state.
    # Its IR token is a logical macro-coverage marker, not device storage.
    if (not arg and '__float22bfloat162_rn' in by['compile_input'].payload and
        any(i['opcode']=='fcmp' and 'uno float' in i['text'] for i in native)):
        add('bf16_rounding_state_token','i32',1)
        # This is a macro coverage marker, not actual compiler CSR storage.
        # Explicit BF16 prefix primitive owners need no extra state allocation.
        # If any node/support uses the marker, validate_ir still requires it;
        # format/native ownership and all real memory are independently audited.
        result['bf16_rounding_state_token']['optional_source_temporary']=True
    return result
