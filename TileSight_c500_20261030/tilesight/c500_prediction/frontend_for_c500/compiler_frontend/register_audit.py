"""Independent compiled register-copy audit: source facts, real memory, work.

Does not import/call family model/extract/Builder. Basic syntax contracts and
intrinsic signature data are shared; expected facts are re-derived here.
"""
import ast,re,math,json,collections
from pathlib import Path
from .parsers.static import tir_model,maca_model,host_model,llvm_module,name,literal,call,split_args
from .parsers.copy_sites import public_copies
from .cpu_memory_audit import Memory,value,quantize,SIZE
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine,AUDIT_VERSION,validate_audit
DT={'float16':'fp16','bfloat16':'bf16','float32':'fp32','float64':'fp64','int8':'i8','uint8':'u8','int32':'i32','int64':'i64','bool':'bool'}
CT={'half_t':'fp16','bfloat16_t':'bf16','float':'fp32','signed char':'i8','unsigned char':'u8','uchar':'u8','bool':'bool','int':'i32','int64_t':'i64'}
REGISTRY={r['symbol']:r for r in json.loads(Path(__file__).parent.joinpath('parsers/native_value_registry.json').read_text())['rules']}
TYPES=r'<\d+ x (?:half|float|i\d+)>|ptr(?: addrspace\(\d+\))?|void|double|float|half|i\d+'


def linear_ast(node,environment):
    if isinstance(node,ast.Name):return linear_ast(environment[node.id],environment) if node.id in environment else {node.id:1}
    if isinstance(node,ast.Constant):return {'':node.value} if node.value else {}
    if isinstance(node,ast.BinOp):
        left,right=linear_ast(node.left,environment),linear_ast(node.right,environment)
        if isinstance(node.op,(ast.Add,ast.Sub)):
            result=dict(left)
            for k,v in right.items():result[k]=result.get(k,0)+(-1 if isinstance(node.op,ast.Sub) else 1)*v
            return {k:v for k,v in result.items() if v}
        if isinstance(node.op,ast.Mult):
            if set(left)<={''}:return {k:left.get('',0)*v for k,v in right.items() if left.get('',0)*v}
            if set(right)<={''}:return {k:right.get('',0)*v for k,v in left.items() if right.get('',0)*v}
    raise ValueError('source address is outside independent affine proof')


def linear_ir(expr):
    if expr.op=='const':return {'':expr.value} if expr.value else {}
    if expr.op=='symbol':return {expr.symbol:1}
    if expr.op=='cast':return linear_ir(expr.args[0])
    if expr.op in {'add','sub'}:
        result=linear_ir(expr.args[0])
        for k,v in linear_ir(expr.args[1]).items():result[k]=result.get(k,0)+(-1 if expr.op=='sub' else 1)*v
        return {k:v for k,v in result.items() if v}
    if expr.op=='mul':
        a,b=map(linear_ir,expr.args)
        if set(a)<={''}:return {k:a.get('',0)*v for k,v in b.items() if a.get('',0)*v}
        if set(b)<={''}:return {k:b.get('',0)*v for k,v in a.items() if b.get('',0)*v}
    raise ValueError('candidate address is not proved affine; corners are insufficient')


def public_bindings(by,t,inputs):
    """Independent positional trace, with metadata identities as reference."""
    tensors=by['inputs'].payload['tensors'];buffers=t['buffers']
    if all(x['name'] in buffers for x in tensors):return {x['name']:x for x in tensors}
    from .parsers.call_binding import forwarding_trace
    order,masks,proof=forwarding_trace(by)
    actual_inputs=set(inputs);inputs=[next(k for k,v in buffers.items() if v['handle']==handle) for handle in t['args'] if any(v['handle']==handle and k in actual_inputs for k,v in buffers.items())]
    if len(order)!=len(inputs) or len(set(order))!=len(tensors):raise ValueError('public/kernel trace is not a bijection')
    for index,(formal,public) in enumerate(zip(inputs,order)):
        meta=next(x for x in tensors if x['name']==public);dtype=DT[buffers[formal]['dtype']]
        if DT[meta['dtype']]!=dtype and not (index in masks and meta['dtype']=='bool' and dtype=='u8'):raise ValueError('unproved public storage reinterpret')
    return {formal:next(x for x in tensors if x['name']==actual) for formal,actual in zip(inputs,order)}


def source_value_tuple(node,bufs,aliases,expected=None):
    """A source-side semantic tree; never reads the candidate IR to infer type."""
    def promote(x,dt):return x if x[1]==dt else ('cast',dt,(x,))
    if isinstance(node,ast.Name):return source_value_tuple(aliases[node.id],bufs,aliases,expected)
    if isinstance(node,ast.Constant):return ('const',expected or ('bool' if type(node.value) is bool else 'fp32' if type(node.value) is float else 'i64'),node.value)
    if isinstance(node,ast.Subscript):return ('load',DT[bufs[name(node.value)]['dtype']],name(node.value),'lane')
    if isinstance(node,ast.UnaryOp):
        op='not' if isinstance(node.op,ast.Not) else 'neg' if isinstance(node.op,ast.USub) else 'bit_not';v=source_value_tuple(node.operand,bufs,aliases,'bool' if op=='not' else expected);return (op,v[1],(v,))
    if isinstance(node,(ast.BinOp,ast.Compare)):
        names={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.FloorDiv:'floordiv',ast.Mod:'mod',ast.Pow:'pow',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor',ast.LShift:'shift_left',ast.RShift:'shift_right',ast.Gt:'gt',ast.GtE:'ge',ast.Lt:'lt',ast.LtE:'le',ast.Eq:'eq',ast.NotEq:'ne'}
        comparison=isinstance(node,ast.Compare);op=names[type(node.ops[0]) if comparison else type(node.op)];a=source_value_tuple(node.left,bufs,aliases,None if comparison else expected);b=source_value_tuple(node.comparators[0] if comparison else node.right,bufs,aliases,a[1]);dt=a[1] if a[1]==b[1] else 'fp32' if 'fp32' in (a[1],b[1]) else a[1]
        return (op,'bool' if comparison else dt,(promote(a,dt),promote(b,dt)))
    if isinstance(node,ast.BoolOp):
        xs=[source_value_tuple(x,bufs,aliases,'bool') for x in node.values];r=xs[0]
        for x in xs[1:]:r=('and' if isinstance(node.op,ast.And) else 'or','bool',(r,x))
        return r
    if isinstance(node,ast.Call):
        fn=name(node.func).split('.')[-1]
        if fn in DT:
            v=literal(node.args[0]);dt=DT[fn]
            if type(v) is str:return ({'nan':'nan','inf':'positive_infinity','-inf':'negative_infinity'}[v],dt,())
            return ('const',dt,v)
        if fn=='Cast':return ('cast',DT[literal(node.args[0])],(source_value_tuple(node.args[1],bufs,aliases),))
        if fn=='infinity':return ('positive_infinity',DT[literal(node.args[0])],())
        if fn=='if_then_else':
            a=source_value_tuple(node.args[1],bufs,aliases,expected);b=promote(source_value_tuple(node.args[2],bufs,aliases,a[1]),a[1]);return ('select',a[1],(source_value_tuple(node.args[0],bufs,aliases,'bool'),a,b))
        if fn=='call_extern':
            if (literal(node.args[0]),literal(node.args[1]))!=('float32','__fdividef'):raise ValueError('unproved extern semantics')
            return ('div','fp32',tuple(source_value_tuple(x,bufs,aliases,'fp32') for x in node.args[2:]))
        mapper={'fabs':'abs','__log':'log','bitwise_and':'bit_and','bitwise_or':'bit_or','shift_left':'shift_left','shift_right':'shift_right'};op=mapper.get(fn,fn)
        xs=[source_value_tuple(node.args[0],bufs,aliases,None if fn=='isnan' else expected)]
        xs.extend(promote(source_value_tuple(x,bufs,aliases,xs[0][1]),xs[0][1]) for x in node.args[1:]);return (op,'bool' if fn=='isnan' else xs[0][1],tuple(xs))
    raise ValueError('source semantic grammar gap '+ast.dump(node))


def candidate_value_tuple(e):
    if e.op=='const':return ('const',e.dtype,e.value)
    if e.op=='load':
        if len(e.args)!=1 or e.args[0].op!='symbol' or e.args[0].symbol!='lane':raise ValueError('actual private value address differs')
        return ('load',e.dtype,e.buffer,'lane')
    return (e.op,e.dtype,tuple(candidate_value_tuple(x) for x in e.args))


def semantic_value(tree,loads):
    op,dt,*tail=tree
    if op=='const':return quantize(tail[0],dt)
    if op=='load':return loads[tail[0]]
    if op=='nan':return math.nan
    if op=='positive_infinity':return math.inf
    if op=='negative_infinity':return -math.inf
    children=tail[0]
    if op=='select':return semantic_value(children[1] if semantic_value(children[0],loads) else children[2],loads)
    xs=[semantic_value(x,loads) for x in children]
    if op=='cast':return quantize(xs[0],dt)
    if op=='isnan':return math.isnan(xs[0])
    functions={'add':lambda a,b:a+b,'sub':lambda a,b:a-b,'mul':lambda a,b:a*b,'div':lambda a,b:a/b,'floordiv':lambda a,b:a//b,'mod':lambda a,b:a%b,'pow':math.pow,'neg':lambda a:-a,'abs':abs,'min':min,'max':max,'copysign':math.copysign,'fmod':math.fmod,'gt':lambda a,b:a>b,'ge':lambda a,b:a>=b,'lt':lambda a,b:a<b,'le':lambda a,b:a<=b,'eq':lambda a,b:a==b,'ne':lambda a,b:a!=b,'and':lambda a,b:a and b,'or':lambda a,b:a or b,'not':lambda a:not a,'bit_and':lambda a,b:a&b,'bit_or':lambda a,b:a|b,'bit_xor':lambda a,b:a^b,'bit_not':lambda a:~a,'shift_left':lambda a,b:a<<b,'shift_right':lambda a,b:a>>b,'exp':math.exp,'exp2':lambda a:2.**a,'log':lambda a:-math.inf if a==0 else math.log(a),'log2':lambda a:-math.inf if a==0 else math.log2(a),'sqrt':math.sqrt,'rsqrt':lambda a:1./math.sqrt(a),'tanh':math.tanh,'sin':math.sin,'cos':math.cos,'erf':math.erf,'floor':math.floor,'ceil':math.ceil,'round':round,'nearbyint':round,'trunc':math.trunc}
    try:r=functions[op](*xs)
    except ValueError:r=math.nan
    except OverflowError:r=math.inf
    except ZeroDivisionError:r=math.copysign(math.inf,xs[0]) if op=='rsqrt' else math.nan if xs[0]==0 else math.copysign(math.inf,xs[0]*math.copysign(1.,xs[1]) if len(xs)>1 else xs[0])
    return quantize(r,dt)


def expected_native_type(x):
    body=x['text'].split(' = ',1)[-1];op=x['opcode']
    if op in {'fcmp','icmp'}:
        m=re.search(r'<(\d+) x ',body);return '<'+m[1]+' x i1>' if m else 'i1'
    if op=='select':return re.match(TYPES,split_args(body[7:])[1]).group(0)
    if op in {'bitcast','addrspacecast','ptrtoint','inttoptr','fptrunc','fpext','trunc','zext','sext','fptosi','fptoui','sitofp','uitofp'}:return re.findall(TYPES,body.rsplit(' to ',1)[-1])[0]
    return x['representation_type']


def audit(bundle,ir,alignment):
    validate_ir(ir);by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});lines=[];diagnostics=[];nodes={n.id:n for n in ir.nodes};buffers={b.id:b for b in ir.buffers};domains={d.id:d for d in ir.domains}
    def check(ident,ok,roles,kind,message):
        refs=tuple(SourceRef(by[r].id,by[r].receipt.sha256,r,'independent '+ident,'compile_00/jit_00') for r in roles);ids=tuple(nodes)
        lines.append(AuditLine(ident,refs,ir.stages[0].symbol,'one archived core register-copy configuration',kind,ids,None,message,'mapped' if ok else 'conflict','' if ok else message))
        if not ok:diagnostics.append(Diagnostic('EVIDENCE_REGISTER_'+ident.upper(),'error',message,ids,'blocks build/freeze/analyze'))
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);ll=llvm_module(by['llvm'].payload,m['symbol']);h=host_model(by['host'].payload,m['symbol'],m['parameters']);resource=by['actual_config'].payload['resources'];stage=ir.stages[0]
    check('helper_domain',len(ll['reachable'])==1,('llvm',),'calling domain','registered scalar domain has one inlined core; defined helpers require explicit invocation multiplicity')
    check('launch',stage.symbol==m['symbol'] and stage.role=='core' and tuple(x.value for x in stage.grid)==t['grid']==tuple(resource['grid_'+a] for a in 'xyz') and tuple(x.value for x in stage.block)==t['block']==tuple(resource['block_'+a] for a in 'xyz') and m['threads']==math.prod(t['block']),('tir','compile_input','actual_config','host'),'actual launch','actual resources/TIR/MACA, no planned configuration fallback')
    check('public_abi',h['public_order']==tuple((next(k for k,b in t['buffers'].items() if b['scope']=='global' and b['handle']==handle),i) for i,handle in enumerate(t['args'])) and all(a==b and b in t['buffers'] for a,b,_ in h['bindings']),('host','tir'),'public ABI','actual host parameter order and device pointer identities')
    check('identity',stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((x.formal,x.actual,x.position) for x in stage.bindings)==h['bindings'],('binary','host'),'separate identities','device binary and host/public ABI independently bound')
    source_ids={a.id:a.receipt.sha256 for a in bundle.artifacts};check('hashes',all(source_ids.get(s.artifact_id)==s.sha256 for n in (*ir.nodes,*ir.buffers,*ir.domains,*ir.dependencies) for s in n.sources),('tir','compile_input','llvm'),'source identity','every source reference is admitted, not a checkout replacement')
    actual_native=[(f.symbol,f.parameters,f.blocks,f.reachable_from,i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for f in ir.native_functions for i in f.instructions];native=[i for f in ll['reachable'] for i in f['instructions']]
    check('native_inventory',actual_native==[(f['symbol'],f['parameters'],tuple(f['blocks']),m['symbol'],i['id'],i['result'],i['opcode'],expected_native_type(i),i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for f in ll['reachable'] for i in f['instructions']],('llvm',),'typed SSA/CFG','exact reachable function/instruction inventory; not alone a semantic proof')
    try:
        arrays={x[1]:{'dtype':CT[x[0]],'length':int(x[2])} for x in re.findall(r'\b('+('|'.join(CT))+r') (\w+)\[(\d+)\];',by['compile_input'].payload)}
        stores=t['stores'];copy=[n for n in t['calls'] if call(n,'copy')];assert len(stores)==1
        store=stores[0];out=name(store.targets[0].value);lanes=arrays[out]['length'];threads=m['threads'];par=[x for x in t['loops'] if x['kind']=='T.parallel' and x['line']<store.lineno<=x['end_line']];assert [x['extent'] for x in par]==[threads,lanes]
        aliases={n.target.id:n.value for n in ast.walk(t['function']) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.lineno<store.lineno};index_expected={par[0]['variable']:lanes,par[1]['variable']:1}
        assert linear_ast(store.targets[0].slice,aliases)==index_expected
        for v in ast.walk(store.value):
            if isinstance(v,ast.Subscript):assert linear_ast(v.slice,aliases)==index_expected
        edges=[(name(n.args[0].args[0].value),name(n.args[1].args[0].value),n) for n in copy];globals_={k for k,v in t['buffers'].items() if v['scope']=='global'};inputs=[a for a,b,_ in edges if a in globals_];bindings=public_bindings(by,t,inputs)
        buffer_errors=[]
        for ident,b in t['buffers'].items():
            actual=buffers.get(ident);dt=DT[b['dtype']];shape=b['shape'] if b['scope']=='global' else (arrays[ident]['length'],)
            if actual is None or actual.space!=('global' if b['scope']=='global' else 'private') or actual.scope!='root' or actual.storage_dtype!=dt or tuple(x.value for x in actual.shape)!=shape or tuple(x.value for x in actual.strides)!=tuple(math.prod(shape[i+1:]) for i in range(len(shape))):buffer_errors.append(ident+':shape/type/stride')
            if ident in bindings:
                meta=bindings[ident];expected_alias=None if meta['name']==ident and tuple(meta['shape'])==b['shape'] and DT[meta['dtype']]==dt else 'public_'+meta['name']
                if actual.alias_of!=expected_alias or (actual.byte_offset.value if actual.byte_offset else None)!=(0 if expected_alias else None):buffer_errors.append(ident+':public alias/offset')
                if expected_alias:
                    root=buffers.get(expected_alias);shape=tuple(meta['shape'])
                    if root is None or root.space!='global' or root.scope!='root' or tuple(x.value for x in root.shape)!=shape or tuple(x.value for x in root.strides)!=tuple(meta['stride']) or root.storage_dtype!=DT[meta['dtype']] or root.alias_of is not None or root.byte_offset is not None or root.identity!='public_input' or root.lifetime!='':buffer_errors.append(ident+':public backing')
            else:
                # Distinct TIR allocations and restrict-qualified actual C
                # formals are roots, including the OUTPUT.  Candidate alias
                # chains cannot supply evidence for their own legitimacy.
                if actual.alias_of is not None or actual.byte_offset is not None:buffer_errors.append(ident+':independent allocation root/offset')
            expected_identity='kernel_view' if ident in bindings and expected_alias else 'public_input' if ident in bindings else 'public_output' if b['scope']=='global' else 'workspace'
            expected_lifetime='thread-private logical array, not physical register allocation' if ident in arrays else ''
            if actual.identity!=expected_identity or actual.lifetime!=expected_lifetime or not isinstance(actual.layout,str) or not actual.layout.startswith('row_major logical view'):buffer_errors.append(ident+':identity/lifetime/layout')
        expected_ids=set(t['buffers'])|set(arrays)
        for formal,meta in bindings.items():
            if meta['name']!=formal or tuple(meta['shape'])!=t['buffers'][formal]['shape'] or DT[meta['dtype']]!=DT[t['buffers'][formal]['dtype']]:expected_ids.add('public_'+meta['name'])
        for ident,source_array in arrays.items():
            actual=buffers.get(ident)
            if actual is None or actual.space!='private' or actual.scope!='root' or actual.storage_dtype!=source_array['dtype'] or tuple(x.value for x in actual.shape)!=(source_array['length'],) or tuple(x.value for x in actual.strides)!=(1,) or actual.alias_of is not None or actual.byte_offset is not None or actual.identity!='workspace':buffer_errors.append(ident+':actual private allocation')
        if set(buffers)!=expected_ids:buffer_errors.append('extra/absent source allocation or public backing')
        check('buffer_binding',not buffer_errors,('tir','compile_input','inputs','host'),'actual buffers and public views',repr(buffer_errors) if buffer_errors else 'full shape/stride/type and frozen public call/flatten alias trace')
        check('parallel_domains',set(domains)=={'threads','lanes'} and domains['threads'].kind=='threads' and domains['threads'].extent.value==threads and domains['threads'].iterator=='tx' and domains['threads'].scope=='root' and domains['threads'].active is None and domains['threads'].dimension=='threadIdx.x' and domains['lanes'].kind=='vector' and domains['lanes'].extent.value==lanes and domains['lanes'].iterator=='lane' and domains['lanes'].scope=='root' and domains['lanes'].active is None and domains['lanes'].dimension=='native_output_lanes',('tir','compile_input'),'count domains','source logical i*L+j bijection to actual tx/lane, all domains exactly once')
        moves=[n for n in ir.nodes if n.kind in {'read','write'}];maths=[n for n in ir.nodes if n.kind=='math'];structure_ok=len(ir.stages)==1 and stage.roots==('thread_region',) and nodes['thread_region'].kind=='parallel' and nodes['thread_region'].domain=='threads' and nodes['scalar_lanes'].kind=='vector' and nodes['scalar_lanes'].domain=='lanes' and nodes['scalar_lanes'].children==('scalar_value',) and tuple(nodes['thread_region'].children)==tuple([n.id for n in moves if n.address.buffer in globals_]+['scalar_lanes']+[n.id for n in moves if n.destination_address.buffer in globals_]) and set(nodes)=={n.id for n in moves}|{'thread_region','scalar_lanes','scalar_value'} and all(n.condition is None for n in ir.nodes)
        check('source_inventory',structure_ok and len(moves)==len(copy) and len(maths)==1 and not any(n.kind in {'for','while','sync','macro'} for n in ir.nodes),('tir','compile_input','llvm'),'canonical source operations','one math owner, one per source transfer, no extra unproven executable nodes')
        physical=public_copies(by['compile_input'].payload,globals_)
        move_errors=[]
        for a,b,source in edges:
            node=next(n for n in moves if n.address.buffer==a and n.destination_address.buffer==b);size=SIZE[buffers[a].storage_dtype];glob=a if a in globals_ else b
            assert math.prod(t['buffers'][glob]['shape'])==stage.grid[0].value*threads*lanes
            assert linear_ast(source.args[0].args[0].slice if a in globals_ else source.args[1].args[0].slice,aliases)=={'bx':threads*lanes}
            if node.work.per_invocation.value!=lanes*size or node.work.unit!='bytes' or set(node.work.domains)!={'threads'}:move_errors.append(node.id+':byte count/domain')
            for address in (node.address,node.destination_address):
                global_access=address.buffer in globals_;expected={'bx':threads*lanes,'tx':lanes} if global_access else {}
                if len(address.indices)!=1 or linear_ir(address.indices[0])!=expected or linear_ir(address.byte_offset)!={k:v*size for k,v in expected.items()} or address.mask.op!='const' or address.mask.value is not True or address.space!=buffers[address.buffer].space:move_errors.append(node.id+':address/space/mask')
            found=[x for x in physical if x['source'] and x['destination'] and x['source']['buffer']==a and x['destination']['buffer']==b]
            if len(found)!=1:move_errors.append(node.id+':actual C vector copy absent/ambiguous')
            else:
                p=found[0]
                for key in ('source','destination'):
                    endpoint=p[key];expected={'bx':threads*lanes,'tx':lanes} if endpoint['buffer'] in globals_ else {}
                    if linear_ir(endpoint['offset'])!=expected or endpoint['bytes']!=lanes*size:move_errors.append(node.id+':C physical copy differs')
        check('physical_copies',not move_errors,('tir','compile_input','llvm'),'full-domain copy proof',repr(move_errors) if move_errors else 'symbolic affine equality, integral coverage, vector byte width and both endpoints, not corner sampling')
        mathnode=maths[0];ref=source_value_tuple(store.value,t['buffers'],aliases,DT[t['buffers'][out]['dtype']]);ref=ref if ref[1]==DT[t['buffers'][out]['dtype']] else ('cast',DT[t['buffers'][out]['dtype']],(ref,))
        check('typed_value_structure',candidate_value_tuple(mathnode.expression)==ref and mathnode.buffer_writes==(out,) and mathnode.destination_address.buffer==out and linear_ir(mathnode.destination_address.indices[0])=={'lane':1} and linear_ir(mathnode.destination_address.byte_offset)=={'lane':SIZE[buffers[out].storage_dtype]} and mathnode.destination_address.mask.value is True,('tir','compile_input','llvm'),'typed mathematical/conditional value','independent source symbolic tree including all casts, operands, branches and private destination')
        check('math_count',mathnode.work.per_invocation.value==1 and set(mathnode.work.domains)=={'threads','lanes'} and mathnode.work.unit=='scalar_evaluations',('tir','compile_input'),'math domain','one logical scalar value, threads and per-thread lanes independently separated')
        from .value_work_audit import check_native_work
        work_receipt=check_native_work(by,ll,mathnode,lanes);check('native_work_ownership',work_receipt['status']=='pass',('llvm','compile_input'),'retained primitive counts/precision/CSE',json.dumps(work_receipt,sort_keys=True))
        from .native_value_audit import cross_layer_values
        values=cross_layer_values(by,t,m,ll,ref,edges,lanes)
        check('spatial_value_domain',values['static_spatial']['status']=='pass',('tir','compile_input','llvm'),'full spatial-domain value/control invariance after proved address normalization',json.dumps(values['static_spatial'],sort_keys=True))
        check('cross_layer_values',values['status']=='pass',('tir','compile_input','llvm'),'independent TIR/MACA/LLVM value correspondence',json.dumps(values,sort_keys=True))
        # Actual alias/copy/read/write execution against independent source math.
        root_factories={};kernel_factories={}
        for index,formal in enumerate(inputs):
            meta=bindings[formal];root='public_'+meta['name'] if meta['name']!=formal or tuple(meta['shape'])!=t['buffers'][formal]['shape'] or DT[meta['dtype']]!=buffers[formal].storage_dtype else formal;dt=DT[meta['dtype']]
            if dt in {'bool','u8','i8','i32','i64'}:factory=lambda n,k=index,dt=dt:quantize(int((n*3+2*k)%5),dt)
            else:factory=lambda n,k=index,dt=dt:quantize(((n*(3+2*k)+5*k)%17+1)/16,dt)
            root_factories[root]=factory;kernel_factories[formal]=factory
        mem=Memory(ir,root_factories);samples=0
        for bx in (0,stage.grid[0].value//2,stage.grid[0].value-1):
            for tx in (0,threads//2,threads-1):
                env={'bx':bx,'by':0,'tx':tx}
                # Root identities are derived above from frozen public binds,
                # never by following the candidate output's alias chain.
                preserved={(root,lane):mem.read(root,(bx*threads*lanes+tx*lanes+lane,) if len(buffers[root].shape)==1 else tuple((bx*threads*lanes+tx*lanes+lane)//math.prod(tuple(x.value for x in buffers[root].shape)[i+1:])%x.value for i,x in enumerate(buffers[root].shape)),env) for root in root_factories for lane in range(lanes)}
                for a,b,source in edges:
                    if a in globals_:mem.move(next(n for n in moves if n.address.buffer==a and n.destination_address.buffer==b),env)
                for lane in range(lanes):
                    sample={**env,'lane':lane};dest=mathnode.destination_address;mem.write(dest.buffer,tuple(value(x,sample,mem) for x in dest.indices),value(mathnode.expression,sample,mem),sample)
                for a,b,source in edges:
                    if b in globals_:mem.move(next(n for n in moves if n.address.buffer==a and n.destination_address.buffer==b),env)
                for lane in range(lanes):
                    logical=bx*threads*lanes+tx*lanes+lane;loads={local:quantize(kernel_factories[global_](logical),DT[t['buffers'][local]['dtype']]) for global_,local,_ in edges if global_ in globals_};expected=semantic_value(ref,loads);output=next(b for a,b,_ in edges if b in globals_);observed=mem.read(output,(logical,),env)
                    if not (observed==expected or isinstance(observed,float) and isinstance(expected,float) and math.isnan(observed) and math.isnan(expected)):raise ValueError('real copy/value/store differs at '+str(logical))
                    samples+=1
                for (root,lane),original in preserved.items():
                    logical=bx*threads*lanes+tx*lanes+lane;shape=tuple(x.value for x in buffers[root].shape);indices=tuple(logical//math.prod(shape[i+1:])%n for i,n in enumerate(shape))
                    if mem.read(root,indices,env)!=original:raise ValueError('read-only public input root was overwritten: '+root)
        check('bounded_real_memory',True,('tir','compile_input','inputs'),'bounded mathematical value and actual memory',str({'samples':samples,'scope':'three CTA/thread positions and all real lanes; symbolic full-domain addresses separately proved; distinct public inputs; no original tensor restoration/device SFU-bit claim'}))
        from .raw16_audit import check_sensitive_raw16
        raw=check_sensitive_raw16(by,t,ll,mathnode);check('ordered_raw16',raw['status'] in {'pass','not_required'},('tir','compile_input','llvm'),'ordered FP16/BF16 full coding space',json.dumps(raw,sort_keys=True))
    except (ValueError,KeyError,StopIteration,AssertionError,TypeError,IndexError,ImportError,SyntaxError,OverflowError,AttributeError) as error:
        check('independent_gap',False,('tir','compile_input','llvm'),'independent proof gap',type(error).__name__+': '+str(error))
    return validate_audit(EvidenceAudit(AUDIT_VERSION,'partial' if diagnostics else 'pass','independent-register-memory-native/3','no extract/models/build calls; full allocation roots, physical copies, independent native value correspondence and unique work ledger',tuple(lines),tuple(diagnostics),'bounded value plus declared full-domain structure; no final ISA/physical transaction/device SFU equivalence'))
