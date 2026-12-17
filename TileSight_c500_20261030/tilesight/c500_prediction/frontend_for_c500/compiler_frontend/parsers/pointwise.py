"""Static register-copy scalar grammar for archived TL0.1.13 MACA.

This support domain is structural. It neither dispatches by operator/case nor
executes archived Python. Direct global/broadcast and shared kernels are
separate domains and fail closed here.
"""
import ast,math,re
from .static import tir_model,maca_model,host_model,llvm_module,name,literal,call,split_args,UnsupportedSyntax
from ...execution_ir.schema import Expr,SourceRef,PrimitiveWork,Unknown
from ..families.compiled import DT,CT,SIZE,c,s,e,need,product

TYPES={**DT,'int8':'i8','uint8':'u8','uint64':'u64','float64':'fp64','int16':'i16'}
SIZES={**SIZE,'i8':1,'u8':1,'i16':2,'u64':8,'fp64':8}
NATIVE_VALUE_HELPERS={
 'llvm.ceil.f32','llvm.convert.from.fp16.f32','llvm.convert.to.fp16.f32','llvm.copysign.f32','llvm.exp2.f32','llvm.fabs.f32','llvm.fabs.v4f16','llvm.floor.f32','llvm.fma.f32','llvm.fma.v2f16','llvm.is.fpclass.f32','llvm.log.f32','llvm.maxnum.f16','llvm.maxnum.f32','llvm.minnum.f16','llvm.minnum.f32','llvm.mxc.cvt.f32tobf16','llvm.mxc.expadd.f32.i32','llvm.mxc.fma.clamp.f32','llvm.mxc.get.exp.i32.f32','llvm.mxc.get.mant.f32','llvm.mxc.gethwreg','llvm.mxc.kindof.f32.i32','llvm.mxc.rcp.f32','llvm.mxc.rsq.f32','llvm.mxc.sethwreg','llvm.rint.f32','llvm.smax.i32','llvm.smin.i32','llvm.sqrt.f32','llvm.trunc.f32'}
COORDINATES={'llvm.mxc.block.id.x','llvm.mxc.block.id.y','llvm.mxc.block.id.z','llvm.mxc.thread.id.x','llvm.mxc.dispatch.ptr','llvm.mxc.implicitarg.ptr'}
NO_VALUE={'llvm.lifetime.start.p5','llvm.lifetime.end.p5','llvm.memcpy.p1.p3.i64','llvm.memcpy.p3.p1.i64','llvm.memcpy.p3.p4.i64','llvm.mxc.barrier'}
UNARY={'fabs':'abs','abs':'abs','exp':'exp','exp2':'exp2','__log':'log','log':'log','log2':'log2','sqrt':'sqrt','rsqrt':'rsqrt','tanh':'tanh','sin':'sin','cos':'cos','erf':'erf','floor':'floor','ceil':'ceil','round':'round','nearbyint':'nearbyint','trunc':'trunc','isnan':'isnan'}
BIN={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.FloorDiv:'floordiv',ast.Mod:'mod',ast.Pow:'pow',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor',ast.LShift:'shift_left',ast.RShift:'shift_right'}
CMP={ast.Gt:'gt',ast.GtE:'ge',ast.Lt:'lt',ast.LtE:'le',ast.Eq:'eq',ast.NotEq:'ne'}

def affine(n,bindings=None):
    bindings=bindings or {}
    if isinstance(n,ast.Name):return affine(bindings[n.id],bindings) if n.id in bindings else {n.id:1}
    if isinstance(n,ast.Constant) and type(n.value) in (int,float):return {'':n.value}
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return {k:-v for k,v in affine(n.operand,bindings).items()}
    if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub)):
        a=affine(n.left,bindings);sign=1 if isinstance(n.op,ast.Add) else -1
        for k,v in affine(n.right,bindings).items():a[k]=a.get(k,0)+sign*v
        return {k:v for k,v in a.items() if v}
    if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mult):
        a,b=affine(n.left,bindings),affine(n.right,bindings)
        if set(a)<= {''}:return {k:a.get('',0)*v for k,v in b.items()}
        if set(b)<= {''}:return {k:b.get('',0)*v for k,v in a.items()}
    if isinstance(n,ast.Call) and name(n.func).split('.')[-1] in {'int32','int64','Cast'}:return affine(n.args[-1],bindings)
    raise UnsupportedSyntax('non-affine source index in register-copy domain '+ast.unparse(n))

def private_arrays(text):
    kinds='|'.join(sorted(CT,key=len,reverse=True))
    return tuple({'buffer':m[2],'ctype':m[1],'elements':int(m[3]),'line':text[:m.start()].count('\n')+1} for m in re.finditer(r'\b('+kinds+r') (\w+)\[(\d+)\];',text))

def public_views(by,t,h,input_order):
    tensors=by['inputs'].payload['tensors'];public={k:b for k,b in t['buffers'].items() if b['scope']=='global'}
    need(len(input_order)==len(tensors),'input cardinality differs; no implicit dropped tensor')
    if all(x['name'] in public for x in tensors):
        for tensor in tensors:
            b=public[tensor['name']];need(tuple(tensor['shape'])==b['shape'] and TYPES[tensor['dtype']]==TYPES[b['dtype']] and tuple(tensor['stride'])==tuple(math.prod(b['shape'][i+1:]) for i in range(len(b['shape']))),'direct public view differs')
        return {},{'kind':'direct named ABI','input_order':input_order}
    need(all(k in by for k in ('wrapper_operator','wrapper_kernel','wrapper_flat')),'frozen public flatten relation absent')
    from .call_binding import forwarding_trace
    order,masks,proof=forwarding_trace(by)
    need(len(order)==len(input_order),'compiled/public input cardinality differs')
    flat=ast.parse(by['wrapper_flat'].payload)
    need(any(isinstance(n,ast.Return) and isinstance(n.value,ast.Call) and name(n.value.func)=='t.reshape' and literal(n.value.args[0])==-1 for n in ast.walk(flat)),'flatten alias implementation absent')
    views={}
    for ordinal,(kernel_name,public_name) in enumerate(zip(input_order,order)):
        tensor=next(x for x in tensors if x['name']==public_name);shape=tuple(tensor['shape']);b=public[kernel_name]
        need(tuple(tensor['stride'])==tuple(math.prod(shape[i+1:]) for i in range(len(shape))),'noncontiguous public materialization requires separate external binding')
        need(math.prod(shape)==math.prod(b['shape']) and (TYPES[tensor['dtype']]==TYPES[b['dtype']] or ordinal in masks and tensor['dtype']=='bool' and b['dtype']=='uint8'),'flatten shape/dtype association differs')
        views[kernel_name]=tensor
    return views,{**proof,'public_order':order,'kernel_order':input_order,'mask_byte_views':masks}


def model(bundle):
    need(bundle.status=='ready','evidence is not ready');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts})
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'unsupported target/compiler version')
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);m['private_arrays']=private_arrays(by['compile_input'].payload)
    need(all(not b['scope'].startswith('shared') for b in t['buffers'].values()),'shared structure is outside register-copy family')
    need(not any(isinstance(n,(ast.If,ast.While)) for n in ast.walk(t['function'])),'source control region is outside register-copy family')
    need(not any(call(n,k) for n in t['calls'] for k in ('reduce','gemm','im2col')),'source macro is outside pointwise family')
    stores=t['stores'];copies=[n for n in t['calls'] if call(n,'copy')]
    need(len(stores)==1 and len(copies)>=2,'one private scalar store and explicit copies required')
    store=stores[0];out=name(store.targets[0].value);need(out in t['buffers'] and t['buffers'][out]['scope']!='global','private output store required')
    arrays={a['buffer']:a for a in m['private_arrays']};need(out in arrays,'lowered output private array absent');lanes=arrays[out]['elements']
    need(1<=lanes<=32,'unregistered per-thread lane domain');r=by['actual_config'].payload['resources']
    need(t['grid']==tuple(r['grid_'+x] for x in 'xyz') and t['block']==tuple(r['block_'+x] for x in 'xyz') and m['threads']==math.prod(t['block']),'actual/TIR/MACA launch differs')
    need(t['grid'][1:]==(1,1) and t['block'][1:]==(1,1) and r['dynamic_shared_memory_bytes']==0,'register-copy launch/shared domain differs')
    pp=[l for l in t['loops'] if l['kind']=='T.parallel' and l['line']<store.lineno<=l['end_line']]
    need(len(pp)==2 and (pp[0]['extent'],pp[1]['extent'])==(m['threads'],lanes),'source parallel decomposition not thread-by-lane')
    bindings={n.target.id:n.value for n in ast.walk(t['function']) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.lineno<store.lineno}
    index=store.targets[0].slice;want={pp[0]['variable']:lanes,pp[1]['variable']:1};need(affine(index,bindings)==want,'logical/physical lane map is not proved')
    private={k:b for k,b in t['buffers'].items() if b['scope']!='global'};globals_={k:b for k,b in t['buffers'].items() if b['scope']=='global'}
    for load in ast.walk(store.value):
        if isinstance(load,ast.Subscript):need(name(load.value) in private and affine(load.slice,bindings)==want,'private math load index differs from output lane')
    edges=[]
    for copy in copies:
        src,dst=[arg.args[0] for arg in copy.args[:2]];a,b=name(src.value),name(dst.value)
        need((a in globals_ and b in private) or (a in private and b in globals_),'copy does not cross declared public/private boundary')
        global_name=a if a in globals_ else b;local_name=b if a in globals_ else a
        need(len(globals_[global_name]['shape'])==1 and local_name in arrays and arrays[local_name]['elements']==lanes,'unsupported rank/vector copy relation')
        need(t['buffers'][local_name]['shape']==(m['threads']*lanes,) and TYPES[t['buffers'][local_name]['dtype']]==CT[arrays[local_name]['ctype']],'TIR logical CTA to C private allocation mismatch')
        need(literal(copy.args[0].args[-1])==literal(copy.args[1].args[-1])==m['threads']*lanes,'source copy extent differs')
        gidx=src.slice if a in globals_ else dst.slice;lidx=dst.slice if a in globals_ else src.slice
        need(affine(gidx,bindings)=={'bx':m['threads']*lanes} and affine(lidx,bindings) in ({},{'':0}),'source copy offset not dense CTA slice')
        need(math.prod(globals_[global_name]['shape'])==t['grid'][0]*m['threads']*lanes,'nonintegral global copy launch; tail requires separate rule')
        edges.append((a,b,copy.lineno))
    input_sources={a for a,b,_ in edges if a in globals_};input_order=[next(k for k,v in globals_.items() if v['handle']==handle) for handle in t['args'] if any(v['handle']==handle and k in input_sources for k,v in globals_.items())];need(len(set(input_order))==len(input_order) and len(edges)==len(globals_),'duplicate or omitted public copy')
    h=host_model(by['host'].payload,m['symbol'],m['parameters'])
    expected_public=tuple((next(k for k,b in globals_.items() if b['handle']==handle),i) for i,handle in enumerate(t['args']))
    need(h['public_order']==expected_public,'public host ABI order differs')
    need([v for _,v in h['launch_integers']]==[l['extent'] for l in t['loops'] if l['binding'] and l['binding'].startswith('blockIdx.')]+list(t['block']),'host actual launch differs')
    need(all(formal==actual and actual in globals_ for formal,actual,_ in h['bindings']),'host public pointer binding differs')
    views,binding_proof=public_views(by,t,h,input_order);t['public_views']=views
    ll=llvm_module(by['llvm'].payload,m['symbol']);need(len(ll['reachable'])==1,'defined helper call multiplicity requires an explicit calling domain');need('"target-cpu"="xcore1000"' in by['llvm'].payload,'target CPU differs')
    allowed=NATIVE_VALUE_HELPERS|COORDINATES|NO_VALUE
    for f in ll['reachable']:
        for i in f['instructions']:
            need(all(x in allowed or x in {f['symbol'] for f in ll['reachable']} for x in i['callees']),'unregistered pointwise intrinsic/helper signature')
            need(not any(x in {'llvm.mxc.barrier'} for x in i['callees']),'unexpected source synchronization')
    return (by,t,m,h,ll,r),{'lanes':lanes,'store':store,'bindings':bindings,'logical_index':want,'edges':edges,'input_order':input_order,'binding_proof':binding_proof}


def expression(node,private,bindings,expected=None):
    def cast(x,dt):return x if x.dtype==dt else Expr('cast',dt,(x,))
    if isinstance(node,ast.Constant):return c(node.value,expected or ('bool' if type(node.value) is bool else 'fp32' if isinstance(node.value,float) else 'i64'))
    if isinstance(node,ast.Name):
        need(node.id in bindings,'unresolved scalar source symbol '+node.id);return expression(bindings[node.id],private,bindings,expected)
    if isinstance(node,ast.Subscript):
        ident=name(node.value);need(ident in private,'math global lookup not covered by explicit copy');return Expr('load',TYPES[private[ident]['dtype']],(s('lane'),),buffer=ident)
    if isinstance(node,ast.UnaryOp):
        if isinstance(node.op,ast.Not):return e('not',expression(node.operand,private,bindings,'bool'),dtype='bool')
        v=expression(node.operand,private,bindings,expected);return e('neg' if isinstance(node.op,ast.USub) else 'bit_not',v,dtype=v.dtype)
    if isinstance(node,(ast.BinOp,ast.Compare)):
        op=BIN.get(type(node.op)) if isinstance(node,ast.BinOp) else CMP.get(type(node.ops[0]));need(op,'unregistered typed source binary operation')
        left=node.left;right=node.right if isinstance(node,ast.BinOp) else node.comparators[0]
        a=expression(left,private,bindings,None if isinstance(node,ast.Compare) else expected);b=expression(right,private,bindings,a.dtype)
        dtype=a.dtype if a.dtype==b.dtype else 'fp32' if 'fp32' in (a.dtype,b.dtype) else a.dtype
        return e(op,cast(a,dtype),cast(b,dtype),dtype='bool' if isinstance(node,ast.Compare) else dtype)
    if isinstance(node,ast.BoolOp):
        items=[expression(x,private,bindings,'bool') for x in node.values];v=items[0]
        for x in items[1:]:v=e('and' if isinstance(node.op,ast.And) else 'or',v,x,dtype='bool')
        return v
    if isinstance(node,ast.Call):
        fn=name(node.func).split('.')[-1]
        if fn=='Cast':return Expr('cast',TYPES[literal(node.args[0])],(expression(node.args[1],private,bindings),))
        if fn in TYPES:
            v=literal(node.args[0]);dt=TYPES[fn]
            if isinstance(v,str) and v.lower() in {'nan','inf','-inf'}:return Expr({'nan':'nan','inf':'positive_infinity','-inf':'negative_infinity'}[v.lower()],dt)
            return c(v,dt)
        if fn=='infinity':return Expr('positive_infinity',TYPES[literal(node.args[0])])
        if fn=='if_then_else':
            a=expression(node.args[1],private,bindings,expected);b=cast(expression(node.args[2],private,bindings,a.dtype),a.dtype)
            return e('select',expression(node.args[0],private,bindings,'bool'),a,b,dtype=a.dtype)
        if fn=='call_extern':
            need(literal(node.args[1])=='__fdividef' and literal(node.args[0])=='float32','unregistered external scalar math')
            return e('div',*(expression(x,private,bindings,'fp32') for x in node.args[2:]),dtype='fp32')
        if fn in UNARY:
            arg=expression(node.args[0],private,bindings,expected if fn!='isnan' else None)
            return e(UNARY[fn],arg,dtype='bool' if fn=='isnan' else arg.dtype)
        pairs={'max':'max','min':'min','copysign':'copysign','fmod':'fmod','bitwise_and':'bit_and','bitwise_or':'bit_or','shift_left':'shift_left','shift_right':'shift_right'}
        if fn in pairs:
            a=expression(node.args[0],private,bindings,expected);b=cast(expression(node.args[1],private,bindings,a.dtype),a.dtype);return e(pairs[fn],a,b,dtype=a.dtype)
    raise UnsupportedSyntax('unsupported scalar value syntax '+ast.unparse(node))
