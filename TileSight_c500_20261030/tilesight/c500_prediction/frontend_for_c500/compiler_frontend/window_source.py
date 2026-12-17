"""Closed static max-with-NaN fixed-window grammar, never source execution.

This primitive structure matcher uses typed stores/loops, not case/operator
names. Larger masked/staged/indices windows require a separate contract.
"""
import ast,math
from .parsers.static import name,literal
from .direct_address import *
from .direct_space import from_ast,substitute,DT,native_maps

def require(ok,msg):
    if not ok:raise Gap(msg)
def dump(n):return ast.dump(n,include_attributes=False)
def expression(text):return ast.parse(text,mode='eval').body

def source_maps(t,m):
    require(all(isinstance(n,(ast.FunctionDef,ast.For,ast.With,ast.Assign,ast.AnnAssign,ast.Expr)) for n in ast.walk(t['function']) if isinstance(n,ast.stmt)),'unknown source executable statement')
    pub={k:b for k,b in t['buffers'].items() if b['scope']=='global'};private={k:b for k,b in t['buffers'].items() if b['scope']!='global'}
    require(len(pub)==len(private)==2 and sorted(b['dtype'] for b in private.values())==['bool','float32'],'one fp32 maximum and bool NaN state required')
    require(all(b['shape']==(1,) and b['scope']=='local.var' for b in private.values()),'window source state shape/scope')
    maximum=next(k for k,b in private.items() if b['dtype']=='float32');flag=next(k for k,b in private.items() if b['dtype']=='bool')
    pp=[l for l in t['loops'] if l['kind']=='T.parallel'];serial=[l for l in t['loops'] if not l.get('binding') and l['kind']!='T.parallel']
    require(len(pp)==len(serial)==1 and serial[0]['kind']=='range','one source output parallel region and one finite window loop')
    P=pp[0];S=serial[0];T=m['threads'];B=P['extent'];K=S['extent'];L=B//T
    for loop in t['loops']:
        require(len(loop['node'].iter.args)==1 and not loop['node'].orelse and isinstance(loop['node'].target,ast.Name),'source loop bound/target/else outside grammar')
        require([k.arg for k in loop['node'].iter.keywords]==(['thread'] if loop['binding'] else []),'source loop unsupported keyword')
    for key,b in t['buffers'].items():
        require([k.arg for k in b['node'].value.keywords]==(['strides'] if b['scope']=='global' else ['scope']),'source buffer alias/offset/layout keyword outside grammar')
    require(t['grid'][1:]==(1,1) and t['block']==(T,1,1) and B%T==0 and 1<=L<=8 and 1<=K<=32,'window launch/loop support domain')
    body=P['node'].body;require(not P['node'].orelse and len(body)==7 and all(isinstance(n,ast.AnnAssign) and name(n.annotation)=='T.int32' and isinstance(n.target,ast.Name) for n in body[:3]),'window exact typed address/value phases')
    require(body[5] is S['node'] and not S['node'].orelse and len(S['node'].body)==3,'window serial body')
    valnode,flagnode,maxnode=S['node'].body
    require(isinstance(valnode,ast.AnnAssign) and name(valnode.annotation)=='T.float32' and isinstance(valnode.target,ast.Name) and isinstance(valnode.value,ast.Call) and name(valnode.value.func)=='T.Cast' and len(valnode.value.args)==2 and not valnode.value.keywords and literal(valnode.value.args[0])=='float32' and isinstance(valnode.value.args[1],ast.Subscript),'window typed input promotion')
    val=valnode.target.id;load=valnode.value.args[1];input_=name(load.value);output=body[-1]
    require(isinstance(output,ast.Assign) and len(output.targets)==1 and isinstance(output.targets[0],ast.Subscript),'window one public output store')
    out=name(output.targets[0].value);require(input_ in pub and out in pub and input_!=out and pub[out]['dtype']==pub[input_]['dtype'] and pub[out]['dtype'] in {'float16','bfloat16'},'window public storage contract')
    expected=[(body[3],f'{maximum}[0] = T.float32("-inf")'),(body[4],f'{flag}[0] = T.bool(False)'),(flagnode,f'{flag}[0] = T.bitwise_or({flag}[0], T.isnan({val}))'),(maxnode,f'{maximum}[0] = T.max({maximum}[0], {val})')]
    for n,text in expected:require(dump(n)==dump(ast.parse(text).body[0]),'window initial/carry/NaN/maximum source math conflict')
    require(dump(output.value)==dump(expression(f'T.Cast("{pub[out]["dtype"]}", T.if_then_else({flag}[0], T.float32("nan"), {maximum}[0]))')),'window final NaN selection/storage cast conflict')
    require(len(t['stores'])==5 and all(n in [body[3],body[4],flagnode,maxnode,output] for n in t['stores']),'unowned source store')
    require(not any(isinstance(n,(ast.If,ast.While,ast.Break,ast.Continue,ast.AugAssign,ast.Return)) for n in ast.walk(t['function'])),'window unsupported source control')
    for n in ast.walk(t['function']):
        if isinstance(n,ast.Expr):require(isinstance(n.value,ast.Call) and name(n.value.func) in {'T.reads','T.writes'} and not n.value.args and not n.value.keywords,'unowned source statement')
        if isinstance(n,ast.With):require(len(n.items)==1 and isinstance(n.items[0].context_expr,ast.Call) and name(n.items[0].context_expr.func)=='T.sblock' and len(n.items[0].context_expr.args)==1 and literal(n.items[0].context_expr.args[0])=='tilelang_root','unowned source lexical block')
        if isinstance(n,ast.Assign) and n not in t['stores']:require(isinstance(n.targets[0],ast.Name) and n.targets[0].id in t['buffers'] and t['buffers'][n.targets[0].id]['node'] is n,'unowned source assignment')
        if isinstance(n,ast.AnnAssign):require(n in body[:3] or n is valnode,'unowned source let')
    require({l['binding'] for l in t['loops'] if l['binding']}=={'blockIdx.x','threadIdx.x','threadIdx.y','threadIdx.z'} and len(t['loops'])==6,'source launch axes conflict')
    domain={'bx':(0,t['grid'][0]-1),'by':(0,0),'tx':(0,T-1),'ty':(0,0),'tz':(0,0),'lane':(0,L-1),'kw':(0,K-1)}
    env={l['variable']:{'blockIdx.x':'bx','threadIdx.x':'tx','threadIdx.y':'ty','threadIdx.z':'tz'}[l['binding']] for l in t['loops'] if l['binding']}
    require(len(env)==4,'duplicate source launch variable')
    declared=[n.target.id for n in body[:3]]+[val]
    loopvars=[l['variable'] for l in t['loops']]
    require(len(set(loopvars+declared))==len(loopvars+declared) and not set(loopvars+declared)&(set(t['buffers'])|set(t['args'])|{'T','__native_tx','__native_lane','__source_kw'}),'source typed let/loop shadows state, coordinate or another lexical binder')
    env.update({'__native_tx':'tx','__native_lane':'lane','__source_kw':'kw'});matches=[]
    for layout,text in [('blocked',f'__native_tx + __native_lane*{T}'),('interleaved',f'__native_tx*{L}+__native_lane')]:
        bindings={P['variable']:expression(text),**{n.target.id:n.value for n in body[:3]}}
        bindings[S['variable']]=ast.Name(id='__source_kw')
        def indices(n):return tuple(from_ast(a,domain,env,bindings) for a in (n.slice.elts if isinstance(n.slice,ast.Tuple) else [n.slice]))
        ins,outs=indices(load),indices(output.targets[0]);qin=plus(*(scale(q,s) for q,s in zip(ins,pub[input_]['strides'])));qout=plus(*(scale(q,s) for q,s in zip(outs,pub[out]['strides'])))
        want=plus(scale(var('bx'),B),from_ast(bindings[P['variable']],domain,env,{}));prove_equal(qout,want,domain)
        require(math.prod(pub[out]['shape'])==t['grid'][0]*B,'window output boundary requires a mask contract')
        for q,shape in zip(ins,pub[input_]['shape']):
            lo,hi=interval(q,domain);require(0<=lo<=hi<shape,'window input bounds are not proved')
        maps={'domain':domain,'lanes':L,'loads':[(input_,substitute(qin,'kw',k)) for k in range(K)],'output':(out,qout),'window':K,'input':input_,'out':out,'maximum':maximum,'flag':flag,'input_indices':ins,'output_indices':outs,'layout':layout,'source_nodes':(body[3],body[4],valnode,flagnode,maxnode,output),'source_loop':S['node'],'source_parallel':P['node']}
        matches.append(maps)
    return matches

def choose_native(by,t,m,ll):
    found=[];diagnostics=[]
    for maps in source_maps(t,m):
        try:proof=native_maps(t,m,ll,by['llvm'].payload,maps);found.append((maps,proof))
        except Gap as error:diagnostics.append(str(error))
    if len(found)!=1 and not (len(found)==2 and found[0][0]['lanes']==1):raise Gap('window source/native layout absent or ambiguous: '+repr(diagnostics))
    return found[0]
