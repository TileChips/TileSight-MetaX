"""Draft independent direct-public-map spatial/traffic contract."""
import ast,math,re,copy
from .direct_address import *
from .spatial_value_audit import LLVMSpatial,source_envelope,walk
from .direct_machine import MapCParser as CParser
from .parsers.static import name,split_args
from .llvm_value_audit import FLAGS,syntax_typed
from .value_machine import size
COORD={'llvm.mxc.block.id.x':'bx','llvm.mxc.block.id.y':'by','llvm.mxc.thread.id.x':'tx'}
CACHE={}

def equal(a,b,domain):
    key=(a,b,tuple(sorted(domain.items())))
    if key not in CACHE:CACHE[key]=prove_equal(a,b,domain)
    return CACHE[key]
def c_address(n,domain):
    op=n[0]
    if op=='constant' and n[1].startswith('i'):q=const(n[2])
    elif op=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):
        key={('threadIdx','x'):'tx',('blockIdx','x'):'bx',('blockIdx','y'):'by'}.get((n[1][1],n[2]))
        if key is None:raise Gap('unproved C coordinate axis')
        q=var(key)
    elif op=='cast' and n[1] in ('i32','i64'):q=c_address(n[2],domain)
    elif op=='binary':
        a,b=c_address(n[2],domain),c_address(n[3],domain)
        if n[1] in ('+','-'):q=plus(a,scale(b,-1 if n[1]=='-' else 1))
        elif n[1]=='*' and b[0]=='const':q=scale(a,b[1])
        elif n[1]=='*' and a[0]=='const':q=scale(b,a[1])
        elif n[1] in ('/','%') and b[0]=='const' and interval(a,domain)[0]>=0:q=(divide if n[1]=='/' else modulo)(a,b[1])
        elif n[1] in ('<<','>>') and b[0]=='const' and 0<=b[1]<32 and interval(a,domain)[0]>=0:q=scale(a,1<<b[1]) if n[1]=='<<' else divide(a,1<<b[1])
        else:raise Gap('unproved C quasi-affine operation')
    else:raise Gap('C address not closed '+repr(n))
    return fit(q,domain,64 if op=='cast' and n[1]=='i64' else 32)

def source_maps(t,m):
    if len(t['stores'])!=1 or any(b['scope']!='global' for b in t['buffers'].values()):raise Gap('direct map requires one global scalar store and no source allocations')
    st=t['stores'][0];pp=[l for l in t['loops'] if not l.get('binding')]
    if len(pp)!=2 or any(l['kind']!='T.parallel' for l in pp) or pp[0]['extent']!=m['threads'] or not 1<=pp[1]['extent']<=32:raise Gap('direct source thread/lane domain not proved')
    pp.sort(key=lambda l:l['line']);L=pp[1]['extent']
    if any(isinstance(n,(ast.If,ast.While,ast.Break,ast.Continue)) for n in ast.walk(t['function'])):raise Gap('direct TIR control requires separate rule')
    if any(isinstance(n,(ast.Return,ast.AugAssign,ast.Raise,ast.Try,ast.Assert)) for n in ast.walk(t['function'])):raise Gap('direct unsupported TIR statement')
    if any(isinstance(n,ast.Expr) and (not isinstance(n.value,ast.Call) or name(n.value.func) not in {'T.reads','T.writes'}) for n in ast.walk(t['function'])):raise Gap('direct unowned TIR executable statement')
    declarations=sorted([n for n in ast.walk(t['function']) if isinstance(n,ast.AnnAssign)],key=lambda n:n.lineno)
    if any(not isinstance(n.target,ast.Name) for n in declarations) or len({n.target.id for n in declarations})!=len(declarations):raise Gap('direct typed lets require unique unshadowed names')
    bindings={n.target.id:n.value for n in declarations}
    env={l['variable']:{'blockIdx.x':'bx','blockIdx.y':'by','threadIdx.x':'tx','threadIdx.y':'ty','threadIdx.z':'tz'}.get(l['binding']) for l in t['loops'] if l.get('binding')}
    if None in env.values():raise Gap('direct source unknown launch axis')
    if len(env) not in (4,5) or len(set(env.values()))!=len(env):raise Gap('direct duplicate/unknown launch binding')
    env.update({pp[0]['variable']:'tx',pp[1]['variable']:'lane'});domain={'bx':(0,t['grid'][0]-1),'by':(0,t['grid'][1]-1),'tx':(0,m['threads']-1),'lane':(0,L-1),'ty':(0,0),'tz':(0,0)}
    loop_variables={l['variable'] for l in t['loops']}
    launch_start=min(l['line'] for l in t['loops'] if l.get('binding'));buffer_names=[]
    for n in ast.walk(t['function']):
        if isinstance(n,ast.Assign) and n is not st:
            if not (len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Call) and name(n.value.func)=='T.match_buffer' and n.lineno<launch_start):raise Gap('direct untyped/rebinding assignment outside source buffer declarations')
            buffer_names.append(n.targets[0].id)
        if isinstance(n,ast.With) and any(item.optional_vars is not None or not isinstance(item.context_expr,ast.Call) or name(item.context_expr.func)!='T.sblock' for item in n.items):raise Gap('direct unknown source block/context')
    if len(buffer_names)!=len(set(buffer_names)) or set(buffer_names)!=set(t['buffers']):raise Gap('direct source buffer declaration multiplicity')
    before={}
    for n in declarations:
        if n.target.id in loop_variables or n.target.id in t['buffers'] or n.lineno>=st.lineno or not all(l['line']<n.lineno<=l['end_line'] for l in pp):raise Gap('direct let scope/order/shadowing')
        annotation=name(n.annotation)
        if annotation=='T.int32':from_ast(n.value,domain,env,before)
        elif isinstance(n.value,ast.Subscript) and name(n.value.value) in t['buffers'] and annotation=='T.'+t['buffers'][name(n.value.value)]['dtype']:
            ix=n.value.slice.elts if isinstance(n.value.slice,ast.Tuple) else [n.value.slice]
            for idx in ix:from_ast(idx,domain,env,before)
        else:raise Gap('direct typed let precision/semantics requires explicit cast or new contract')
        before[n.target.id]=n.value
    def flatten(n):
        if isinstance(n,ast.Name) and n.id in bindings:return flatten(bindings[n.id])
        result=copy.deepcopy(n)
        for field,child in ast.iter_fields(result):
            if isinstance(child,ast.AST):setattr(result,field,flatten(child))
            elif isinstance(child,list):setattr(result,field,[flatten(x) if isinstance(x,ast.AST) else x for x in child])
        return result
    def address(n):
        root=name(n.value)
        if root not in t['buffers']:raise Gap('unresolved source public load')
        b=t['buffers'][root];ix=n.slice.elts if isinstance(n.slice,ast.Tuple) else [n.slice];strides=b['strides'] or tuple(math.prod(b['shape'][i+1:]) for i in range(len(b['shape'])))
        if len(ix)!=len(b['shape']):raise Gap('source index arity')
        q=plus(*(scale(from_ast(x,domain,env,bindings),stride) for x,stride in zip(ix,strides)));a,z=interval(q,domain)
        if a<0 or z>=math.prod(b['shape']):raise Gap('source public address bounds')
        return root,q
    expanded=flatten(st.value);out=address(st.targets[0]);loads=[];load_nodes=[];source_locations={}
    for node in ast.walk(expanded):
        if isinstance(node,ast.Subscript):
            a=address(node);source_locations.setdefault(a,set()).add((getattr(node,'lineno',-1),getattr(node,'col_offset',-1)))
            if a not in loads:loads.append(a);load_nodes.append(node)
    if not loads or any(root==out[0] for root,q in loads) or set(m['parameters'])!={root for root,q in loads}|{out[0]}:raise Gap('source public input/output roles')
    if t['block']!=(m['threads'],1,1) or t['grid'][2]!=1:raise Gap('direct actual launch support')
    # Full output bijection: contiguous logical rows/CTA vector lanes.
    expected=plus(scale(var('by'),t['grid'][0]*m['threads']*L),scale(var('bx'),m['threads']*L),scale(var('tx'),L),var('lane'))
    equal(out[1],expected,domain)
    if math.prod(t['buffers'][out[0]]['shape'])!=math.prod(t['grid'])*m['threads']*L:raise Gap('direct output completeness/bijection')
    return {'store':st,'load_nodes':load_nodes,'load_source_sites':tuple(tuple(sorted(source_locations[a])) for a in loads),'output_node':st.targets[0],'expanded_value':expanded,'loads':loads,'output':out,'lanes':L,'domain':domain,'environment':env,'bindings':bindings}

class NativeQ(LLVMSpatial):
    def __init__(self,fn,m,t,text,domain):
        super().__init__(fn,m['parameters'],t['buffers'],domain,m['threads'],1,text)
    def affine(self,token,seen=()):
        if not token.startswith('%') and re.fullmatch(r'-?\d+',token):return const(int(token))
        key=token.removeprefix('%')
        if key in self.affine_cache:return self.affine_cache[key]
        if key in seen or key not in self.defs:raise Gap('native address cycle/unknown producer')
        i=self.defs[key];op=i['opcode'];body=self.body(i);seen=seen+(key,)
        if op=='call' and len(i['callees'])==1 and i['callees'][0] in COORD:q=var(COORD[i['callees'][0]]);typ='i32';unsigned=False
        elif op in ('zext','sext','trunc'):
            src,dst=body[len(op)+1:].rsplit(' to ',1);old,v=self.typed(src);q=self.affine(v,seen);fit(q,self.domain,int(old[1:]),op=='sext');typ=dst;unsigned=op!='sext'
        elif op in ('add','sub','mul','shl','lshr','ashr','udiv','urem','or','and'):
            aa=split_args(body[len(op)+1:]);typ,v=self.typed(aa[0]);a=self.affine(v,seen);b=self.affine(aa[1].strip(),seen);unsigned='nuw' in i['text'] or op in ('lshr','udiv','urem')
            if op in ('add','sub'):q=plus(a,scale(b,-1 if op=='sub' else 1))
            elif op=='mul' and b[0]=='const':q=scale(a,b[1])
            elif op=='mul' and a[0]=='const':q=scale(b,a[1])
            elif b[0]=='const' and op in ('udiv','urem') and interval(a,self.domain)[0]>=0:q=(divide if op=='udiv' else modulo)(a,b[1])
            elif b[0]=='const' and op in ('shl','lshr','ashr') and 0<=b[1]<int(typ[1:]) and interval(a,self.domain)[0]>=0:q=scale(a,1<<b[1]) if op=='shl' else divide(a,1<<b[1])
            elif op=='or' and self.possible_bits(a)&self.possible_bits(b)==0:q=plus(a,b)
            elif op=='and' and b[0]=='const' and b[1]>0 and b[1]&(b[1]+1)==0:q=modulo(a,b[1]+1)
            else:raise Gap('native address operation unsupported '+i['text'])
        else:raise Gap('unproved native address '+i['text'])
        fit(q,self.domain,int(typ[1:]),not unsigned);self.affine_cache[key]=q;return q
    def possible_bits(self,q):
        lo,hi=interval(q,self.domain)
        if lo<0:raise Gap('negative bitwise address')
        def alignment(q):
            if q[0]=='const':return abs(q[1])
            if q[0]=='scale':return abs(q[2])*alignment(q[1])
            if q[0]=='add':return math.gcd(*(alignment(v) for v in q[1:]))
            return 1
        g=alignment(q);low=(g&-g)-1 if g else (1<<max(1,hi.bit_length()))-1
        return ((1<<hi.bit_length())-1)&~low
    def pointer(self,token,seen=()):
        token=token.removeprefix('%')
        if token in self.parameters:return self.parameters[token],const(0)
        if token in self.ptr_cache:return self.ptr_cache[token]
        if token in seen or token not in self.defs:return None
        i=self.defs[token];op=i['opcode'];body=self.body(i)
        if op in ('addrspacecast','bitcast'):
            _,v=self.typed(body[len(op)+1:].rsplit(' to ',1)[0]);result=self.pointer(v,seen+(token,))
        elif op=='getelementptr':
            aa=split_args(re.sub(r'^getelementptr\s+(?:inbounds\s+)?','',body));_,v=self.typed(aa[1]);base=self.pointer(v,seen+(token,))
            if base is None or len(aa)!=3:raise Gap('unproved native direct pointer')
            _,v=self.typed(aa[2]);result=(base[0],plus(base[1],scale(self.affine(v),self.typed_size(aa[0]))))
        else:return None
        self.ptr_cache[token]=result;return result

def substitute(q,key,v):
    if q[0]=='const':return q
    if q[0]=='var':return const(v) if q[1]==key else q
    if q[0]=='scale':return scale(substitute(q[1],key,v),q[2])
    if q[0]=='add':return plus(*(substitute(x,key,v) for x in q[1:]))
    return (divide if q[0]=='div' else modulo)(substitute(q[1],key,v),q[2])
DT={'float16':'half','bfloat16':'bf16','float32':'float','int8':'i8','bool':'i8'}

def native_maps(t,m,ll,text,maps):
    if len(ll['reachable'])!=1:raise Gap('direct map defined helper calling domain unproved')
    fn=ll['reachable'][0];machine=NativeQ(fn,m,t,text,maps['domain']);defs=machine.defs;taint={};approved=set();sites=[];coverage={};
    successors={b:[] for b in fn['blocks']}
    for i in fn['instructions']:
        successors[i['block']].extend(i['successors'])
        if i['result']:taint[i['result']]={COORD[c] for c in i['callees'] if c in COORD}
    def dfs(b,path=()):
        if b in path:raise Gap('direct native cyclic work needs explicit loop domain')
        for s in successors[b]:dfs(s,path+(b,))
    dfs(fn['blocks'][0]);changed=True
    while changed:
        changed=False
        for i in fn['instructions']:
            if i['result'] and i['opcode']!='load':
                nxt=taint[i['result']]|set().union(*(taint.get(x,set()) for x in i['operands']))
                if nxt!=taint[i['result']]:taint[i['result']]=nxt;changed=True
    logical=maps['loads']+[maps['output']]
    for i in fn['instructions']:
        if i['opcode'] not in ('load','store'):continue
        aa=split_args(machine.body(i)[len(i['opcode'])+1:]);typ=aa[0] if i['opcode']=='load' else syntax_typed(aa[0])[0];_,ptr=syntax_typed(aa[1]);p=machine.pointer(ptr)
        if p is None:raise Gap('direct native memory outside public roots')
        root,q=p;unit=size(DT[t['buffers'][root]['dtype']]);width=size(typ);found=[]
        if i['opcode']=='store' and taint.get(syntax_typed(aa[0])[1].removeprefix('%')):raise Gap('native coordinates flow into output value')
        for ordinal,(r,source) in enumerate(logical):
            if root!=r or (i['opcode']=='store')!=(ordinal==len(logical)-1):continue
            count=maps['lanes'] if 'lane' in names(source) else 1
            for start in range(count):
                if width%unit or start+width//unit>count:continue
                try:receipt=equal(q,scale(substitute(source,'lane',start),unit),maps['domain'])
                except Gap:continue
                found.append((ordinal,start,width//unit,receipt))
        if len(found)!=1:raise Gap('native memory association absent/ambiguous '+i['text'])
        ordinal,start,count,proof=found[0];owned=coverage.setdefault(ordinal,set());bytes_=set(range(start*unit,(start+count)*unit))
        if owned&bytes_:raise Gap('duplicate native public traffic needs explicit issued multiplicity')
        owned|=bytes_;approved|=machine.slice(ptr);sites.append({'id':i['id'],'root':root,'kind':i['opcode'],'bytes':width,'logical_input_or_output':ordinal,'first_lane':start,'proof':proof,'Q_bytes':q})
    for j,(root,q) in enumerate(logical):
        expected=set(range((maps['lanes'] if 'lane' in names(q) else 1)*size(DT[t['buffers'][root]['dtype']])))
        if coverage.get(j)!=expected:raise Gap('native public byte coverage incomplete')
    for i in fn['instructions']:
        if i['opcode'] in ('load','store'):continue
        if i['result'] and taint.get(i['result']) and i['result'] not in approved or not i['result'] and any(taint.get(x) for x in i['operands']):raise Gap('native coordinate escapes public address slice '+i['text'])
    return {'status':'pass','public_memory_sites':sites,'proved_address_SSA':sorted(approved&set(defs)),'scope':'all source/native public words, complete spatial periods and coordinate def-use/acyclic work domain'}

def c_maps(by,t,m,maps):
    source_envelope(by['compile_input'],t,m)
    tree=CParser(by['compile_input'],m['symbol']).tree;public={k:b for k,b in t['buffers'].items() if b['scope']=='global'};logical=maps['loads']+[maps['output']];approved=set();sites=[];covered={}
    def endpoint(n):
        if n[0]=='index' and n[1][0]=='name' and n[1][1] in public:
            root=n[1][1];q=c_address(n[2],maps['domain']);return root,q,size(DT[public[root]['dtype']]),n[2]
        if n[0:2]==('unary','*') and n[2][0]=='castptr':
            _,typ,p=n[2]
            if p[0]=='name':root=p[1];q=const(0);approved_node=p
            elif p[0:2]==('binary','+') and p[2][0]=='name':root=p[2][1];q=c_address(p[3],maps['domain']);approved_node=p[3]
            else:return None
            if root in public:return root,q,size(typ),approved_node
        return None
    def memory(n,kind):
        p=endpoint(n)
        if p:
            root,q,width,index=p;unit=size(DT[public[root]['dtype']]);found=[]
            for ordinal,(r,source) in enumerate(logical):
                if r!=root or (kind=='store')!=(ordinal==len(logical)-1):continue
                count=maps['lanes'] if 'lane' in names(source) else 1
                for start in range(count):
                    if width%unit or start+width//unit>count:continue
                    try:proof=equal(scale(q,unit),scale(substitute(source,'lane',start),unit),maps['domain'])
                    except Gap:continue
                    found.append((ordinal,start,width//unit,proof))
            if len(found)!=1:raise Gap('C public root/address/width association absent/ambiguous '+repr(n))
            ordinal,start,count,proof=found[0];covered.setdefault(ordinal,set()).update(range(start,start+count));approved.update(id(node) for path,node in walk(index));sites.append({'kind':kind,'root':root,'Q_elements':q,'bytes':width,'logical_input_or_output':ordinal,'proof':proof});return
        if isinstance(n,tuple):
            for v in n:
                if isinstance(v,tuple):memory(v,kind)
    def stmt(n):
        if n[0]=='block':
            for child in n[1]:stmt(child)
        elif n[0]=='decl':
            if n[3] is not None:
                count=c_address(n[3],maps['domain'])
                if count[0]!='const' or not 1<=count[1]<=32:raise Gap('direct C dynamic array domain not admitted')
            if n[4] is not None:memory(n[4],'load')
        elif n[0]=='assign':memory(n[1],'store');memory(n[2],'load')
        else:raise Gap('direct C control/work statement requires another contract '+n[0])
    stmt(tree)
    for j,(root,q) in enumerate(logical):
        if covered.get(j)!=set(range(maps['lanes'] if 'lane' in names(q) else 1)):raise Gap('C public words incomplete')
    for path,n in walk(tree):
        if n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')) and id(n) not in approved:raise Gap('C coordinate escapes proved public address '+path)
    return {'status':'pass','sites':sites,'source':'all actual C public reads/writes and complete AST coordinate uses','duplicate_reads':'syntactic replicated scalar pack reads may be CSE; actual LLVM issued traffic counted independently'}
