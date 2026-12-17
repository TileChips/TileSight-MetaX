"""Independent full spatial-domain closure for the register-copy value rule.

No extractor/IR/Builder expected facts. C coordinate reads are admitted only in
proved top-level affine copy endpoints. LLVM coordinate SSA may feed only proved
public addresses, never store data, predicates, local addresses or value helpers.
After normalization, public input lanes are arbitrary independent values; the
finite data witness at the origin is not used to prove spatial invariance.
M1 cooperative scan/search/matrix macros deliberately do not use this rule.
"""
import ast,math,re,copy
from .parsers.static import name,split_args
from .maca_value_audit import CParser
from .llvm_value_audit import syntax_typed,FLAGS
from .value_machine import size

VERSION='ts-c500.register-spatial-closure/1'
DT={'float16':'half','bfloat16':'bf16','float32':'float','int8':'i8','uint8':'i8','int32':'i32','int64':'i64','bool':'i8'}
COORD={'llvm.mxc.thread.id.x':'threadIdx.x','llvm.mxc.block.id.x':'blockIdx.x'}
class SpatialGap(ValueError):pass

def clean(a):return {k:v for k,v in a.items() if v}
def plus(a,b,sign=1):
    result=dict(a)
    for k,v in b.items():result[k]=result.get(k,0)+sign*v
    return clean(result)
def scale(a,n):return clean({k:v*n for k,v in a.items()})
def bounds(a,domain):
    lo=hi=a.get('',0)
    for k,v in a.items():
        if not k:continue
        low,high=domain[k];lo+=min(v*low,v*high);hi+=max(v*low,v*high)
    return lo,hi

def walk(node,path='body'):
    if isinstance(node,tuple):
        yield path,node
        for i,child in enumerate(node):
            if isinstance(child,tuple):yield from walk(child,path+'/'+str(i))
def is_coord(n):
    return (len(n)==3 and n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx'))) or len(n)==2 and n[0]=='name' and n[1] in ('threadIdx','blockIdx')
def c_int_type(n):
    if n[0] in ('constant','cast'):return n[1]
    if n[0]=='member':return 'i32'
    if n[0]=='unary':return c_int_type(n[2])
    if n[0]=='binary':return 'i64' if 'i64' in (c_int_type(n[2]),c_int_type(n[3])) else 'i32'
    raise SpatialGap('MACA address type outside integer domain')
def c_affine(n,domain):
    a=_c_affine(n,domain);typ=c_int_type(n);lo,hi=bounds(a,domain)
    if typ not in ('i32','i64') or lo<-(1<<(int(typ[1:])-1)) or hi>(1<<(int(typ[1:])-1))-1:raise SpatialGap('MACA address arithmetic can wrap outside proved integer range')
    return a
def _c_affine(n,domain):
    if n[0]=='constant' and n[1].startswith('i'):return {'':n[2]} if n[2] else {}
    if n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):
        axis=n[1][1]+'.'+n[2]
        if axis not in domain:raise SpatialGap('MACA unproved coordinate axis '+axis)
        return {axis:1}
    if n[0]=='cast' and n[1] in ('i32','i64'):
        a=c_affine(n[2],domain);low,high=bounds(a,domain)
        if low<0 or high>(1<<(int(n[1][1:])-1))-1:raise SpatialGap('MACA coordinate cast can wrap in declared domain')
        return a
    if n[0]=='unary' and n[1] in ('+','-'):return scale(c_affine(n[2],domain),-1 if n[1]=='-' else 1)
    if n[0]=='binary':
        op=n[1];a,b=c_affine(n[2],domain),c_affine(n[3],domain)
        if op in ('+','-'):return plus(a,b,1 if op=='+' else -1)
        if op=='*':
            if set(a)<={''}:return scale(b,a.get('',0))
            if set(b)<={''}:return scale(a,b.get('',0))
        if op=='<<' and set(b)<={''} and 0<=b.get('',0)<32:return scale(a,1<<b.get('',0))
    raise SpatialGap('MACA copy address outside proved nonwrapping affine grammar: '+repr(n))
def c_endpoint(n,roots,domain):
    if n[0:2]!=('unary','*') or n[2][0]!='castptr':return None
    _,vector,pointer=n[2]
    if pointer[0]=='name':root=pointer[1];offset={}
    elif pointer[0:2]==('binary','+') and pointer[2][0]=='name':root=pointer[2][1];offset=c_affine(pointer[3],domain)
    else:return None
    if root not in roots:return None
    return root,offset,size(vector),pointer

def source_envelope(text,t,m):
    """Close helper/macro bindings and C pointer element sizes, not just names."""
    from .value_machine import CT
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
    for line in text.splitlines():
        if line.lstrip().startswith('#') and not re.fullmatch(r'\s*#(?:include\s+<[^>]+>|pragma\s+unroll)\s*',line):raise SpatialGap('MACA unproved preprocessor/helper rebinding: '+line)
    definition=re.search(r'extern "C" __global__ void __launch_bounds__\([^)]*\)\s*'+re.escape(m['symbol'])+r'\(([^)]*)\)\s*\{',text)
    if not definition:raise SpatialGap('MACA closed definition envelope absent')
    prefix=text[:definition.start()];headers=re.findall(r'^\s*#include\s+<([^>]+)>\s*$',prefix,re.M)
    known={'tl_templates/maca/'+n+'.h' for n in ('reduce','scan','intrin','atomic','threadblock_swizzle','debug')}
    if set(headers)-known:raise SpatialGap('MACA header binding outside pinned register family')
    prefix=re.sub(r'^\s*#include\s+<[^>]+>\s*$','',prefix,flags=re.M).strip()
    prototype=re.fullmatch(r'extern "C" __global__ void '+re.escape(m['symbol'])+r'\(([^)]*)\);',prefix)
    if not prototype or re.sub(r'\s+','',prototype[1])!=re.sub(r'\s+','',definition[1]):raise SpatialGap('MACA extra definition/global/helper or incompatible prototype outside closed envelope')
    declarations=split_args(definition[1]);types={}
    for decl,formal in zip(declarations,m['parameters']):
        match=re.fullmatch(r'\s*(?:const\s+)?([\w ]+)\*\s*__restrict__\s+'+re.escape(formal)+r'\s*',decl)
        if not match or match[1].strip() not in CT:raise SpatialGap('MACA public pointer type not admitted: '+decl)
        actual=CT[match[1].strip()];expected=DT[t['buffers'][formal]['dtype']]
        # uchar is unsigned storage i8; bit interpretation is separately bound.
        if actual!=expected:raise SpatialGap('MACA pointer element type differs from TIR/host binding: '+formal+' '+actual+' != '+expected)
        types[formal]=actual
    if len(types)!=len(m['parameters']):raise SpatialGap('MACA formal arity differs')
    return {'status':'pass','headers':headers,'public_pointer_element_types':types,'scope':'one definition plus identical prototype, known includes, unroll pragmas; no local helper/global/preprocessor rebinding'}

def check_c(tree,t,m,edges,lanes,domain):
    globals_={k:b for k,b in t['buffers'].items() if b['scope']=='global'}
    arrays={n[2] for _,n in walk(tree) if n and n[0]=='decl' and n[3] is not None};roots=set(globals_)|arrays;allowed=set();copies=[]
    symbols=set(m['parameters'])|{n[2] for _,n in walk(tree) if n and n[0]=='decl'}|{n[1] for _,n in walk(tree) if n and n[0]=='for'}
    function_nodes={id(n[1]) for _,n in walk(tree) if n and n[0]=='call'}
    unknown=[(p,n[1]) for p,n in walk(tree) if len(n)==2 and n[0]=='name' and n[1] not in symbols|{'threadIdx','blockIdx'} and id(n) not in function_nodes]
    if unknown:raise SpatialGap('MACA unbound symbol/global/macro outside registered value closure: '+repr(unknown[:8]))
    source_edges={(a,b) for a,b,_ in edges};expected={'blockIdx.x':m['threads']*lanes,'threadIdx.x':lanes}
    if tree[0]!='block':raise SpatialGap('MACA entry is not one closed body')
    for ordinal,statement in enumerate(tree[1]):
        if statement[0]!='assign':continue
        left=c_endpoint(statement[1],roots,domain);right=c_endpoint(statement[2],roots,domain)
        if not left or not right or not ({left[0],right[0]}&set(globals_)):continue
        if (right[0],left[0]) not in source_edges:raise SpatialGap('MACA global copy binding not present in TIR: '+str((right[0],left[0])))
        glob=left[0] if left[0] in globals_ else right[0];width=lanes*size(DT[globals_[glob]['dtype']])
        if left[2]!=right[2] or left[2]!=width:raise SpatialGap('MACA global copy byte width differs')
        for endpoint in (left,right):
            root,offset,_,pointer=endpoint
            if offset!=(expected if root in globals_ else {}):raise SpatialGap('MACA global/private copy address differs from full-domain mapping: '+root)
            if root in globals_:
                allowed.update(id(n) for _,n in walk(pointer) if is_coord(n))
        copies.append({'statement':ordinal,'source':right[0],'destination':left[0],'bytes':width,'global_index':expected,'private_index':0,'scope':'unconditional top-level copy'})
    if len(copies)!=len(edges) or {(x['source'],x['destination']) for x in copies}!=source_edges:raise SpatialGap('MACA unconditional global copy coverage incomplete/duplicated')
    refs=[(p,n) for p,n in walk(tree) if is_coord(n)]
    unproved=[{'AST_path':p,'coordinate':repr(n)} for p,n in refs if id(n) not in allowed]
    if unproved:raise SpatialGap('MACA spatial value/condition/output/work dependence outside proved copy addresses: '+repr(unproved[:8]))
    return {'status':'pass','coordinate_reads':len(refs),'all_reads_admitted':True,'copies':copies,'proof':'all coordinate syntax references, including casts/aliases/unvisited conditions, occur only inside these exact affine public-copy endpoints; private math/control has none','unsupported':'coordinate aliases or coordinate use outside inline proved copy endpoints require a new independently justified rule; not silently evaluated at zero'}

def check_tir(t,store,domain,threads,lanes):
    from .register_audit import linear_ast
    # The value expression alone does not describe its execution predicate.
    # Admit the entire source statement envelope before projecting that value.
    # Cooperative/conditional statement kernels need their own source contract.
    allowed=(ast.FunctionDef,ast.Assign,ast.AnnAssign,ast.For,ast.With,ast.Expr)
    for n in ast.walk(t['function']):
        if isinstance(n,ast.stmt) and (not isinstance(n,allowed) or isinstance(n,ast.FunctionDef) and n is not t['function']):
            raise SpatialGap('TIR unproved enclosing control/work statement '+type(n).__name__+' at '+str(n.lineno))
        if isinstance(n,ast.For) and (n.orelse or name(n.iter.func) not in ('T.thread_binding','T.parallel')):
            raise SpatialGap('TIR extra serial/conditional work path outside register spatial contract at '+str(n.lineno))
        if isinstance(n,ast.Expr) and (not isinstance(n.value,ast.Call) or name(n.value.func) not in ('T.reads','T.writes','T.copy')):
            raise SpatialGap('TIR unproved executable work outside copies/value at '+str(n.lineno))
        if isinstance(n,ast.With) and (len(n.items)!=1 or not isinstance(n.items[0].context_expr,ast.Call) or name(n.items[0].context_expr.func)!='T.sblock'):
            raise SpatialGap('TIR unproved execution scope at '+str(n.lineno))
    if len(t['loops'])!=6 or len([l for l in t['loops'] if l['kind']=='T.parallel'])!=2:
        raise SpatialGap('TIR additional iteration/work domain outside four launch bindings and two private dimensions')
    loops=[l for l in t['loops'] if l['kind']=='T.parallel' and l['line']<store.lineno<=l['end_line']]
    if len(loops)!=2 or [l['extent'] for l in loops]!=[threads,lanes]:raise SpatialGap('TIR thread/lane normalization not proved')
    aliases={n.target.id:n.value for n in ast.walk(t['function']) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.lineno<store.lineno}
    def expand(node,seen=()):
        if isinstance(node,ast.Name) and node.id in aliases and node.id not in t['buffers']:
            if node.id in seen:raise SpatialGap('TIR scalar alias cycle')
            return expand(aliases[node.id],seen+(node.id,))
        result=copy.copy(node)
        for field,val in ast.iter_fields(node):
            if isinstance(val,ast.AST):setattr(result,field,expand(val,seen))
            elif isinstance(val,list):setattr(result,field,[expand(x,seen) if isinstance(x,ast.AST) else x for x in val])
        return result
    math_value=expand(store.value)
    indices={loops[0]['variable']:lanes,loops[1]['variable']:1};covered=set()
    for load in [store.targets[0],*(x for x in ast.walk(math_value) if isinstance(x,ast.Subscript))]:
        if name(load.value) not in t['buffers'] or t['buffers'][name(load.value)]['scope']=='global' or linear_ast(load.slice,aliases)!=indices:raise SpatialGap('TIR private value access not a thread/lane bijection')
        covered.update(id(x) for x in ast.walk(load.slice))
    spatial={l['variable'] for l in t['loops'] if (l.get('binding') or '').startswith(('threadIdx.','blockIdx.'))}|{loops[0]['variable']}
    def inspect(node,seen=()):
        if id(node) in covered:return
        if isinstance(node,ast.Name):
            if node.id in spatial:raise SpatialGap('TIR unproved spatial value/condition symbol '+node.id)
            if node.id in aliases:
                if node.id in seen:raise SpatialGap('TIR alias cycle')
                inspect(aliases[node.id],seen+(node.id,));return
        for child in ast.iter_child_nodes(node):inspect(child,seen)
    inspect(math_value)
    return {'status':'pass','statement_envelope':'whole function: four launch bindings, two parallel dimensions, allocation/transparent let, root sblock and copies/value; no enclosing conditional or extra work path','parallel_variables':[l['variable'] for l in loops],'extents':[threads,lanes],'private_flat_index':indices,'normalization':'TIR thread*lanes+lane equals one actual per-thread private lane; coordinate values do not enter source math/conditions outside verified indices'}

class LLVMSpatial:
    def __init__(self,fn,parameters,globals_,domain,threads,lanes,text):
        self.fn=fn;self.parameters=dict(zip(fn['parameters'],parameters));self.globals=globals_;self.domain=domain;self.threads=threads;self.lanes=lanes;self.defs={i['result']:i for i in fn['instructions'] if i['result']};self.affine_cache={};self.ptr_cache={};self.text=text
    def body(self,i):return FLAGS.sub('',i['text'].split(' = ',1)[-1])
    def typed(self,x):
        t,v=syntax_typed(x);return t,v.strip()
    def typed_size(self,t):
        if t.startswith('%'):
            match=re.search(r'^'+re.escape(t)+r'\s*=\s*type\s*\{\s*(i\d+)\s*\}',self.text,re.M)
            if not match:raise SpatialGap('LLVM unproved struct element size '+t)
            return size(match[1])
        return size(t)
    def fit(self,a,t,signed=False):
        lo,hi=bounds(a,self.domain);bits=int(t[1:]);minimum=-(1<<(bits-1)) if signed else 0;maximum=(1<<(bits-1))-1 if signed else (1<<bits)-1
        if lo<minimum or hi>maximum:raise SpatialGap('LLVM address integer may wrap/truncate in actual grid/block: '+repr((a,t,(lo,hi))))
    def bitmask(self,a):
        low,high=bounds(a,self.domain)
        if low<0:raise SpatialGap('LLVM bitwise address needs nonnegative range')
        if not high:return 0
        values=[abs(x) for x in a.values() if x];g=math.gcd(*values);tz=(g&-g).bit_length()-1
        return ((1<<high.bit_length())-1)&~((1<<tz)-1)
    def affine(self,token,seen=()):
        if not token.startswith('%') and re.fullmatch(r'-?\d+',token):return {'':int(token)} if int(token) else {}
        token=token.removeprefix('%')
        if token in self.affine_cache:return self.affine_cache[token]
        if token in seen or token not in self.defs:raise SpatialGap('LLVM non-affine coordinate address dependency '+token)
        i=self.defs[token];op=i['opcode'];body=self.body(i);next_seen=seen+(token,)
        if op=='call' and len(i['callees'])==1 and i['callees'][0] in COORD:a={COORD[i['callees'][0]]:1};typ='i32'
        elif op in ('zext','sext','trunc'):
            src,dst=body[len(op)+1:].rsplit(' to ',1);old,v=self.typed(src);a=self.affine(v,next_seen);self.fit(a,old,signed=op=='sext');self.fit(a,dst,signed=False);typ=dst
        elif op in ('add','sub','mul','shl','lshr','ashr','or','and'):
            args=split_args(body[len(op)+1:]);typ,v=self.typed(args[0]);a=self.affine(v,next_seen);b=self.affine(args[1].strip(),next_seen)
            if op in ('add','sub'):a=plus(a,b,1 if op=='add' else -1)
            elif op=='mul' and set(a)<={''}:a=scale(b,a.get('',0))
            elif op=='mul' and set(b)<={''}:a=scale(a,b.get('',0))
            elif op=='shl' and set(b)<={''} and 0<=b.get('',0)<int(typ[1:]):a=scale(a,1<<b.get('',0))
            elif op in ('lshr','ashr') and set(b)<={''} and 0<=b.get('',0)<int(typ[1:]) and all(x%(1<<b.get('',0))==0 for x in a.values()):a=scale(a,1/(1<<b.get('',0)));a={k:int(v) for k,v in a.items()}
            elif op=='or' and self.bitmask(a)&self.bitmask(b)==0:a=plus(a,b)
            elif op=='and' and set(b)<={''} and self.bitmask(a)&~b.get('',0)==0:pass
            else:raise SpatialGap('LLVM address operation not proved affine/disjoint: '+i['text'])
        else:raise SpatialGap('LLVM address producer outside affine grammar: '+i['text'])
        self.fit(a,typ,signed=bounds(a,self.domain)[0]<0);self.affine_cache[token]=clean(a);return clean(a)
    def pointer(self,token,seen=()):
        token=token.removeprefix('%')
        if token in self.parameters:return self.parameters[token],{}
        if token in self.ptr_cache:return self.ptr_cache[token]
        if token in seen or token not in self.defs:return None
        i=self.defs[token];op=i['opcode'];body=self.body(i)
        if op in ('addrspacecast','bitcast'):
            _,v=self.typed(body[len(op)+1:].rsplit(' to ',1)[0]);result=self.pointer(v,seen+(token,))
        elif op=='getelementptr':
            args=split_args(re.sub(r'^getelementptr\s+(?:inbounds\s+)?','',body));_,v=self.typed(args[1]);base=self.pointer(v,seen+(token,))
            if base is None:return None
            if len(args)!=3:raise SpatialGap('LLVM public pointer aggregate GEP unsupported')
            _,v=self.typed(args[2]);result=(base[0],plus(base[1],scale(self.affine(v),self.typed_size(args[0]))))
        else:return None
        self.ptr_cache[token]=result;return result
    def slice(self,token):
        reached=set();todo=[token.removeprefix('%')]
        while todo:
            x=todo.pop()
            if x in reached:continue
            reached.add(x)
            if x in self.defs:todo.extend(self.defs[x]['operands'])
        return reached
    def check(self,inputs,outputs):
        taint={p:set() for p in self.parameters}
        for i in self.fn['instructions']:
            if i['result']:taint[i['result']]=set(COORD[c] for c in i['callees'] if c in COORD)
        # Loads acquire an arbitrary normalized input/local value, not the
        # numeric value of their address. Address correctness is proved below.
        changed=True
        while changed:
            changed=False
            for i in self.fn['instructions']:
                if not i['result'] or i['opcode']=='load':continue
                result=taint[i['result']]|set().union(*(taint.get(x,set()) for x in i['operands']))
                if result!=taint[i['result']]:taint[i['result']]=result;changed=True
        approved=set();sites=[]
        for i in self.fn['instructions']:
            if i['opcode'] not in ('load','store'):continue
            body=self.body(i);args=split_args(body[len(i['opcode'])+1:]);_,ptr=self.typed(args[1]);p=self.pointer(ptr)
            if i['opcode']=='store':
                _,data=self.typed(args[0])
                if data.startswith('%') and taint.get(data[1:]):raise SpatialGap('LLVM coordinate flows into store data (including private/alias staging): '+i['id']+' <- '+data)
            if p is None:
                if taint.get(ptr.removeprefix('%')):raise SpatialGap('LLVM unproved coordinate-dependent local/unknown memory address '+i['id'])
                continue
            root,offset=p
            if root not in (inputs if i['opcode']=='load' else outputs):raise SpatialGap('LLVM public memory direction/root differs: '+i['id']+' '+root)
            unit=size(DT[self.globals[root]['dtype']]);expected={'blockIdx.x':self.threads*self.lanes*unit,'threadIdx.x':self.lanes*unit};constant=offset.get('',0);nonconstant={k:v for k,v in offset.items() if k}
            typ=args[0] if i['opcode']=='load' else syntax_typed(args[0])[0];width=size(typ)
            if nonconstant!=expected or constant<0 or constant+width>self.lanes*unit or constant%unit:raise SpatialGap('LLVM public address not the same normalized thread/lane window as TIR/MACA: '+i['text']+' '+repr(offset))
            approved|=self.slice(ptr);sites.append({'id':i['id'],'line':i['line'],'kind':i['opcode'],'root':root,'byte_offset':offset,'bytes':width})
        violations=[]
        for i in self.fn['instructions']:
            result=i['result']
            if i['opcode'] in ('load','store'):continue
            if result and taint.get(result) and result not in approved:violations.append({'SSA':result,'opcode':i['opcode'],'coordinates':sorted(taint[result]),'text':i['text']})
            if not result and any(taint.get(x) for x in i['operands']):violations.append({'site':i['id'],'opcode':i['opcode'],'text':i['text']})
        if violations:raise SpatialGap('LLVM coordinate value/predicate/work path outside proved address SSA: '+repr(violations[:8]))
        return {'status':'pass','coordinate_SSA':{x:sorted(v) for x,v in taint.items() if v},'approved_address_SSA':sorted(approved&set(self.defs)),'public_memory_sites':sites,'proof':'fixed-point coordinate def-use closure over every block; every spatial SSA use is confined to these nonwrapping affine public-address slices; store data and control/predicates cannot receive coordinate values; coordinate-dependent local staging is rejected'}

def verify_spatial(by,t,m,ll,edges,lanes):
    r=by['actual_config'].payload['resources']
    if tuple(r['grid_'+axis] for axis in 'xyz')!=t['grid'] or tuple(r['block_'+axis] for axis in 'xyz')!=t['block']:raise SpatialGap('actual recorded grid/block differs from source spatial proof')
    if t['block']!=(m['threads'],1,1) or t['grid'][1:]!=(1,1) or len(ll['reachable'])!=1:raise SpatialGap('register spatial rule requires one inlined 1D core with actual grid/block')
    domain={'threadIdx.x':(0,m['threads']-1),'blockIdx.x':(0,t['grid'][0]-1)};globals_={k:b for k,b in t['buffers'].items() if b['scope']=='global'};inputs={a for a,b,_ in edges if a in globals_};outputs={b for a,b,_ in edges if b in globals_}
    if len(t['stores'])!=1:raise SpatialGap('TIR spatial value owner not unique')
    envelope=source_envelope(by['compile_input'].payload,t,m);tir=check_tir(t,t['stores'][0],domain,m['threads'],lanes);tree=CParser(by['compile_input'].payload,m['symbol']).tree;c=check_c(tree,t,m,edges,lanes,domain);llvm=LLVMSpatial(ll['reachable'][0],m['parameters'],globals_,domain,m['threads'],lanes,by['llvm'].payload).check(inputs,outputs)
    return {'schema':VERSION,'status':'pass','domain':domain,'lanes':lanes,'TIR':tir,'MACA':c,'C_bindings':envelope,'LLVM':llvm,'sources':{r:by[r].receipt.sha256 for r in ('tir','compile_input','llvm','actual_config')},'claim':'mathematical/control value paths are independent of thread/CTA coordinates after the proved public-copy lane normalization over the complete recorded spatial domain','limits':'not arbitrary C aliases/LLVM pointer CFG, cooperative M1 macros, all numerical inputs or final ISA; unproved spatial uses fail closed'}
