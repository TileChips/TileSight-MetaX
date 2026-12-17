"""Static address/coordinate closure + actual bounded cooperative C AST audit.

Only reads archived C text. No compiler/runtime/native library execution.
All real threads run as CPU generators sharing one byte-addressed CTA memory.
"""
import re,hashlib,copy
from .maca_value_audit import CParser,CValues
from .register_audit import linear_ir
from .value_machine import Ptr,cast,signed,size
from .cpu_memory_audit import quantize
_VALUE_CACHE={}


def walk(n):
    if isinstance(n,tuple):
        yield n
        for child in n:
            if isinstance(child,tuple):yield from walk(child)


def parse_source(raw,m):
    # Declared shared pointers are already independently parsed/bound from C;
    # substitute their environment, not a default zero or guessed allocation.
    known={x['buffer'] for x in m['shared']}
    stripped=[]
    for line in raw.splitlines():
        if re.fullmatch(r'\s*extern __shared__ __align__\(\d+\) uchar \w+\[\];\s*',line):continue
        match=re.fullmatch(r'\s*void\* (\w+) = \(\(void\*\)\(\(char\*\)\w+ \+ \d+\)\);\s*',line)
        if match:
            if match[1] not in known:raise ValueError('prefix unknown shared alias')
            continue
        stripped.append(line.replace('__syncthreads();','__c500_barrier = __c500_barrier;'))
    return CParser('\n'.join(stripped),m['symbol']).tree


class ThreadC(CValues):
    def __init__(self,tree,parameters,public,tx):
        super().__init__(tree,parameters,public);self.tx=tx;self.arrays=set(self.env)
    def expr(self,n):
        if n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):
            if n[2]!='x':raise ValueError('prefix unknown spatial axis')
            return cast(self.tx if n[1][1]=='threadIdx' else 0,'i32')
        return super().expr(n)
    def execute(self,s,outer,width):
        self.statements+=1
        if self.statements>20000:raise ValueError('prefix C bounded statement limit')
        op=s[0]
        if op=='block':
            for child in s[1]:yield from self.execute(child,outer,width)
        elif op=='decl':
            _,dt,ident,count,initial=s
            if ident in self.env and self.declarations.get(ident)!=id(s):raise ValueError('prefix C shadow/duplicate binding')
            self.declarations[ident]=id(s);n=signed(self.expr(count)) if count else 1
            if ident in self.mem.roots:self.mem.roots[ident]=[None]*(n*size(dt))
            else:self.mem.alloc(ident,n*size(dt))
            p=Ptr(ident,0,dt);self.env[ident]=p
            if count:self.arrays.add(ident)
            if initial:self.mem.store(p,cast(self.expr(initial),dt))
        elif op=='assign':
            if s[1]==('name','__c500_barrier'):
                if s[2]!=s[1]:raise ValueError('prefix barrier substitution invalid')
                yield id(s)
            else:
                p=self.ptr(s[1]);self.mem.store(p,cast(self.expr(s[2]),p.element))
        elif op=='if':yield from self.execute(s[2] if self.expr(s[1]).data else s[3],outer,width)
        elif op=='for':
            _,var,start,stop,body=s;lo=signed(self.expr(start));hi=signed(self.expr(stop))
            if lo!=0 or hi<0 or hi>max(width,outer[1]):raise ValueError('prefix C unknown iteration domain')
            if var==outer[0]:
                if hi!=outer[1]:raise ValueError('prefix C outer bound differs from TIR')
                hi=min(hi,2)
            for i in range(lo,hi):self.env[var]=cast(i,'i32');yield from self.execute(body,outer,width)
        else:raise ValueError('prefix unsupported C statement '+op)


def check_c(by,t,m,ir,tiles,width,x,y,sharedin,sharedout,storage='half',operation='mul',identity=1.):
    if storage not in ('half','bf16') or operation not in ('mul','add'):raise ValueError('unsupported cooperative C numerical contract')
    storage_ir={'half':'fp16','bf16':'bf16'}[storage]
    raw=by['compile_input'].payload;tree=parse_source(raw,m)
    outer=next(l for l in m['loops'] if l['extent']==tiles and l['variable'] not in {'i','j'})
    tilevar=outer['variable'];row=t['buffers'][x]['shape'][1]
    # Scalar copies: symbolically check every bx/tile/tx, not sample corners.
    lines=[(j,line) for j,line in enumerate(raw.splitlines(),1) if re.search(r'\b(?:'+re.escape(x)+'|'+re.escape(y)+r')\[',line)]
    if len(lines)!=2:raise ValueError('prefix C public copy inventory differs')
    for ordinal,(line_number,line) in enumerate(lines):
        statement=CParser('__launch_bounds__(1,1) p(){'+line+'}','p').tree[1][0]
        if statement[0]!='assign':raise ValueError('prefix C public copy not assignment')
        left,right=statement[1:];global_access=right if ordinal==0 else left;shared_access=left if ordinal==0 else right
        if global_access[0]!='index' or global_access[1]!=('name',x if ordinal==0 else y):raise ValueError('prefix C global root/direction differs')
        # Convert the integer C AST into our typed polynomial grammar.
        def affine(n):
            a=raw_affine(n);low=high=a.get('',0)
            domain={'bx':(0,t['grid'][0]-1),tilevar:(0,tiles-1),'tx':(0,width-1)}
            for k,v in a.items():
                if k:
                    lo,hi=domain[k];low+=min(lo*v,hi*v);high+=max(lo*v,hi*v)
            if low<-(2**31) or high>2**31-1:raise ValueError('prefix C address intermediate signed overflow not ruled out')
            return a
        def raw_affine(n):
            if n[0]=='constant':return {'':n[2]} if n[2] else {}
            if n[0]=='cast':return affine(n[2])
            if n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')) and n[2]=='x':return {'tx' if n[1][1]=='threadIdx' else 'bx':1}
            if n[0]=='name' and n[1]==tilevar:return {tilevar:1}
            if n[0]=='binary' and n[1] in ('+','*'):
                a,b=affine(n[2]),affine(n[3])
                if n[1]=='+':
                    out=dict(a)
                    for k,v in b.items():out[k]=out.get(k,0)+v
                    return {k:v for k,v in out.items() if v}
                if set(a)<={''}:return {k:v*a.get('',0) for k,v in b.items() if v*a.get('',0)}
                if set(b)<={''}:return {k:v*b.get('',0) for k,v in a.items() if v*b.get('',0)}
            raise ValueError('prefix C address not affine in actual domains')
        if affine(global_access[2])!={'bx':row,tilevar:width,'tx':1}:raise ValueError('prefix C full-domain global address mismatch')
        root=sharedin if ordinal==0 else sharedout
        if shared_access[0]!='index' or shared_access[1]!=('castptr',storage,('name',root)) or affine(shared_access[2])!={'tx':1}:raise ValueError('prefix C shared endpoint/element type differs')
        if row*t['grid'][0]>2**31-1:raise ValueError('prefix source signed address wrap not ruled out')
    c_if=[n for n in walk(tree) if n and n[0]=='if']
    expected=('binary','==',('cast','i32',('member',('name','threadIdx'),'x')),('constant','i32',0))
    if len(c_if)!=1 or c_if[0][1]!=expected:raise ValueError('prefix C leader/unproved coordinate condition')
    # Hardware coordinates may feed proved global/shared indices or that one
    # leader condition, never arithmetic values or additional work paths.
    approved={id(n) for n in walk(c_if[0][1])}
    for n in walk(tree):
        if n and n[0]=='index':
            base=n[1];root=base[1] if base[0]=='name' else base[2][1] if base[0]=='castptr' and base[2][0]=='name' else None
            if root in (x,y,sharedin,sharedout):approved.update(id(q) for q in walk(n[2]))
    if any(n and n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')) and id(n) not in approved for n in walk(tree)):raise ValueError('prefix unproved spatial math/work dependency in C')
    nodes={n.id:n for n in ir.nodes}
    expected_indices=(({'bx':1},{'tile':width,'tx':1}),({},{'tx':1}))
    load,store=nodes['global_to_shared'],nodes['shared_to_global']
    def linear(addr):return tuple(linear_ir(e) for e in addr.indices)
    if linear(load.address)!=expected_indices[0] or linear(load.destination_address)!=expected_indices[1] or linear(store.address)!=expected_indices[1] or linear(store.destination_address)!=expected_indices[0]:raise ValueError('prefix IR global/shared address coefficients differ')
    cache_key=(hashlib.sha256(raw.encode()).hexdigest(),tiles,width,row,m['threads'],by['actual_config'].payload['resources']['dynamic_shared_memory_bytes'],tuple((v['buffer'],v['byte_offset']) for v in m['shared']),storage,operation,identity)
    # Only the independent actual-C numerical execution is reused. All raw
    # source/domain/address and candidate index checks above run every time;
    # any changed C byte or launch/shared parameter has a different key.
    if cache_key in _VALUE_CACHE:return copy.deepcopy(_VALUE_CACHE[cache_key])
    # Actual cooperative C execution with one shared byte backing and all tx.
    def values(i):return ((1.,-1.,.5,2.,1.0009765625,.9990234375) if storage=='half' else (1.,-1.,.5,2.,1.0078125,.9921875))[i%6]
    public=[(x,storage,[values(i) for i in range(row)]),(y,storage,[None]*row)]
    first=ThreadC(tree,m['parameters'],public,0)
    machines=[first]+[ThreadC(tree,m['parameters'],[(x,storage,[]),(y,storage,[])],tx) for tx in range(1,m['threads'])]
    master={x:machines[0].mem.roots[x],y:machines[0].mem.roots[y],'__c500_dynamic_shared':[None]*by['actual_config'].payload['resources']['dynamic_shared_memory_bytes']}
    for machine in machines:
        machine.mem.roots.update(master)
        for item in m['shared']:
            machine.env[item['buffer']]=Ptr('__c500_dynamic_shared',item['byte_offset'],storage);machine.arrays.add(item['buffer'])
    original=tuple(master[x]);generators=[m.execute(tree,(tilevar,tiles),width) for m in machines];rounds=0
    while True:
        waiting=[];done=0
        for gen in generators:
            try:waiting.append(next(gen))
            except StopIteration:done+=1
        if done==len(generators):break
        if done or len(set(waiting))!=1:raise ValueError('prefix actual C divergent/missing barrier')
        rounds+=1
    if rounds!=4 or tuple(master[x])!=original:raise ValueError('prefix C collective count/input preservation')
    running=identity
    for j in range(2*width):
        v=quantize(values(j),storage_ir);running=quantize(running*v if operation=='mul' else running+v,'fp32');observed=machines[0].mem.load(Ptr(y,j*2,storage)).data
        if observed!=quantize(running,storage_ir):raise ValueError('actual C cooperative prefix output mismatch '+str(j))
    result={'schema':'ts-c500.ordered-prefix-C/1','status':'pass','threads':len(machines),'executed_tiles':2,'barriers':rounds,'outputs_checked':2*width,'input_preserved':True,'global_address_coefficients':{'bx':row,tilevar:width,'tx':1},'source_copy_lines':[v[0] for v in lines],'space':'full source address/coordinate closure; bounded actual C byte-memory generators with shared backing','limits':'first two original tiles at bx0; full launch and addresses separately proved; not target runtime execution or all-input/FTZ claim'}
    _VALUE_CACHE[cache_key]=result;return copy.deepcopy(result)
