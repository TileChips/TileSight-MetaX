"""Independent, bounded LLVM19 value/byte-memory interpreter.

Only the admitted loop-free core is interpreted. No host LLVM/JIT/device code
is run. Closed expf lowering is checked by its complete typed dependency graph,
constants and shared range-reduction SSA before ideal exp semantics apply.
Unknown target classifications/ISA behavior fail closed, not invented values.
"""
import re,math,struct
from dataclasses import dataclass
from .parsers.static import split_args
from .value_machine import *
TYPE=r'<\d+ x (?:half|float|double|i\d+)>|ptr(?: addrspace\(\d+\))?|half|float|double|i\d+|void'
FLAGS=re.compile(r'\b(?:nuw|nsw|exact|disjoint|nneg|contract|fast|afn|arcp|reassoc|nnan|ninf|nsz)\s+')
@dataclass(frozen=True)
class Deferred:
    reason:str
@dataclass(frozen=True)
class SavedCSR:
    register:int

def syntax_typed(text):
    text=text.strip();m=re.match(TYPE,text)
    if not m:raise ValueError('LLVM typed operand '+text)
    t=m[0];text=text[m.end():].strip()
    # Attributes do not become numerical data.
    while True:
        q=re.match(r'(?:noundef|nonnull|nocapture|readonly|writeonly|immarg|inreg|signext|zeroext)\s+|(?:align|dereferenceable)\s*\(?\d+\)?\s+',text)
        if not q:break
        text=text[q.end():]
    return t,text

def scalar_constant(t,s):
    s=s.strip()
    if s in ('true','false'):return cast(s=='true',t)
    if s=='zeroinitializer':return cast(tuple(0 for _ in range(parts(t)[0])) if t.startswith('<') else 0,t)
    if s in ('poison','undef'):return Deferred('LLVM '+s)
    if t.startswith('<'):
        if not s.startswith('<'):raise ValueError('LLVM vector literal '+s)
        return V(t,tuple(scalar_constant(*syntax_typed(x)).data for x in split_args(s[1:-1])))
    if s.startswith('0xH'):return unpack(int(s[3:],16).to_bytes(2,'little'),'half')
    if s.startswith('0x') and t in ('float','double'):
        return cast(struct.unpack('>d',int(s[2:],16).to_bytes(8,'big'))[0],t)
    if t in ('float','half','double'):return cast(float(s),t)
    if t.startswith('i'):return cast(int(s,0) if s.startswith('0x') else int(s),t)
    raise ValueError('LLVM literal '+t+' '+s)

class LLVMMapValues:
    def __init__(self,fn,public,*,coordinates,proved_address_ids):
        self.coordinates=coordinates;self.proved_address_ids=set(proved_address_ids)
        self.fn=fn;self.mem=Bytes();self.env={};self.helpers=set();self.macros=[];self.visited=[];self.csr={};self.byresult={i['result']:i for i in fn['instructions'] if i['result']}
        if len(fn['parameters'])!=len(public):raise ValueError('LLVM public arity')
        for formal,(root,dt,vals) in zip(fn['parameters'],public):
            self.mem.alloc(root,len(vals)*size(dt));self.env[formal]=Ptr(root,0,dt)
            for j,x in enumerate(vals):
                if x is not None:self.mem.store(Ptr(root,j*size(dt),dt),cast(x,dt))
        self.initial={k:tuple(v) for k,v in self.mem.roots.items()};self.mem.writes=[]
        self.check_domain()
    def check_domain(self):
        for i in self.fn['instructions']:
            if i['opcode'] in ('udiv','urem') and i['result'] not in self.proved_address_ids:raise ValueError('direct integer divide/remainder not in independently proved address slice')
            if i['opcode'] not in {'ret','br','phi','call','getelementptr','alloca','load','store','bitcast','addrspacecast','trunc','zext','sext','fptrunc','fpext','fptosi','fptoui','sitofp','uitofp','extractelement','insertelement','shufflevector','select','fcmp','icmp','fneg','fadd','fsub','fmul','fdiv','frem','add','sub','mul','and','or','xor','shl','lshr','ashr','udiv','urem'}:raise ValueError('LLVM unsupported opcode (all paths): '+i['opcode'])
            for fn in i['callees']:
                basic=fn in {'llvm.mxc.block.id.x','llvm.mxc.block.id.y','llvm.mxc.thread.id.x','llvm.mxc.gethwreg','llvm.mxc.sethwreg','llvm.convert.from.fp16.f32','llvm.convert.to.fp16.f32','llvm.mxc.cvt.f32tobf16','llvm.mxc.rcp.f32','llvm.mxc.rsq.f32'} or fn.startswith('llvm.lifetime.')
                standard=re.fullmatch(r'llvm\.([a-z][a-z0-9]*)\.(?:f\d+|v\d+f\d+)',fn)
                if not basic and not (standard and standard[1] in MATH) and fn not in {'llvm.mxc.fma.clamp.f32','llvm.mxc.expadd.f32.i32'}:raise ValueError('unproved target value intrinsic (all paths): '+fn)
        for i in self.fn['instructions']:
            if 'llvm.mxc.expadd.f32.i32' in i['callees']:self.expf_input(i['result'],static=True)
        covered={s.removeprefix('%') for m in self.macros for s in m['covered_ssa']}
        if any('llvm.mxc.fma.clamp.f32' in i['callees'] and i['result'] not in covered for i in self.fn['instructions']):raise ValueError('uncovered target clamp outside closed expf graph')
    def val(self,t,s):
        if s.startswith('%'):return self.env[s[1:]]
        return scalar_constant(t,s)
    def typed(self,s):
        t,v=syntax_typed(s);return self.val(t,v)
    def graph(self,result):
        i=self.byresult.get(result.removeprefix('%'))
        if not i:return ('leaf',result)
        body=FLAGS.sub('',i['text'].split(' = ',1)[-1])
        if i['opcode']=='call':
            m=re.search(r'@([\w.]+)\((.*)\)',body)
            if not m:return ('gap',body)
            return ('call',m[1],tuple(syntax_typed(a) for a in split_args(m[2])))
        if i['opcode']=='fneg':return ('fneg',syntax_typed(body[5:]))
        if i['opcode']=='fptosi':return ('fptosi',syntax_typed(body[7:].rsplit(' to ',1)[0]),body.rsplit(' to ',1)[1])
        return ('gap',body)
    def expf_input(self,result,static=False):
        """Exact closed LLVM19 xcore1000 expf graph, not a call-name list.

        Derivation: archived actual MACA expf(float) and its linked mathlib
        lowering. One shared range-reduction SSA; two split log2(e) constants;
        all 10 instructions/constants checked. Fixed before any prediction.
        No arbitrary expadd/clamp semantics are registered by this rule.
        """
        used=[];leaf=None
        def call(r,fn,argc):
            g=self.graph(r)
            if g[:2]!=('call',fn) or len(g[2])!=argc or tuple(t for t,_ in g[2])!=tuple(['float']*(argc-1)+['i32'] if fn=='llvm.mxc.expadd.f32.i32' else ['float']*argc):raise ValueError('closed expf graph mismatch '+str(g))
            used.append(r);return [x[1] for x in g[2]]
        def const(s,x):
            if pack(scalar_constant('float',s))!=pack(cast(x,'float')):raise ValueError('closed expf constant differs '+s)
        a,b=call(result,'llvm.mxc.expadd.f32.i32',2)
        red=self.graph(b)
        if red[0]!='fptosi' or red[1][0]!='float' or red[2]!='i32':raise ValueError('closed expf exponent conversion')
        used.append(b);trunc=red[1][1]
        outer=call(a,'llvm.exp2.f32',1)[0]
        x,lo,inner=call(outer,'llvm.fma.f32',3);const(lo,struct.unpack('>d',bytes.fromhex('3E54AE0C00000000'))[0])
        x2,hi,negative=call(inner,'llvm.fma.f32',3);const(hi,struct.unpack('>d',bytes.fromhex('3FF7154760000000'))[0])
        if x!=x2 or self.graph(negative)!=('fneg',('float',trunc)):raise ValueError('closed expf operand/SSA reduction differs')
        used.append(negative);reduced=call(trunc,'llvm.trunc.f32',1)[0]
        clamp,scale,offset=call(reduced,'llvm.fma.f32',3);const(scale,252.);const(offset,-126.)
        x3,scale2,offset2=call(clamp,'llvm.mxc.fma.clamp.f32',3);const(scale2,struct.unpack('>d',bytes.fromhex('3F777313A0000000'))[0]);const(offset2,.5)
        if x3!=x:raise ValueError('closed expf range-reduction source differs')
        self.macros.append({'rule':'llvm19.xcore1000.expf.closed/1','input':x,'output':result,'covered_ssa':used,'scope':'ideal expf value correspondence; all range reduction constants/edges fixed, no independent expadd/clamp ISA claim'})
        return x if static else self.val('float',x)
    def intrinsic(self,ident,fn,args,t):
        self.helpers.add(fn)
        # Numeric origin is a witness, never a spatial-invariance argument.
        # native_value_audit first proves all coordinate uses over actual bounds.
        if fn in ('llvm.mxc.block.id.x','llvm.mxc.block.id.y','llvm.mxc.thread.id.x'):return cast(self.coordinates[{'llvm.mxc.block.id.x':'blockIdx.x','llvm.mxc.block.id.y':'blockIdx.y','llvm.mxc.thread.id.x':'threadIdx.x'}[fn]],t)
        if fn.startswith('llvm.lifetime.'):
            return None
        if fn=='llvm.mxc.gethwreg':
            reg=args[0].data
            if reg!=2177:raise ValueError('unsupported CSR register')
            return self.csr.get(reg,SavedCSR(reg))
        if fn=='llvm.mxc.sethwreg':
            reg=args[0].data
            if reg!=2177 or not isinstance(args[1],SavedCSR) and (not isinstance(args[1],V) or args[1].data!=0):raise ValueError('unsupported rounding CSR write')
            self.csr[reg]=args[1];return None
        if fn=='llvm.mxc.expadd.f32.i32':
            x=self.expf_input(ident);return cast(safe(math.exp,x.data),t)
        if fn=='llvm.mxc.fma.clamp.f32':return Deferred('only consumed by exact closed expf lowering')
        if any(isinstance(x,Deferred) for x in args):return Deferred('deferred helper '+fn)
        if fn=='llvm.convert.from.fp16.f32':return cast(bitcast(args[0],'half'),t)
        if fn=='llvm.convert.to.fp16.f32':return bitcast(cast(args[0],'half'),'i16')
        if fn=='llvm.mxc.cvt.f32tobf16':return bitcast(cast(args[0],'bf16'),'i16')
        if fn=='llvm.mxc.rcp.f32':return lane_op(lambda x:math.copysign(math.inf,x) if x==0 else 1./x,args,t)
        if fn=='llvm.mxc.rsq.f32':return lane_op(lambda x:math.copysign(math.inf,x) if x==0 else safe(lambda v:1./math.sqrt(v),x),args,t)
        m=re.fullmatch(r'llvm\.([a-z][a-z0-9]*)\.(?:f\d+|v\d+f\d+)',fn)
        if m and m[1] in MATH:return lane_op(lambda *v:safe(MATH[m[1]],*v),args,t)
        raise ValueError('unproved target value intrinsic '+fn)
    def run(self):
        blocks={b:[] for b in self.fn['blocks']}
        for i in self.fn['instructions']:blocks[i['block']].append(i)
        current=self.fn['blocks'][0];previous=None;seen=set()
        while True:
            if current in seen:raise ValueError('LLVM cyclic CFG outside bounded domain')
            seen.add(current);jump=None
            for ins in blocks[current]:
                self.visited.append(ins['id']);op=ins['opcode'];ident=ins['result'];body=FLAGS.sub('',ins['text'].split(' = ',1)[-1]);v=None
                if op=='ret':return self
                if op=='br':
                    xs=split_args(body[3:]);jump=xs[0].removeprefix('label %') if len(xs)==1 else xs[1 if self.typed(xs[0]).data else 2].removeprefix('label %');break
                if op=='phi':
                    t,rest=syntax_typed(body[4:]);pairs=re.findall(r'\[\s*(.*?),\s*%([\w.$-]+)\s*\]',rest);candidate=[x for x,b in pairs if b==previous]
                    if len(candidate)!=1:raise ValueError('LLVM phi predecessor')
                    v=self.val(t,candidate[0])
                elif op=='call':
                    m=re.search(r'@([\w.]+)\((.*)\)',body)
                    if not m:raise ValueError('LLVM indirect call')
                    prefix=body[:m.start()];types=re.findall(TYPE,prefix);t=types[-1];args=[self.typed(x) for x in split_args(m[2]) if x.strip()];v=self.intrinsic(ident,m[1],args,t)
                elif op=='getelementptr':
                    xs=split_args(re.sub(r'^getelementptr\s+(?:inbounds\s+)?','',body));element=xs[0];p=self.typed(xs[1]);indexes=[signed(self.typed(x)) for x in xs[2:]]
                    if len(indexes)!=1:raise ValueError('LLVM aggregate GEP outside flat domain')
                    elem='half' if element=='%struct.__half' else 'bf16' if 'bfloat16' in element else element
                    v=Ptr(p.root,p.offset+indexes[0]*size(elem),elem)
                elif op=='alloca':
                    allocation=re.match(r'alloca (\[\d+ x (?:i\d+|float|half)\]|i\d+|float|half)',body)
                    if not allocation:raise ValueError('unsupported LLVM alloca type')
                    element=allocation[1];array=re.fullmatch(r'\[(\d+) x (.+)\]',element);length=int(array[1])*size(array[2]) if array else size(element)
                    root='allocation:'+ident;self.mem.alloc(root,length);v=Ptr(root,0,array[2] if array else element)
                elif op=='load':
                    xs=split_args(body[5:]);t=xs[0];p=self.typed(xs[1]);v=self.mem.load(p,t)
                elif op=='store':
                    xs=split_args(body[6:]);v=self.typed(xs[0]);p=self.typed(xs[1]);self.mem.store(p,v);v=None
                elif op in ('bitcast','addrspacecast','trunc','zext','sext','fptrunc','fpext','fptosi','fptoui','sitofp','uitofp'):
                    source,target=body[len(op)+1:].rsplit(' to ',1);a=self.typed(source)
                    if isinstance(a,Deferred):v=a
                    elif isinstance(a,Ptr):v=a
                    elif op=='bitcast':v=bitcast(a,target)
                    elif op in ('sext','sitofp'):v=cast(signed(a),target)
                    else:v=cast(a,target)
                elif op in ('extractelement','insertelement','shufflevector'):
                    xs=split_args(body[len(op)+1:]);a=self.typed(xs[0])
                    if op=='extractelement':v=V(parts(a.type)[1],a.data[self.typed(xs[1]).data])
                    elif op=='insertelement':
                        t,_=syntax_typed(xs[0]);n,base=parts(t);data=list(a.data) if isinstance(a,V) else [None]*n;data[self.typed(xs[2]).data]=self.typed(xs[1]).data;v=V(t,tuple(data))
                    else:
                        b=self.typed(xs[1]);mask=self.typed(xs[2]);ta,_=syntax_typed(xs[0]);tb,_=syntax_typed(xs[1]);na,base=parts(ta);nb,_=parts(tb)
                        def chosen(index):
                            if type(index)!=int or not 0<=index<na+nb:raise ValueError('unproved shuffle mask')
                            src,j=(a,index) if index<na else (b,index-na)
                            if not isinstance(src,V) or src.data[j] is None:raise ValueError('shuffle selected poison/unknown lane')
                            return src.data[j]
                        v=V(f'<{len(mask.data)} x {base}>',tuple(chosen(i) for i in mask.data))
                elif op=='select':
                    xs=split_args(body[7:]);c=self.typed(xs[0]);a=self.typed(xs[1]);b=self.typed(xs[2]);v=V(a.type,tuple(x if z else y for z,x,y in zip(c.data,a.data,b.data))) if c.type.startswith('<') else a if c.data else b
                elif op in ('fcmp','icmp'):
                    pred,rest=body[len(op)+1:].split(' ',1);xs=split_args(rest);t,a=syntax_typed(xs[0]);v=comparison(pred,self.val(t,a),self.val(t,xs[1]))
                elif op in ('udiv','urem'):
                    xs=split_args(body[len(op)+1:]);t,a=syntax_typed(xs[0]);a=self.val(t,a).data;b=self.val(t,xs[1]).data
                    if b<=0:raise ValueError('unproved nonpositive divisor')
                    v=cast(a//b if op=='udiv' else a%b,t)
                elif op=='fneg':
                    a=self.typed(body[5:]);v=a if isinstance(a,Deferred) else lane_op(lambda x:-x,[a],a.type)
                elif op in ('fadd','fsub','fmul','fdiv','frem','add','sub','mul','and','or','xor','shl','lshr','ashr'):
                    xs=split_args(body[len(op)+1:]);t,a=syntax_typed(xs[0]);a=self.val(t,a);b=self.val(t,xs[1]);v=Deferred('deferred '+op) if any(isinstance(x,Deferred) for x in (a,b)) else binary(op,a,b,t)
                else:raise ValueError('LLVM value opcode outside closed domain '+op)
                if ident:self.env[ident]=v
            if jump is None:raise ValueError('LLVM block lacks terminator')
            previous,current=current,jump
