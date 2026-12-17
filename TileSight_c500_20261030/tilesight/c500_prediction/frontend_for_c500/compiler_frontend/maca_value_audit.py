"""A closed C++-syntax data interpreter for ACTUAL archived compile_input.

Own token/statement grammar; never exec/eval/compile archived C/Python. Models
bounded scalar/register-vector values and byte views, not general C++ or GPU.
Unknown syntax/helper/undefined read is an audit gap, never a zero fallback.
"""
import re,math
from .value_machine import *

CT['signed_char']='i8'
TOKEN=re.compile(r'\s*(0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+[fF]?|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFuUlL]*|[A-Za-z_][\w:]*(?:<(?:half2|maca_bfloat162)>)?|==|!=|<=|>=|&&|\|\||<<|>>|\+\+|--|[{}()\[\].,;=+*/%&|^~!<>?:-])')
PREC={'||':1,'&&':2,'|':3,'^':4,'&':5,'==':6,'!=':6,'<':7,'<=':7,'>':7,'>=':7,'<<':8,'>>':8,'+':9,'-':9,'*':10,'/':10,'%':10}

class CParser:
    def __init__(self,text,symbol):
        text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
        text=re.sub(r'^\s*#.*$','',text,flags=re.M)
        text=re.sub(r'reinterpret_cast<([\w:]+)\*>',r'ptrcast_\1',text)
        text=re.sub(r'platform::numeric_limits<(half_t|bfloat16_t)>::quiet_NaN',r'nan_\1',text)
        start=re.search(r'__launch_bounds__\([^)]*\)\s*'+re.escape(symbol)+r'\([^)]*\)\s*\{',text)
        if not start:raise ValueError('actual C entry body not unique/recognized')
        text=text[start.end()-1:];text=text.replace('unsigned char','uchar').replace('signed char','signed_char');self.tokens=[];pos=0
        while text[pos:].strip():
            match=TOKEN.match(text,pos)
            if not match:raise ValueError('unsupported C token '+text[pos:pos+80])
            self.tokens.append(match[1]);pos=match.end()
        self.i=0;self.tree=self.statement()
        if self.i!=len(self.tokens):raise ValueError('unparsed C entry suffix')
        self.check_calls(self.tree)
    def check_calls(self,node):
        if not isinstance(node,tuple):return
        if node and node[0]=='call':
            if node[1][0]!='name':raise ValueError('indirect C helper outside closed domain')
            fn=node[1][1];simple={'__habs','__hmin','__hmax','__logf','__fdividef','nearbyintf','__half22float2','__bfloat1622float2','__float22half2_rn','__float22bfloat162_rn','tl::to_uint1'}
            mathkey=fn[4:-1] if fn.startswith('tl::') and fn.endswith('2') else fn[:-1] if fn.endswith('f') else fn
            if fn not in CT and fn not in simple and mathkey not in set(MATH)|{'add','sub','mul','div','min','max'} and not fn.startswith(('ptrcast_','make_float','nan_','tl::from_uint1<')):raise ValueError('unproved actual C helper (all branches): '+fn)
        for child in node:
            if isinstance(child,tuple):self.check_calls(child)
    def peek(self,k=0):return self.tokens[self.i+k] if self.i+k<len(self.tokens) else ''
    def pop(self,expected=None):
        t=self.peek();self.i+=1
        if not t or expected is not None and t!=expected:raise ValueError('C grammar expected '+str(expected)+', got '+t)
        return t
    def expression(self,p=0):
        t=self.pop()
        if t=='(':
            if self.peek() in CT and self.peek(1) in (')','*'):
                typ=CT[self.pop()];pointer=self.peek()=='*'
                if pointer:self.pop('*')
                self.pop(')');left=('castptr' if pointer else 'cast',typ,self.expression(11))
            else:left=self.expression();self.pop(')')
        elif t in ('*','&','-','+','!','~'):left=('unary',t,self.expression(11))
        elif re.match(r'\d|\.\d',t):
            if 'p' in t.lower():left=('constant','float',float.fromhex(t.rstrip('fF')))
            elif any(c in t for c in '.eE') or t.endswith(('f','F')):left=('constant','float',float(t.rstrip('fF')))
            else:left=('constant','i32',int(t.rstrip('uUlL')))
        else:left=('name',t)
        while True:
            t=self.peek()
            if t=='[':
                self.pop();idx=self.expression();self.pop(']');left=('index',left,idx)
            elif t=='.':self.pop();left=('member',left,self.pop())
            elif t=='(':
                self.pop();args=[]
                if self.peek()!=')':
                    while True:
                        args.append(self.expression())
                        if self.peek()!=',':break
                        self.pop(',')
                self.pop(')');left=('call',left,tuple(args))
            elif t in PREC and PREC[t]>p:
                self.pop();left=('binary',t,left,self.expression(PREC[t]))
            else:break
        return left
    def statement(self):
        if self.peek()=='{':
            self.pop();xs=[]
            while self.peek()!='}':xs.append(self.statement())
            self.pop();return ('block',tuple(xs))
        if self.peek()=='if':
            self.pop();self.pop('(');cond=self.expression();self.pop(')');yes=self.statement();no=('block',())
            if self.peek()=='else':self.pop();no=self.statement()
            return ('if',cond,yes,no)
        if self.peek()=='for':
            self.pop();self.pop('(');self.pop('int');var=self.pop();self.pop('=');start=self.expression();self.pop(';');self.pop(var);self.pop('<');stop=self.expression();self.pop(';');self.pop('++');self.pop(var);self.pop(')');return ('for',var,start,stop,self.statement())
        if self.peek() in CT:
            typ=CT[self.pop()];ident=self.pop();count=None;init=None
            if self.peek()=='[':self.pop();count=self.expression();self.pop(']')
            if self.peek()=='=':self.pop();init=self.expression()
            self.pop(';');return ('decl',typ,ident,count,init)
        lhs=self.expression();self.pop('=');rhs=self.expression();self.pop(';');return ('assign',lhs,rhs)

class CValues:
    def __init__(self,tree,parameters,public):
        self.tree=tree;self.mem=Bytes();self.env={};self.helpers=set();self.statements=0;self.declarations={}
        for formal,dt,vals in public:
            self.mem.alloc(formal,len(vals)*size(dt));self.env[formal]=Ptr(formal,0,dt)
            for i,x in enumerate(vals):
                if x is not None:self.mem.store(Ptr(formal,i*size(dt),dt),cast(x,dt))
        self.initial={k:tuple(v) for k,v in self.mem.roots.items()};self.mem.writes=[]
    def ptr(self,n):
        op=n[0]
        if op=='name':
            v=self.env[n[1]]
            if not isinstance(v,Ptr):raise ValueError('not a C lvalue')
            return v
        if op=='index':
            p=self.expr(n[1]);i=signed(self.expr(n[2]));return Ptr(p.root,p.offset+i*size(p.element),p.element)
        if op=='unary' and n[1]=='*':return self.expr(n[2])
        if op=='member':
            p=self.ptr(n[1]);num,dt=parts(p.element);i='xyzw'.index(n[2])
            if i>=num:raise ValueError('C vector member out of range')
            return Ptr(p.root,p.offset+i*size(dt),dt)
        raise ValueError('unsupported C lvalue '+str(n))
    def expr(self,n):
        op=n[0]
        if op=='constant':return cast(n[2],n[1])
        if op=='name':
            if n[1] in ('threadIdx','blockIdx'):return n[1]
            v=self.env[n[1]]
            return v if not isinstance(v,Ptr) or n[1].startswith('array:') or n[1] in self.arrays else self.mem.load(v)
        if op=='castptr':
            p=self.expr(n[2]);return Ptr(p.root,p.offset,n[1])
        if op=='cast':return cast(self.expr(n[2]),n[1])
        if op=='index':return self.mem.load(self.ptr(n))
        if op=='member':
            if n[1][0]=='name' and n[1][1] in ('threadIdx','blockIdx'):
                if n[2]!='x':raise ValueError('C bounded coordinate domain')
                # Origin data witness; evidence admission additionally requires
                # independent full spatial closure before this interpreter runs.
                return cast(0,'i32')
            return self.mem.load(self.ptr(n))
        if op=='unary':
            if n[1]=='&':return self.ptr(n[2])
            x=self.expr(n[2])
            if n[1]=='*':return self.mem.load(x)
            if n[1]=='-':return lane_op(lambda v:-v,[x],x.type)
            if n[1]=='+':return x
            if n[1]=='!':return cast(not x.data,'i1')
            if n[1]=='~':return lane_op(lambda v:~v,[x],x.type)
        if op=='binary':
            a,b=self.expr(n[2]),self.expr(n[3])
            if n[1] in ('==','!=','<','<=','>','>=','&&','||'):return comparison(n[1],a,b)
            return binary(n[1],a,b)
        if op=='call':
            if n[1][0]!='name':raise ValueError('indirect C helper')
            fn=n[1][1];xs=[self.expr(a) for a in n[2]];self.helpers.add(fn)
            if fn.startswith('ptrcast_'):
                p=xs[0];return Ptr(p.root,p.offset,CT[fn[len('ptrcast_'):]])
            if fn in CT:return cast(xs[0],CT[fn])
            if fn.startswith('make_float'):return cast(tuple(x.data for x in xs),CT[fn[5:]])
            if fn.startswith('nan_'):return cast(math.nan,CT[fn[4:]])
            if fn in ('__half22float2','__bfloat1622float2'):return cast(xs[0],'<2 x float>')
            if fn in ('__float22half2_rn','__float22bfloat162_rn'):return cast(xs[0],'<2 x half>' if 'half2' in fn else '<2 x bf16>')
            if fn.startswith('tl::from_uint1<'):
                return bitcast(xs[0],'<2 x half>' if '<half2>' in fn else '<2 x bf16>')
            if fn=='tl::to_uint1':return bitcast(xs[0],'<1 x i32>')
            mapper={'__habs':'fabs','__hmin':'minnum','__hmax':'maxnum','__logf':'log','__fdividef':'div','nearbyintf':'rint'}
            key=mapper.get(fn,fn[4:-1] if fn.startswith('tl::') and fn.endswith('2') else fn[:-1] if fn.endswith('f') else fn)
            if key in ('add','sub','mul','div'):return binary({'add':'+','sub':'-','mul':'*','div':'/'}[key],*xs)
            key={'min':'minnum','max':'maxnum'}.get(key,key)
            if key in MATH:return lane_op(lambda *v:safe(MATH[key],*v),xs,xs[0].type)
            raise ValueError('unsupported actual C helper '+fn)
        raise ValueError('unsupported C expression '+str(n))
    def run(self):
        self.arrays={formal for formal in self.env}
        def stmt(s):
            self.statements+=1
            if self.statements>10000:raise ValueError('C statement bound')
            op=s[0]
            if op=='block':
                for item in s[1]:stmt(item)
            elif op=='decl':
                _,dt,ident,count,initial=s
                if ident in self.env and self.declarations.get(ident)!=id(s):raise ValueError('shadow/duplicate C local outside closed domain')
                self.declarations[ident]=id(s)
                n=signed(self.expr(count)) if count else 1
                if ident in self.mem.roots:self.mem.roots[ident]=[None]*(n*size(dt))
                else:self.mem.alloc(ident,n*size(dt))
                p=Ptr(ident,0,dt);self.env[ident]=p
                if count:self.arrays.add(ident)
                if initial:self.mem.store(p,cast(self.expr(initial),dt))
            elif op=='assign':
                p=self.ptr(s[1]);self.mem.store(p,cast(self.expr(s[2]),p.element))
            elif op=='if':stmt(s[2] if self.expr(s[1]).data else s[3])
            elif op=='for':
                _,var,start,stop,body=s;lo=signed(self.expr(start));hi=signed(self.expr(stop))
                if not 0<=hi-lo<=32:raise ValueError('C register loop domain >32')
                for i in range(lo,hi):self.env[var]=cast(i,'i32');stmt(body)
            else:raise ValueError('C statement gap '+op)
        stmt(self.tree);return self
