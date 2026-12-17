"""Bounded reuse of the closed scalar LLVM19 byte interpreter for bin literals.

At most one independently proved literal loop, at most10iterations, is allowed.
This keeps the existing default acyclic interpreter unchanged. Every block
visit is checked against the recurrence proof; unknown op/intrinsic stillfails.
The run method mirrors direct_llvm_machine scalar semantics with a proof-bound
visit check replacing the acyclic check. No JIT or native code is executed.
"""
from .direct_llvm_machine import *
from .adaptive_average_spatial import native_function
from .native_loop_domains import prove_loop_domains
from ..execution_ir.schema import Unknown
class LiteralBinValues(LLVMMapValues):
    def __init__(self,fn,public,*,coordinates,proved_address_ids,source_by):
        proof=prove_loop_domains(native_function(source_by,{'reachable':[fn]}))
        if proof.diagnostics or len(proof.loops)>1 or any(not isinstance(loop.iterations_per_entry,int) or not 1<=loop.iterations_per_entry<=10 for loop in proof.loops):raise ValueError('acyclic or one finite literal bin loop required')
        self.block_budget=dict(proof.block_multiplicity_envelope)
        if any(type(v)!=int or not 1<=v<=10 for v in self.block_budget.values()):raise ValueError('unknown or excessive native bin block budget')
        super().__init__(fn,public,coordinates=coordinates,proved_address_ids=proved_address_ids)
    def run(self):
        blocks={b:[] for b in self.fn['blocks']}
        for i in self.fn['instructions']:blocks[i['block']].append(i)
        current=self.fn['blocks'][0];previous=None;seen={}
        while True:
            seen[current]=seen.get(current,0)+1
            if seen[current]>self.block_budget[current]:raise ValueError('literal native loop exceeded its independently proved block visit envelope')
            jump=None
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
