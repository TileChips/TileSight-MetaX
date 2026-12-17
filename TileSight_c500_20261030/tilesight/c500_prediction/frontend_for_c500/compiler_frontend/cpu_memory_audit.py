"""Bounded memory-path audit: public backing -> alias/copy -> math -> output.

No input tensor deserialization, source execution or extractor calls. Synthetic
values differ between public operands. This is a CPU semantics check, not a
claim of device rounding/denormal behavior or original input restoration.
"""
import math
import struct
SIZE={'fp16':2,'fp32':4,'i64':8,'i32':4,'bool':1,'bf16':2,'i8':1,'u8':1,'u64':8,'fp64':8}
def quantize(x,dt):
    if dt=='fp64':return float(x)
    if dt=='bf16':
        bits=struct.unpack('<I',struct.pack('<f',float(x)))[0]
        if bits&0x7fffffff>0x7f800000:bits|=0x00400000
        else:bits=(bits+0x7fff+((bits>>16)&1))&0xffffffff
        return struct.unpack('<f',struct.pack('<I',bits&0xffff0000))[0]
    if dt=='fp16':
        try:return struct.unpack('<e',struct.pack('<e',x))[0]
        except OverflowError:return math.copysign(math.inf,x)
    if dt=='fp32':return struct.unpack('<f',struct.pack('<f',x))[0]
    if dt=='bool':return bool(x)
    return int(x)

def value(expr,env,mem):
    if expr.op=='const':return quantize(expr.value,expr.dtype)
    if expr.op=='symbol':return env[expr.symbol]
    if expr.op=='load':return mem.read(expr.buffer,tuple(value(a,env,mem) for a in expr.args),env)
    if expr.op=='negative_infinity':return -math.inf
    if expr.op=='positive_infinity':return math.inf
    if expr.op=='nan':return math.nan
    if expr.op=='select':return value(expr.args[1] if value(expr.args[0],env,mem) else expr.args[2],env,mem)
    args=[value(a,env,mem) for a in expr.args]
    ops={'add':lambda:args[0]+args[1],'sub':lambda:args[0]-args[1],'mul':lambda:args[0]*args[1],
        'floordiv':lambda:args[0]//args[1],'mod':lambda:args[0]%args[1],'bit_and':lambda:args[0]&args[1],
        'shift_right':lambda:args[0]>>args[1],'shift_left':lambda:args[0]<<args[1],'bit_xor':lambda:args[0]^args[1],
        'eq':lambda:args[0]==args[1],'ne':lambda:args[0]!=args[1],'lt':lambda:args[0]<args[1],
        'le':lambda:args[0]<=args[1],'gt':lambda:args[0]>args[1],'isnan':lambda:math.isnan(args[0]),
        'max':lambda:max(args),'min':lambda:min(args),'cast':lambda:args[0],
        'neg':lambda:-args[0],'abs':lambda:abs(args[0]),'not':lambda:not args[0],'and':lambda:args[0] and args[1],'or':lambda:args[0] or args[1],
        'ge':lambda:args[0]>=args[1],'div':lambda:args[0]/args[1], 'bit_or':lambda:args[0]|args[1],'bit_not':lambda:~args[0],'pow':lambda:math.pow(*args),
        'exp':lambda:math.exp(args[0]),'exp2':lambda:2.**args[0],'log':lambda:math.log(args[0]),'log2':lambda:math.log2(args[0]),'sqrt':lambda:math.sqrt(args[0]),'rsqrt':lambda:1./math.sqrt(args[0]),
        'tanh':lambda:math.tanh(args[0]),'sin':lambda:math.sin(args[0]),'cos':lambda:math.cos(args[0]),'erf':lambda:math.erf(args[0]),'floor':lambda:math.floor(args[0]),'ceil':lambda:math.ceil(args[0]),
        'round':lambda:round(args[0]),'nearbyint':lambda:round(args[0]),'trunc':lambda:math.trunc(args[0]),'copysign':lambda:math.copysign(*args),'fmod':lambda:math.fmod(*args)}
    if expr.op not in ops:raise ValueError('CPU value op unsupported '+expr.op)
    try:result=ops[expr.op]()
    except ValueError:result=math.nan
    except OverflowError:result=math.inf
    except ZeroDivisionError:result=math.nan if args[0]==0 else math.copysign(math.inf,args[0])
    return quantize(result,expr.dtype)

class Memory:
    def __init__(self,ir,factories):
        self.buffers={b.id:b for b in ir.buffers};self.factories=factories;self.cells={};self.events=[]
    def location(self,ident,indices,env,extra=0):
        b=self.buffers[ident]
        if len(indices)!=len(b.shape) or any(i<0 or i>=s.value for i,s in zip(indices,b.shape)):raise ValueError('out of range '+ident+repr(indices))
        linear=sum(i*s.value for i,s in zip(indices,b.strides));byte=linear*SIZE[b.storage_dtype]+extra
        total=math.prod(s.value for s in b.shape)*SIZE[b.storage_dtype]
        if byte<0 or byte+SIZE[b.storage_dtype]>total:raise ValueError('copy crosses allocation '+ident)
        seen=set()
        while b.alias_of:
            if b.id in seen:raise ValueError('alias cycle')
            seen.add(b.id);byte+=b.byte_offset.value;b=self.buffers[b.alias_of]
        if byte<0 or byte+SIZE[self.buffers[ident].storage_dtype]>math.prod(s.value for s in b.shape)*SIZE[b.storage_dtype]:raise ValueError('alias outside backing')
        thread=env.get('tx',0) if b.space in {'private','fragment'} else None
        return (b.id,thread,byte)
    def read(self,ident,indices,env,extra=0):
        key=self.location(ident,indices,env,extra)
        if key in self.cells:return self.cells[key]
        root=key[0]
        if root not in self.factories:raise ValueError('read uninitialized '+str(key))
        return quantize(self.factories[root](key[2]//SIZE[self.buffers[root].storage_dtype]),self.buffers[root].storage_dtype)
    def write(self,ident,indices,x,env,extra=0):
        key=self.location(ident,indices,env,extra);self.cells[key]=quantize(x,self.buffers[ident].storage_dtype)
    def move(self,node,env):
        src,dst=node.address,node.destination_address
        if not value(src.mask,env,self) or not value(dst.mask,env,self):return
        source=self.buffers[src.buffer];dest=self.buffers[dst.buffer]
        if source.storage_dtype!=dest.storage_dtype:raise ValueError('copy silently changes dtype')
        si=tuple(value(e,env,self) for e in src.indices);di=tuple(value(e,env,self) for e in dst.indices)
        size=SIZE[source.storage_dtype];count=int(node.work.per_invocation.value)//size
        if count*size!=node.work.per_invocation.value:raise ValueError('nonintegral copy')
        for lane in range(count):self.write(dst.buffer,di,self.read(src.buffer,si,env,lane*size),env,lane*size)
        self.events.append(('copy',node.id,count))

def check_elementwise(ir,expected):
    # Factories are bound from independently derived public identities, never
    # from the candidate alias relationships being checked.
    roots=[k for k,b in expected.items() if b['space']=='global' and b['alias'] is None and k.startswith('public_')]
    if len(roots)!=2:raise ValueError('bounded public-view audit requires two frozen wrapper inputs')
    f={roots[0]:lambda n:((n*3)%29-14)/8,roots[1]:lambda n:((n*5+7)%31-15)/4}
    mem=Memory(ir,f);nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};samples=0
    def execute(ident,env):
        n=nodes[ident]
        if n.kind=='parallel':
            extent=domains[n.domain].extent.value
            for thread in (0,extent//2,extent-1):
                for child in n.children:execute(child,{**env,domains[n.domain].iterator:thread})
        elif n.kind=='vector':
            for lane in range(domains[n.domain].extent.value):
                for child in n.children:execute(child,{**env,domains[n.domain].iterator:lane})
        elif n.kind in {'read','write'}:mem.move(n,env)
        elif n.kind=='math':
            destination=n.destination_address
            if destination:indices=tuple(value(a,env,mem) for a in destination.indices)
            else:
                # Compatibility for frozen IR1.1: its sole elementwise result
                # uses the same private lane index as the source TIR store.
                if ir.schema!='ts-c500.execution-ir/1.1' or len(n.buffer_writes)!=1:raise ValueError('explicit math store required')
                indices=(env['lane'],)
            mem.write(n.buffer_writes[0],indices,value(n.expression,env,mem),env)
        elif n.kind=='sequence':
            for child in n.children:execute(child,env)
        else:raise ValueError('bounded straight-line interpreter unsupported '+n.kind)
    for bx in (0,ir.stages[0].grid[0].value-1):
        for root in ir.stages[0].roots:execute(root,{'bx':bx,'by':0,'tx':0})
    output=next(k for k,b in expected.items() if b['space']=='global' and b['alias'] is None and not k.startswith('public_'))
    for key,x in mem.cells.items():
        if key[0]!=output:continue
        logical=key[2]//SIZE[mem.buffers[output].storage_dtype]
        reference=quantize(f[roots[0]](logical)+f[roots[1]](logical),'fp16')
        if x!=reference:raise ValueError('public/copy/value output mismatch at '+str(logical))
        samples+=1
    if samples!=2*3*4 or sum(e[0]=='copy' for e in mem.events)!=2*3*3:raise ValueError('missing sample copy/output coverage')
    return {'samples':samples,'copy_executions':len(mem.events),'scope':'two CTA corners, three threads, four real lanes; distinct public A/B backing; alias and all three copy paths executed'}


class BreakLoop(Exception):pass

class Execution:
    """Cooperative CPU interpreter for explicit canonical memory/control IR.

    Native control support is an atomic RN/restore semantic annotation; its
    numerical register contents and device timings are not interpreted.
    """
    def __init__(self,ir,factories,limits=None,uniform_search=True):
        self.ir=ir;self.nodes={n.id:n for n in ir.nodes};self.domains={d.id:d for d in ir.domains};self.mem=Memory(ir,factories);self.limits=limits or {};self.uniform_search=uniform_search;self.search_cache={};self.support_events=[];self.exchanges=0;self.barriers=0
        from ..execution_ir.native_groups import groups
        self.cost_groups,_included=groups(ir)
    def execute(self,ident,env):
        n=self.nodes[ident]
        if n.kind in {'sequence','parallel'}:
            for child in n.children:yield from self.execute(child,env)
        elif n.kind in {'for','vector','while'}:
            d=self.domains[n.domain];extent=d.extent.value;extent=min(extent,self.limits.get(d.id,extent))
            external_private=set();written=set();desc=[]
            def walk(key):
                node=self.nodes[key];desc.append(node)
                for c in node.children:walk(c)
            if n.kind=='while':
                walk(n.id);written={b for node in desc for b in node.buffer_writes};external_private={b for node in desc for b in node.buffer_reads if self.mem.buffers[b].space=='private'}-written
                # Uniform search coalescing is legal only for identical
                # read-only shared addresses and observed uniform external
                # private state. It does not alter modeled thread/work counts.
                def symbols(e):return ({e.symbol} if e and e.op=='symbol' else set()) | set().union(*(symbols(a) for a in e.args)) if e else set()
                uniform=self.uniform_search and all('tx' not in symbols(node.expression) | symbols(node.condition) | set().union(*(symbols(a) for a in node.address.indices)) if node.address else 'tx' not in symbols(node.expression) | symbols(node.condition) for node in desc)
                uniform &= all(self.mem.buffers[b].space=='private' for b in written)
                for bid in external_private:
                    try:vals=[self.mem.read(bid,(0,),{**env,'tx':i}) for i in range(self.ir.stages[0].block[0].value)];uniform &= all(x==vals[0] for x in vals)
                    except ValueError:uniform=False
                key=(n.id,env.get('bx'),tuple((k,v) for k,v in env.items() if k not in {'tx',d.iterator}))
                if uniform and key in self.search_cache:
                    for bid,v in self.search_cache[key].items():self.mem.write(bid,(0,),v,env)
                    return
            try:
                for i in range(extent):
                    local={**env,d.iterator:i}
                    if n.kind=='while' and not value(n.condition,local,self.mem):break
                    for child in n.children:yield from self.execute(child,local)
            except BreakLoop:
                if n.kind!='while':raise
            if n.kind=='while' and uniform:
                self.search_cache[key]={bid:self.mem.read(bid,(0,),env) for bid in written}
        elif n.kind=='if':
            if value(n.condition,env,self.mem):
                for child in n.children:yield from self.execute(child,env)
        elif n.kind=='break':raise BreakLoop()
        elif n.kind in {'read','write'}:self.mem.move(n,env)
        elif n.kind=='math':
            if n.destination_address is None:raise ValueError('math has no explicit destination '+n.id)
            dest=n.destination_address
            if value(dest.mask,env,self.mem):self.mem.write(dest.buffer,tuple(value(x,env,self.mem) for x in dest.indices),value(n.expression,env,self.mem),env)
        elif n.kind=='phi':pass # Explicit carried buffer state is retained.
        elif n.kind=='sync':yield (n.id,dict(env))
        elif n.native_support:
            if n.native_support.kind not in {'fp16_round_pack_csr','lane_identity'}:raise ValueError('unsupported atomic native support')
            self.support_events.append(n.id)
        elif n.id in self.cost_groups:pass # Known cost-only owner: expanded math executed separately.
        elif n.matrix:raise ValueError('matrix uses separate explicit physical-copy/contraction audit')
        else:raise ValueError('uninterpreted canonical kind '+n.kind)
    def run(self,bx=0):
        count=self.ir.stages[0].block[0].value
        def thread(tx):
            for root in self.ir.stages[0].roots:yield from self.execute(root,{'tx':tx,'bx':bx,'by':0})
        generators=[thread(i) for i in range(count)]
        while True:
            waiting=[];finished=0
            for gen in generators:
                try:waiting.append(next(gen))
                except StopIteration:finished+=1
            if finished==count:return self
            if finished or len({e[0] for e in waiting})!=1:raise ValueError('divergent/missing collective or loop dependency')
            n=self.nodes[waiting[0][0]]
            if n.sync.kind=='barrier':self.barriers+=1;continue
            if n.exchange is None:raise ValueError('untyped exchange cannot execute')
            ex=n.exchange;source=[self.mem.read(ex.source_buffer,(0,),e[1]) for e in waiting];old=[self.mem.read(ex.old_buffer,(0,),e[1]) for e in waiting];result=[]
            for tx,(_id,env) in enumerate(waiting):
                lane=tx%ex.group_width;base=tx-lane
                if ex.kind=='bpermute':dest=int(value(ex.lane_index,env,self.mem));x=source[base+dest]
                else:
                    row=lane//16;bank=(lane%16)//4
                    if not (ex.row_mask>>row)&1 or not (ex.bank_mask>>bank)&1:x=old[tx]
                    elif ex.control<256:dest=lane//4*4+((ex.control>>(2*(lane%4)))&3);x=source[base+dest]
                    elif ex.control==0x128:x=source[base+row*16+(lane%16+8)%16]
                    elif ex.control==0x104:x=source[tx+4]
                    elif ex.control==0x114:x=source[tx-4]
                    else:raise ValueError('unsupported DPP control')
                result.append(x)
            for tx,(_id,env) in enumerate(waiting):self.mem.write(n.buffer_writes[0],(0,),result[tx],env)
            self.exchanges+=1

def check_scan(ir,input_name,output_name,row_width,tile_width):
    reference_values=lambda i:((i*7+3)%19-9)/8
    execution=Execution(ir,{input_name:reference_values},limits={'tiles':2}).run()
    running=0.
    for j in range(2*tile_width):
        running=quantize(running+quantize(reference_values(j),'fp16'),'fp32')
        observed=execution.mem.read(output_name,(0,j),{'tx':0})
        if observed!=quantize(running,'fp16'):raise ValueError('prefix/carry/copy output mismatch '+str(j))
    if execution.barriers!=4:raise ValueError('two source barriers per tile not preserved')
    return {'status':'pass','elements':2*tile_width,'threads':ir.stages[0].block[0].value,'tiles_executed':2,'barriers':execution.barriers,'scope':'full native prefix width and all participating threads, first two true source tiles; source full domains independently checked'}

def check_arg(ir,input_name,output_name,width):
    cases=[]
    factories=(lambda i:float('nan') if i in (3,31) else 50. if i in (7,67) else ((i*13)%37-18)/4,
               lambda i:50. if i in (13,71) else ((i*11)%29-14)/8,
               lambda i:0. if i in (5,65) else -float((i%7)+1))
    for factory in factories:
        execution=Execution(ir,{input_name:factory}).run()
        values=[quantize(factory(i),'fp16') for i in range(width)];nan=next((i for i,v in enumerate(values) if math.isnan(v)),None)
        expected=nan if nan is not None else values.index(max(values));actual=execution.mem.read(output_name,(0,),{'tx':0})
        if actual!=expected:raise ValueError('first-hit/NaN/shared reduction output mismatch '+str((actual,expected)))
        if execution.exchanges!=7 or execution.barriers!=8:raise ValueError('native helper exchange/barrier coverage mismatch')
        cases.append({'index':actual,'reference':expected,'barriers':execution.barriers,'exchanges':execution.exchanges})
    return {'status':'pass','cases':cases,'width':width,'scope':'true input/shared/private/workspace alias, exact seven-call lane routing and first-hit conditions; uniform read-only search value paths coalesced after uniformity proof, model work still all threads/full-bound; device bit-level behavior not claimed'}
