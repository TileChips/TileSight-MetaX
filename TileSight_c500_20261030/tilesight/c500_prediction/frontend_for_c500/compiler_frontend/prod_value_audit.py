"""Bounded cooperative execution of actual product IR, not a target ISA VM.

All256 lanes execute phases together over byte-backed shared aliases. One
synthetic row is sufficient for value witnesses; complete grid/addresses are
separately closed by source/native contract. Not original input restoration.
"""
import numpy as np
from ml_dtypes import bfloat16
DT={'fp16':np.float16,'bf16':bfloat16,'fp32':np.float32,'i64':np.int64,'i32':np.int32,'bool':np.bool_}
SIZE={k:np.dtype(v).itemsize for k,v in DT.items()}
class ProductIR:
    def __init__(self,ir,values):
        self.ir=ir;self.nodes={n.id:n for n in ir.nodes};self.buffers={b.id:b for b in ir.buffers};self.domains={d.id:d for d in ir.domains};self.T=int(ir.stages[0].block[0].value);self.env={'bx':0,'by':0,'tx':np.arange(self.T,dtype=np.int64)};self.mask=np.ones(self.T,dtype=bool);self.data={};self.defined={};self.storage={};self.defined_storage={};self.visited=set();self.bytes_read=0;self.bytes_written=0
        def root(b):return root(self.buffers[b.alias_of]) if b.alias_of else b.id
        sizes={}
        for b in ir.buffers:
            if b.space=='shared':sizes[root(b)]=max(sizes.get(root(b),0),(b.byte_offset.value if b.byte_offset else 0)+int(np.prod([e.value for e in b.shape]))*SIZE[b.storage_dtype])
        for name,n in sizes.items():self.storage[name]=bytearray(n);self.defined_storage[name]=np.zeros(n,dtype=bool)
        for b in ir.buffers:
            shape=tuple(int(e.value) for e in b.shape);typ=DT[b.storage_dtype]
            if b.space=='shared':
                off=b.byte_offset.value if b.byte_offset else 0;self.data[b.id]=np.ndarray(shape,dtype=typ,buffer=self.storage[root(b)],offset=off);self.defined[b.id]=(self.defined_storage[root(b)],off)
            else:
                actual=(self.T,*shape) if b.space=='private' else (1,*shape[1:]) if len(shape)>1 else (1,)
                self.data[b.id]=np.zeros(actual,dtype=typ);self.defined[b.id]=np.zeros(actual,dtype=bool)
        self.data['x'][0,:]=values;self.defined['x'][:]=True;self.before=self.data['x'].tobytes()
    def indices(self,b,ix,extra=0):
        shape=tuple(int(e.value) for e in b.shape);stride=[int(np.prod(shape[j+1:])) for j in range(len(shape))];flat=sum(np.asarray(q,dtype=np.int64)*s for q,s in zip(ix,stride))+extra;flat=np.broadcast_to(flat,(self.T,));return flat
    def read(self,name,ix,extra=0):
        b=self.buffers[name];flat=self.indices(b,ix,extra);active=np.flatnonzero(self.mask);arr=self.data[name];out=np.zeros(self.T,dtype=arr.dtype)
        if b.space=='private':
            view=arr.reshape(self.T,-1);defined=self.defined[name].reshape(self.T,-1);loc=flat[active]
            if np.any(loc<0) or np.any(loc>=view.shape[1]) or not np.all(defined[active,loc]):raise ValueError('IR private undefined/OOB read '+name)
            out[active]=view[active,loc]
        else:
            view=arr.reshape(-1);loc=flat[active]
            if np.any(loc<0) or np.any(loc>=len(view)):raise ValueError('IR shared/global OOB read '+name)
            if b.space=='shared':
                bits,off=self.defined[name]
                if any(not np.all(bits[off+int(i)*SIZE[b.storage_dtype]:off+(int(i)+1)*SIZE[b.storage_dtype]]) for i in loc):raise ValueError('IR undefined shared read '+name)
            elif not np.all(self.defined[name].reshape(-1)[loc]):raise ValueError('IR undefined global read '+name)
            out[active]=view[loc]
        self.bytes_read+=len(active)*SIZE[b.storage_dtype];return out
    def write(self,name,ix,value,extra=0):
        b=self.buffers[name];flat=self.indices(b,ix,extra);active=np.flatnonzero(self.mask);arr=self.data[name];v=np.broadcast_to(np.asarray(value,dtype=arr.dtype),(self.T,));loc=flat[active]
        if b.space=='private':
            view=arr.reshape(self.T,-1)
            if np.any(loc<0) or np.any(loc>=view.shape[1]):raise ValueError('IR private OOB write '+name)
            view[active,loc]=v[active];self.defined[name].reshape(self.T,-1)[active,loc]=True
        else:
            view=arr.reshape(-1)
            if np.any(loc<0) or np.any(loc>=len(view)):raise ValueError('IR shared/global OOB write '+name)
            # Any conflicting parallel write is rejected, rather than won by order.
            for i in np.unique(loc):
                vals=v[active[loc==i]]
                if len(vals)>1 and not np.all(vals.view(np.uint8).reshape(len(vals),-1)==vals[:1].view(np.uint8)):raise ValueError('IR conflicting parallel write '+name)
            view[loc]=v[active]
            if b.space=='shared':
                bits,off=self.defined[name]
                for i in loc:bits[off+int(i)*SIZE[b.storage_dtype]:off+(int(i)+1)*SIZE[b.storage_dtype]]=True
            else:self.defined[name].reshape(-1)[loc]=True
        self.bytes_written+=len(active)*SIZE[b.storage_dtype]
    def val(self,x):
        if x.op=='const':return x.value
        if x.op=='symbol':return self.env[x.symbol]
        if x.op=='load':return self.read(x.buffer,[self.val(q) for q in x.args])
        a=[self.val(q) for q in x.args]
        f={'add':lambda:a[0]+a[1],'mul':lambda:a[0]*a[1],'sub':lambda:a[0]-a[1],'eq':lambda:a[0]==a[1],'ne':lambda:a[0]!=a[1],'mod':lambda:a[0]%a[1],'floordiv':lambda:a[0]//a[1],'bit_xor':lambda:np.bitwise_xor(a[0],a[1]),'cast':lambda:a[0]}
        if x.op not in f:raise ValueError('product IR evaluator op unsupported '+x.op)
        return np.asarray(f[x.op](),dtype=DT[x.dtype])
    def node(self,key):
        n=self.nodes[key];self.visited.add(key)
        if not np.any(self.mask):return
        if n.kind in ('sequence','parallel','phi'):
            for child in n.children:self.node(child)
        elif n.kind in ('for','vector'):
            d=self.domains[n.domain]
            for k in range(int(d.extent.value)):
                self.env[d.iterator]=k
                for child in n.children:self.node(child)
        elif n.kind=='if':
            old=self.mask.copy();self.mask=old&np.broadcast_to(np.asarray(self.val(n.condition),dtype=bool),(self.T,))
            for child in n.children:self.node(child)
            self.mask=old
        elif n.kind in ('read','write'):
            if self.buffers[n.address.buffer].storage_dtype!=self.buffers[n.destination_address.buffer].storage_dtype:raise ValueError('move hides dtype conversion')
            si=[self.val(x) for x in n.address.indices];di=[self.val(x) for x in n.destination_address.indices];width=int(n.work.per_invocation.value)//SIZE[self.buffers[n.address.buffer].storage_dtype]
            for j in range(width):self.write(n.destination_address.buffer,di,self.read(n.address.buffer,si,j),j)
        elif n.kind=='math':
            if not n.destination_address:raise ValueError('IR math destination absent')
            self.write(n.destination_address.buffer,[self.val(x) for x in n.destination_address.indices],self.val(n.expression))
        elif n.kind=='sync':
            if n.sync.kind=='shuffle':
                ex=n.exchange;old=self.read(ex.source_buffer,[0]).copy();partner=np.asarray(self.val(ex.lane_index),dtype=np.int64)
                if np.any((partner//ex.group_width)!=(np.arange(self.T)//ex.group_width)):raise ValueError('exchange leaves declared subgroup')
                self.write(n.buffer_writes[0],[0],old[partner])
            elif n.sync.kind!='barrier':raise ValueError('unknown cooperative sync')
        else:raise ValueError('product IR evaluator node unsupported '+n.kind)
    def run(self):
        for key in self.ir.stages[0].roots:self.node(key)
        if self.data['x'].tobytes()!=self.before:raise ValueError('IR modified public input')
        if not np.all(self.defined['out']):raise ValueError('IR output not defined')
        return self.data['out'][0]

def check_values(ir):
    n=next(b for b in ir.buffers if b.id=='x').shape[1].value;dt=DT[next(b for b in ir.buffers if b.id=='x').storage_dtype];rng=np.random.default_rng(20261104);cases=[]
    base=(1+rng.choice([-1,1],size=n)/128).astype(dt)
    for name,x in [('near_one',base),('alternating_sign',base*np.asarray([1 if i%2 else -1 for i in range(n)],dtype=dt)),('negative_one',np.full(n,-1,dtype=dt)),('zero',np.where(np.arange(n)==n//2,0,1).astype(dt)),('nan',np.where(np.arange(n)==n-1,np.nan,1).astype(dt)),('infinity',np.where(np.arange(n)==0,np.inf,1).astype(dt))]:
        with np.errstate(all='ignore'):
            machine=ProductIR(ir,x);got=float(machine.run());ref=float(np.asarray(np.prod(np.asarray(x,dtype=np.float64)),dtype=dt));ok=(np.isnan(got) and np.isnan(ref)) or got==ref or np.isfinite(got) and np.isfinite(ref) and abs(got-ref)/max(abs(ref),1e-20)<=4*np.finfo(np.float32).eps*n+float(np.finfo(dt).eps if dt!=bfloat16 else .0078125)
        if not ok:raise ValueError('actual IR product differs from independent product '+name+': '+str(got)+' / '+str(ref))
        cases.append({'case':name,'status':'pass','elements':n,'visited_IR_nodes':len(machine.visited),'read_bytes':machine.bytes_read,'written_bytes':machine.bytes_written})
    return {'status':'pass','samples':cases,'scope':'actual IR, one complete synthetic row and all256 lanes; real shared byte aliases, explicit loops/exchanges/stores and input preservation; full grid proven statically, not original inputs or device bitwise/FTZ/physical proof'}
