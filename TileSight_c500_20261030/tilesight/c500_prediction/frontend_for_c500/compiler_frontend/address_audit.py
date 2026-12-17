"""Typed address consistency and allocation bounds, independent of frontend."""
import itertools
import math
from .cpu_memory_audit import value,SIZE

def symbols(expr):
    if expr is None:return set()
    return ({expr.symbol} if expr.op=='symbol' else set()) | set().union(*(symbols(a) for a in expr.args))

def check_addresses(ir,allow_masked=False):
    if any(not hasattr(d.extent,'value') or not isinstance(d.extent.value,int) for d in ir.domains):return ['unknown/nonintegral address domain; source bounds required']
    buffers={b.id:b for b in ir.buffers};ranges={d.iterator:(0,d.extent.value-1) for d in ir.domains};stage=ir.stages[0]
    ranges.update(bx=(0,stage.grid[0].value-1),by=(0,stage.grid[1].value-1),tx=(0,stage.block[0].value-1))
    errors=[]
    for node in ir.nodes:
        for address in (node.address,node.destination_address):
            if address is None:continue
            relevant=symbols(address.byte_offset)|symbols(address.mask)|set().union(*(symbols(e) for e in address.indices));keys=sorted(relevant)
            if not relevant<=set(ranges):errors.append(node.id+':unbounded pointer symbols');continue
            for sample in itertools.product(*(tuple(dict.fromkeys(ranges[k])) for k in keys)):
                env=dict(zip(keys,sample));b=buffers[address.buffer]
                indices=tuple(value(e,env,None) for e in address.indices);offset=value(address.byte_offset,env,None)
                if not value(address.mask,env,None):
                    if allow_masked:continue
                    errors.append(node.id+':unproved mask in full-tile support domain');break
                if any(i<0 or i>=dim.value for i,dim in zip(indices,b.shape)):errors.append(node.id+':index outside view');break
                if offset!=sum(i*s.value for i,s in zip(indices,b.strides))*SIZE[b.storage_dtype]:errors.append(node.id+':byte offset differs from typed indices/strides');break
                length=node.work.per_invocation.value if node.kind in {'read','write'} else SIZE[b.storage_dtype]
                if offset+length>math.prod(d.value for d in b.shape)*SIZE[b.storage_dtype]:errors.append(node.id+':access crosses allocation');break
    return errors
