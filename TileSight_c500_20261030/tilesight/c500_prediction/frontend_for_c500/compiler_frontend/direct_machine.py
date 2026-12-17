"""Draft isolated pure-pack C semantics and lazy original-shape byte memory."""
from .maca_value_audit import CParser,CValues
from .value_machine import *
class MapCParser(CParser):
    def check_calls(self,node):
        if isinstance(node,tuple) and node and node[0]=='call' and node[1][0]=='name':
            fn=node[1][1];arity={'make_uint1':1,'make_uint2':2,'make_uint4':4,'__pack_half2':2,'__pack_maca_bfloat162':2}.get(fn)
            if arity is not None:
                if len(node[2])!=arity:raise ValueError('pure constructor arity differs '+fn)
                for child in node[2]:self.check_calls(child)
                return
        return super().check_calls(node)
class MapCValues(CValues):
    def __init__(self,*args,coordinates,**kwargs):self.coordinates=coordinates;super().__init__(*args,**kwargs)
    def expr(self,n):
        if n[0]=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):
            key=n[1][1]+'.'+n[2]
            if key not in self.coordinates:raise ValueError('unproved map coordinate')
            return cast(self.coordinates[key],'i32')
        if n[0]=='call' and n[1][0]=='name':
            fn=n[1][1]
            if fn in ('make_uint1','make_uint2','make_uint4'):
                values=[self.expr(a) for a in n[2]];self.helpers.add(fn)
                if any(not isinstance(v,V) or v.type.startswith('<') for v in values):raise ValueError('uint constructor requires scalar values')
                return V('<'+str(len(values))+' x i32>',tuple(cast(v,'i32').data for v in values))
            if fn in ('__pack_half2','__pack_maca_bfloat162'):
                xs=[self.expr(a) for a in n[2]];dt='half' if fn=='__pack_half2' else 'bf16';self.helpers.add(fn)
                return bitcast(V('<2 x '+dt+'>',tuple(cast(x,dt).data for x in xs)),'i32')
        return super().expr(n)
class LazyCells:
    def __init__(self,count,dt,factory=None,readonly=False):self.count=count;self.dt=dt;self.factory=factory;self.readonly=readonly;self.cells={};self.cache={};self.length=count*size(dt)
    def __len__(self):return self.length
    def one(self,k):
        if not 0<=k<self.length:raise ValueError('lazy byte access outside original shape')
        if k in self.cells:return self.cells[k]
        if self.factory is None:return None
        element,offset=divmod(k,size(self.dt))
        if element not in self.cache:self.cache[element]=pack(cast(self.factory(element),self.dt))
        return self.cache[element][offset]
    def __getitem__(self,k):
        if isinstance(k,slice):
            if k.step not in (None,1) or k.start<0 or k.stop>self.length:raise ValueError('lazy slice outside original shape')
            return [self.one(j) for j in range(k.start,k.stop)]
        return self.one(k)
    def __setitem__(self,k,v):
        if self.readonly:raise ValueError('compiled path writes readonly public input')
        if not isinstance(k,slice) or k.start<0 or k.stop>self.length or k.stop-k.start!=len(v):raise ValueError('bad lazy byte store')
        self.cells.update(zip(range(k.start,k.stop),v))
