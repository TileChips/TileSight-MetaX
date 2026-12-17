"""Rank-preserving contiguous physical element views, no inferred aliases."""
import math
from .compiled import c,e,SIZE
from ...execution_ir.schema import Address

def flat(a,ident,offset):
 b=a.buf(ident);shape=tuple(v.value for v in b.shape);indices=[]
 for i,n in enumerate(shape):
  stride=math.prod(shape[i+1:]);index=offset if stride==1 else e('floordiv',offset,c(stride))
  if i or len(shape)>1:index=e('mod',index,c(n))if i else index
  indices.append(index)
 return Address(ident,tuple(indices),e('mul',offset,c(SIZE[b.storage_dtype])),c(True,'bool'),b.space)
