"""Namespaced reuse of the qualified shared/native64 AllReduce emitter.

No algorithm/case dispatch, raw files or costs are read here. Caller supplies
explicit selected helper call/mbcnt sites, workspace, actual thread domain and
live output activity. Existing default single-helper emitter is unchanged.
"""
from dataclasses import replace
from .cooperative_additive import allreduce
from ...execution_ir.schema import Expr
class HelperNamespace:
 def __init__(self,a,prefix,workspace,lane_sites):
  if not prefix:raise ValueError('explicit nonempty helper namespace required')
  self.a=a;self.prefix=prefix;self.names={'workspace':workspace,'workspace_peer':prefix+'workspace_peer','lane_identity_token':prefix+'lane_identity_token',**{'exchange_value_'+str(k):prefix+'exchange_value_'+str(k) for k in range(7)}};allowed={i['id'] for i in lane_sites};self.ll={**a.ll,'reachable':[{**fn,'instructions':[i for i in fn['instructions'] if not set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'} or i['id'] in allowed]} for fn in a.ll['reachable']]}
 def __getattr__(self,key):return getattr(self.a,key)
 def ident(self,key):return self.names.get(key,key)
 def expression(self,e):return replace(e,buffer=self.ident(e.buffer) if e.buffer else None,args=tuple(self.expression(v) for v in e.args))
 def buffer(self,key,*args,**kwargs):return self.a.buffer(self.ident(key),*args,**kwargs)
 def load(self,key,*args,**kwargs):return self.a.load(self.ident(key),*args,**kwargs)
 def math(self,key,expr,reads,writes,*args,**kwargs):return self.a.math(self.prefix+key,self.expression(expr),tuple(self.ident(v) for v in reads),tuple(self.ident(v) for v in writes),*args,**kwargs)
 def move(self,key,src,dst,*args,**kwargs):return self.a.move(self.prefix+key,self.ident(src),self.ident(dst),*args,**kwargs)
 def sync(self,key,*args,**kwargs):return self.a.sync(self.prefix+key,*args,**kwargs)
 def node(self,key,*args,**kwargs):
  for name in ('buffer_reads','buffer_writes'):
   if name in kwargs:kwargs[name]=tuple(self.ident(v) for v in kwargs[name])
  if kwargs.get('exchange'):
   op=kwargs['exchange'];kwargs['exchange']=replace(op,source_buffer=self.ident(op.source_buffer),old_buffer=self.ident(op.old_buffer))
  return self.a.node(self.prefix+key,*args,**kwargs)
def emit(a,*,prefix,accumulator,workspace,barriers,calls,lane_sites,threads,operator='add',leader=False,unroll=1):
 if len(calls)!=7*unroll or len(lane_sites)%unroll:raise ValueError('explicit complete helper site/unroll association required')
 q=HelperNamespace(a,prefix,workspace,lane_sites);groups=tuple(tuple(calls[j*7+k] for j in range(unroll)) for k in range(7));return allreduce(q,accumulator,barriers,leader,operator=operator,call_groups=groups,lane_group_count=unroll,threads=threads)
