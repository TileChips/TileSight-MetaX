"""Public KernelBuilder emitter plus explicit official-contract move normalization."""
import json,hashlib,math,ast
from pathlib import Path
from dataclasses import replace
DT={'float16':'fp16','bfloat16':'bf16','float32':'fp32','float64':'fp64'}
def dtype(x):return DT.get(x,x)
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for z in iter(lambda:f.read(1048576),b''):h.update(z)
 return h.hexdigest()
def manifest(p):return {str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
def check(p,m):
 for name,h in m.items():
  f=p/name
  if f.is_symlink() or not f.resolve().is_relative_to(p.resolve()) or sha(f)!=h:raise ValueError('artifact drift '+str(f))
def case_name(base):
 for n in ('admission_review.json','source/case_identity.json','case_identity.json'):
  if (base/n).exists():return read(base/n)['case']
 return base.parent.name if base.name=='prediction_current' else base.name

def walk_ops(x,loops=()):
 if isinstance(x,dict):
  if x.get('type')=='Loop':yield from walk_ops(x['body'],loops+(x,))
  elif x.get('type') in ('Compute','Load','Store','Sync'):yield x,loops
  else:
   for v in x.values():yield from walk_ops(v,loops)
 elif isinstance(x,list):
  for v in x:yield from walk_ops(v,loops)

def basic_facts(base,family):
 cfg=read(base/'source/evidence/actual_configuration.json');r=cfg['resources'];case=case_name(base)
 return {'case':case,'family':family,'threads':r['threads'],'grid':{'bx':r['grid_x'],'by':r.get('grid_y',1),'bz':r.get('grid_z',1)},'resources':r}

class Emitter:
 def __init__(self,facts,case=None,name=None):
  from tilesight import KernelBuilder
  self.facts=facts;self.case=case or facts['case'];self.kb=KernelBuilder(name or 'native_'+facts['family'],grid=facts['grid'],threads=facts['threads'],residency='auto',metadata={'case':self.case,'model_version':'reduction_v2','source':'frozen TIR/CXX/target IR; no target timing','native_resources_json':json.dumps(facts.get('resources',{}),sort_keys=True)})
  self.mapping=[];self.allocations=[];self.globals={};self.normalization_records=[];self._moves={};self._uses={}
 def reg(self,name,shape,dt,carried=True):
  b=self.kb.fragment(name,tuple(shape),dtype(dt),carried=carried);self.allocations.append({'name':name,'storage':'register','shape':list(shape),'dtype':dtype(dt),'interpretation':'source/IR logical thread-private value layout over CTA or active subset; not certified physical register allocation/liveness'});return b
 def shared(self,name,shape,dt):
  b=self.kb.shared(name,tuple(shape),dtype(dt));self.allocations.append({'name':name,'storage':'smem','shape':list(shape),'dtype':dtype(dt),'interpretation':'actual physical shared buffer/layout; aliases explicit'});return b
 def alias(self,name,buffers):
  self.kb.alias(name,list(buffers),slots=1);self.allocations.append({'storage_group':name,'kind':'alias','members':[b.name for b in buffers],'slots':1});return name
 def global_(self,name,shape,dt):
  t=self.kb.tensor(name,tuple(shape),dtype(dt));self.globals[name]=t;self.allocations.append({'name':name,'storage':'global','shape':list(shape),'dtype':dtype(dt),'interpretation':'real physical input/output identity, no expanded global tensor'});return t
 def loop(self,name,trips):return self.kb.loop(name,int(trips))
 def compute(self,name,work,reads=(),writes=(),category='alu',metadata=None,logical_shape=None):
  from tilesight.modeling.ops.schema import ElementwiseOpSpec,ScalarWorkSpec,TensorOperandSpec,TensorResultSpec
  meta=dict(metadata or {});ins=list(reads);outs=list(writes);worklist=[]
  for w in work:
   if isinstance(w,dict):f=w['op_class'];d=dtype(w['dtype']);n=w['count'];attrs={k:v for k,v in w.items() if k not in ('op_class','dtype','count')}
   else:f,d,n=w[:3];d=dtype(d);attrs={}
   if n<0 or not math.isfinite(n):raise ValueError('invalid scalar count')
   engine='sfu' if f in ('exp','log','sqrt','rsqrt','sin','cos') else 'cuda'
   worklist.append(ScalarWorkSpec(f,float(n),engine,d,1. if f in ('add','sub','mul') and d in ('fp16','bf16','fp32','fp64') and meta.get('arithmetic_role','data')=='data' else 0.,1.,attrs={'issue_unit':'sfu_op' if engine=='sfu' else 'cuda_instruction','count_scope':'per execution of this node; enclosing serial Loop counted exactly once','category':category,**attrs}))
  if not worklist:raise ValueError('empty Compute not allowed')
  out=outs[0] if outs else ins[0]
  view=tuple(logical_shape or meta.get('logical_shape') or out.shape)
  operands=tuple(TensorOperandSpec(b.name,view,b.dtype,access='affine',index_map={'physical_allocation_shape':list(b.shape),'logical_active_shape':list(view),'native_index_binding_json':json.dumps(meta.get('operand_views',meta),sort_keys=True)}) for b in ins) or (TensorOperandSpec(out.name,view,out.dtype),)
  meta['result_view']={'physical_shape':list(out.shape),'logical_shape':list(view),'mapping':meta.get('result_index',meta.get('native_index','see native source evidence and loop context'))}
  spec=ElementwiseOpSpec(name,operands,TensorResultSpec(out.name,view,out.dtype),tuple(worklist),compute_dtype=out.dtype,attrs={'category':category,'execution_evidence_json':json.dumps(meta,sort_keys=True),'case':self.case})
  op=self.kb.compute(name,spec,reads=ins,writes=outs);self._uses[op.op_id]=([b.name for b in ins],[b.name for b in outs]);self.mapping.append({'node':op.op_id,'kind':'Compute','category':category,'work':[{'op_class':w.op_class,'dtype':w.dtype.name,'count':w.count} for w in worklist],'reads':[b.name for b in ins],'writes':[b.name for b in outs],'evidence':meta});return op
 def move(self,name,src,dst,nbytes,metadata=None):
  from tilesight.modeling.ops.schema import ElementwiseOpSpec,ScalarWorkSpec,TensorOperandSpec,TensorResultSpec
  metadata=dict(metadata or {});srcglobal=src.name in self.globals;dstglobal=dst.name in self.globals
  if srcglobal and dstglobal:raise ValueError('global-to-global requires actual intermediate')
  rs=[] if srcglobal else [src];ws=[] if dstglobal else [dst];out=ws[0] if ws else rs[0]
  # Builder creates legal buffer usage; placeholder spec is removed before analysis.
  spec=ElementwiseOpSpec(name,(TensorOperandSpec(out.name,out.shape,out.dtype),),TensorResultSpec(out.name,out.shape,out.dtype),(ScalarWorkSpec('identity',1,'cuda','fp32',0.,1.,attrs={'issue_unit':'cuda_instruction'}),),compute_dtype=out.dtype)
  op=self.kb.compute(name,spec,reads=rs,writes=ws);self._moves[op.op_id]={'source':'global' if srcglobal else src.storage,'destination':'global' if dstglobal else dst.storage,'source_name':src.name,'destination_name':dst.name,'source_shape':list(src.shape),'destination_shape':list(dst.shape),'source_dtype':src.dtype,'destination_dtype':dst.dtype,'bytes':float(nbytes),'metadata':metadata};self._uses[op.op_id]=([x.name for x in rs],[x.name for x in ws]);self.mapping.append({'node':op.op_id,'kind':'Move',**self._moves[op.op_id]});return op
 def barrier(self,name,metadata=None):
  op=self.kb.sync(name,kind='barrier');self.mapping.append({'node':op.op_id,'kind':'Sync','scope':'CTA','evidence':metadata or {}});return op
 def program(self):
  from tilesight import program_to_snapshot,program_from_snapshot
  from tilesight.modeling.program.contract import Load,Store,Sequence
  p=self.kb.program(name=self.case+'_compiled_execution_v2')
  def norm(x):
   ident=getattr(x,'op_id',None)
   if ident in self._moves:
    m=self._moves[ident];cls=Load if m['source']=='global' or m['destination']=='register' else Store;rs,ws=self._uses[ident]
    obj=cls(ident,m['source'],m['destination'],engine='ldst',bytes=m['bytes'],actor='compute',reads=tuple(rs),writes=tuple(ws),metadata={'physical_source':m['source_name'],'physical_destination':m['destination_name'],'source_shape_json':json.dumps(m['source_shape']),'destination_shape_json':json.dumps(m['destination_shape']),'source_dtype':m['source_dtype'],'destination_dtype':m['destination_dtype'],'native_mapping_json':json.dumps(m['metadata'],sort_keys=True),'normalization':'official Builder usage -> official Load/Store; placeholder Compute removed; real endpoints retained'})
    self.normalization_records.append({'node':ident,'before':'Builder Compute usage carrier','after':cls.__name__,'source':m['source'],'destination':m['destination'],'bytes':m['bytes'],'zero_placeholder_cost_remains':True});return obj
   if ident in self._uses:
    rs,ws=self._uses[ident];return replace(x,reads=tuple(rs),writes=tuple(ws))
   if isinstance(x,Sequence):return replace(x,children=tuple(norm(y) for y in x.children))
   if hasattr(x,'body'):return replace(x,body=norm(x.body))
   return x
  p=replace(p,launches=tuple(replace(l,body=norm(l.body)) for l in p.launches));s=program_to_snapshot(p)
  if program_to_snapshot(program_from_snapshot(s))!=s:raise ValueError('official contract/snapshot roundtrip mismatch')
  return p
