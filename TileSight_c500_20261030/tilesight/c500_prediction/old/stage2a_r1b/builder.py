"""R1 public Builder; optional mutations are CPU negative-test inputs only."""
from tilesight import KernelBuilder
from tilesight.modeling.ops.schema import ScalarWorkSpec,ElementwiseOpSpec,TensorOperandSpec,TensorResultSpec
def plan(s):
 t=s['tile'];d='fp16' if s['dtype']=='float16' else 'bf16';k=s['kind'];steps=[]
 def add(name,ins,out,storage,cls,compute,count=t,engine='cuda',flops=0):steps.append(dict(name=name,inputs=ins,output=out,storage=storage,op_class=cls,compute=compute,count=count,engine=engine,semantic_flops_per_op=flops))
 if k=='add':
  if d=='bf16':
   add('promote_a',['a'],'af','fp32','convert','fp32');add('promote_b',['b'],'bf','fp32','convert','fp32');add('math_add',['af','bf'],'sum','fp32','add','fp32',flops=1);add('round_output',['sum'],'out',d,'convert','fp32')
  else:add('math_add',['a','b'],'out',d,'add',d,flops=1)
 elif k=='relu':
  source='x'
  if d=='bf16':
   add('promote_x',['x'],'xf','fp32','convert','fp32');source='xf'
   add('zero_bf16_per_thread',[],'zero_bf','bf16','convert','fp32',s['threads'])
   add('zero_promote_per_thread',['zero_bf'],'zero_fp','fp32','convert','fp32',s['threads'])
  add('ordered_gt_zero',[source]+(['zero_fp'] if d=='bf16' else []),'predicate','bool','compare','fp32' if d=='bf16' else d)
  add('select_original_bits',['x','predicate']+(['zero_bf'] if d=='bf16' else []),'out',d,'select','int32')
 else:
  add('promote_x',['x'],'xf','fp32','convert','fp32');add('math_'+k,['xf'],'yf','fp32',k,'fp32',engine='sfu');add('round_output',['yf'],'out',d,'convert','fp32')
 return steps

def construct(s, mutation=None):
 if s['broadcast']:raise ValueError('blocked_address: exact physical B map unresolved')
 kb=KernelBuilder('native_kernel',grid={'bx':s['grid']},threads=s['threads'],residency='auto',metadata={'case':s['case'],'actual_strategy':s['strategy'],'num_per_thread':s['num_per_thread'],'native_thread_map':'offset=bx*tile+tx*num_per_thread+j','formal_prediction_allowed':False})
 d='fp16' if s['dtype']=='float16' else 'bf16';t=s['tile'];buffers={};ops=[]
 for name in ['a','b'] if s['kind']=='add' else ['x']:
  ten=kb.tensor(name,(s['N'],),d);reg=kb.fragment(name+'_reg',(t,),d);buffers[name]=reg;ops.append(kb.copy(ten['bx'],reg,name='load_'+name))
 steps=plan(s)
 if mutation:
  for step in steps:
   if mutation=='cast_count' and step['op_class']=='convert':step['count']*=2
   if mutation=='zero_sharing' and 'per_thread' in step['name']:step['count']=t
   if mutation=='arithmetic' and step['op_class']=='add':step['op_class']='sub'
   if mutation=='dependency' and step['name']=='math_add':step['inputs']=[step['inputs'][0]]*2
 if mutation=='unused_cast':steps.append(dict(name='unused_cast',inputs=['a'],output='unused',storage='fp32',op_class='convert',compute='fp32',count=t,engine='cuda',semantic_flops_per_op=0))
 for step in steps:
  out=kb.fragment(step['output'],(t,),step['storage']);ins=[buffers[n] for n in step['inputs']]
  attrs={'constant':0 if not ins else None,'semantic':s['kind']}
  pricing={}
  execution_dtype=step['compute']
  if step['op_class']=='compare':attrs.update(predicate='ordered_gt',left_input=0,right_input=1 if len(ins)>1 else None,right_literal=0)
  if step['op_class']=='select':
   execution_dtype=d;attrs.update(execution='raw_bits_select',predicate_input=1,true_input=0,false_input=2 if len(ins)>2 else None,false_literal_bits=0,LLVM_type_is_not_hardware_width=True)
   pricing['pricing_mapping']='unvalidated_int32_proxy_not_LLVM_or_hardware_type'
  work=ScalarWorkSpec(step['op_class'],step['count'],step['engine'],step['compute'],step['semantic_flops_per_op'],1.0,attrs={'issue_unit':'sfu_op' if step['engine']=='sfu' else 'cuda_instruction','native_role':step['name'],**pricing})
  spec=ElementwiseOpSpec(step['name'],tuple(TensorOperandSpec(b.name,b.shape,b.dtype) for b in ins) or (TensorOperandSpec(out.name,out.shape,out.dtype),),TensorResultSpec(out.name,out.shape,out.dtype),(work,),compute_dtype=execution_dtype,attrs=attrs)
  ops.append(kb.compute(step['name'],spec,reads=ins,writes=[out]));buffers[step['output']]=out
 y=kb.tensor('y',(s['N'],),d);ops.append(kb.copy(buffers['out'],y['bx'],name='store_y'));p=kb.program(name=s['case']+'_candidate')
 return p,ops

