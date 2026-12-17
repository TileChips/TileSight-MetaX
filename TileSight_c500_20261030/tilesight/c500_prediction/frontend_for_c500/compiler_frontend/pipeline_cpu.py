"""Bounded original-K checkpoint execution, full geometry proved separately."""
import math
from .cpu_memory_audit import Execution,quantize
from .grouped_audit import fast_moves

def check(ir,data,p,A,B,owners):
 K=p['k_tiles'];C=p['input_shape'][1];IS=math.prod(p['input_shape'][2:]);OS=p['output_shape'][2:];S=math.prod(OS);KS=p['weight_shape'][2:];KP=math.prod(KS);OC=p['weight_shape'][0];Ktot=p['k_total'];dt=p['dtype'];xf=lambda i:((i*3+7)%17-8)/32;wf=lambda i:((i*5+2)%19-9)/32;bf=lambda i:((i*7+3)%13-6)/32
 def material_x(i):
  n,rem=divmod(i,IS*C);sp,c=divmod(rem,C);return xf((n*C+c)*IS+sp)
 def material_w(i):
  oc,rem=divmod(i,Ktot);kp,c=divmod(rem,C);return wf((oc*C+c)*KP+kp)
 main_indices=(0,1,K-2);selected=(*main_indices,K-1);nodes={n.id:n for n in ir.nodes};main=nodes['main_pipeline'];after_reuse=main.children[main.children.index('main_operands_reuse')+1:];chosen={(rr,cc)for rr in(0,31,63)for cc in(0,OC//2,OC-1)}
 class MatrixExecution(Execution):
  def execute(self,key,env):
   n=self.nodes[key]
   if key=='main_pipeline':
    for k in main_indices:
     if k==K-2:
      for child in after_reuse:yield from self.execute(child,{**env,'k_iter':k-1})
     for child in n.children:yield from self.execute(child,{**env,'k_iter':k})
    return
   if n.kind=='if':
    if self.coordinate_value(n.condition,env):
     for child in n.children:yield from self.execute(child,env)
    return
   if n.matrix:yield(key,dict(env));return
   if n.native_support:self.support_events.append(key);return
   yield from super().execute(key,env)
 records=[]
 for bycoord in(0,p['selection'].core.grid[1]-1):
  ex=MatrixExecution(ir,{'x':xf,'weight':wf,p['x_materialized']:material_x,p['weight_materialized']:material_w,'bias':bf});fast_moves(ex)
  def thread(tx):
   for root in ir.stages[0].roots:yield from ex.execute(root,{'bx':0,'by':bycoord,'bz':0,'tx':tx})
  generators=[thread(tx)for tx in range(256)];barriers=0;matrix_steps=[]
  while True:
   waits=[];done=0
   for gen in generators:
    try:waits.append(next(gen))
    except StopIteration:done+=1
   if done==256:break
   if done or len({key for key,env in waits})!=1:raise ValueError('divergent multilaunch core collective')
   n=nodes[waits[0][0]]
   if n.sync:barriers+=1;continue
   env=waits[0][1];phase='main'if n.id=='main_matrix'else'tail';k=env['k_iter']if phase=='main'else K-1;ki=env[phase+'_ki'];matrix_steps.append((k,ki))
   for rr,cc in chosen:
    tx,slot=owners[rr,cc];ev={'tx':tx};acc=ex.mem.read('out_local',(slot,),ev)
    for kk in range(ki*16,(ki+1)*16):
     av=ex.mem.read('data_shared',divmod(A[rr,kk],32),ev);bv=ex.mem.read('weight_shared',divmod(B[cc,kk],32),ev);acc=quantize(acc+av*bv,'fp32')
    ex.mem.write('out_local',(slot,),acc,ev)
  if matrix_steps!=[(k,ki)for k in selected for ki in range(2)]or barriers!=9:raise ValueError('bounded actual prefill/main/prefetch/tail/barrier schedule differs')
  for rr,cc in chosen:
   linear=bycoord*64+rr;batch,sp=divmod(linear,S);outcoords=[(sp//math.prod(OS[d+1:]))%OS[d]for d in range(p['rank'])];acc=0.
   for k in selected:
    for kk in range(32):
     q=k*32+kk;kp,ci=divmod(q,C);coords=[outcoords[d]*p['stride'][d]+(kp//math.prod(KS[d+1:]))%KS[d]*p['dilation'][d]-p['padding'][d]for d in range(p['rank'])]
     if any(v<0 or v>=p['input_shape'][d+2]for d,v in enumerate(coords)):continue
     xi=batch*C+ci
     for d,v in enumerate(coords):xi=xi*p['input_shape'][d+2]+v
     wi=(cc*C+ci)*KP+kp;acc=quantize(acc+quantize(xf(xi),dt)*quantize(wf(wi),dt),'fp32')
   if p['has_bias']:acc=quantize(acc+quantize(bf(cc),dt),'fp32')
   expected=quantize(acc,dt)
   if p['rank']==2:actual=ex.mem.read('out',(batch,cc,*outcoords),{'tx':0})
   else:actual=ex.mem.read(p['output_backing'],(batch,*outcoords,cc),{'tx':0})
   if expected!=actual:raise ValueError('bounded IR cooperative gather/matrix/bias/output differs '+str((bycoord,rr,cc,actual,expected)))
  output=p['output_backing'];stores=sum(key[0]==output for key in ex.mem.cells)
  if stores!=64*OC:raise ValueError('all actual core output masks/store owners differ')
  if any(key[0]in {'x','weight','bias',p['x_materialized'],p['weight_materialized']}for key in ex.mem.cells):raise ValueError('core modified readonly input backing')
  records.append({'CTA':[0,bycoord,0],'threads':256,'selected_K32':selected,'K16_steps':matrix_steps,'barriers':barriers,'output_stores':stores,'numerical_outputs':len(chosen)})
 return{'status':'pass','records':records,'actual_original_K_tiles':K,'skipped_middle_K_tiles':K-4,'scope':'all256 threads at two original CTA corners, exact source memory/prefetch/state paths for first2 + penultimate + tail K32 checkpoints; separately seed the real prefetch before skipped interval. Nine numerical outputs per CTA and every output store/mask. Complete all-K geometry/count proof is separate; not full-K numerical/ISA or original tensor execution.'}
