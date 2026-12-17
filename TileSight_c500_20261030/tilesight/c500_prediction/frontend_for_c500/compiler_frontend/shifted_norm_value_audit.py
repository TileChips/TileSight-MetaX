"""Execute actual candidate views/two carries/two collectives/all output lanes.

Synthetic binary inputs and independent dense centered-moment reference, not
archived input restoration, GPU execution or SDK device approximation proof.
"""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,N,instance):
 dt=next(b.storage_dtype for b in ir.buffers if b.id=='public_x');channels=next(b.shape[0].value for b in ir.buffers if b.id=='weight');rows=ir.stages[0].grid[0].value;records=[]
 for row in (0,rows-1):
  for label,xf in (('signed_binary',lambda i:((i*3+i//N)%9-4)/4),('shifted_spike',lambda i:1.5+(2. if i%N==N-5 else -.5 if i%128==3 else 0.))):
   wf=lambda i:((i*5)%7-3)/4;bf=lambda i:((i*3+1)%5-2)/4
   run=Execution(ir,{'public_x':xf,'weight':wf,'bias':bf}).run(bx=row);shift=quantize(xf(row*N),dt);xs=[quantize(quantize(xf(row*N+j),dt)-shift,'fp32') for j in range(N)];mean=quantize(sum(xs)/N,'fp32');ss=quantize(sum(v*v for v in xs)/N,'fp32');var=quantize(ss-quantize(mean*mean,'fp32'),'fp32');arg=quantize(var+quantize(1e-5,'fp32'),'fp32');rstd=quantize(1./math.sqrt(arg),'fp32')
   for j,x in enumerate(xs):
    ch=row%channels if instance else (row%32)*4+j//1024;w=quantize(wf(ch),dt);bias=quantize(bf(ch),dt);center=quantize(x-mean,'fp32')
    mul=quantize(center*quantize(w*rstd,'fp32'),'fp32') if instance else quantize(quantize(center*rstd,'fp32')*w,'fp32');want=quantize(quantize(mul+bias,'fp32'),dt);got=run.mem.read('y',(row,j),{'tx':0})
    if got!=want:raise ValueError('shifted true IR/dense centered-moment mismatch '+repr((label,row,j,got,want)))
   if run.barriers!=5 or run.exchanges!=14 or any(k[0] in ('public_x','weight','bias') for k in run.mem.cells):raise ValueError('two helper/5bar/public input immutability mismatch')
   if sum(k[0]=='public_y' for k in run.mem.cells)!=N:raise ValueError('output not written through distinct original-shape public root')
   records.append({'sample':label,'row':row,'outputs':N,'threads':128,'barriers':5,'native_exchange_rounds':14})
 return {'status':'pass','samples':records,'scope':'actual IR/all original row elements and128threads at both CTA corners, true4D public backing/core view, scalar channel broadcasts, two separate carries/shared scratch lifetimes; ideal publicrsqrt and FP32association; not original input/deviceULP/FTZ/physical performance proof'}
