"""Independent full-row true two-pass IR value audit at two CTA corners."""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,N):
 dt=next(b.storage_dtype for b in ir.buffers if b.id=='x');records=[]
 for row in (0,ir.stages[0].grid[0].value-1):
  for label,xf in (('binary_period',lambda i:((i*3+i//N)%8-4)/4),('half_row_step',lambda i:-.5 if i%N<N//2 else 1.5)):
   wf=lambda i:((i*5)%7-3)/4;bf=lambda i:((i*3+1)%5-2)/4;run=Execution(ir,{'x':xf,'weight':wf,'bias':bf}).run(bx=row);xs=[quantize(xf(row*N+j),dt) for j in range(N)];mean=quantize(sum(xs)/N,'fp32');var=quantize(sum((v-mean)**2 for v in xs)/N,'fp32');arg=quantize(var+quantize(1e-5,'fp32'),'fp32');rstd=quantize(1./math.sqrt(arg),'fp32')
   for j,x in enumerate(xs):
    want=quantize(quantize(quantize(quantize(quantize(x-mean,'fp32')*rstd,'fp32')*quantize(wf(j),dt),'fp32')+quantize(bf(j),dt),'fp32'),dt);got=run.mem.read('y',(row,j),{'tx':0})
    if got!=want:raise ValueError('actual two-pass LayerNorm IR/dense reference mismatch '+repr((label,row,j,got,want)))
   bars=9 if N==8192 else 5
   if run.barriers!=bars or run.exchanges!=14 or any(k[0] in ('x','weight','bias') for k in run.mem.cells):raise ValueError('two-pass collective/input immutability mismatch')
   if sum(k[0]=='y' for k in run.mem.cells)!=N:raise ValueError('output coverage incomplete')
   records.append({'sample':label,'row':row,'outputs':N,'threads':128,'barriers':bars,'exchange_rounds':14})
 return {'status':'pass','samples':records,'scope':'actual candidate typed IR, two complete passes and source serial carries/shared staging/helpers/scratch/affine output at both CTA corners; ideal publicrsqrt, synthetic binary data, not originalinput/deviceULP/FTZ/physicalcost proof'}
