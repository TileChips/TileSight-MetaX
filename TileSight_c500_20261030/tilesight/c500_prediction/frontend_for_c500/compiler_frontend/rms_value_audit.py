"""Actual candidate RMS IR: full original row/all128threads and typed byte flow."""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,N):
 dt=next(b.storage_dtype for b in ir.buffers if b.id=='x');records=[]
 for label,xf,wf in (('signed_binary',lambda i:((i*3)%9-4)/4,lambda i:((i*5)%7-3)/4),('late_extreme',lambda i:2. if i==N-5 else -.5 if i%128==3 else 0.,lambda i:1. if i%2 else -.5)):
  run=Execution(ir,{'x':xf,'weight':wf}).run();total=0.
  for i in range(N):
   v=quantize(xf(i),dt);total+=v*v
  # Binary samples make every source square and complete sum exact. This
  # independent dense formula is not obtained from the candidate carry graph.
  argument=quantize(quantize(total/N,'fp32')+quantize(1e-5,'fp32'),'fp32');scale=quantize(1./math.sqrt(argument),'fp32')
  for i in range(N):
   x=quantize(xf(i),dt);w=quantize(wf(i),dt);want=quantize(quantize(quantize(x*scale,'fp32')*w,'fp32'),dt);got=run.mem.read('y',(0,i),{'tx':0})
   if got!=want:raise ValueError('actual RMS IR/independent dense value mismatch '+repr((label,i,got,want)))
  if run.barriers!=5 or run.exchanges!=7 or any(k[0] in ('x','weight') for k in run.mem.cells):raise ValueError('actual RMS byte/collective/input-immutability mismatch')
  records.append({'sample':label,'elements':N,'threads':128,'outputs_checked':N,'barriers':run.barriers,'native_exchange_rounds':run.exchanges})
 return {'status':'pass','samples':records,'scope':'actual candidate IR/all original row elements and128threads/privatecarry/sharedscratch/xlocal/weight/outputbytes, ideal wholepublicrsqrt; synthetic binary data, not deletedinput/deviceULP/FTZ/finalISA/physicalcost proof'}
