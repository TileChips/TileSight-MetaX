"""Actual IR nonzero counts over full source rows/all256threads, synthetic only."""
import math
from .cpu_memory_audit import Execution,quantize
def check_values(ir,columns,unused,barriers):
 dt=next(b.storage_dtype for b in ir.buffers if b.id=='x');records=[]
 for label,factory in (('signed_zeros',lambda i:-0. if i%2 else 0.),('all_nonzero',lambda i:1.),('sparse_late_NaN',lambda i:math.nan if i==columns-3 else -2. if i%127==6 else 0.)):
  run=Execution(ir,{'x':factory}).run();want=sum(quantize(factory(i),dt)!=0 for i in range(columns));got=run.mem.read('out',(0,),{'tx':0})
  if got!=want or run.barriers!=barriers or run.exchanges!=7*(columns//4096):raise ValueError('actual count IR value/carry/execution mismatch '+str((label,got,want,run.barriers,barriers)))
  if any(k[0]=='x' for k in run.mem.cells):raise ValueError('candidate overwrote input')
  records.append({'sample':label,'actual_int64':got,'independent':want,'source_elements':columns,'threads':256,'barriers':run.barriers,'exchanges':run.exchanges})
 return {'status':'pass','samples':records,'scope':'actual candidate IR/full originalrows/all256threads/tilecarry/unique FP16BF16 predicate primitives/15retained sums/sharedaliases/exchanges/int64 output; synthetic only, not deletedinputs/deviceISA/FTZ/physicalcost proof'}
