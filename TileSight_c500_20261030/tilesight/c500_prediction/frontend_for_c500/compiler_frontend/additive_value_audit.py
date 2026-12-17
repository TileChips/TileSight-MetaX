"""Independent bounded synthetic values through actual additive IR/all threads.

Uses accepted byte-memory/collective machine, no alternate Program or LLVM VM.
Original source row and all serial tiles are executed; no tensor payload read.
"""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,columns,mean,barriers):
 dtype=next(b.storage_dtype for b in ir.buffers if b.id=='x');samples=(('finite_all_tiles',lambda i:((i*7)%29-14)/32),('NaN_from_late_tile',lambda i:math.nan if i==columns-7 else ((i*13)%19-9)/32));records=[]
 for name,f in samples:
  run=Execution(ir,{'x':f}).run();vals=[quantize(f(i),dtype) for i in range(columns)];expected=math.fsum(vals);expected=expected/columns if mean else expected;expected=quantize(expected,dtype);observed=run.mem.read('out',(0,),{'tx':0})
  if not (math.isnan(expected) and math.isnan(observed)) and observed!=expected:raise ValueError('actual additive IR output mismatch '+name+': '+repr((observed,expected)))
  if run.barriers!=barriers or run.exchanges!=7:raise ValueError('actual additive collective count mismatch')
  if any(k[0]=='x' for k in run.mem.cells):raise ValueError('candidate IR overwrote public input')
  records.append({'sample':name,'status':'pass','source_elements':columns,'all_threads':256,'barriers':run.barriers,'native_exchanges':run.exchanges})
 return {'status':'pass','cases':records,'scope':'all original row elements/source tiles and256lane actual IR memory/carry/shared alias/typed exchange; exact binary-fraction synthetic sums and propagatedNaN only, not original tensors or final device ISA/FTZ/physicalcost'}
