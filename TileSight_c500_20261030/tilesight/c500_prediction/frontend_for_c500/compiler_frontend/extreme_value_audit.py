"""Independent actual IR values for native maxnum/min macro domain."""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,columns,minimum,barriers):
 dtype=next(b.storage_dtype for b in ir.buffers if b.id=='x');polarity=-1 if minimum else 1;samples=(('late_tile_extreme',lambda i:polarity*(50. if i==columns-9 else ((i*7)%29-14)/8)),('NaN_ignored_by_native_maxnum',lambda i:math.nan if i%31==0 else polarity*((i*11)%37-18)/8));records=[]
 for name,factory in samples:
  run=Execution(ir,{'x':factory}).run();vs=[quantize(factory(i),dtype) for i in range(columns)];valid=[v for v in vs if not math.isnan(v)];expected=(min if minimum else max)(valid) if valid else math.inf if minimum else -math.inf;expected=quantize(expected,dtype);got=run.mem.read('out',(0,),{'tx':0})
  if got!=expected:raise ValueError('actual extreme IR maxnum/carry/workspace/negate mismatch '+name+': '+repr((got,expected)))
  if run.barriers!=barriers or run.exchanges!=7*(columns//4096):raise ValueError('actual extreme IR source tile collective coverage mismatch')
  if any(k[0]=='x' for k in run.mem.cells):raise ValueError('candidate IR overwrote public input')
  records.append({'sample':name,'status':'pass','elements':columns,'source_tiles':columns//4096,'threads':256,'barriers':run.barriers,'native_exchanges':run.exchanges})
 return {'status':'pass','cases':records,'scope':'original full row/source tiles, all256threads, actual byte-memory/carry/min-negation/shared/target permutation IR; native maxnum ignoresNaN against numericidentity. Synthetic data only, no originalinputs/deviceULP/FTZ/physicalcost certification'}
