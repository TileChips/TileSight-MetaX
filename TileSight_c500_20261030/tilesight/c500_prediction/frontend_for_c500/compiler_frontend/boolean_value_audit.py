"""Actual IR boolean predicate/reduction witnesses, original rows/all256lanes."""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,columns,all_values,barriers):
 dtype=next(b.storage_dtype for b in ir.buffers if b.id=='x');samples=(('all_nonzero' if all_values else 'all_signed_zeros',lambda i:1. if all_values else -0. if i%2 else 0.),('late_zero' if all_values else 'late_nonzero',lambda i:0. if all_values and i==columns-7 else 1. if all_values else -2. if i==columns-7 else 0.),('NaN_is_nonzero',lambda i:math.nan if i==columns-5 else 1. if all_values else 0.));records=[]
 for name,factory in samples:
  run=Execution(ir,{'x':factory}).run();flags=[quantize(factory(i),dtype)!=0 for i in range(columns)];expected=int((all if all_values else any)(flags));got=run.mem.read('out',(0,),{'tx':0})
  if got!=expected:raise ValueError('actual boolean IR predicate/carry/int8 mismatch '+name+': '+repr((got,expected)))
  if run.barriers!=barriers or run.exchanges!=7*(columns//4096):raise ValueError('actual boolean collective/domain mismatch')
  if any(k[0]=='x' for k in run.mem.cells):raise ValueError('candidate IR overwrote public input')
  records.append({'sample':name,'status':'pass','actual':got,'independent':expected,'source_elements':columns,'threads':256,'barriers':run.barriers,'native_exchanges':run.exchanges})
 return {'status':'pass','cases':records,'scope':'full original source row/all serial tiles/256threads, byte memory/shared aliases/FP16 or BF16 value semantics/exact native permutation, NaN nonzero and signedzero checks, actuali8 output. Synthetic only, not originaltensor/ISA/FTZ or physicalcost proof'}
