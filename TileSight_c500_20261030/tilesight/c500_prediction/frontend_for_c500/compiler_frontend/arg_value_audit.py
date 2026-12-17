"""Bounded actual arg IR execution reusing accepted cooperative memory machine.

Two actual source iterations witness cross-tile carry; original shapes/domains
remain intact and are checked statically. This is not a new-shape prediction.
"""
import math
from .cpu_memory_audit import Execution,quantize

def check_values(ir,operation,columns,tiles):
    dtype=next(b.storage_dtype for b in ir.buffers if b.id=='x');count=min(2,tiles);width=4096;end=count*width;polarity=1 if operation=='max' else -1;cases=[]
    def numeric(i):return polarity*(90. if i in (width+7,width+71) else 80. if i in (13,71) else ((i*11)%29-14)/8)
    samples=[('cross_tile_improvement',numeric),('first_NaN_across_tiles',lambda i:math.nan if i in (3,width+11) else numeric(i)),('later_NaN_priority',lambda i:math.nan if i==width+5 else numeric(i)),('tie_first_index',lambda i:polarity*80. if i in (13,71,width+7) else polarity*((i*11)%29-14)/8),('signed_zero_first_index',lambda i:-0. if i==5 else 0. if i==65 else -polarity*float(i%7+1))]
    for name,factory in samples:
        run=Execution(ir,{'x':factory},limits={'input_tiles':count}).run();vals=[quantize(factory(i),dtype) for i in range(end)];nan=next((i for i,v in enumerate(vals) if math.isnan(v)),None);expected=nan if nan is not None else vals.index((max if operation=='max' else min)(vals));got=run.mem.read('out',(0,),{'tx':0})
        if got!=expected:raise ValueError('actual arg IR first-hit/cross-tile/NaN mismatch '+name+': '+str((got,expected)))
        if run.exchanges!=7*count or run.barriers!=8*count:raise ValueError('actual IR collective/dependency coverage mismatch')
        if any(k[0]=='x' for k in run.mem.cells):raise ValueError('candidate IR modified public input')
        cases.append({'sample':name,'status':'pass','actual_index':got,'independent_index':expected,'tiles_executed':count,'barriers':run.barriers,'exchanges':run.exchanges})
    return {'status':'pass','cases':cases,'scope':'actual typed IR/byte-offset aliases, all128lanes/32local steps/7exchanges/2true first-hit While per source tile; first2actual source tiles witness state carry, full domain checked independently; synthetic values, not original inputs or finalISA/FTZ/physical cost'}
