"""Bounded all-spatial-closure-first actual IR/C/LLVM bin values and outputbytes."""
import math
from .cpu_memory_audit import Execution,quantize
from .direct_machine import MapCParser,MapCValues,LazyCells
from .literal_bin_machine import LiteralBinValues
from .value_machine import Ptr,size

def check_values(ir,by,t,m,ll,f,spatial):
 if spatial['status']!='pass':raise ValueError('complete coordinate closure required before values')
 dt='half' if f['dtype']=='float16' else 'bf16';irdt='fp16' if dt=='half' else 'bf16';ctree=MapCParser(by['compile_input'].payload,m['symbol']).tree;K=f['K'];P=f['P'];H=f['H'];C=f['C'];records=[]
 samples=(('signed_binary',lambda i:((i*5+(i//H))%13-6)/8),('late_sparse',lambda i:2. if i% (H*H)==H*H-1 else -.25 if i%17==3 else 0.))
 # ActualIR all256threads on a complete originalCTA, all serial source bins.
 for name,factory in samples:
  run=Execution(ir,{'x':factory}).run()
  for tx in (0,1,127,255):
   idx=tx;plane=idx//(P*P);oh=(idx//P)%P;ow=idx%P;hs=oh*H//P;ws=ow*H//P;total=0.
   for kh in range(K):
    for kw in range(K):total=quantize(total+quantize(factory(plane*H*H+(hs+kh)*H+ws+kw),irdt),'fp32')
   want=quantize(total/(K*K),irdt);got=run.mem.read('out',(plane//C,plane%C,oh,ow),{'tx':tx})
   if got!=want:raise ValueError('actual IR full bin value mismatch '+repr((name,tx,got,want)))
  if run.barriers or run.exchanges or any(k[0]=='x' for k in run.mem.cells):raise ValueError('scalar bin path invented sync or overwrote input')
  # Different nonzero coordinates, lastCTA and modulo bin boundaries. Static
  # spatial proof covered full ranges before these finite data witnesses.
  coords=tuple(dict.fromkeys(((0,0),(0,1),(min(1,t['grid'][0]-1),127),(t['grid'][0]-1,255))))
  for bx,tx in coords:
   idx=bx*256+tx;plane=idx//(P*P);oh=(idx//P)%P;ow=idx%P;hs=oh*H//P;ws=ow*H//P;total=0.
   for kh in range(K):
    for kw in range(K):total=quantize(total+quantize(factory(plane*H*H+(hs+kh)*H+ws+kw),irdt),'fp32')
   want=quantize(total/(K*K),irdt);xy={'blockIdx.x':bx,'blockIdx.y':0,'threadIdx.x':tx};public=[(root,dt,[]) for root in m['parameters']];machines=(MapCValues(ctree,m['parameters'],public,coordinates=xy),LiteralBinValues(ll['reachable'][0],public,coordinates=xy,proved_address_ids=spatial['proved_address_SSA'],source_by=by));values=[]
   for machine in machines:
    for root in m['parameters']:machine.mem.roots[root]=LazyCells(math.prod(t['buffers'][root]['shape']),dt,factory if root=='x' else None,root=='x')
    machine.run();observed={j for root,start,width in machine.mem.writes if root=='out' for j in range(start,start+width)}
    if observed!={idx*2,idx*2+1}:raise ValueError('actual compiled output byte ownership mismatch')
    values.append(machine.mem.load(Ptr('out',idx*2,dt)).data)
   if any(v!=want for v in values):raise ValueError('source/actual C/native bin value mismatch '+repr((name,bx,tx,want,values)))
   records.append({'sample':name,'bx':bx,'tx':tx,'expected':want,'compiled_C':values[0],'native_LLVM':values[1],'source_bin_elements':K*K})
 return {'status':'pass','records':records,'actual_IR_all_threads':256,'scope':'full-space byte/coordinate closure plus exact original bin source/C/native finite values including nonzero/last coordinates, actual IR complete originalCTA/two serial carries; synthetic only, not deleted original inputs/deviceULP/FTZ/physicalcost proof'}
