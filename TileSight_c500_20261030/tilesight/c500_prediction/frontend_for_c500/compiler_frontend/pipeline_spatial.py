"""Complete finite original core input-staging coordinate proof, no source exec."""
import math
from collections import Counter
import numpy as np
from .pipeline_copies import staging
from .integer_arrays import evaluate,integer_callable
from .cpu_memory_audit import value

def packet_coordinates(data,p):
 by,t,m,h,ll,r=data;events,records,rows,bounds=staging(data,p);bars=m['barrier_lines'];mainline=next(v['line']for v in m['loops']if v['variable']=='k_iter');K=p['k_tiles'];C=p['input_shape'][1];X=p['input_shape'];W=p['weight_shape'];O=W[0];OS=p['output_shape'][2:];IS=p['input_shape'][2:];A={};B={};receipts=[]
 for event in events:
  main=any(v=='k_iter'for v,n in event['loops']);groups=[v for v in event['loops']if v[0]!='k_iter'];gvar,GN=groups[0]if groups else(None,1);V=event['width'];isdata=event['source']==p['x_materialized'];targetmap=A if isdata else B
  # A full physical tile bijection for every source packet geometry.
  layout={};occupied=set();destination_fn=integer_callable(event['destination_offset'])
  for g in range(GN):
   for tx in range(256):
    env={'bx':0,'by':0,'bz':0,'tx':tx,'k_iter':0}
    if gvar:env[gvar]=g
    off=int(destination_fn(env))
    for lane in range(V):
     if isdata:row=(tx//4 if V==8 else g*8+tx//32);k=(tx%4)*8+lane if V==8 else tx%32;key=(row,k)
     else:key=(g*64+tx//4,(tx%4)*8+lane)
     if key in layout or off+lane in occupied:raise ValueError('input physical packet tile overlap')
     layout[key]=off+lane;occupied.add(off+lane)
  wanted={(r,k)for r in range(64 if isdata else 256)for k in range(32)}
  if set(layout)!=wanted:raise ValueError('actual input staging geometry incomplete')
  if targetmap and targetmap!=layout:raise ValueError('prefill/current/prefetch/tail physical operand layouts disagree')
  targetmap.update(layout)
  # Exhaust the exact original source launch, K, copy group and thread
  # coordinates with typed integer arrays. No random spatial sampling.
  axes=[('by',p['selection'].core.grid[1]),('tx',256)]+([('k_iter',K-1)]if main else[])+([(gvar,GN)]if gvar else[]);count=math.prod(n for name,n in axes);active_total=0
  for start in range(0,count,65536):
   length=min(65536,count-start);index=np.arange(start,start+length,dtype=np.int64);env={'bx':0,'bz':0,'k_iter':0}
   for name,n in axes[::-1]:env[name]=index%n;index=index//n
   cache={};actual=np.ones(length,dtype=np.bool_)
   for expr,truth in event['guards']:actual &= evaluate(expr,env,cache) if truth else np.logical_not(evaluate(expr,env,cache))
   tx=env['tx'];g=env.get(gvar,0);bycoord=env['by'];it=env['k_iter'];phase=(it+(1 if event['line']>bars[1]else 0))if main else(0 if event['line']<mainline else K-1)
   if isdata:
    row=tx//4 if V==8 else g*8+tx//32;localK=(tx%4)*8 if V==8 else tx%32;q=phase*32+localK;sp=bycoord*64+row;batch=sp//math.prod(OS);pos=sp%math.prod(OS);ci=q%C;kernel=q//C;expected=batch;valid=(batch<X[0])&(q<p['k_total'])
    for d in range(p['rank']):
     outcoord=(pos//math.prod(OS[d+1:]))%OS[d];kcoord=(kernel//math.prod(W[3+d:]))%W[2+d];coord=outcoord*p['stride'][d]+kcoord*p['dilation'][d]-p['padding'][d];expected=expected*IS[d]+coord;valid=valid&(coord>=0)&(coord<IS[d])
    expected=expected*C+ci
    if np.any(q%C+V>C):raise ValueError('input vector crosses kernel/channel coordinate')
   else:
    col=g*64+tx//4;q=phase*32+(tx%4)*8;expected=col*p['k_total']+q;valid=(col<O)&(q+V<=p['k_total'])
   offset=np.broadcast_to(evaluate(event['source_offset'],env,cache),(length,))
   if np.any(actual!=valid)or np.any(offset[actual]!=np.broadcast_to(expected,(length,))[actual]):raise ValueError('actual C input guard/address differs from source contraction at '+str((event['line'],start,isdata)))
   active_total+=int(np.count_nonzero(actual))
  receipts.append({'source_line':event['read_line'],'stage_line':event['line'],'root':event['source'],'width_halfwords':V,'candidate_packets':count,'active_packets':active_total,'scope':'all original CTA/K/group/thread coordinates, exact guard equivalence and each active vector base; vector does not cross kernel/channel boundary'})
 return A,B,{'status':'pass','input_packets':receipts,'A_tile':len(A),'B_tile':len(B),'claim':'complete finite source coordinate and physical layout proof, not only endpoints or synthetic numeric samples'}

def fragments_and_output(data,p,A,B):
 by,t,m,h,ll,r=data;events,records,rows,bounds=staging(data,p);record={v.line:v for v in records};ai={v:k for k,v in A.items()};bi={v:k for k,v in B.items()};compiled={}
 def calc(x,env):
  if x not in compiled:compiled[x]=integer_callable(x)
  return int(compiled[x](env))
 for suffix in('','_1'):
  ar=next(v for v in rows if v['left']and v['left']['buffer']=='A_local'+suffix);br=next(v for v in rows if v['left']and v['left']['buffer']=='B_local'+suffix);avs=record[ar['line']].loops[-2:];bvs=record[br['line']].loops[-2:]
  for ki in range(2):
   ac=Counter();bc=Counter()
   for tx in range(256):
    for group in range(2):
     off=calc(ar['right']['offset'],{'tx':tx,avs[0][0]:ki,avs[1][0]:group})
     for lane in range(4):ac[ai[off+lane]]+=1
    for group in range(8):
     off=calc(br['right']['offset'],{'tx':tx,bvs[0][0]:ki,bvs[1][0]:group})
     for lane in range(4):bc[bi[off+lane]]+=1
   if set(ac)!={(r,k)for r in range(64)for k in range(ki*16,(ki+1)*16)}or set(ac.values())!={2}:raise ValueError('actual A matrix fragment cover/repetition differs')
   if set(bc)!={(c,k)for c in range(256)for k in range(ki*16,(ki+1)*16)}or set(bc.values())!={2}:raise ValueError('actual B matrix fragment cover/repetition differs')
 # Derive all source output owners from the compiled physical store, then
 # independently check the MMA register/lane formula and actual global copy.
 import re
 from .parsers.c_coordinates import coordinate
 stores=[v for v in rows if v['left']and v['left']['buffer']=='out_shared'];transposed=t['buffers']['out_shared']['shape']==(256,64)
 if stores:site=stores[0];rec=record[site['line']];fn=lambda env:calc(site['left']['offset'],env);V=site['left']['bytes']//2
 else:
  rec=next(v for v in records if m['barrier_lines'][3]<v.line<m['barrier_lines'][4]and re.search(r'\(\((?:half_t|bfloat16_t)\*\)out_shared\)\[',v.text));match=re.search(r'\(\((?:half_t|bfloat16_t)\*\)out_shared\)\[([^\]]+)\]',rec.text);fn=coordinate(match[1],set(bounds));V=1
 it,extent=rec.loops[-1];owners={}
 for tx in range(256):
  for group in range(extent):
   base=fn({'tx':tx,it:group})
   for lane in range(V):
    off=base+lane;rc=(off%64,off//64)if transposed else divmod(off,256);slot=group*V+lane;expected=((tx%128)//64*32+slot//32*16+tx%16,tx//128*128+(slot%32)//4*16+(tx%64)//16*4+slot%4)
    if rc!=expected or rc in owners:raise ValueError('actual matrix result/output staging owner differs')
    owners[rc]=(tx,slot)
 if set(owners)!={(r,c)for r in range(64)for c in range(256)}:raise ValueError('full source output ownership absent')
 output=next(b['formal']for b in p['selection'].core.ABI['bindings']if b['backing']==p['output_backing']);sites=[v for v in rows if v['left']and v['left']['buffer']==output];written=0;S=math.prod(p['output_shape'][2:]);OC=p['weight_shape'][0]
 for site in sites:
  rec=record[site['line']];it,extent=rec.loops[-1];guards=[(coordinate(expr,set(bounds)),truth)for expr,truth in rec.guards];V=site['left']['bytes']//2
  for bycoord in range(p['selection'].core.grid[1]):
   observed=set()
   for tx in range(256):
    for g in range(extent):
     env={'bx':0,'by':bycoord,'bz':0,'tx':tx,it:g};active=all(bool(fn(env))==truth for fn,truth in guards);src=calc(site['right']['offset'],env);dst=calc(site['left']['offset'],env)
     for lane in range(V):
      off=src+lane;rr,cc=(off%64,off//64)if transposed else divmod(off,256);valid=cc<OC
      if active!=valid:raise ValueError('actual final output row/vector mask differs')
      spatial=bycoord*64+rr;batch,sp=divmod(spatial,S);expected=(batch*OC+cc)*S+sp if p['rank']==2 else spatial*OC+cc
      if active:
       if dst+lane!=expected or(rr,cc)in observed:raise ValueError('actual final output pointer/owner differs')
       observed.add((rr,cc))
   if len(observed)!=64*OC:raise ValueError('actual output tile coverage incomplete')
   written+=len(observed)
 return owners,{'status':'pass','A_repetition':2,'B_repetition':2,'output_tile_owners':16384,'all_launch_output_elements':written,'source_output_transposed':transposed,'scope':'all256 threads, both native K16 phases/fragments, all output packet owners and every original core CTA final output vector coordinate'}
