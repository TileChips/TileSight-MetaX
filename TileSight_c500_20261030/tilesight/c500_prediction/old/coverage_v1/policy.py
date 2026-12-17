"""Fixed before analysis. No rule reads predicted or measured durations."""
from dataclasses import replace
from .common import *
REGISTRY={'version':'coverage-assumptions-v1','authority':'latest user coverage-first authorization for remaining360; old18 immutable','target_measurements_used':False,'rules':[
 {'id':'W1','families':['all'],'basis':'frozen generated TIR expression and bounded integer domains; corrected index/data roles','formula':'source data expression occurrences * enclosing non-thread loop trips; thread_binding not multiplied into parallel; conditional branches conservatively both charged','unit':'scalar instruction-equivalent; SFU evaluations; tensor semantic FLOPs separate','scope':'unproved CSE/FMA/predication; no assumed optimization; known shared definitions retained','mismatch':'logical source is not final ISA; conditional upper-bound execution','measured':False,'affected_nodes':'source expression and initialization nodes','rule_version':1},
 {'id':'A1','families':['broadcast','gather','reduction','normalization','gemm','conv','pool','scan'],'basis':'real buffer identities/shapes, TIR regions and load/store expressions','formula':'source issued logical accesses * storage bytes; global misses charged at DDR/L2/L1.5; no unproved reuse','unit':'bytes per physical CTA','scope':'exact address when supported; otherwise official byte-stream TrafficAssumption; no imaginary global expanded tensors','mismatch':'not cache transactions, coalescing or hit rates; padded/conditional source accesses conservatively charged','measured':False,'affected_nodes':'access=None global Load/Store','rule_version':1},
 {'id':'P1','families':['unmatched scalar operations','ReLU select'],'basis':'official loaded C500 fp32_cuda_core_flops','formula':'explicit cuda.dtype.operation capacity = official FP32 FMA peak; GenericOracle divides by2 for cuda_instruction; work factor one per logical scalar, independent of LLVM storage packing width','unit':'raw FMA-peak-equivalent FLOP/s; normalized scalar issue/s after /2','scope':'per op/dtype records; native supported operations retained unless known unvalidated pricing mapping','mismatch':'proxy not independently measured throughput, not physical LLVM type width or int hardware parameter','measured':False,'affected_nodes':'listed capacity request keys only','rule_version':1},
 {'id':'F1','families':['named mathematical helpers'],'basis':'actual intrinsic or TIR function expression','formula':'one scalar function evaluation per active source occurrence using generic SFU; helper inside macro exclusive of expanded nodes; external casts separate','unit':'sfu_op','scope':'named functions only, not an entire unknown operator','mismatch':'generic function proxy does not certify target intrinsic device bits/ISA','measured':False,'affected_nodes':'SFU work records','rule_version':1},
 {'id':'C1','families':['reduction','scan','matrix','explicit sync'],'basis':'official independent profile shared_memory_latency_cycles and SM clock','formula':'positive shared latency per source sync or assumed tree exchange stage; reduction exchange depth ceil(log2(extent)); source loop repetitions retained','unit':'cycles converted by official Context SM clock','scope':'borrowed latency for communication, no extra charge inside covered macro','mismatch':'not measured barrier/shuffle latency','measured':False,'affected_nodes':'Sync nodes, Context latency table','rule_version':1},
 {'id':'S1','families':['all'],'basis':'actual launch and source pipeline metadata','formula':'auto1 fallback; source stages serialized, loop total work aggregated when macro-lowered; capacity_policy=report','unit':'source repetitions; actual CTA/thread/tile unchanged','scope':'conservative schedule with real resources archived','mismatch':'not measured occupancy/overlap; accounting fragments need not match physical allocator layout','measured':False,'affected_nodes':'Launch/Sequence and capacity diagnostics','rule_version':1},
 {'id':'R1','families':['reduction','normalization'],'basis':'actual T.reduce axes/reducer and accumulation dtype','formula':'rows*(axis_extent-1) scalar tree operations; fill separately; positive ceil(log2(axis_extent)) communication stages; padding follows source region','unit':'scalar combine operations per CTA','scope':'each actual reduction separate; min/max/arg states preserve source expressions','mismatch':'fixed balanced tree proxy, not reconstructed final shuffle/shared instruction trace','measured':False,'affected_nodes':'reduction macro and communication nodes','rule_version':1}]}

def all_ops(s):
 out=[]
 def rec(x):
  if isinstance(x,dict):
   if x.get('type') in ('Compute','Load','Store','Sync'):out.append(x)
   else:
    for v in x.values():rec(v)
  elif isinstance(x,list):
   for v in x:rec(v)
 rec(s);return out

def configure(arch,snapshot,model):
 from tilesight import Options,Context
 from tilesight.modeling.ops.throughput import ThroughputRequest,resolve_throughput
 from tilesight.modeling.program.options import LatencyEntry,LatencyTable,TrafficAssumption
 from tilesight.modeling.program.traffic import Traffic
 opt=Options(kernel_launch_s=0,host_dispatch_s=0,capacity_policy='report');rates={};sources=[]
 for op in all_ops(snapshot):
  if op['type']!='Compute':continue
  for w in op['spec']['operations'] if 'operations' in op.get('spec',{}) else []:
   e=w['engine'];d=w['dtype'];f=w['op_class'];res=resolve_throughput(arch,ThroughputRequest(engine=e,dtype=d,op_class=f),opt.throughput_fallback)
   proxy=(not res.supported) or (e=='cuda' and f in ('select','compare','logical_not','logical_and','logical_or','bit_and','bit_or','bit_xor','bit_not','floor_div','mod','floor','ceil','round','trunc','identity','initialize','index'))
   if proxy:
    if e!='cuda':raise ValueError('unmatched non-scalar throughput '+str((e,d,f)))
    key=e+'.'+d+'.'+f;rates[key]=arch.fp32_cuda_core_flops;sources.append({'key':key,'raw_capacity_per_s':rates[key],'rule':'P1','basis':'official C500.fp32_cuda_core_flops','CUDA_generic_divisor':2,'physical_operation_throughput_verified':False})
 opt=replace(opt,throughput_fallback=replace(opt.throughput_fallback,explicit_capacities=tuple(sorted(rates.items()))))
 context=Context.from_arch_utilization(arch);lat=LatencyEntry(arch='*',kind='sync',latency=arch.shared_memory_latency_cycles,unit='cycle',clock_domain='sm',source_file='independent_profile:borrowed_shared_memory_latency_cycles;C1')
 traffic=[]
 for op in all_ops(snapshot):
  if op['type'] not in ('Load','Store') or op.get('access') is not None:continue
  if 'global' not in (op['source'],op['destination']):continue
  n=op['bytes'];rd=op['source']=='global';r=n if rd else 0.;w=0. if rd else n
  t=Traffic(payload_read_bytes=r,payload_write_bytes=w,ddr_read_bytes=r,ddr_write_bytes=w,l2_read_request_bytes=r,l2_write_request_bytes=w,l1_5_read_request_bytes=r,l1_5_write_request_bytes=w,register_read_bytes=w,register_write_bytes=r)
  traffic.append((op['op_id'],TrafficAssumption(t,'A1:source-logical-access DDR miss, no unproved reuse',hit_rate_l2=0)))
 context=replace(context,latency_table=LatencyTable((lat,)),traffic_assumptions=tuple(traffic),label='coverage-fixed-policy-v1')
 return opt,context,{'explicit_proxy_capacity_sources':sources,'communication_proxy':lat.canonical(),'traffic_rule':'A1','shared_latency_is_not_measured_barrier':True}
