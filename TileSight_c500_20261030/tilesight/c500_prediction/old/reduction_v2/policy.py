"""Versioned, timing-blind choices fixed before first new analyze invocation."""
from dataclasses import replace
from .common import *
POLICY={'schema':'reduction-v2.fixed-policy.1','authority':'user-approved structural calibration of exact20 reduction cases','target_timing_used_to_set_parameters':False,'base':'official canonical C500 + original independent profile via unchanged c500_profile.py','rules':[
 {'id':'N2','kind':'structure','formula':'actual target CXX/LLVM serial domains, native barrier counts, warp exchange stages, active lanes and complete on-chip allocation; loop body work counted once','unit':'per node execution, serial iteration, lane instance, CTA or warp scope kept distinct','measurement':False,'limits':'LLVM not final ISA; physical scheduler and cache transactions unproved'},
 {'id':'M2','kind':'memory','formula':'native logical issued byte requests at actual global/SMEM/register endpoints; explicit alias for actual equal-offset nonoverlap','unit':'bytes per node execution','source':'TIR/CXX/LLVM actual addresses and regions','measurement':False,'limits':'logical SMEM request bytes may differ from bank broadcast physical transactions; no target cache-hit tuning; global miss policy retained'},
 {'id':'L2','kind':'latency','formula':'CTA barrier completion floor uses C500.barrier_latency_cycles; SMEM read uses C500.shared_memory_latency_cycles; dependent ALU/shuffle/packing/move-write minimum completion uses C500.vector_alu_issue_cycles','unit':'cycles / official SM clock; completion=max(service,declared floor), never adds service twice','source':'unmodified official C500 declared independent architecture fields','measurement':'inherited declared provenance, original raw files missing as previously recorded','limits':'barrier/source latency fields are architecture inputs; applying shared pointer-chase latency to each modeled read is an explicit conservative proxy, not measured bank/broadcast latency; vector issue cycle is only an assumed lower-bound dependency floor, not measured ALU/CSR/shuffle latency'},
 {'id':'P2','kind':'pricing','formula':'native capacities/official BF16 alias retained; unsupported scalar op/dtype explicit FP32-equivalent raw capacity; GenericOracle CUDA FMA-peak/2 once','unit':'scalar instruction equivalent; conversions normalized, packing/CSR separate only when outside conversion macro','measurement':False,'limits':'proxies not physical integer/select/CSR capacities; no aliases invented to obtain lookup'},
 {'id':'E2','kind':'branch','formula':'arg native two search CFGs/early-break retained as evidence; primary Program uses full-bound legal path4096 iterations per search and source tile count','unit':'native threads, scalar comparisons, shared reads, loop trips','measurement':False,'limits':'data-dependent actual break path unknown after authorized full inputs.pt pruning; not exact per-input dynamic work or an absolute walltime bound'},
 {'id':'S2','kind':'resources','formula':'actual launch/grid/tile/native allocation metadata, serial loops and ordering; official auto1 fallback and capacity_policy report','unit':'native dimensions and capacity bytes','measurement':False,'limits':'does not claim measured occupancy or accurate scheduler latency hiding; no registers*threads occupancy inference'}]}

def configure(arch,snapshot):
 from tilesight import Options,Context
 from tilesight.modeling.ops.throughput import ThroughputRequest,resolve_throughput
 from tilesight.modeling.program.options import LatencyTable,LatencyEntry,TrafficAssumption
 from tilesight.modeling.program.traffic import Traffic
 opt=Options(kernel_launch_s=0,host_dispatch_s=0,capacity_policy='report');rates={};sources=[]
 ops=list(walk_ops(snapshot))
 for op,L in ops:
  if op['type']!='Compute':continue
  for w in op['spec']['operations']:
   f=w['op_class'];d=w['dtype'];e=w['engine'];native=resolve_throughput(arch,ThroughputRequest(engine=e,dtype=d,op_class=f),opt.throughput_fallback)
   if not native.supported or f in ('compare','logical','logical_not','logical_and','logical_or','select','assign','initialize','shuffle','packing','csr_get','csr_set','index','bit_and','bit_or','shift_left','shift_right'):
    if e!='cuda':raise ValueError('no declared non-CUDA proxy '+str((e,d,f)))
    key=e+'.'+d+'.'+f;rates[key]=arch.fp32_cuda_core_flops
    sources.append({'request':key,'raw_capacity_per_s':rates[key],'basis':'C500.fp32_cuda_core_flops','proxy':'FP32-equivalent scalar issue, generic FMA/2 applies once','native_resolution':native.source,'physical_capacity_verified':False})
 opt=replace(opt,throughput_fallback=replace(opt.throughput_fallback,explicit_capacities=tuple(sorted(rates.items()))))
 entries=[LatencyEntry(arch='*',kind='sync',latency=arch.barrier_latency_cycles,unit='cycle',clock_domain='sm',measured_quantity='completion_latency',source_file='official C500.barrier_latency_cycles; L2 fixed-before-analysis'),LatencyEntry(arch='*',kind='compute',latency=arch.vector_alu_issue_cycles,unit='cycle',clock_domain='sm',measured_quantity='completion_latency',source_file='official C500.vector_alu_issue_cycles; assumed dependency floor, not measured latency; L2'),LatencyEntry(arch='*',kind='load',source='smem',destination='register',latency=arch.shared_memory_latency_cycles,unit='cycle',clock_domain='sm',measured_quantity='completion_latency',source_file='official C500.shared_memory_latency_cycles; read/broadcast proxy; L2'),LatencyEntry(arch='*',kind='store',destination='smem',latency=arch.vector_alu_issue_cycles,unit='cycle',clock_domain='sm',measured_quantity='completion_latency',source_file='official vector issue minimum SMEM-write completion floor; L2')]
 traffic=[]
 for op,L in ops:
  if op['type'] not in ('Load','Store') or 'global' not in (op['source'],op['destination']):continue
  n=op['bytes'];rd=op['source']=='global';params={'payload_read_bytes':n if rd else 0,'payload_write_bytes':0 if rd else n,'ddr_read_bytes':n if rd else 0,'ddr_write_bytes':0 if rd else n,'l2_read_request_bytes':n if rd else 0,'l2_write_request_bytes':0 if rd else n,'l1_5_read_request_bytes':n if rd else 0,'l1_5_write_request_bytes':0 if rd else n}
  for level in ('smem','register'):
   params[level+'_read_bytes']=n if op['source']==level else 0;params[level+'_write_bytes']=n if op['destination']==level else 0
  traffic.append((op['op_id'],TrafficAssumption(Traffic(**params),'M2: real native endpoints/logical bytes, no unproved global reuse',hit_rate_l2=0)))
 ctx=replace(Context.from_arch_utilization(arch),latency_table=LatencyTable(tuple(entries)),traffic_assumptions=tuple(traffic),label='reduction-v2-native-structure-fixed-costs')
 provenance={'policy':POLICY['schema'],'explicit_capacity_sources':sources,'architecture_latency_fields':{'barrier_latency_cycles':arch.barrier_latency_cycles,'shared_memory_latency_cycles':arch.shared_memory_latency_cycles,'vector_alu_issue_cycles':arch.vector_alu_issue_cycles,'freq_hz':arch.freq},'latency_entries':[x.canonical() for x in entries],'completion_floor_excludes_duplicate_service':True,'no_target_duration_parameter':True}
 return opt,ctx,provenance
