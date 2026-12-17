"""Canonical loader only; called in each case's fresh process."""
import sys,json
from pathlib import Path
from tilesight import Options,Context
from tilesight.modeling.ops.throughput import resolve_throughput,ThroughputRequest
from .common import sha

def load_configuration(ops,root):
 sys.path.insert(0,str(root/'tools'))
 from c500_profile import load_c500
 import c500_profile
 arch,provenance=load_c500()
 options=Options(kernel_launch_s=0,host_dispatch_s=0);context=Context.from_arch_utilization(arch)
 modules={n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(m,'__file__',None)}
 assert all(Path(p).is_relative_to(root.resolve()) for p in modules.values()),'nonlocal imported tilesight module'
 bindings=[]
 for op in ops:
  if hasattr(op,'spec'):
   for w in op.spec.work_items:
    r=resolve_throughput(arch,ThroughputRequest(w.engine,w.dtype,w.op_class),options.throughput_fallback)
    bindings.append({'node':op.op_id,'op_class':w.op_class,'work_dtype':w.dtype.name,'scalar_count_per_CTA':w.count,'unit':dict(w.attrs)['issue_unit'],'supported_lookup':r.supported,'capacity_per_s':r.capacity_per_s,'capacity_unit':r.unit,'source':r.source,'fallback':r.fallback,'generic_oracle_capacity_divisor':2 if w.engine.name=='cuda' else 1,'no_service_time_calculated':True,'mapping_status':'unvalidated_int32_pricing_hypothesis' if w.op_class=='select' else 'normalized_work_policy','hardware_type_inferred':False})
 semantic={'Options':options.canonical(),'Context':context.canonical(),'profile_hash':provenance['microbenchmark_sha256'],'architecture_hash':provenance['architecture_sha256'],'configuration_hash':provenance['configuration_sha256'],'loader_hash':sha(c500_profile.__file__),'architecture_class':provenance['architecture_class'],'parameters':provenance['parameters'],'additional_parameters':{k:getattr(arch,k) for k in ['fp32_cuda_core_flops','int32_cuda_core_flops','max_threads_per_sm','max_blocks_per_sm'] if hasattr(arch,k)},'bindings':bindings,'explicit_capacities':[],'auto_residency':'auto fallback 1 CTA/SM, not measured occupancy'}
 semantic=json.loads(json.dumps(semantic))
 return {'semantic':semantic,'provenance':{'Python':sys.executable,'python_version':sys.version,'loader_actual_path':str(Path(c500_profile.__file__).resolve()),'loader_sha256':sha(c500_profile.__file__),'canonical_loader_return':provenance,'tilesight_actual_imports':modules},'formal_prediction_allowed':False,'no_time_calculation':True}
