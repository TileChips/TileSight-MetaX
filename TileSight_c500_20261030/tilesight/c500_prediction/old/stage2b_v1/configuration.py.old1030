"""Fresh subprocess canonical loader and capacity lookup only; no service times."""
import sys,json,importlib.metadata
from pathlib import Path
from .common import *
def load(ops,root):
 sys.path.insert(0,str(root/'tools'));import c500_profile
 from tilesight import Options,Context
 from tilesight.modeling.ops.throughput import resolve_throughput,ThroughputRequest
 arch,prov=c500_profile.load_c500();opt=Options(kernel_launch_s=0,host_dispatch_s=0);ctx=Context.from_arch_utilization(arch);bindings=[]
 modules={n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items() if (n=='tilesight' or n.startswith('tilesight.')) and getattr(m,'__file__',None)}
 assert all(Path(p).is_relative_to(root.resolve()) for p in modules.values()),'nonlocal tilesight import'
 for op in ops:
  if not hasattr(op,'spec'):continue
  for w in op.spec.work_items:
   r=resolve_throughput(arch,ThroughputRequest(w.engine,w.dtype,w.op_class),opt.throughput_fallback)
   bindings.append({'node':op.op_id,'operation':w.op_class,'pricing_dtype':w.dtype.name,'engine':w.engine.name,'count_per_CTA_source_site':w.count,'unit':dict(w.attrs).get('issue_unit','tensor_FLOPs' if w.engine.name=='tensor' else 'unknown'),'lookup_supported':r.supported,'capacity_per_s':r.capacity_per_s,'capacity_unit':r.unit,'source':r.source,'fallback':r.fallback,'mapping_validation':dict(w.attrs).get('pricing_mapping','tensor_semantic_macro_candidate'),'lookup_is_not_semantic_or_cost_certification':True})
 semantic={'Options':opt.canonical(),'Context':ctx.canonical(),'architecture_hash':prov['architecture_sha256'],'loader_hash':sha(c500_profile.__file__),'configuration_hash':prov['configuration_sha256'],'profile_hash':prov['microbenchmark_sha256'],'parameters':prov['parameters'],'explicit_capacities':[],'auto_residency':'official auto1 fallback, not measured occupancy','bindings':bindings}
 return {'semantic':json.loads(json.dumps(semantic)),'provenance':{'Python':sys.executable,'python_version':sys.version,'dependency_versions':{name:importlib.metadata.version(name) for name in ('numpy','scipy','Cython','tilelang','tileops')},'loader_actual_path':str(Path(c500_profile.__file__).resolve()),'loader_sha256':sha(c500_profile.__file__),'canonical_loader_return':prov,'tilesight_actual_imports':modules},'no_service_time_calculated':True,'formal_prediction_allowed':False}
