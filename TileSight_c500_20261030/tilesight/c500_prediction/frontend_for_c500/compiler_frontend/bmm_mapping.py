"""Source-only full-grid BMM rasterization plan and independent audit."""
import hashlib,math,copy,json
from tilesight import program_to_snapshot
from .bmm_audit import SWIZZLE_SHA256,_swizzle_pair

def plan(ir,source,helper):
 if hashlib.sha256(helper).hexdigest()!=SWIZZLE_SHA256 or 'tl::rasterization2DRow<10>()'not in source:raise ValueError('pinned source helper10 required')
 if len(ir.stages)!=1 or ir.stages[0].symbol!='_bmm_main_kernel':raise ValueError('one original BMM required')
 gx,gy,gz=(v.value for v in ir.stages[0].grid);coordinates=[]
 for z in range(gz):
  for y in range(gy):
   for x in range(gx):
    serial=x+y*gx;panel,offset=divmod(serial,10*gx);height=min(10,gy-panel*10);col=offset//height
    if panel%2:col=gx-1-col
    coordinates.append([z,panel*10+offset%height,col])
 return {'schema':'c500.bmm.source-rasterization/1','case':ir.case_id,'grid':[gx,gy,gz],'coordinates':coordinates,'helper_sha256':SWIZZLE_SHA256,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'source_fact':'logical blockIdx = rasterization2DRow10(physical blockIdx); physical x-fast then y then batch z','k_identity':'existing initial K0 and next loop i -> K i+1; all access fields unchanged','cost_changes':False}

def audit(ir,source,helper,p,original,candidate):
 if p['source_sha256']!=hashlib.sha256(source.encode()).hexdigest()or p['helper_sha256']!=hashlib.sha256(helper).hexdigest()or p['helper_sha256']!=SWIZZLE_SHA256:raise ValueError('source identity mismatch')
 gx,gy,gz=(v.value for v in ir.stages[0].grid);expected=[]
 for z in range(gz):
  for y in range(gy):
   for x in range(gx):
    sx,sy=_swizzle_pair(x,y,gx,gy,10);expected.append([z,sy,sx])
 if p['grid']!=[gx,gy,gz]or p['coordinates']!=expected or len({tuple(c)for c in expected})!=gx*gy*gz:raise ValueError('full grid/batch mapping mismatch')
 # Per-batch bijection, including the short final panel and odd-panel reversal.
 for z in range(gz):
  if {tuple(c[1:])for c in expected if c[0]==z}!={(y,x)for y in range(gy)for x in range(gx)}:raise ValueError('batch mapping not bijective')
 old=program_to_snapshot(original);new=copy.deepcopy(program_to_snapshot(candidate));l=new['launches'][0];original_l=old['launches'][0]
 if l['grid']!=[gx,gy,gz]or l['dispatch_order']['order']!=expected or l['dispatch_order']['label']!='source_rasterization2DRow10':raise ValueError('Program mapping mismatch')
 if l['metadata'].pop('bmm_source_mapping',None)!='rasterization2DRow10/1':raise ValueError('mapping selection missing')
 l['grid']=original_l['grid'];l['dispatch_order']=original_l['dispatch_order']
 if new!=old:raise ValueError('unexpected nonmapping Program change')
 if [(s.path,s.chain,s.op)for s in original.op_sites()]!=[(s.path,s.chain,s.op)for s in candidate.op_sites()]:raise ValueError('original work/access/loop/sync changed')
 ids={s.op.op_id:s.op for s in candidate.op_sites()};wanted={'load_matrix_a_initial':('bz','by'),'load_matrix_a_next':('bz','by','k_loop'),'load_matrix_b_initial':('bz','bx'),'load_matrix_b_next':('bz','bx','k_loop'),'store_matrix':('bz','by','bx')}
 for name,axes in wanted.items():
  a=ids[name].access
  if a is None or a.index_map.work_axes!=axes:raise ValueError('batch or initial/next K identity lost')
 s1=gx==1
 if s1 and candidate.launches[0].instance_coordinates()!=original.launches[0].instance_coordinates():raise ValueError('s1 mapping not equivalent')
 return {'status':'pass','full_grid_CTAs':gx*gy*gz,'per_batch_bijection':True,'s1_equivalent':s1,'all_nonmapping_fields_and_op_paths_unchanged':True,'initial_next_K_keys_unchanged':True,'helper_source_sha256':SWIZZLE_SHA256,'actual_dispatch_order_is_compiler_projection_not_hardware_dispatch_certification':True}
