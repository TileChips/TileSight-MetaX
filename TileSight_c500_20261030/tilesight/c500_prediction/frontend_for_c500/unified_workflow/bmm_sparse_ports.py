"""Opt-in sensitivity assumption: fixed uniform per-SM DDR/L2 ingress budgets.

This is not a measurement, compiler fact, or fitted bandwidth correction.
The architecture and all Program/cache/schedule inputs remain untouched.
"""
from dataclasses import replace
import math
RULE='c500.bmm.uniform-per-sm-ingress/1'
def apply(program,arch,options,context):
    if len(program.launches)!=1:raise ValueError('one BMM launch required')
    launch=program.launches[0];meta=dict(launch.metadata)
    if launch.name!='_bmm_main_kernel' or meta.get('model_hypothesis')!='c500.whole-tile-three-stage-pipeline/1':raise ValueError('source audited BMM pipeline required')
    if meta.get('bmm_source_mapping')!='rasterization2DRow10/1' or meta.get('bmm_operand_policy')!='source_separate_operand_groups/1':raise ValueError('source corrections required')
    if options.cache!='trace' or context.residency_overrides:raise ValueError('trace cache and original conservative residency required')
    if 'bmm_uniform_per_sm_ingress_v1' in context.label:raise ValueError('already applied')
    grid=launch.grid
    if not isinstance(grid,tuple)or len(grid)!=3 or not all(isinstance(x,int)and x>0 for x in grid):raise ValueError('positive physical 3D source grid required')
    sm=arch.sm_count
    if not isinstance(sm,int)or sm<=0:raise ValueError('positive architectural SM count required')
    count=math.prod(grid);active=min(sm,count);factor=active/sm
    util=dict(context.max_util)
    if util.get('ddr')!=1. or util.get('l2')!=1.:raise ValueError('original unit DDR/L2 utilization required')
    receipt={'rule':RULE,'model_hypothesis_not_compiler_fact_or_measurement':True,'physical_grid':grid,'physical_CTAs':count,'active_sms':active,'sm_count':sm,'factor':factor,'free_parameters':0,'unchanged_Program_architecture_cache_and_other_costs':True,'formula':'effective DDR/L2 bandwidth per active SM = original device_peak / total_SM_count, residency unchanged'}
    if factor==1.:return options,context,receipt
    # Two declared max_util fields express the assumption; no architecture replacement.
    values=tuple((k,v*factor if k in('ddr','l2')else v)for k,v in context.max_util)
    return options,replace(context,max_util=values,label=context.label+';bmm_uniform_per_sm_ingress_v1'),receipt
