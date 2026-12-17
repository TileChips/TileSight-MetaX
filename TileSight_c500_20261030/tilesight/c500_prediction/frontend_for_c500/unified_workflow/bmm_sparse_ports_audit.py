"""Independent full-configuration restoration, without importing the policy module."""
import copy
from dataclasses import asdict
from tilesight import program_to_snapshot
RULE='c500.bmm.uniform-per-sm-ingress/1'
def audit(program,before_program,arch,options,context,old_options,old_context):
    if program_to_snapshot(program)!=program_to_snapshot(before_program):raise ValueError('Program/work/schedule changed')
    if asdict(options)!=asdict(old_options):raise ValueError('Options changed')
    n=asdict(context);o=asdict(old_context);launch=program.launches[0]
    if launch.name!='_bmm_main_kernel':raise ValueError('wrong core')
    grid=launch.grid;ctas=1
    for size in grid:ctas*=size
    active=min(ctas,arch.sm_count);ratio=active/arch.sm_count
    expected=copy.deepcopy(o)
    if ratio<1:
        expected['max_util']=tuple((k,v*ratio if k in('ddr','l2')else v)for k,v in expected['max_util']);expected['label']+=';bmm_uniform_per_sm_ingress_v1'
    if n!=expected:raise ValueError('unexplained Context change')
    return {'status':'pass','full_Program_and_Options_equal':True,'only_two_declared_context_util_fields_and_label_changed':True,'derived_ratio':ratio,'same_full_config_at_all_SM_active':ratio==1.,'no_independent_physical_cap_certification':True}
