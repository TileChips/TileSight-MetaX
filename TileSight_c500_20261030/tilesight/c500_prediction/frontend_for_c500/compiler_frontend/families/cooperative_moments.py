"""Archived mean/variance kernel, qualified as a two-pass moment algorithm."""
from dataclasses import replace
from .compiled import Assembly, DT
from .cooperative_variance import assemble
from ..moments_contract import validate_sources
from ..production_rules import Rule, RuleRegistry, SupportDomain, StructuralFeatures, TARGET, COMPILER, CatalogReceipt

RULE='m2.two_pass_mean_variance/1'

def extract(bundle):
    from ..parsers.static import UnsupportedSyntax
    try:
        data,f,native=validate_sources(bundle)
        by,t,m,h,ll,r=data
        f['std']=False
        a=Assembly(bundle,data)
        ir=assemble(a,f,native,moments=True)
    except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
        raise UnsupportedSyntax(type(ex).__name__+': '+str(ex)) from ex
    ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-two-pass-mean-variance/'+('1' if f['multi'] else '3'),rule_versions=(RULE if f['multi'] else RULE.replace('/1','/3'),))
    from ...execution_ir.validation import validate_ir
    validate_ir(ir)
    features=('exact_two_pass_mean_centered_square','actual_fp32_fdiv_n_minus_1','eight_source_tile_carries' if f['multi'] else 'single_source_tile','complete_native_allreduce_cfg','separate_mean_and_variance_outputs')
    dt=DT[f['dtype']];sig='two-pass-moments:'+dt+':'+str(f['columns'])
    refs=a.source_all()
    rule=Rule('m2.two_pass_mean_variance','1' if f['multi'] else '3','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),('fp32',),'two-pass FP32 mean, centered square sum, fdiv by N-1; both public outputs are separately converted','shared source staging, distinct row accumulators and actual workspace aliases retained','two 256-thread reductions per pass/tile; barrier/shuffle rounds are not multiplied by participants','private 16-value folds, true eight-tile serial domains and row carries are separate','exact compile macro owns native helper expansion once; no target latency or original-input claim',refs,'implemented')
    reg=RuleRegistry();reg.register(rule);matched=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family')
    return ir,CatalogReceipt('ts-c500.production-rules/3',matched,'cooperative_moments',features,(rule,),(),(),('historical welford label is not used as an algorithm claim','exact source is the two-pass mean/centered-square implementation','actual compiler values and target performance remain distinct'))

