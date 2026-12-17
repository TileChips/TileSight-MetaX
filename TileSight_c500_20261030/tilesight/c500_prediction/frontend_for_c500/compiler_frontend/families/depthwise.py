"""Evidence-selected scalar depthwise window with true masks and FP32 carry."""
import json
from dataclasses import replace
from .compiled import Assembly,c,s,e,DT,SIZE
from ..depthwise_contract import model,RULE,VERSION
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import Alignment,Dependency,Unknown
from ...execution_ir.validation import validate_ir


def coordinates():
    linear=e('add',s('bx'),e('mul',s('by'),c(25)))
    panel=e('floordiv',linear,c(50));offset=e('mod',linear,c(50))
    col=e('floordiv',offset,c(2))
    x=e('select',e('eq',e('mod',panel,c(2)),c(1),dtype='bool'),e('sub',c(24),col),col)
    y=e('add',e('mod',offset,c(2)),e('mul',panel,c(2)))
    index=e('add',e('mul',x,c(128)),s('tx'))
    ih=e('sub',e('add',e('floordiv',index,c(56)),s('kh')),c(1))
    iw=e('sub',e('add',e('mod',index,c(56)),s('kw')),c(1))
    valid=e('and',e('lt',index,c(3136),dtype='bool'),e('and',e('ge',ih,c(0),dtype='bool'),e('and',e('lt',ih,c(56),dtype='bool'),e('and',e('ge',iw,c(0),dtype='bool'),e('lt',iw,c(56),dtype='bool'),dtype='bool'),dtype='bool'),dtype='bool'),dtype='bool')
    return index,y,ih,iw,valid


def extract(bundle):
    data,p=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data);dt=DT[p['dtype']]
    a.buffer('out_flat',(1,32,3136),dt,'global','kernel_output_view',a.src('tir','out_flat data=out.data')+a.src('host','out_flat=out_handle.data'))
    out=a.buf('out_flat');a.buffers[a.buffers.index(out)]=replace(out,alias_of='out',byte_offset=c(0))
    for ident,dtype in [('input_word',dt),('weight_word',dt),('input_f32','fp32'),('weight_f32','fp32'),('product','fp32'),('output_word',dt)]:a.buffer(ident,(1,),dtype,'private')
    a.sym('kh','i64','root','loop');a.sym('kw','i64','root','loop');a.sym('sum_carry','fp32','root','loop_carried')
    a.domain('kh_domain','root','serial','kh',3,'kernel_height','three ordered source window rows')
    a.domain('kw_domain','root','serial','kw',3,'kernel_width','three ordered source window columns')
    normal=('threads',);serial=('threads','kh_domain','kw_domain')
    idx,ch,ih,iw,valid=coordinates()
    init=a.math('initialize_sum',c(0.0,'fp32'),(),('out_local',),domains=normal,role='T.fill zero, once per output-owning thread')
    zero=a.math('padding_zero',c(0.0,'fp32'),(),('product',),domains=serial,role='canonical false arm of source select; replaced on valid taps')
    rx=a.move('read_input','x','input_word',SIZE[dt],serial,source_indices=(c(0),ch,ih,iw),role='only valid source taps issue a load')
    rw=a.move('read_weight','weight','weight_word',SIZE[dt],serial,source_indices=(ch,c(0),s('kh'),s('kw')),role='depthwise channel-local weight, no channel reduction')
    cx=a.math('promote_input',e('cast',a.load('input_word'),dtype='fp32'),('input_word',),('input_f32',),domains=serial)
    cw=a.math('promote_weight',e('cast',a.load('weight_word'),dtype='fp32'),('weight_word',),('weight_f32',),domains=serial)
    mul=a.math('multiply_tap',e('mul',a.load('input_f32'),a.load('weight_f32'),dtype='fp32'),('input_f32','weight_f32'),('product',),domains=serial,role='FP32 product, LLVM contract flag retained separately')
    guard=a.node('valid_tap','if',children=(rx,rw,cx,cw,mul),condition=valid,semantic_role='source conditional tap; false branch is zero and performs no memory read')
    add=a.math('accumulate',e('add',a.load('out_local'),a.load('product'),dtype='fp32'),('out_local','product'),('out_local',),domains=serial,role='nine ordered FP32 carry updates including zero padding')
    kw=a.node('window_width','for',children=(zero,guard,add),domain='kw_domain')
    kh=a.node('window_height','for',children=(kw,),domain='kh_domain')
    cast=a.math('round_output',e('cast',a.load('out_local'),dtype=dt),('out_local',),('output_word',),domains=normal)
    store=a.move('store_output','output_word','out_flat',SIZE[dt],normal,source_indices=(c(0),),dest_indices=(c(0),ch,idx))
    final=a.node('valid_output','if',children=(cast,store),condition=e('lt',idx,c(3136),dtype='bool'),semantic_role='last CTA has only 64 spatial outputs')
    root=a.node('thread_region','parallel',children=(init,kh,final),domain='threads')
    conditional={rx,rw,cx,cw,mul,cast,store}
    for i,n in enumerate(a.nodes):
        if n.id in conditional:a.nodes[i]=replace(n,work=replace(n.work,actual_executions=Unknown('active lanes and padded taps vary across physical CTA coordinates','IR retains exact predicate; Program uses the registered full-bound work-path projection, not an actual-count claim')))
    for ident,loop in [('row_carry',kh),('column_carry',kw)]:a.deps.append(Dependency(ident,'carry',add,add,'sum_carry',loop,1,a.source_all()))
    a.links.extend((
        Alignment('host_output_view','host_bound',a.src('tir','out_flat.data=out.data')+a.src('host','public handle2 -> out_flat data; ndim/dtype/shape/strides/offset guards'),(store,),'public out remains a separate output allocation; out_flat is the same zero-offset backing and a rank-three contiguous view'),
        Alignment('native_swizzle','lowered',a.src('tl_swizzle_header','rasterization2DRow<2>')+a.source_all(),tuple(n.id for n in a.nodes),json.dumps({'physical_grid':[25,32,1],'panel_width':2,'logical_grid':[25,32,1],'index_space':'physical bx/by; every memory coordinate uses the explicit row-rasterization expression','bijection':True},sort_keys=True)),
        Alignment('closed_compiler_graph','qualified_macro',a.source_all(),tuple(n.id for n in a.nodes),'complete typed LLVM graph and C statement contract; source loop and FP32 conditional product/carry preserved; native loop is unrolled, source layers add no duplicate work'),
    ))
    ir=a.finish((root,),'depthwise_3x3_scalar');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=VERSION,rule_versions=(RULE,));validate_ir(ir)
    features=('single_core','typed_host_data_root','depthwise_3x3','fp32_accumulate','masked_window','rasterization2DRow2','complete_native_graph')
    signature='depthwise3x3:'+p['dtype']+':1x32x56x56'
    refs=a.source_all()+a.src('host','public ABI')+a.src('conv_impl','GroupConv2dKernel.forward')+a.src('conv_common','_launch')+a.src('tl_swizzle_header','rasterization2DRow<2>')
    rule=Rule('m2.depthwise_3x3_scalar','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('thread',),features),(dt,),(dt,),'ordered FP32 product and sum across a 3x3 depthwise window, true zero padding and storage cast','explicit physical-to-logical rasterized CTA mapping and host out-handle contiguous output view','no shared memory or synchronization; input/weight reads conditional on retained spatial bounds','128 participating threads, three serial rows and columns; two carry dependencies; tail output guard retained','registered source-scalar full-bound work-path projection; no target timing; address arithmetic and physical issued traffic not certified',refs,'implemented')
    registry=RuleRegistry();registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'thread',features,refs),'family')
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'depthwise_3x3_scalar',features,(rule,),(),(),('full-bound masks project inactive lanes/taps in official Program; IR retains exact execution conditions','source FP32 order retained; LLVM contract/rounding CSR retained in native evidence, final ISA/FTZ or FMA contraction not certified','original parameters only; no prediction or original-tensor replay'))
