"""Compiled BatchNorm inference: guarded channel setup plus streamed affine map."""
import json
import re
from dataclasses import replace

from .compiled import Assembly, c, s, e, DT, need
from ..batch_norm_infer_contract import validate_sources
from ..batch_norm_native_facts import partition as native_partition
from ..production_rules import (CatalogReceipt, IntrinsicReceipt, COMPILER,
                                TARGET, TYPE_RE, SIGNATURES)
from ..rules import Rule, RuleRegistry, SupportDomain, StructuralFeatures
from ..parsers.static import split_args, UnsupportedSyntax
from ..parsers.value_work import RULES as VALUE_RULES
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE = 'm2.batch_norm_inference/1'
EPSILON = 1.0000000000000001e-05


def _attach_native(a, node_id, work, mathematical=None):
    index = next(i for i,n in enumerate(a.nodes) if n.id == node_id)
    node = a.nodes[index]
    if not work:
        raise UnsupportedSyntax('BatchNorm phase has no independently partitioned native value work: '+node_id)
    execution = ';'.join(sorted({v.execution_dtype for v in work}))
    pricing = ';'.join(sorted({v.pricing_dtype for v in work}))
    a.nodes[index] = replace(node, primitive_work=tuple(work),
        types=MathTypes(mathematical or node.expression.dtype,
                        a.buf(node.buffer_writes[0]).storage_dtype,
                        'complete typed native SSA retained; unique phase partition in PrimitiveWork',
                        execution, pricing,
                        'source mathematics and target storage conversion retained separately'))


def _emit(a, data, f):
    by,t,m,h,ll,resources=data
    channels=f['channels'];dt=DT[f['dtype']];tile_count=f['tile_iterations'];vector=f['values_per_thread']
    partition=native_partition(by,ll,channels,vector,tile_count)
    allrefs=a.source_all()+a.src('generated','actual generated source')
    # Source and lowering temporaries have explicit lifetime and are logical
    # registers; they are not promoted to physical register-allocation claims.
    for name,kind in (('weight_channel','weight'),('variance_channel','variance'),
                      ('bias_channel','bias'),('mean_channel','mean'),
                      ('scale_register','scale'),
                      ('shift_register','shift'),('tile_scale','per-k shared scalar load'),
                      ('tile_shift','per-k shared scalar load')):
        a.buffer(name,(1,),'fp32','private',sources=allrefs+a.src('compile_input','logical '+kind+' scalar'))
    a.buffer('channel_guard_value',(1,),'bool','private',sources=allrefs+a.src('llvm','channel guard predicate result'))

    a.domain('channel_lanes','root','vector','tx',channels,'threadIdx.x where tx<channels',
             'exactly C active channel lanes, proved by the retained guard')
    guard_eval=a.math('evaluate_channel_guard',e('lt',s('tx'),c(channels),dtype='bool'),(),
                      ('channel_guard_value',),domains=('threads',),dest_indices=(c(0),),
                      role='native integer comparison controlling the channel initialization branch; predicate cost is one per thread')
    _attach_native(a,guard_eval,partition['guard'])
    init_scope=a.scope('channel_init_scope','root','loop')
    a.sym('c','i64',init_scope,'loop')
    a.domain('channel_init','channel_init_scope','serial','c',1,'source_channel_setup','TIR range(1)')
    ch=e('add',e('mul',s('c'),c(256)),s('tx'))
    guard=a.load('channel_guard_value')
    sc=e('div',a.load('weight_channel'),
         e('sqrt',e('add',a.load('variance_channel'),c(EPSILON,'fp32'),dtype='fp32'),dtype='fp32'),
         dtype='fp32')
    shift_expr=e('sub',a.load('bias_channel'),
                 e('mul',a.load('mean_channel'),
                   e('div',a.load('weight_channel'),
                     e('sqrt',e('add',a.load('variance_channel'),c(EPSILON,'fp32'),dtype='fp32'),dtype='fp32'),
                     dtype='fp32'),dtype='fp32'),dtype='fp32')
    init=[]
    init.append(a.move('load_weight_channel','weight','weight_channel',4,('channel_lanes',),scope=init_scope,
                       source_indices=(ch,),dest_indices=(c(0),),role='one FP32 weight per active channel thread'))
    init.append(a.move('load_running_variance','running_var','variance_channel',4,('channel_lanes',),scope=init_scope,
                       source_indices=(ch,),dest_indices=(c(0),),role='one FP32 variance per active channel thread'))
    scale_id=a.math('compute_shared_scale',sc,('weight_channel','variance_channel'),('scale_register',),
                    domains=('channel_lanes',),scope=init_scope,dest_indices=(c(0),),
                    role='source scale = weight/sqrt(variance+eps); compiler graph macro and fixed native work owned once')
    _attach_native(a,scale_id,partition['scale'])
    init.append(scale_id)
    init.append(a.move('store_shared_scale','scale_register','scale',4,('channel_lanes',),scope=init_scope,
                       source_indices=(c(0),),dest_indices=(ch,),role='write shared scale[ch]'))
    init.append(a.move('load_bias_channel','bias','bias_channel',4,('channel_lanes',),scope=init_scope,
                       source_indices=(ch,),dest_indices=(c(0),),role='one FP32 bias per active channel thread'))
    init.append(a.move('load_running_mean','running_mean','mean_channel',4,('channel_lanes',),scope=init_scope,
                       source_indices=(ch,),dest_indices=(c(0),),role='one FP32 running mean per active channel thread'))
    shift_id=a.math('compute_shared_shift',shift_expr,('bias_channel','mean_channel','weight_channel','variance_channel'),('shift_register',),
                    domains=('channel_lanes',),scope=init_scope,dest_indices=(c(0),),
                    role='source shift = bias - running_mean * scale; unique native multiply/subtract work')
    _attach_native(a,shift_id,partition['shift'])
    init.append(shift_id)
    init.append(a.move('store_shared_shift','shift_register','shift',4,('channel_lanes',),scope=init_scope,
                       source_indices=(c(0),),dest_indices=(ch,),role='write shared shift[ch]'))
    guard_node=a.node('active_channel_setup','if',init_scope,children=tuple(init),condition=guard,
                      buffer_reads=('channel_guard_value',),
                      semantic_role='retained source/C predicate; exactly C of 256 tx execute channel initialization')
    setup=a.node('channel_init_loop','for',init_scope,children=(guard_node,),domain='channel_init')

    barrier=next(i for fn in ll['reachable'] for i in fn['instructions'] if 'llvm.mxc.barrier' in i['callees'])
    # Assembly.sync's fourth positional fields are domains/scope; supply the
    # exact LLVM barrier site while preserving one round per CTA (not 256).
    sync=a.sync('shared_parameters_ready',barrier['line'],(), 'root')

    tile_scope=a.scope('tile_loop_scope','root','loop')
    a.sym('k','i64',tile_scope,'loop')
    a.domain('tile_k',tile_scope,'serial','k',tile_count,'source_k','two ordered 1024-element CTA tiles')
    value_scope=a.scope('output_value_scope',tile_scope,'loop')
    a.sym('i','i64',value_scope,'loop')
    a.domain('output_values',value_scope,'serial','i',vector,'source_scalar_output_loop','four ordered scalar affine outputs per thread/tile')
    base=e('add',e('mul',s('bx'),c(2048)),e('mul',e('add',e('mul',s('k'),c(256)),s('tx')),c(vector)))
    complete=e('le',e('add',base,c(vector)),c(f['elements']),dtype='bool')
    channel=e('mod',e('floordiv',base,c(1024)),c(channels))
    tile_body=[]
    tile_body.append(a.move('load_input_vector','x','v',vector*2,('threads','tile_k'),tile_scope,
                            source_indices=(base,),dest_indices=(c(0),),
                            role='one uint2 / 8-byte input vector per thread per serial k tile'))
    # The actual LLVM reuses each shared scalar once per thread and k iteration;
    # the source-level four scalar references remain attached in the alignment.
    tile_body.append(a.move('load_tile_scale','scale','tile_scale',4,('threads','tile_k'),tile_scope,
                            source_indices=(channel,),dest_indices=(c(0),),
                            role='one logical shared scalar address per thread/tile; CTA broadcast not assumed'))
    tile_body.append(a.move('load_tile_shift','shift','tile_shift',4,('threads','tile_k'),tile_scope,
                            source_indices=(channel,),dest_indices=(c(0),),
                            role='one logical shared scalar address per thread/tile; CTA broadcast not assumed'))
    out_expr=e('cast',e('add',
        e('mul',e('cast',a.load('v',(s('i'),)),dtype='fp32'),a.load('tile_scale'),dtype='fp32'),
        a.load('tile_shift'),dtype='fp32'),dtype=dt)
    output_id=a.math('apply_affine_value',out_expr,('v','tile_scale','tile_shift'),('o',),
                     domains=('threads','tile_k','output_values'),scope=value_scope,
                     dest_indices=(s('i'),),
                     role='FP32 input promote, scale multiply, shift add, then one real storage codec per scalar')
    _attach_native(a,output_id,partition['output'],mathematical='fp32')
    value_loop=a.node('output_value_loop','for',value_scope,children=(output_id,),domain='output_values')
    tile_body.append(value_loop)
    tile_body.append(a.move('store_output_vector','o','y',vector*2,('threads','tile_k'),tile_scope,
                            source_indices=(c(0),),dest_indices=(base,),
                            role='one uint2 / 8-byte output vector per thread per serial k tile'))
    full_tile=a.node('full_tile_guard','if',tile_scope,children=tuple(tile_body),condition=complete,
                     semantic_role='all original CTAs/threads satisfy base+4<=elements; TIR tail branch is proved unreachable for recorded launch')
    tile_loop=a.node('tile_loop','for',tile_scope,children=(full_tile,),domain='tile_k')
    roots=(guard_eval,setup,sync,tile_loop)
    root=a.node('thread_region','parallel',children=roots,domain='threads')
    a.links.extend((
        Alignment('batch_norm_public_flatten_binding','host_bound',
            a.src('inputs','/tensors/x')+a.src('wrapper_operator_leaf','BatchNormFwdOp.forward')+
            a.src('wrapper_kernel_leaf','BatchNormFwdInferKernel.forward'),
            ('load_input_vector','store_output_vector'),json.dumps({'public_x_shape':f['original_public_shape'],'core_elements':f['elements'],
             'public_y_shape':'same as x by frozen wrapper return','view':'contiguous x.reshape(-1) and y.reshape(x.shape)',
             'host_bindings':h['bindings']},sort_keys=True)),
        Alignment('batch_norm_channel_guard_lowering','lowered',
            a.src('tir','for c in range(1), if ch<channels')+a.src('compile_input','if threadIdx.x<channels')+
            a.src('llvm','entry -> if.then -> if.end'),
            ('channel_init_loop','active_channel_setup','compute_shared_scale','compute_shared_shift'),
            'TIR c range(1) and ch=c*256+tx map to actual C tx<C guard; LLVM places all channel initialization in the guard block; channel_lanes extent C counts only active tx.'),
        Alignment('batch_norm_source_shift_recalculation','multi_source_normalization',
            a.src('tir','shift[ch]=bias[ch]-running_mean[ch]*sc')+
            a.src('compile_input','shift[ch]=bias[ch]-running_mean[ch]*(weight[ch]/sqrtf(var[ch]+eps))')+
            a.src('llvm','one sqrt result, two fdiv sites, native typed SSA'),
            ('compute_shared_scale','compute_shared_shift'),
            'TIR reuses sc; compile-input spells out the quotient again. IR preserves the repeated quotient in the shift expression; the shared sqrt/helper SSA subgraph is owned once by the scale phase, while shift owns its unique fdiv and consumer.'),
        Alignment('batch_norm_full_tile_relation','proved_optimization',
            a.src('tir','base+4<=elements and scalar tail branch')+a.src('compile_input','one unconditional uint2 load/store per k')+
            a.src('actual_config','grid=256 block=256 num_per_thread=4'),
            ('full_tile_guard','load_input_vector','store_output_vector'),
            'For bx<256,k<2,tx<256, base=bx*2048+(k*256+tx)*4. Hence base+4<=524288 for all participants; compiler-eliminated tail is unreachable in this original launch.'),
        Alignment('batch_norm_serial_tile_and_value_domains','unrolled',
            a.src('tir','k range(2), i range(4), vectorized load/store(4)')+
            a.src('compile_input','k loop and scalar i loop over vector values')+
            a.src('llvm','two native k residues; four output values per residue'),
            ('tile_loop','output_value_loop','apply_affine_value'),
            'Serial k=2 and serial i=4 are separate. The 4-wide memory vector is already represented by 8-byte moves; it is not multiplied a second time into the math domain.'),
        Alignment('batch_norm_native_phase_partition','multi_source_normalization',
            a.src('llvm','complete native function; block-labeled unique value instruction IDs')+
            a.src('compile_input','guarded channel setup and post-barrier output loop'),
            ('compute_shared_scale','compute_shared_shift','apply_affine_value'),
            partition['scope']+'; source/IR expressions are structural semantics, PrimitiveWork is the sole native value cost owner.'),
    ))
    ir=a.finish((root,),'batch_norm_inference')
    ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-batch-norm-inference/1',
               rule_versions=(RULE,))
    validate_ir(ir)
    features=('one_core','NCHW_flat_public_view','shared_channel_affine','guarded_channel_threads',
              'one_CTA_barrier','two_serial_tiles','four_serial_values_per_tile','full_vector_coverage',
              'closed_target_intrinsics','unique_native_phase_partition')
    signature='batch-norm-inference:'+dt+':C'+str(channels)+':T256:V4'
    refs=(a.src('tir','full typed PrimFunc'),a.src('compile_input','actual MACA core'),
          a.src('generated','generated MACA source'),a.src('llvm','complete reachable core graph'),
          a.src('host','packed public/core binding'),a.src('actual_config','resolved launch and resource record'),
          a.src('inputs','original public tensor metadata'),a.src('wrapper_operator_leaf','public operator forward'),
          a.src('wrapper_kernel_leaf','flatten/core/output wrapper'))
    family_rule=Rule('m2.batch_norm_inference','1','family',
        SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('CTA','threadIdx.x','serial-k','serial-i'),features),
        ('fp32-parameters',dt),(dt,),
        'channel scale=weight/sqrt(running_var+eps); shift=bias-running_mean*scale; output=round_fp32(fp32(x)*shared_scale+shared_shift)',
        'five distinct read-only public roots; flat x/y kernel views alias exact original contiguous NCHW tensors; shared scale/shift occupy disjoint aligned ranges; vector global reads/writes and per-tile shared scalar addresses retained',
        '256-thread CTA; exactly C active channel setup threads; one CTA barrier; all 256 threads execute two ordered tiles with four scalar output recurrences per tile',
        'channel setup once per active channel thread and per CTA; output native sites normalized by exact two-tile x four-value domain; no duplicate source/native charge',
        'LLVM registered native scalar/SFU value-equivalent counts plus logical issued-byte flow; fixed M2 policy, no timing input',
        refs,'implemented')
    registry=RuleRegistry();registry.register(family_rule)
    matched=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'CTA',features,refs),'family')
    declarations={}
    for line in by['llvm'].payload.splitlines():
        found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
        if found:
            declarations[found[2]]=(re.findall(TYPE_RE,found[1])[-1],
                                     tuple(re.match(TYPE_RE,x).group(0) for x in split_args(found[3]) if re.match(TYPE_RE,x)))
    used=sorted({cal for fn in ll['reachable'] for ins in fn['instructions'] for cal in ins['callees']})
    intrinsics=[];intrinsic_rules=[]
    for symbol in used:
        callsites=[ins for fn in ll['reachable'] for ins in fn['instructions'] if symbol in ins['callees']]
        if symbol in VALUE_RULES:
            registered=VALUE_RULES[symbol];ret=registered['returns'];args=tuple(registered['arguments'])
            semantics=registered['semantics'];side=registered['memory_sync'];count=registered['count'];cover=registered['coverage']
        else:
            ret,args=SIGNATURES.get(symbol,(None,None))
            if declarations.get(symbol)!=(ret,args):raise UnsupportedSyntax('unregistered BatchNorm target intrinsic signature '+symbol)
            if symbol=='llvm.mxc.barrier':
                semantics='CTA shared-memory ordering barrier';side='synchronizes all 256 threads and shared writes';count='one CTA barrier round, never multiplied by participating threads';cover='owned only by shared_parameters_ready Sync node'
            else:
                semantics='launch coordinate intrinsic';side='returns block/thread coordinate';count='address-domain fact, not scalar compute work';cover='coordinate and address expressions retained in IR'
        locations=tuple(a.src('llvm',ins['line'])[0] for ins in callsites)
        intrinsics.append(IntrinsicReceipt(symbol,ret,args,tuple(ins['id'] for ins in callsites),semantics,side,count,cover,locations))
        intrinsic_rule=Rule('m2.batch_norm_inference.'+symbol,'1','intrinsic',
            SupportDomain(TARGET,(COMPILER,),(symbol,),(dt,),('CTA',),('typed_signature','closed_batch_norm_core')),
            args or ('void',),(ret,),semantics,side,
            side if symbol=='llvm.mxc.barrier' else 'no implicit synchronization; address/value ownership is explicit in IR',
            count,'unique native value work, or address/sync facts excluded from math charge',
            locations,'implemented',macro_group=symbol,representation='expanded')
        registry.register(intrinsic_rule)
        intrinsic_rules.append(intrinsic_rule)
    receipt=CatalogReceipt('ts-c500.production-rules/3',matched,'batch_norm_inference',features,
        (family_rule,),tuple(intrinsic_rules),tuple(intrinsics),
        ('complete typed TIR/C/LLVM graph contract; no name-only helper acceptance',
         'input/output views proven from frozen wrapper AST and actual host slot order',
         'logical shared reads do not claim physical bank/broadcast timing',
         'all native math/codec sites have exactly one phase owner; barrier is one CTA round',
         'no archived input values, output latency, old prediction or APE used'))
    return ir,receipt


def extract(bundle):
    try:
        data,f=validate_sources(bundle)
        a=Assembly(bundle,data)
        return _emit(a,data,f)
    except UnsupportedSyntax:
        raise
    except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
        raise UnsupportedSyntax('batch_norm_inference structural adapter: '+str(ex)) from ex
