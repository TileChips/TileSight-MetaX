"""Evidence-driven register-copy family. No operator/case-name dispatch."""
from dataclasses import replace
import json,math,re
from .compiled import Assembly,c,s,e,SIZE,DT,CT
from ..parsers.pointwise import model,expression,SIZES,TYPES
from ..parsers.value_work import demands,target_registry,result_representation
from ..parsers.static import UnsupportedSyntax,call,name,literal
from ..production_rules import CatalogReceipt,IntrinsicReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

RULE='m2.register_copy_value/3'

def extract(bundle):
    data,shape=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data)
    # Actual source private arrays absent from high-level TIR remain explicit
    # source-stage allocations. They are not a claim of physical registers.
    for item in m['private_arrays']:
        if not any(b.id==item['buffer'] for b in a.buffers):a.buffer(item['buffer'],(item['elements'],),CT[item['ctype']],'private',sources=a.src('compile_input',item['line']))
    lanes=shape['lanes'];a.sym('lane','i64','root','lane');a.domain('lanes','root','vector','lane',lanes,'native_output_lanes','per-thread logical values; vector width and thread participation separate')
    base=e('add',e('mul',s('bx'),c(m['threads']*lanes)),e('mul',s('tx'),c(lanes)))
    body=[];outputs=[]
    for ordinal,(src,dst,line) in enumerate(shape['edges']):
        global_input=a.buf(src).space=='global';size=SIZES[a.buf(src).storage_dtype]
        ident=a.move('copy_'+str(ordinal),src,dst,lanes*size,('threads',),source_indices=(base,) if global_input else None,dest_indices=None if global_input else (base,),role='actual dense thread-private vector copy; static bijection audit required')
        a.nodes[-1]=replace(a.nodes[-1],sources=a.src('tir',line)+a.src('compile_input','global/private vector copy')+a.src('llvm','actual core transfer closure'))
        (body if global_input else outputs).append(ident)
    store=shape['store'];target=name(store.targets[0].value);private={k:b for k,b in t['buffers'].items() if b['scope']!='global'};expr=expression(store.value,private,shape['bindings'],a.buf(target).storage_dtype)
    if expr.dtype!=a.buf(target).storage_dtype:expr=Expr('cast',a.buf(target).storage_dtype,(expr,))
    reads=[]
    def collect(x):
        if x.op=='load' and x.buffer not in reads:reads.append(x.buffer)
        for y in x.args:collect(y)
    collect(expr);work,coverage=demands(by,ll,lanes)
    ident=a.math('scalar_value',expr,reads,(target,),domains=('threads','lanes'),dest_indices=(s('lane'),),role='source typed value expression; independently counted lowered primitives own all cost')
    a.nodes[-1]=replace(a.nodes[-1],primitive_work=work,sources=a.src('tir',store.lineno)+a.src('compile_input','per-thread source math')+tuple(src for w in work for src in w.source_instructions),types=MathTypes(expr.dtype,a.buf(target).storage_dtype,'retained typed native SSA; primitives record execution types',';'.join(sorted({x.execution_dtype for x in work})),';'.join(sorted({x.pricing_dtype for x in work})),'source typed casts and ordered selects; device bit behavior only where separately audited'))
    body.append(a.node('scalar_lanes','vector',children=(ident,),domain='lanes'));body.extend(outputs);root=a.node('thread_region','parallel',children=tuple(body),domain='threads')
    ir=a.finish((root,),'register_copy_value')
    ir=replace(ir,native_functions=tuple(replace(f,instructions=tuple(replace(i,representation_type=result_representation(next(x for z in ll['reachable'] if z['symbol']==f.symbol for x in z['instructions'] if x['id']==i.id))) for i in f.instructions)) for f in ir.native_functions),schema=VERSION,frontend_version='compiled-register-value-frontend/3',rule_versions=(RULE,))
    align=Alignment('native_value_unique_ownership','expanded',a.source_all(),(ident,),json.dumps(coverage,sort_keys=True));binding=Alignment('frozen_public_binding','host_bound',a.src('host','public/kernel ABI')+a.src('inputs','/tensors'),tuple(n.id for n in ir.nodes),json.dumps(shape['binding_proof'],sort_keys=True))
    ir=replace(ir,alignments=ir.alignments+(align,binding));validate_ir(ir)
    evidence=a.source_all();features=('one_compiled_core','register_copies','one_scalar_store','source_thread_lane_bijection','closed_typed_native_values','actual_launch')
    dtype='+'.join(sorted({b.storage_dtype for b in ir.buffers if b.space=='global'}));signature='register-copy:'+str(len(shape['input_order']))+'->1'
    registry=RuleRegistry();rule=Rule('m2.register_copy_value','3','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dtype,),('cta',),features),tuple(a.buf(k).storage_dtype for k in shape['input_order']),(a.buf(target).storage_dtype,),'typed source scalar expression including ordered condition/casts; true lowered precision in primitive work','source global/private/global copies with exact thread/lane coverage; public flatten binding separately proved','no source/native barrier; unknown native branch activity retains explicit envelope','native value instruction lanes per thread divided by output lanes; multiply active domains once','scalar or SFU instruction equivalent',evidence,'implemented')
    registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dtype,'cta',features,evidence),'family')
    intrinsic=[];irules=[]
    for raw in target_registry(by,ll):
        symbol=raw['symbol'];sites=[i for f in ll['reachable'] for i in f['instructions'] if symbol in i['callees']];refs=tuple(a.src('llvm',i['line'])[0] for i in sites)
        irule=Rule('m2.value.'+symbol,'1','intrinsic',SupportDomain(TARGET,(COMPILER,),(symbol,),(dtype,),('cta',),('typed_signature','source_known_scalar_family')),tuple(raw['arguments']) or ('void',),(raw['returns'],),raw['semantics'],raw['memory_sync'],raw['memory_sync'],raw['count'],'nominal lane/scalar instruction equivalents',refs,'implemented',macro_group=symbol,representation='expanded');irules.append(irule)
        intrinsic.append(IntrinsicReceipt(symbol,raw['returns'],tuple(raw['arguments']),tuple(i['id'] for i in sites),raw['semantics'],raw['memory_sync'],raw['count'],raw['coverage'],refs))
    receipt=CatalogReceipt('ts-c500.production-rules/3',match,'register_copy_value',features,(rule,),tuple(irules),tuple(intrinsic),('independent spatial closure is required before value probes/build; extraction alone is not evidence acceptance','source typed math is value semantics, not another work count','primitive value demands are uniquely owned','address/SSA/transfer relations never double-count scalar work','conditional native work is explicit union envelope, not exact original path'))
    return ir,receipt
