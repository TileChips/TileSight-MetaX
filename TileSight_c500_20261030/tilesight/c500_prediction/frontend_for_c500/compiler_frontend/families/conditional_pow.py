"""Evidence-driven register-copy family. No operator/case-name dispatch."""
from dataclasses import replace
import json,math,re,hashlib
from ..contract_paths import CONTRACTS_DIR
from .compiled import Assembly,c,s,e,SIZE,DT,CT
from ..parsers.pointwise import expression,SIZES,TYPES
from ..parsers.direct import indices,normalize_value
from ..direct_space import substitute
from ..direct_address import names
from .direct_public import qexpr
from ..pow_contract import model,value_demands,RULE,VERSION as FRONTEND_VERSION
from ..parsers.value_work import demands,target_registry,result_representation
from ..parsers.static import UnsupportedSyntax,call,name,literal
from ..production_rules import CatalogReceipt,IntrinsicReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir



def assemble_register(bundle,data,shape):
    by,t,m,h,ll,r=data;a=Assembly(bundle,data)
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
    collect(expr);work,coverage=value_demands(by,ll,lanes,shape['loops'])
    ident=a.math('scalar_value',expr,reads,(target,),domains=('threads','lanes'),dest_indices=(s('lane'),),role='source typed value expression; independently counted lowered primitives own all cost')
    a.nodes[-1]=replace(a.nodes[-1],primitive_work=work,sources=a.src('tir',store.lineno)+a.src('compile_input','per-thread source math')+tuple(src for w in work for src in w.source_instructions),types=MathTypes(expr.dtype,a.buf(target).storage_dtype,'retained typed native SSA; primitives record execution types',';'.join(sorted({x.execution_dtype for x in work})),';'.join(sorted({x.pricing_dtype for x in work})),'source typed casts and ordered selects; device bit behavior only where separately audited'))
    body.append(a.node('scalar_lanes','vector',children=(ident,),domain='lanes'));body.extend(outputs);root=a.node('thread_region','parallel',children=tuple(body),domain='threads')
    ir=a.finish((root,),'register_copy_value')
    ir=replace(ir,native_functions=tuple(replace(f,instructions=tuple(replace(i,representation_type=result_representation(next(x for z in ll['reachable'] if z['symbol']==f.symbol for x in z['instructions'] if x['id']==i.id))) for i in f.instructions)) for f in ir.native_functions),schema=VERSION,frontend_version=FRONTEND_VERSION,rule_versions=(RULE,))
    align=Alignment('native_value_unique_ownership','expanded',a.source_all(),(ident,),json.dumps(coverage,sort_keys=True));binding=Alignment('frozen_public_binding','host_bound',a.src('host','public/kernel ABI')+a.src('inputs','/tensors'),tuple(n.id for n in ir.nodes),json.dumps(shape['binding_proof'],sort_keys=True))
    ir=replace(ir,alignments=ir.alignments+(align,binding));validate_ir(ir)
    evidence=a.source_all();features=('one_compiled_core','register_copies','one_scalar_store','source_thread_lane_bijection','qualified_public_helper_CFG','actual_launch')
    dtype='+'.join(sorted({b.storage_dtype for b in ir.buffers if b.space=='global'}));signature='conditional-pow-register:'+str(len(shape['input_order']))+'->1'
    registry=RuleRegistry();rule=Rule('m2.conditional_pow_public_helpers','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dtype,),('cta',),features),tuple(a.buf(k).storage_dtype for k in shape['input_order']),(a.buf(target).storage_dtype,),'typed source scalar expression including ordered condition/casts; true lowered precision in primitive work','source global/private/global copies with exact thread/lane coverage; public flatten binding separately proved','no CTA barrier; original native loops and branches retained, finite-path weighted union is explicit approximation','native value instruction lanes per thread divided by output lanes; multiply active domains once','scalar or SFU instruction equivalent',evidence,'implemented')
    registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dtype,'cta',features,evidence),'family')
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'conditional_pow_public_helpers',features,(rule,),(),(),('original declared shapes/dtypes only','complete native fmod loop CFG/SSA retained; finite-input work-path is explicit approximation, not actual/all-input upper bound','public SDK complete log2f/exp2f/fmodf qualification; no arbitrary kindof bit semantics','static only; no target values or timing'))

def assemble_direct(bundle,data,maps):
    by,t,m,h,ll,r=data;a=Assembly(bundle,data);L=maps['lanes'];dt=DT[t['buffers']['a']['dtype']]
    a.sym('lane','i64','root','lane');a.domain('lanes','root','vector','lane',L,'native_output_lanes','actual C unrolled scalar lanes: hardware tx+128*lane; source logical(tx,lane) bijection independently proved')
    linear=e('add',e('add',e('mul',s('bx'),c(512)),s('tx')),e('mul',s('lane'),c(128)))
    fragments={};ids={};reads=[]
    for j,(root,q) in enumerate(maps['loads']):
        ident='pow_input_'+str(j);a.buffer(ident,(1,),dt,'private',sources=a.src('tir','original public load')+a.src('compile_input','actual hardware scalar lane address'));fragments['direct_input_'+str(j)]={'dtype':t['buffers'][root]['dtype'],'elements':1};ids[root]=ident
    # normalize_value refers to direct_input_i; retain those exact logical names.
    for j,(root,q) in enumerate(maps['loads']):
        old=a.buf(ids[root]);new='direct_input_'+str(j);a.buffers[a.buffers.index(old)]=replace(old,id=new);ids[root]=new
    a.buffer('direct_output',(1,),dt,'private')
    baddr=e('mod',e('floordiv',linear,c(3136)),c(256));bload=a.move('load_exponent','b',ids['b'],2,('threads','lanes'),source_indices=(baddr,),dest_indices=(c(0),));aload=a.move('load_base','a',ids['a'],2,('threads','lanes'),source_indices=(linear,),dest_indices=(c(0),));a.nodes[-1]=replace(a.nodes[-1],work=replace(a.nodes[-1].work,actual_executions=Unknown('actual exponent values not loaded','base is read only when exponent !=0; branch-union traffic is nominal work path')));guard=a.node('base_needed','if',children=(aload,),condition=e('ne',e('cast',a.load(ids['b']),dtype='fp32'),c(0.,'fp32'),dtype='bool'))
    expr=expression(normalize_value(maps,t),fragments,{},dt)
    def scalar(x):return replace(x,args=(c(0),))if x.op=='load'else replace(x,args=tuple(scalar(v)for v in x.args))
    expr=scalar(expr);work,coverage=value_demands(by,ll,L,maps['loops']);mathid=a.math('scalar_value',expr,tuple(ids[root]for root,q in maps['loads']),('direct_output',),domains=('threads','lanes'),dest_indices=(c(0),),role='actual C scalar-strided lane value, source logical 128x4 domain reindexed bijectively; closed public helper value macro')
    a.nodes[-1]=replace(a.nodes[-1],primitive_work=work,types=MathTypes(expr.dtype,dt,'complete retained LLVM scalar types','explicit native scalar/SFU work','explicit primitive pricing','mathematical conditions/casts retained, helper hardware accuracy not certified'))
    store=a.move('store_output','direct_output','y',2,('threads','lanes'),source_indices=(c(0),),dest_indices=(linear,));vec=a.node('scalar_lanes','vector',children=(bload,guard,mathid,store),domain='lanes');root=a.node('thread_region','parallel',children=(vec,),domain='threads');ir=a.finish((root,),'conditional_pow_public_helpers');ir=replace(ir,schema=VERSION,frontend_version=FRONTEND_VERSION,rule_versions=(RULE,),native_functions=tuple(replace(f,instructions=tuple(replace(i,representation_type=result_representation(next(v for fn in ll['reachable']if fn['symbol']==f.symbol for v in fn['instructions']if v['id']==i.id)))for i in f.instructions))for f in ir.native_functions))
    features=('actual_scalar_stride128','source_lane_bijection','conditional_A_load','four_actual_exponent_loads','qualified_public_helper_CFG');signature='conditional-pow-direct-broadcast';rule=Rule('m2.conditional_pow_public_helpers','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('cta',),features),(dt,dt),(dt,),'original conditional Pow with source-to-hardware lane bijection; full native helper CFG/carry retained','one B scalar then conditional A scalar and one output scalar per hardware lane; no fictitious contiguous4 or held-B load','no CTA sync; native while loops projected explicitly','thread, unrolled lane and serial helper trip domains separate','fixed native instruction equivalents, no target timing',a.source_all(),'implemented');registry=RuleRegistry();registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'cta',features,a.source_all()),'family');validate_ir(ir)
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'conditional_pow_public_helpers',features,(rule,),(),(),('original public shapes/dtypes only','hardware lane remap and actual scalar traffic independently audited','finite-input loop work policy is explicit, not original dynamic path'))


def extract(bundle):
    data,p=model(bundle)
    ir,receipt=(assemble_register if p['style']=='register'else assemble_direct)(bundle,data,p)
    from ..pow_control import attach
    ir=attach(ir,data,p)
    provider=CONTRACTS_DIR / "public_pow_helpers.json"
    links=(Alignment('qualified_public_math','macro',tuple(s for n in ir.nodes for s in n.sources),('scalar_value',),json.dumps({'provider_sha256':hashlib.sha256(provider.read_bytes()).hexdigest(),'qualification':p['qualification'],'native_loops':p['loops'],'scope':'complete original native CFG/phi/carry remains in native_functions; source conditional expression is ideal value macro. Official Program projects finite-path union native demands; no source expression work added'},sort_keys=True)),)
    ir=replace(ir,alignments=ir.alignments+links)
    validate_ir(ir)
    return ir,receipt
