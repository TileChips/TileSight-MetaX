"""Actual four-phase held/private broadcast map; no operator-ID templates."""
import json
from dataclasses import replace
from .compiled import Assembly,c,s,e,DT,CT,SIZE
from ..parsers.direct import indices,normalize_value
from ..parsers.held import model
from ..parsers.static import UnsupportedSyntax
from ..parsers.pointwise import expression
from ..parsers.value_work import demands,target_registry,result_representation
from ..direct_address import names
from ..direct_space import substitute
from ..production_rules import CatalogReceipt,IntrinsicReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.held_private_map/1'

def qexpr(q):
    if q[0]=='const':return c(q[1])
    if q[0]=='var':return s(q[1])
    if q[0]=='scale':return e('mul',qexpr(q[1]),c(q[2]))
    if q[0]=='add':
        a=c(0)
        for x in q[1:]:a=e('add',a,qexpr(x))
        return a
    return e('floordiv' if q[0]=='div' else 'mod',qexpr(q[1]),c(q[2]))

def assemble(bundle,data,maps):
    by,t,m,h,ll,r=data;a=Assembly(bundle,data);L=maps['lanes']
    for item in m['private_arrays']:
        if not any(b.id==item['buffer'] for b in a.buffers):a.buffer(item['buffer'],(item['elements'],),CT[item['ctype']],'private',sources=a.src('compile_input',item['line']))
    a.sym('lane','i64','root','lane');a.domain('lanes','root','vector','lane',L,'native_output_lanes','source scalar lanes distinct from thread participation')
    fragments={};body=[]
    for j,((root,q),source) in enumerate(zip(maps['loads'],maps['load_nodes'])):
        ident='direct_input_'+str(j);count=L if 'lane' in names(q) else 1;dt=DT[t['buffers'][root]['dtype']]
        a.buffer(ident,(count,),dt,'private',sources=a.src('tir',source.lineno)+a.src('compile_input','logical native/packed view of source private array'));a.buffers[-1]=replace(a.buffers[-1],alias_of=maps['source_private_inputs'][j],byte_offset=c(0),lifetime='logical native view of source private staging');fragments[ident]={'dtype':t['buffers'][root]['dtype'],'elements':count}
        source_indices=tuple(qexpr(substitute(v,'lane',0)) for v in indices(source,t,maps))
        body.append(a.move('load_view_'+str(j),root,ident,count*SIZE[dt],('threads',),source_indices=source_indices,role='actual unique native public word window; held broadcast input has one value per thread'))
        a.nodes[-1]=replace(a.nodes[-1],work=replace(a.nodes[-1].work,source_sites=len(maps['load_source_sites'][j])))
    target='direct_output';out=maps['output'][0];outdt=DT[t['buffers'][out]['dtype']];a.buffer(target,(L,),outdt,'private',sources=a.src('tir',maps['store'].lineno)+a.src('llvm','logical source/native store value view, not physical allocation'))
    a.buffers[-1]=replace(a.buffers[-1],alias_of=maps['source_private_output'],byte_offset=c(0),lifetime='logical native view of source private staging')
    expr=expression(normalize_value(maps,t),fragments,{},outdt)
    if expr.dtype!=outdt:expr=Expr('cast',outdt,(expr,))
    def held(x):
        return replace(x,args=(c(0),)) if x.op=='load' and fragments[x.buffer]['elements']==1 else replace(x,args=tuple(held(y) for y in x.args))
    expr=held(expr);work,coverage=demands(by,ll,L)
    ident=a.math('scalar_value',expr,tuple(fragments),(target,),domains=('threads','lanes'),dest_indices=(s('lane'),),role='source typed direct value; only unique native primitives own compute cost')
    a.nodes[-1]=replace(a.nodes[-1],primitive_work=work,types=MathTypes(expr.dtype,outdt,'exact retained target SSA; primitive execution types separate',';'.join(sorted({w.execution_dtype for w in work})),';'.join(sorted({w.pricing_dtype for w in work})),'logical native value views; held broadcasts reuse one value, no duplicated source/native math'))
    body.append(a.node('scalar_lanes','vector',children=(ident,),domain='lanes'))
    dest_indices=tuple(qexpr(substitute(v,'lane',0)) for v in indices(maps['output_node'],t,maps))
    body.append(a.move('store_output',target,out,L*SIZE[outdt],('threads',),dest_indices=dest_indices,role='one complete actual output lane window'))
    ir=a.finish((a.node('thread_region','parallel',children=tuple(body),domain='threads'),),'held_private_map')
    ir=replace(ir,schema=VERSION,frontend_version='compiled-held-private-map-frontend/1',rule_versions=(RULE,),native_functions=tuple(replace(f,instructions=tuple(replace(i,representation_type=result_representation(next(j for z in ll['reachable'] if z['symbol']==f.symbol for j in z['instructions'] if j['id']==i.id))) for i in f.instructions)) for f in ir.native_functions),alignments=ir.alignments+(Alignment('direct_native_unique_work','expanded',a.source_all(),('scalar_value',),json.dumps(coverage,sort_keys=True)),Alignment('direct_public_binding','host_bound',a.src('host','public ABI')+a.src('inputs','/tensors'),tuple(n.id for n in ir.nodes),json.dumps(maps['binding_proof'],sort_keys=True)),Alignment('source_native_load_CSE','expanded',a.source_all(),tuple('load_view_'+str(j) for j in range(len(maps['loads']))),json.dumps({'raw_source_site_locations':maps['load_source_sites'],'count_policy':'source sites distinct from unique actual native word loads and billed bytes; native full spatial/traffic proof mandatory'},sort_keys=True)),Alignment('held_source_phase_inventory','lowered',a.source_all(),tuple(body),json.dumps(maps['source_phase_inventory'],sort_keys=True)),Alignment('logical_native_views','lowered',a.source_all(),tuple(body),'canonical native views alias actual source private staging roots at offset zero; four real source phases remain represented; independent full address/word proof and CSE traffic audit mandatory')))
    validate_ir(ir);features=('one_compiled_core','held_private_map','one_scalar_store','thread_lane_bijection','exact_public_address_domain','unique_native_work','actual_launch');dtype='+'.join(sorted({b.storage_dtype for b in ir.buffers if b.space=='global'}));signature='held-private:'+str(len(maps['input_order']))+'inputs:'+str(len(maps['loads']))+'views';registry=RuleRegistry()
    rule=Rule('m2.held_private_map','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dtype,),('cta',),features),tuple(DT[t['buffers'][k]['dtype']] for k in maps['input_order']),(outdt,),'four actual source phases, typed private value/select, held scalar input per thread; source private aggregate and C per-thread shapes retained','complete output bijection, independent quasi-affine source/C/native public byte proof, explicit unique native issued input traffic','no source synchronization or serial domains; acyclic native paths only','source lane and thread domains once; native primitive site/lane count normalized; held input loaded once','existing fixed M2 scalar/SFU native instruction proxy',a.source_all(),'implemented');registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dtype,'cta',features,a.source_all()),'family')
    receipts=[];rules=[]
    for raw in target_registry(by,ll):
        symbol=raw['symbol'];sites=[i for f in ll['reachable'] for i in f['instructions'] if symbol in i['callees']];refs=tuple(a.src('llvm',i['line'])[0] for i in sites)
        receipts.append(IntrinsicReceipt(symbol,raw['returns'],tuple(raw['arguments']),tuple(i['id'] for i in sites),raw['semantics'],raw['memory_sync'],raw['count'],raw['coverage'],refs));rules.append(Rule('m2.direct.'+symbol,'1','intrinsic',SupportDomain(TARGET,(COMPILER,),(symbol,),(dtype,),('cta',),('typed_signature','closed_direct_map')),tuple(raw['arguments']) or ('void',),(raw['returns'],),raw['semantics'],raw['memory_sync'],raw['memory_sync'],raw['count'],'native instruction equivalents, no target fitting',refs,'implemented',macro_group=symbol,representation='expanded'))
    from ..direct_machine import MapCParser
    from ..spatial_value_audit import walk
    try:c_tree=MapCParser(by['compile_input'].payload,m['symbol']).tree
    except ValueError as error:raise UnsupportedSyntax('direct actual C syntax/helper gap: '+str(error)) from error
    calls={n[1][1] for path,n in walk(c_tree) if n and n[0]=='call' and n[1][0]=='name'}
    constructors={'make_uint1':('i32',),'make_uint2':('i32','i32'),'make_uint4':('i32','i32','i32','i32'),'__pack_half2':('fp16','fp16'),'__pack_maca_bfloat162':('bf16','bf16')}
    for symbol in sorted(calls&set(constructors)):
        args=constructors[symbol];ret='i32' if symbol.startswith('__pack') else '<'+str(len(args))+' x i32>';refs=a.src('compile_input','pure constructor '+symbol)+a.src('llvm','actual native word/value dataflow')
        meaning='typed aggregate construction or low/high 16-bit packing per rule_references/direct_packing.json; exact source/native values independently audited'
        receipts.append(IntrinsicReceipt('C::'+symbol,ret,args,('actual C AST calls',),meaning,'pure register value/view, no memory/synchronization side effect','native expansion/CSE counted only in the native primitive ledger','C helper macro excluded from additional compute charge',refs))
        rules.append(Rule('m2.direct.C.'+symbol,'1','intrinsic',SupportDomain(TARGET,(COMPILER,),(symbol,),(dtype,),('cta',),('typed_arity','pure_bit_aggregate')),args,(ret,),meaning,'none','none','source description only; native unique work owns billing','no extra macro work',refs,'implemented',macro_group='direct.C.'+symbol,representation='expanded'))
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'held_private_map',features,(rule,),tuple(rules),tuple(receipts),('all complete spatial residues plus proved translations; no fixed-coordinate bypass','actual C and LLVM values checked independently against TIR before Program','private logical native views are not physical register allocation','source math and native cost not charged twice','only fixed source/C lane loops and private value choices; no serial native loop/shared/unknown helper or target latency inputs'))


def extract(bundle):
    data,maps=model(bundle)
    return assemble(bundle,data,maps)
