"""Structure-selected fixed source window with preserved ordered state math."""
import json
from dataclasses import replace
from .compiled import Assembly,c,s,e,DT,SIZE
from .direct_public import qexpr
from ..parsers.window import model
from ..parsers.value_work import demands,target_registry,result_representation
from ..production_rules import CatalogReceipt,IntrinsicReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.native_groups import RULE as GROUP_RULE,ROLE
from ...execution_ir.validation import validate_ir
RULE='m2.fixed_nan_max_window/1'

def assemble(bundle,data,maps):
    by,t,m,h,ll,r=data;a=Assembly(bundle,data);L=maps['lanes'];K=maps['window'];x,y,mx,flag=(maps[k] for k in ('input','out','maximum','flag'));dt=DT[t['buffers'][x]['dtype']]
    tensor=maps['public_tensor'];a.buffer('public_'+x,tuple(tensor['shape']),dt,'global','public_input',a.src('inputs','/tensors/0')+a.src('wrapper_window_kernel','forward contiguous view'));b=a.buf(x);a.buffers[a.buffers.index(b)]=replace(b,identity='kernel_view',alias_of='public_'+x,byte_offset=c(0),sources=b.sources+a.src('wrapper_window_kernel','forward contiguous view'))
    a.sym('lane','i64','root','lane');a.sym('kw','i64','root','serial');a.domain('lanes','root','vector','lane',L,'native_output_lanes','source parallel i = tx + lane*threads, proven uniquely by actual LLVM words' if maps['layout']=='blocked' else 'source parallel i = tx*lanes+lane, proven by actual LLVM words');a.domain('window','root','serial','kw',K,'source_window','ordered source window state updates; actual native body is fully unrolled')
    for key,dtype,life in [('window_input',dt,'one source input word per lane and window step'),('window_value','fp32','typed source val SSA, one window iteration'),('window_output',dt,'one output scalar per logical source parallel lane')]:
        a.buffer(key,(1,),dtype,'private',sources=a.source_all());a.buffers[-1]=replace(a.buffers[-1],lifetime=life)
    for ident in (mx,flag):
        b=a.buf(ident);a.buffers[a.buffers.index(b)]=replace(b,lifetime='per output lane, reset before source window and carried across its steps')
    normal=('threads','lanes');serial=('threads','lanes','window');mathids=[]
    def mathnode(id,expr,reads,writes,domains=normal):
        mathids.append(a.math(id,expr,reads,writes,domains=domains,dest_indices=(c(0),),role='true source window math; numerical semantics retained, cost included once in native group'));n=a.nodes[-1];a.nodes[-1]=replace(n,work=replace(n.work,billed_amount=c(0),billing_unit='included_native_group',conversion_rule=GROUP_RULE));return id
    initmax=mathnode('init_maximum',e('negative_infinity',dtype='fp32'),(),(mx,));initflag=mathnode('init_nan',c(False,'bool'),(),(flag,))
    read=a.move('load_window_word',x,'window_input',SIZE[dt],serial,source_indices=tuple(qexpr(q) for q in maps['input_indices']),dest_indices=(c(0),),role='each original window scalar issued once per logical output lane')
    promote=mathnode('promote_window',e('cast',a.load('window_input'),dtype='fp32'),('window_input',),('window_value',),serial)
    updflag=mathnode('update_nan',e('or',a.load(flag),e('isnan',a.load('window_value'),dtype='bool'),dtype='bool'),(flag,'window_value'),(flag,),serial)
    updmax=mathnode('update_maximum',e('max',a.load(mx),a.load('window_value'),dtype='fp32'),(mx,'window_value'),(mx,),serial)
    loop=a.node('window_loop','for',children=(read,promote,updflag,updmax),domain='window')
    output=mathnode('select_round_output',e('cast',e('select',a.load(flag),e('nan',dtype='fp32'),a.load(mx),dtype='fp32'),dtype=dt),(flag,mx),('window_output',))
    primitive,coverage=demands(by,ll,L);rs=tuple(sorted({b for n in a.nodes if n.id in mathids for b in n.buffer_reads}));ws=tuple(sorted({b for n in a.nodes if n.id in mathids for b in n.buffer_writes}));work=a.work(1,domains=normal);work=replace(work,source_sites=0,billed_amount=c(sum(w.numerator/w.denominator for w in primitive)*m['threads']*L,'fp64'),billing_unit='native_lane_equivalents',conversion_rule=GROUP_RULE)
    owner=a.node('native_window_values','macro',buffer_reads=rs,buffer_writes=ws,work=work,primitive_work=primitive,semantic_role=ROLE)
    store=a.move('store_window_output','window_output',y,SIZE[dt],normal,source_indices=(c(0),),dest_indices=tuple(qexpr(q) for q in maps['output_indices']),role='true public output scalar per logical output lane')
    # The billing owner closes a value region. Output store follows it and is
    # outside that region, so neither traffic nor serial multiplicity is lost.
    phase=a.node('window_value_region','sequence',children=(initmax,initflag,loop,output,owner));lane=a.node('window_lanes','vector',children=(phase,store),domain='lanes');root=a.node('thread_region','parallel',children=(lane,),domain='threads')
    a.coverage.append(Coverage('native_window_unique_cost',owner,tuple(mathids),'macro',GROUP_RULE))
    for key,node,dtype in [('maximum',updmax,'fp32'),('nan',updflag,'bool')]:
        a.sym(key+'_carry',dtype,'root','loop_carried');a.deps.append(Dependency(key+'_recurrence','carry',node,node,key+'_carry',loop,1,a.source_all()))
    ir=a.finish((root,),'fixed_nan_max_window');ir=replace(ir,schema=VERSION,frontend_version='compiled-fixed-window-frontend/1',rule_versions=(RULE,),native_functions=tuple(replace(f,instructions=tuple(replace(i,representation_type=result_representation(next(j for z in ll['reachable'] if z['symbol']==f.symbol for j in z['instructions'] if j['id']==i.id))) for i in f.instructions)) for f in ir.native_functions),alignments=ir.alignments+(Alignment('window_native_work','expanded',a.source_all(),(owner,),json.dumps(coverage,sort_keys=True)),Alignment('window_public_binding','host_bound',a.src('inputs','/tensors/0')+a.src('wrapper_window_kernel','forward'),tuple(n.id for n in ir.nodes),json.dumps(maps['public_binding'],sort_keys=True)),Alignment('window_full_spatial','lowered',a.source_all(),(read,store),json.dumps(maps['native_proof'],sort_keys=True))))
    validate_ir(ir);features=('one_core','fixed_window','fp32_max_nan_state','full_spatial_words','serial_state_carry','unrolled_native','unique_native_cost');dtype=dt;sig='fixed-window:'+str(K);registry=RuleRegistry();rule=Rule('m2.fixed_nan_max_window','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dtype,),('cta',),features),(dt,),(dt,),'ordered fp32 maximum and bool NaN accumulation; exact source initial values, carry, final NaN selection and storage conversion','all source/C/native public scalar words proved over full spatial period; source NCL contiguous core view is separately hash anchored','no synchronization, masking or native cyclic CFG in this support domain','fixed source window serial trip count kept; native fully unrolled value work charged once outside source Loop','fixed/2 native scalar/SFU proxy, no target latency fitting',a.source_all(),'implemented');registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,sig,dtype,'cta',features,a.source_all()),'family');receipts=[];intrinsic_rules=[]
    for raw in target_registry(by,ll):
        sites=[i for f in ll['reachable'] for i in f['instructions'] if raw['symbol'] in i['callees']];refs=tuple(a.src('llvm',i['line'])[0] for i in sites);receipts.append(IntrinsicReceipt(raw['symbol'],raw['returns'],tuple(raw['arguments']),tuple(i['id'] for i in sites),raw['semantics'],raw['memory_sync'],raw['count'],raw['coverage'],refs));intrinsic_rules.append(Rule('m2.window.'+raw['symbol'],'1','intrinsic',SupportDomain(TARGET,(COMPILER,),(raw['symbol'],),(dtype,),('cta',),('typed_signature','closed_native_window')),tuple(raw['arguments']) or ('void',),(raw['returns'],),raw['semantics'],raw['memory_sync'],raw['memory_sync'],raw['count'],'native unique group lane equivalents; no target fitting',refs,'implemented',macro_group=raw['symbol'],representation='expanded'))
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'fixed_nan_max_window',features,(rule,),tuple(intrinsic_rules),tuple(receipts),('source serial/value semantics retained; Program event model is not a numeric carry interpreter','fully unrolled native work scheduled as one end-of-window cost group; instruction phase schedule loss disclosed','public issued words not physical transactions or cacheline certification','finite independent CPU values required after full spatial closure; no unknown helper defaults'))

def extract(bundle):
    data,maps=model(bundle);return assemble(bundle,data,maps)
