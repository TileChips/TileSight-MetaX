"""Actual NN grouped GEMM metadata search and pipelined physical operands."""
from dataclasses import replace
import json,re
from .compiled import Assembly,c,s,e,SIZE,CT
from .refinements import flat_address,add_codec
from .native_group import close
from ..grouped_contract import model,RULE,VERSION as FRONTEND_VERSION
from ..parsers.indirect_copies import sites,integer
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

def extract(bundle):
 data,p=model(bundle);by,t,m,h,ll,r=data;dt=p['dtype'];a=Assembly(bundle,data)
 # a/b -> A/B is positional, proved by both frozen forward call bodies.
 for ident,name in [('A','a'),('B','b')]:
  current=a.buf(ident);a.buffer('public_'+name,tuple(v.value for v in current.shape),dt,'global','public_input',a.src('inputs',name)+a.src('grouped_impl','forward positional identity')+a.src('wrapper_operator_leaf','_eager_forward positional identity'));a.buffers[a.buffers.index(current)]=replace(current,identity='kernel_view',alias_of='public_'+name,byte_offset=c(0))
 # Compiler creates two B tiles; TIR logical operand shape remains a resource.
 b=a.buf('B_shared');a.resources.append(Resource('TIR_logical_B_shared','per_CTA','logical_cta_aggregate',Fact('static_parse','(32, 128)','shape',b.sources),False));a.buffers[a.buffers.index(b)]=replace(b,shape=(c(2),c(32),c(128)),strides=(c(4096),c(128),c(1)),lifetime='two physical K32 prefetch slots, parity toggles each source K')
 gap=a.buffer('shared_alignment_gap',(3,),'fp32','shared');a.buffers[a.buffers.index(gap)]=replace(gap,byte_offset=c(68),lifetime='unused source-proven alignment bytes between s_cum[17] and B_shared at byte 80')
 for arr in m['private_arrays']:
  if not any(b.id==arr['buffer'] for b in a.buffers):a.buffer(arr['buffer'],(arr['elements'],),CT[arr['ctype']],'private',sources=a.src('compile_input',arr['line']))
 a.buffer('staging_zero',(8,),dt,'private')
 for key in ('prefix_acc','size_word','gate_word','search_word','mid','base_word','offset_word','group_size','m_start','actual_rows'):
  a.buffer(key,(1,),'i32','private')
 for ident,kind,n in [('g','serial',16),('search','serial',4),('k','serial',127),('ki','serial',2),('ki_1','serial',2),('i','vector',32),('i_1','vector',4),('i_2','vector',4),('i_3','vector',4),('i_4','vector',4),('j','vector',8),('local_id','vector',4),('i_6','vector',4),('i_7','vector',4),('j_2','vector',8),('local_id_1','vector',4),('i_9','vector',32),('lane','vector',4),('zero_lane','vector',8)]:
  a.sym(ident,'i64','root','loop' if kind=='serial' else 'lane');a.domain(ident+'_domain','root',kind,ident,n,ident,'original native source domain, once per serial entry')
 normal=('threads',);L=lambda b:a.load(b);I=lambda b:e('cast',L(b),dtype='i64');i32=lambda x:e('cast',x,dtype='i32');ops=lambda op,*args:e(op,*args,dtype='i32');unknown=Unknown('actual grouped metadata values and per-CTA branch activity unavailable after input pruning','full eligible-CTA and reachable-path envelope is an explicit Program assumption, not actual execution count or a latency bound')
 def move(key,src,dst,so,do,n,ds):return a.node(key,'write' if a.buf(dst).space=='global' else 'read',address=flat_address(a,src,so),destination_address=flat_address(a,dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=a.work(n,'bytes',ds),semantic_role='actual native typed physical copy')
 def math(key,expr,rs,dst,ds=normal,index=None):return a.math(key,expr,rs,(dst,),domains=ds,dest_indices=flat_address(a,dst,c(0) if index is None else index).indices)
 def vector(key,it,kids):return a.node(key,'vector',children=tuple(kids),domain=it+'_domain')
 def cond(key,guard,kids):return a.node(key,'if',children=tuple(kids),condition=guard)
 def barrier(key,index,ds=()):return a.sync(key,p['bars'][index]['line'],ds)
 # Native prefix load of s_cum[0] is hoisted once; 15 later source loads
 # are proved register-carried by the complete LLVM graph in the contract.
 init=math('initialize_cum_zero',c(0,'i32'),(),'s_cum');bar0=barrier('prefix_initial_ready',0)
 carry=move('read_prefix_seed','s_cum','prefix_acc',c(0),c(0),4,normal)
 size=move('read_prefix_size','batch_sizes','size_word',s('g'),c(0),4,normal+('g_domain',))
 update=math('prefix_update',ops('add',L('prefix_acc'),ops('shift_right',ops('add',L('size_word'),c(127,'i32')),c(7,'i32'))),('prefix_acc','size_word'),'prefix_acc',normal+('g_domain',))
 store=move('store_prefix','prefix_acc','s_cum',c(0),e('add',s('g'),c(1)),4,normal+('g_domain',))
 prefixloop=a.node('prefix_loop','for',children=(size,update,store),domain='g_domain');a.deps.append(Dependency('prefix_carry','carry',update,update,None,prefixloop,1,a.source_all()))
 prefix=close(a,'prefix_native_work',(update,),(carry,prefixloop),p['prefix_work']);bar1=barrier('prefix_ready',1)
 gate=move('read_active_gate','s_cum','gate_word',c(16),c(0),4,normal);active=e('lt',e('floordiv',s('bx'),c(32)),I('gate_word'),dtype='bool')
 lo=math('initialize_lo',c(0,'i32'),(),'lo');hi=math('initialize_hi',c(15,'i32'),(),'hi')
 mid=math('search_mid',ops('shift_right',ops('add',L('lo'),L('hi')),c(1,'i32')),('lo','hi'),'mid',normal+('search_domain',))
 word=move('read_search_prefix','s_cum','search_word',e('add',I('mid'),c(1)),c(0),4,normal+('search_domain',))
 cmp=e('le',I('search_word'),e('floordiv',s('bx'),c(32)),dtype='bool')
 newlo=math('select_search_lo',e('select',cmp,ops('add',L('mid'),c(1,'i32')),L('lo'),dtype='i32'),('search_word','mid','lo'),'lo',normal+('search_domain',))
 newhi=math('select_search_hi',e('select',cmp,L('hi'),L('mid'),dtype='i32'),('search_word','mid','hi'),'hi',normal+('search_domain',))
 searchloop=a.node('search_loop','for',children=(mid,word,newlo,newhi),domain='search_domain');a.deps.extend(Dependency(k,'carry',n,n,None,searchloop,1,a.source_all()) for k,n in [('search_lo_carry',newlo),('search_hi_carry',newhi)])
 group=math('choose_group',L('lo'),('lo',),'cur_batch_idx');base=move('read_group_tile_base','s_cum','base_word',I('lo'),c(0),4,normal)
 row=math('group_local_row',i32(e('mul',e('sub',e('floordiv',s('bx'),c(32)),I('base_word')),c(128))),('base_word',),'row')
 searchregion=close(a,'search_native_work',(lo,hi,mid,newlo,newhi,group,row),(lo,hi,searchloop,group,base,row),p['search_work']);guardsearch=cond('active_group_search',active,(searchregion,));bar2=barrier('group_search_complete',2)
 valid=e('and',e('ge',I('cur_batch_idx'),c(0),dtype='bool'),e('lt',I('cur_batch_idx'),c(16),dtype='bool'),dtype='bool');invalid=e('eq',valid,c(False,'bool'),dtype='bool')
 offset=move('load_group_offset','batch_offsets','offset_word',I('cur_batch_idx'),c(0),4,normal);sz=move('load_group_size','batch_sizes','group_size',I('cur_batch_idx'),c(0),4,normal)
 defaultoff=math('invalid_offset_zero',c(0,'i32'),(),'offset_word');defaultsz=math('invalid_size_zero',c(0,'i32'),(),'group_size')
 loadmeta=cond('valid_group_metadata',valid,(offset,sz));badmeta=cond('invalid_group_metadata',invalid,(defaultoff,defaultsz))
 start=math('compute_m_start',ops('add',L('offset_word'),L('row')),('offset_word','row'),'m_start');count=math('compute_actual_rows',ops('min',c(128,'i32'),ops('sub',L('group_size'),L('row'))),('group_size','row'),'actual_rows')
 initacc=math('initialize_accumulator',c(0.,'fp32'),(),'C_local',normal+('i_domain','lane_domain'),e('add',e('mul',s('i'),c(4)),s('lane')));invec=vector('initialize_accumulator_lanes','lane',(initacc,));initvec=vector('initialize_accumulator_groups','i',(invec,))
 variables={d.iterator for d in a.domains}|{'bx','by','tx'};scalars={'cur_batch_idx':'i32','m_start':'i32','actual_rows':'i32'};copies=sites(by['compile_input'].payload,scalars,variables)
 def copy_global(key,src,dst,source,dest,it,ds,guard):
  load=move(key,src,dst,source,dest,16,ds+(it+'_domain',));yes=cond(key+'_valid',guard,(load,));zeros=math(key+'_zero',c(0.,dt),(),'staging_zero',ds+(it+'_domain','zero_lane_domain'),s('zero_lane'))
  zv=vector(key+'_zero_vector','zero_lane',(zeros,));storezero=move(key+'_zero_store','staging_zero',dst,c(0),dest,16,ds+(it+'_domain',));no=cond(key+'_padding',e('eq',guard,c(False,'bool'),dtype='bool'),(zv,storezero));return vector(key+'_groups',it,(yes,no))
 def nth(side,buf,n=0):return [v for v in copies if v[side] and v[side]['buffer']==buf][n]
 initialB=nth('right','B');initialdest=nth('left','B_shared');prefetch=copy_global('prefetch_B0','B','B_shared',initialB['right']['offset'],initialdest['left']['offset'],'i_1',normal,valid)
 nextB=nth('right','B',1);nextdest=nth('left','B_shared',1);nextprefetch=copy_global('prefetch_B_next','B','B_shared',nextB['right']['offset'],nextdest['left']['offset'],'i_2',normal+('k_domain',),valid)
 def stage_A(n,it,ds):
  src=nth('right','A',n);dst=nth('left','A_shared',n);rr=e('add',e('mul',s(it),c(32)),e('floordiv',s('tx'),c(4)));globalrow=e('add',rr,I('m_start'));guard=e('and',e('lt',rr,I('actual_rows'),dtype='bool'),e('and',e('ge',globalrow,c(0),dtype='bool'),e('lt',globalrow,c(4096),dtype='bool'),dtype='bool'),dtype='bool');return copy_global('load_A_'+str(n),'A','A_shared',src['right']['offset'],dst['left']['offset'],it,ds,guard)
 pipelineA=stage_A(0,'i_3',normal+('k_domain',));finalA=stage_A(1,'i_6',normal)
 # Exact scalar shared->private B path is distinct from uint2 A fragments.
 def matrix_phase(suffix,ki,it,j,lid,serial,ds):
  ap=nth('left','A_local'+suffix);reada=move('read_A_fragment'+suffix,'A_shared','A_local'+suffix,ap['right']['offset'],ap['left']['offset'],8,ds+(ki+'_domain',it+'_domain'));avec=vector('A_fragments'+suffix,it,(reada,))
  pattern=re.compile(r'B_local'+re.escape(suffix)+r'\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)B_shared\)\[(.*?)\];');match=pattern.search(by['compile_input'].payload);assert match
  bp=integer(match[2],scalars,variables);bd=integer(match[1],scalars,variables);readb=move('read_B_fragment'+suffix,'B_shared','B_local'+suffix,bp,bd,2,ds+(ki+'_domain',j+'_domain',lid+'_domain'));bvec=vector('B_fragment_lanes'+suffix,lid,(readb,));bvec=vector('B_fragments'+suffix,j,(bvec,))
  mat=a.node('matrix'+suffix,'macro',expression=Expr('gemm','fp32'),buffer_reads=('A_local'+suffix,'B_local'+suffix,'C_local'),buffer_writes=('C_local',),matrix=MatrixOperation(128,128,16,False,False,dt,'fp32','NN grouped tile; actual A once / B twice issued fragment coordinates and source/native MMA ABI'),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',dt,'original FP32 matrix carry'),work=a.work(2*128*128*16,'semantic_flops',serial+(ki+'_domain',)),semantic_role='matrix_explicit_physical_operands')
  loop=a.node('matrix_K16'+suffix,'for',children=(avec,bvec,mat),domain=ki+'_domain');a.deps.append(Dependency('matrix_inner_carry'+suffix,'carry',mat,mat,None,loop,1,a.source_all()));return loop,mat
 inner,mat=matrix_phase('','ki','i_4','j','local_id',('k_domain',),normal+('k_domain',));finalinner,finalmat=matrix_phase('_1','ki_1','i_7','j_2','local_id_1',(),normal)
 kloop=a.node('pipeline_main_loop','for',children=(barrier('pipeline_B_ready',4,('k_domain',)),nextprefetch,pipelineA,barrier('pipeline_A_ready',5,('k_domain',)),inner),domain='k_domain')
 # LLVM text order lists tail-cleanup barrier before the loop body. Source
 # lines and loop block memberships, rather than lexical LLVM ordering,
 # distinguish B-ready (body), A-ready (latch) and final two barriers.
 native=ll['reachable'][0]['instructions'];loopblocks=set(__import__('tilesight.c500_prediction.compiler_frontend.native_loop_domains',fromlist=['prove_loop_domains']).prove_loop_domains(__import__('tilesight.c500_prediction.compiler_frontend.literal_native_demands',fromlist=['function']).function(by,ll['reachable'][0])).loops[0].blocks)
 loopbars=[v for v in p['bars'] if v['block'] in loopblocks];tailbars=[v for v in p['bars'][3:] if v['block'] not in loopblocks]
 for key,ins in [('pipeline_B_ready',loopbars[0]),('pipeline_A_ready',loopbars[1])]:
  n=next(n for n in a.nodes if n.id==key);a.nodes[a.nodes.index(n)]=replace(n,sources=a.src('llvm',ins['line']))
 tailbar0=a.sync('last_B_ready',tailbars[0]['line']);tailbar1=a.sync('last_A_ready',tailbars[1]['line'])
 a.deps.extend((Dependency('matrix_pipeline_carry','carry',mat,mat,None,kloop,1,a.source_all()),Dependency('matrix_final_carry','memory',mat,finalmat,None,None,0,a.source_all())))
 out=nth('left','C');localrow=e('add',e('add',e('mul',e('floordiv',s('tx'),c(64)),c(64)),e('mul',e('floordiv',s('i_9'),c(8)),c(16))),e('mod',s('tx'),c(16)));outrow=e('add',localrow,I('m_start'));outguard=e('and',e('lt',localrow,I('actual_rows'),dtype='bool'),e('and',e('ge',outrow,c(0),dtype='bool'),e('lt',outrow,c(4096),dtype='bool'),dtype='bool'),dtype='bool')
 roundnode=math('round_output',e('cast',a.load('C_local',(e('add',e('mul',s('i_9'),c(4)),s('lane')),)),dtype=dt),('C_local',),'C_local_cast',normal+('i_9_domain','lane_domain'),s('lane'));roundvector=vector('round_output_lanes','lane',(roundnode,));outcopy=move('store_output','C_local_cast','C',c(0),out['left']['offset'],8,normal+('i_9_domain',));outregion=cond('valid_output',outguard,(roundvector,outcopy));outvector=vector('output_groups','i_9',(outregion,))
 if dt=='fp16':codec=add_codec(a,'root',normal)
 else:
  from ..parsers.native_support import bf16_round_pack_slice
  support=bf16_round_pack_slice(native,128);a.buffer('bf16_codec_token',(1,),'i32','private');codec=a.node('rounding_support','macro',buffer_writes=('bf16_codec_token',),work=a.work(len(support),'scalar_evaluations',normal),native_support=NativeSupport('bf16_rn_round_pack',tuple(v['id'] for v in support),len(support),'one complete original native output phase per thread','c500.native_bf16_round_pack_proxy/2',('NaN canonicalization','RNE high-word extraction','paired halfword packing')),types=MathTypes('i32/i64','bf16','native float/integer carriers','native codec support','fp32','explicit fixed positive proxy'))
 body=(loadmeta,badmeta,start,count,initvec,prefetch,kloop,tailbar0,finalA,tailbar1,finalinner,outvector,codec);core=cond('active_matrix_region',active,body);root=a.node('thread_region','parallel',children=(init,bar0,prefix,bar1,gate,guardsearch,bar2,core),domain='threads')
 # Every guarded fact retains unknown actual activity, including CTA rounds.
 # Program projection deliberately traverses the declared full-bound envelope.
 guarded=set()
 def collect(key):
  guarded.add(key)
  for child in next(n for n in a.nodes if n.id==key).children:collect(child)
 collect(guardsearch);collect(core)
 for i,n in enumerate(a.nodes):
  if n.id in guarded and n.work :a.nodes[i]=replace(n,work=replace(n.work,actual_executions=unknown))
 a.links.extend((Alignment('grouped_metadata_control','lowered',a.source_all(),(prefixloop,searchloop,kloop,core),'prefix source shared recurrence becomes one shared seed plus register carry; four search steps become select/phi; padded_offsets eliminated from device ABI, preserved public root; runtime metadata never read'),Alignment('grouped_pipeline_schedule','lowered',a.source_all(),tuple(n.id for n in a.nodes),json.dumps({'prefix_native_work':p['prefix_receipt'],'search_native_work':p['search_receipt'],'K32_main':127,'K32_tail':1,'B_slots':2,'B_prefetch_distance':1,'barrier_active_CTA':259,'barrier_inactive_CTA':3,'A_fragment_repetition':1,'B_fragment_repetition':2,'actual_activity':'unknown; full-bound/reachable-path envelope'},sort_keys=True))))
 ir=a.finish((root,),'grouped_nn_pipeline');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=FRONTEND_VERSION,rule_versions=(RULE,));validate_ir(ir)
 feats=('original_NN','typed_dynamic_metadata','four_search_steps','K32_two_slot_pipeline','public_metadata_elimination','K16_matrix_carry');sig='grouped_nn:4096:16:4096:4096';rule=Rule('m2.grouped_nn_pipeline','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),feats),(dt,dt,'i32','i32','i32'),(dt,),'actual grouped NN prefix/search/padded rows and FP32 matrix recurrence','actual global/shared/private and two-slot B prefetch schedule','three metadata barriers plus two per entered K32 tile','true native/source paths retained; activity unknown, declared reachable-path work envelope','fixed/2 scalar/matrix/codec proxies; no target timing',a.source_all(),'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',feats,a.source_all()),'family')
 return ir,CatalogReceipt('ts-c500.production-rules/3',match,'grouped_nn_pipeline',feats,(rule,),(),(),('original NN shape/compiler domain only; metadata actual values unavailable','all active CTA and padding branches projected as explicit nominal work envelope, not measured path or latency bound','qualified matrix semantics; no final ISA/FTZ/contraction certificate'))
