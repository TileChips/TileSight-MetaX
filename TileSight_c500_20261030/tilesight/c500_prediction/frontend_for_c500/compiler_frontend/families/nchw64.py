"""Actual NN64 convolution, including proved dead K/output work domains."""
import json,re,math
from dataclasses import replace
from .compiled import Assembly,c,s,e,CT
from .physical_address import flat
from ..nchw64_contract import model,RULE,VERSION as FRONTEND_VERSION
from ..parsers.cta_coordinates import substitute
from ..parsers.copy_sites import integer
from ..parsers.c_coordinate_ir import typed_coordinate
from ..cpu_memory_audit import value
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

def extract(bundle):
 data,p=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data);dt=p['dtype'];X=p['input_shape'];O=p['outputs'];G=p['groups'];CG=p['group_channels'];OG=p['group_outputs'];KS=p['kernel'];OS=p['output_shape'][2:];K=p['k_tiles'];Ktot=p['k_total'];IS=math.prod(X[2:]);S=math.prod(OS);M=p['matrix_m'];AG=p['A_groups'];live=p['live_output_lanes'];inv=p['coordinates'];rows=inv['vector_rows'];normal=('threads',);a.sym('bz','i64','root','block')
 # Here grid_y=1. Qualified rasterization has panel0/height1, hence x=bx,
 # y=0 over the entire actual launch; no fabricated coordinate arithmetic.
 assert p['grid'][1]==1;bx=s('bx');bycoord=c(0);bz=s('bz')
 for ident,shape,root in [('weight_flat',(O,Ktot),'weight'),('out_flat',(X[0],O,S),'out')]:
  a.buffer(ident,shape,dt,'global','kernel_view'if root=='weight'else'kernel_output_view',a.src('host','explicit '+ident+' DLTensor data root')+a.src('tir','contiguous public logical/flattened coordinate relation'));b=a.buf(ident);a.buffers[a.buffers.index(b)]=replace(b,alias_of=root,byte_offset=c(0))
 b=a.buf('out_shared');a.buffers[a.buffers.index(b)]=replace(b,alias_of='weight_shared',byte_offset=c(0),lifetime='after all operand K reads; output staging reuses weight arena byte0')
 old=a.buf('out_local');a.buffers[a.buffers.index(old)]=replace(old,shape=(c(len(live)),),strides=(c(1),),layout='retained per-thread SSA lanes; packed logical source rows '+str(p['retained_source_rows']),lifetime='native live accumulator, not physical register allocation')
 a.resources.append(Resource('native_live_accumulator_lanes','per_CTA','logical_cta_aggregate',Fact('proved',len(live)*128,'FP32_lanes',a.source_all(),'complete retained MMA return/use count and source output-domain eligibility agree'),False))
 W=inv['weight'][0]['right']['bytes']//2;WG=inv['weight_loop'][1]
 for ident,shape,dtype in [('weight_word',(W,),dt),('data_word',(1,),dt)]:a.buffer(ident,shape,dtype,'private')
 for phase in range(K):
  suffix=''if phase==0 else'_'+str(phase)
  for ident,n in [('A_local',AG*4),('B_local',16)]:a.buffer(ident+suffix,(n,),dt,'private',sources=a.src('compile_input',next(v['line']for v in m['private_arrays']if v['buffer']==ident+suffix)))
  for ident,kind,n,dim in [('ki_'+str(phase),'serial',4,'native_K16_phase_'+str(phase)),('a_'+str(phase),'vector',AG,'retained_A_fragment_groups'),('b_'+str(phase),'vector',4,'native_B_fragment_groups'),('bl_'+str(phase),'vector',4,'native_B_fragment_lanes')]:a.sym(ident,'i64','root','loop'if kind=='serial'else'lane');a.domain(ident+'_domain','root',kind,ident,n,dim,'actual native retained domain')
 for ident,n in [('weight_lane',W),('zero_lane',len(live))]:a.sym(ident,'i64','root','lane');a.domain(ident+'_domain','root','vector',ident,n,ident,'actual scalarized private vector lanes')
 a.sym('source_k','i64','root','loop');a.domain('source_k_domain','root','serial','source_k',K,'TIR_serial_K64','source TIR K domain; actual MACA/LLVM fully unrolled into ordered phase nodes, never multiplied into work again')
 native=[v for f in ll['reachable']for v in f['instructions']];bars=[v for v in native if 'llvm.mxc.barrier'in v['callees']];proofs=[]
 def move(key,src,dst,so,do,n,ds):return a.node(key,'write'if a.buf(dst).space=='global'else'read',address=flat(a,src,so),destination_address=flat(a,dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=a.work(n,'bytes',ds),semantic_role='actual issued typed byte transfer, source scalar/vector packing retained in alignment')
 def mathnode(key,expr,reads,dst,ds=normal,index=None):return a.math(key,expr,reads,(dst,),domains=ds,dest_indices=flat(a,dst,c(0)if index is None else index).indices)
 def cond(key,test,kids):return a.node(key,'if',children=tuple(kids),condition=test)
 def vec(key,it,kids):return a.node(key,'vector',children=tuple(kids),domain=it+'_domain')
 def proofnode(key,why):
  a.sym(key+'_fact','bool','root','derived');return a.node(key,'phi',outputs=(key+'_fact',),expression=c(False,'bool'),semantic_role='proved empty source domain; '+why)
 def eligible(key,predicate):
  count=sum(bool(value(predicate,{'tx':tx,'bx':0,'by':0,'bz':0},None))for tx in range(128));proofs.append({'domain':key,'participants':count,'predicate':encode(predicate),'method':'exhaust all128 actual thread coordinates, with source constant group and actual finite launch domain'})
  a.resources.append(Resource(key+'_count','per_CTA','logical_cta_aggregate',Fact('proved',count,'threads',a.source_all(),'complete finite thread-domain evaluation of source shape/K/output eligibility'),False))
  if count==128:return normal
  if not count:return None
  a.domains.append(Domain(key,'root','parallel_group','tx',c(count),predicate,'threadIdx.x','known K/row eligible subset; final spatial/launch guard also retained; replaces full threads, never multiplies it',a.source_all()));return(key,)
 zero=mathnode('zero_live_accumulator',c(0.,'fp32'),(),'out_local',normal+('zero_lane_domain',),s('zero_lane'));zero=vec('initialize_live_accumulator','zero_lane',(zero,));prefix=[]
 if p['zero_conversions']:
  assert len(p['zero_conversions'])==1;ins=p['zero_conversions'][0];assert p['zero_conversion_proof'];a.buffer('native_bf16_zero',(1,),'bf16','private');z=mathnode('materialize_bf16_zero',e('cast',c(0.,'fp32'),dtype='bf16'),(),'native_bf16_zero');node=a.nodes[-1];ref=a.src('llvm',ins['line']);pw=PrimitiveWork('hoisted_bf16_zero','native_convert','i16','fp32','cuda',1,1,'scalar_instruction_equivalent',ref,'one actual zero conversion on all normal kernel completions; source CFG dominance/cycle proof retained','unconditional per thread',c(1),0.);a.nodes[-1]=replace(node,sources=node.sources+ref,primitive_work=(pw,),types=replace(node.types,llvm_representation='i16',execution_work='single FP32->BF16 zero conversion'));prefix.append(z)
 def zero_value():return a.load('native_bf16_zero')if p['zero_conversions']else c(0.,dt)
 zero_reads=('native_bf16_zero',)if p['zero_conversions']else()
 initial=[*prefix,zero];phase_roots=[];matrix_ids=[]
 # Source gather uses one hardware thread axis and32 unrolled rows:
 # local K=2*g+tx//64, local spatial=tx%64. No tile-parallel×thread product.
 for phase,(git,source_gathers)in enumerate(inv['gathers'].items()):
  tag='p'+str(phase);suffix=''if phase==0 else'_'+str(phase);body=[];wp=inv['weight_profiles'][phase];wg,WG=wp['loop'];W=wp['width'];wbase=wp['source']['right']['offset'];wtarget=wp['destination']['left']['offset']
  for group in range(WG):
   key=tag+'_weight_'+str(group);sub={wg:c(group),'by':bycoord};source=substitute(wbase,sub);dst=substitute(wtarget,sub);row=substitute(wp['row'],sub);col=substitute(wp['column'],sub);kvalid=e('le',e('add',col,c(W)),c(Ktot),dtype='bool');valid=e('and',kvalid,e('lt',row,c(O),dtype='bool'),dtype='bool');ds=eligible(key+'_threads',substitute(kvalid,{'bz':c(0)}));kids=[]
   if ds is not None:kids.append(move(key+'_read','weight_flat','weight_word',source,c(0),W*2,ds))
   else:kids.append(proofnode(key+'_read_eliminated','constant K tile proves no input load'))
   yes=cond(key+'_valid',valid,kids);clear=mathnode(key+'_zero',zero_value(),zero_reads,'weight_word',normal+('weight_lane_domain',),s('weight_lane'));clear=vec(key+'_zero_lanes','weight_lane',(clear,));no=cond(key+'_padding',e('not',valid,dtype='bool'),(clear,));store=move(key+'_stage','weight_word','weight_shared',c(0),dst,W*2,normal);body.extend((yes,no,store))
  # The actual source statement has one scalar shared destination for each
  # pair(g,tx). Its independently audited physical layout stays explicit.
  target=inv['gather_destinations'][git][0]['address'].expression
  for group in range(32):
   key=tag+'_input_'+str(group);q=e('add',c(phase*64+group*2),e('floordiv',s('tx'),c(64)));sp=e('add',e('mul',bx,c(64)),e('mod',s('tx'),c(64)));channel=e('add',e('mul',e('mod',bz,c(G)),c(CG)),e('floordiv',q,c(math.prod(KS))));batch=e('floordiv',bz,c(G));offset=e('add',e('mul',batch,c(X[1])),channel);test=e('and',e('lt',q,c(Ktot),dtype='bool'),e('lt',sp,c(S),dtype='bool'),dtype='bool')
   for d in range(p['rank']):
    output_coord=e('mod',e('floordiv',sp,c(math.prod(OS[d+1:]))),c(OS[d]));kernel_coord=e('floordiv',e('mod',q,c(math.prod(KS[d:]))),c(math.prod(KS[d+1:])));coord=e('sub',e('add',e('mul',output_coord,c(p['stride'][d])),e('mul',kernel_coord,c(p['dilation'][d]))),c(p['padding'][d]));offset=e('add',e('mul',offset,c(X[2+d])),coord);test=e('and',test,e('and',e('ge',coord,c(0),dtype='bool'),e('lt',coord,c(X[2+d]),dtype='bool'),dtype='bool'),dtype='bool')
   ds=eligible(key+'_threads',e('lt',q,c(Ktot),dtype='bool'));kids=(move(key+'_read','x','data_word',offset,c(0),2,ds),)if ds is not None else(proofnode(key+'_read_eliminated','all threads outside literal K bound'),);yes=cond(key+'_valid',test,kids);clear=mathnode(key+'_zero',zero_value(),zero_reads,'data_word');no=cond(key+'_padding',e('not',test,dtype='bool'),(clear,));dest=substitute(target,{git:c(group),'by':bycoord});store=move(key+'_stage','data_word','data_shared',c(0),dest,2,normal);body.extend((yes,no,store))
  body.append(a.sync(tag+'_operands_ready',bars[phase*2]['line']))
  ki='ki_'+str(phase);ai='a_'+str(phase);bj='b_'+str(phase);bl='bl_'+str(phase);md=normal+(ki+'_domain',)
  ar=next(v for v in rows if v['left']and v['left']['buffer']=='A_local'+suffix);arec=next(v for v in inv['records']if v.line==ar['line']);avars=arec.loops[-2:];sub={avars[0][0]:s(ki),avars[1][0]:s(ai),'by':bycoord};ra=move(tag+'_A_fragment','weight_shared','A_local'+suffix,substitute(ar['right']['offset'],sub),substitute(ar['left']['offset'],sub),8,md+(ai+'_domain',));av=vec(tag+'_A_groups',ai,(ra,))
  pattern=re.compile(r'B_local'+re.escape(suffix)+r'\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\];');match=pattern.search(by['compile_input'].payload);assert match;brec=next(v for v in inv['records']if match[2]in v.text);bvars=brec.loops[-3:];sub={bvars[0][0]:s(ki),bvars[1][0]:s(bj),bvars[2][0]:s(bl),'by':bycoord};rb=move(tag+'_B_fragment','data_shared','B_local'+suffix,substitute(integer(match[2]),sub),substitute(integer(match[1]),sub),2,md+(bj+'_domain',bl+'_domain'));bv=vec(tag+'_B_lanes',bl,(rb,));bv=vec(tag+'_B_groups',bj,(bv,))
  mat=a.node(tag+'_matrix','macro',expression=Expr('gemm','fp32'),buffer_reads=('A_local'+suffix,'B_local'+suffix,'out_local'),buffer_writes=('out_local',),matrix=MatrixOperation(M,64,16,False,False,dt,'fp32','retained native row packing '+str(p['retained_source_rows'])+'; input fragment groups qualified from actual MMA SSA, not useful-output shape'),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',dt,'true FP32 retained accumulation'),work=a.work(2*M*64*16,'semantic_flops',(ki+'_domain',)),semantic_role='matrix_explicit_physical_operands');matrix_ids.append(mat);loop=a.node(tag+'_K16_loop','for',children=(av,bv,mat),domain=ki+'_domain');a.deps.append(Dependency(tag+'_K16_carry','carry',mat,mat,None,loop,1,a.source_all()));body.extend((loop,a.sync(tag+'_operands_reuse',bars[phase*2+1]['line'])));phase_roots.append(a.node(tag+'_phase','sequence',children=tuple(body)))
 if K>1:a.deps.extend(Dependency('K_phase_carry_'+str(i),'memory',matrix_ids[i-1],matrix_ids[i],None,None,0,a.source_all())for i in range(1,K))
 # Original C accumulator32 is pruned only where the complete native graph
 # and source output bounds agree. Removed source lanes retain a fact node.
 biasbody=[];promoted={};biasplan=p['bias'];codec_ds=None
 for lane in range(32):
  key='out_'+str(lane);word='output_word_'+str(lane);a.buffer(word,(1,),dt,'private');biased='biased_value_'+str(lane)
  if p['has_bias']and lane in live:a.buffer(biased,(1,),'fp32','private')
  localrow=e('add',e('add',e('mul',e('floordiv',s('tx'),c(64)),c(32)),c(lane//16*16)),e('mod',s('tx'),c(16)));localcol=e('add',c((lane%16)//4*16+lane%4),e('mul',e('floordiv',e('mod',s('tx'),c(64)),c(16)),c(4)));oc=e('add',e('mul',e('mod',bz,c(G)),c(OG)),localrow);sp=e('add',e('mul',bx,c(64)),localcol);row_test=e('lt',localrow,c(OG),dtype='bool');test=e('and',row_test,e('lt',sp,c(S),dtype='bool'),dtype='bool');ds=eligible(key+'_threads',row_test);kids=[]
  if ds is not None:
   codec_ds=ds
   if p['has_bias']:
    owner=biasplan['lane_load_ids'][lane]
    if owner not in promoted:
     ident='bias_'+str(len(promoted));a.buffer(ident,(1,),dt,'private');a.buffer(ident+'_fp32',(1,),'fp32','private');load=move(key+'_read_bias','bias',ident,oc,c(0),2,ds);cast=mathnode(key+'_promote_bias',e('cast',a.load(ident),dtype='fp32'),(ident,),ident+'_fp32',ds);kids.extend((load,cast));promoted[owner]=ident+'_fp32'
    add=mathnode(key+'_bias_sum',e('add',a.load('out_local',(c(lane),)),a.load(promoted[owner]),dtype='fp32'),('out_local',promoted[owner]),biased,ds);kids.append(add);expr=a.load(biased);reads=(biased,)
   else:expr=a.load('out_local',(c(lane),));reads=('out_local',)
   cast=mathnode(key+'_round',e('cast',expr,dtype=dt),reads,word,ds);kids.append(cast)
  else:kids.append(proofnode(key+'_math_eliminated','source output row bound is false for all threads; native MMA/casts and accumulator lanes removed'))
  yes=cond(key+'_valid',test,kids);clear=mathnode(key+'_zero',zero_value(),zero_reads,word);no=cond(key+'_padding',e('not',test,dtype='bool'),(clear,));destination=e('add',e('mul',localrow,c(64)),localcol);stage=move(key+'_stage',word,'out_shared',c(0),destination,2,normal);biasbody.extend((yes,no,stage))
 bias_root=a.node('output_round_and_bias','sequence',children=tuple(biasbody));outready=a.sync('output_ready',bars[-1]['line'])
 # Actual final copies may be scalar/vector and some complete unrolled
 # groups are statically dead. Keep their source guards/fact markers.
 last=[];public='out_flat'if'out_flat'in m['parameters']else'out';vector=[v for v in rows if v['left']and v['left']['buffer']==public]
 if vector:
  site=vector[0];rec=next(v for v in inv['records']if v.line==site['line']);V=site['left']['bytes']//2;source=site['right']['offset'];dest=site['left']['offset']
 else:
  rec=next(v for v in inv['records']if re.match(re.escape(public)+r'\[',v.text));match=re.search(re.escape(public)+r'\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)out_shared\)\[(.*?)\];',rec.text);assert match;V=1;source=typed_coordinate(match[2],inv['bounds']).expression;dest=typed_coordinate(match[1],inv['bounds']).expression
 it,extent=rec.loops[-1]
 for group in range(extent):
  key='copy_output_'+str(group);src=substitute(source,{it:c(group),'by':bycoord});dst=substitute(dest,{it:c(group),'by':bycoord});localrow=e('floordiv',src,c(64));localcol=e('mod',src,c(64));rowtest=e('lt',localrow,c(OG),dtype='bool');test=e('and',rowtest,e('le',e('add',e('add',e('mul',bx,c(64)),localcol),c(V)),c(S),dtype='bool'),dtype='bool');ds=eligible(key+'_threads',rowtest)
  child=move(key,'out_shared',public,src,dst,V*2,ds)if ds is not None else proofnode(key+'_eliminated','entire native output vector group is beyond public group row extent');last.append(cond(key+'_guard',test,(child,)))
 outputcopies=a.node('source_output_vector_groups','sequence',children=tuple(last));support=None
 if p['codec_instructions']:
  ns=p['codec_instructions'];a.buffer('rounding_state_token',(1,),'i32','private');kind='fp16_round_pack_csr'if dt=='fp16'else'bf16_rn_round_pack';support=a.node('rounding_support','macro',buffer_writes=('rounding_state_token',),work=a.work(len(ns),'scalar_evaluations',codec_ds),native_support=NativeSupport(kind,tuple(v['id']for v in ns),len(ns),'retained native output conversion phase per eligible source row cohort','c500.native_codec.fp32_proxy/1'if dt=='fp16'else'c500.native_bf16_round_pack_proxy/2',('FP32 source math/casts separate','native CSR/representation/RNE helper slice only','spatial tail activity unknown')),types=MathTypes('i32/i64','i32','native codec carriers','native codec support','fp32','existing positive capacity proxy; no final ISA timing'))
 else:raise ValueError('direct codec mode needs explicit lowering in this family')
 root=a.node('thread_region','parallel',children=tuple(initial+phase_roots+[bias_root,outready,outputcopies]+([support]if support else[])),domain='threads')
 unknown=Unknown('coordinate-dependent branch/tail activity not materialized as one cross-CTA number','literal K/thread-empty domains removed exactly; remaining work uses declared eligible-cohort/full-candidate envelope')
 table={n.id:n for n in a.nodes};guarded=set()
 def collect(key):
  guarded.add(key)
  for child in table[key].children:collect(child)
 for n in a.nodes:
  if n.kind=='if':collect(n.id)
 for i,n in enumerate(a.nodes):
  if n.id in guarded and n.work:a.nodes[i]=replace(n,work=replace(n.work,actual_executions=unknown))
 a.links.extend((Alignment('source_K_unroll','unrolled',a.source_all(),tuple(phase_roots),'TIR serial K64 count'+str(K)+' maps to exact ordered MACA/LLVM unrolled phases with explicit FP32 carry; original source domain retained but not multiplied again'),Alignment('native_matrix_pruning','optimized',a.source_all(),tuple(matrix_ids),json.dumps({'source_M':64,'retained_source_rows':p['retained_source_rows'],'actual_M':M,'native_A_groups':AG,'live_per_thread_accumulator':len(live),'source_C_declared_lanes':32,'basis':'complete retained native MMA call/use count and proved never-observed output row groups; full shared staging retained'},sort_keys=True)),Alignment('static_eligibility','optimized',a.source_all(),tuple(n.id for n in a.nodes),json.dumps(proofs,sort_keys=True)),Alignment('rasterization_identity','lowered',a.src('tl_swizzle_header','rasterization2DRow<2>')+a.source_all(),tuple(n.id for n in a.nodes),'actual grid_y1 => panel0/height1; logical x equals physical x, logical y0 over the complete finite launch'),Alignment('public_flattened_views','lowered',a.source_all(),tuple(n.id for n in a.nodes if n.address),'host exact DLTensor data roots plus contiguous public strides and complete actual/source coordinate proof; weight_flat/out_flat are zero-offset views, no size-only alias'),Alignment('native_zero_domain','lowered',a.source_all(),tuple(prefix),json.dumps(p['zero_conversion_proof'],sort_keys=True)),Alignment('native_bias_CSE','optimized',a.source_all(),tuple(n.id for n in a.nodes if'bias'in n.id),json.dumps(biasplan,sort_keys=True))))
 ir=a.finish((root,),'nchw64_gather_matrix');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=FRONTEND_VERSION,rule_versions=(RULE,));validate_ir(ir)
 feats=('single_core_NN64','typed_NCHW_NCDHW','literal_K_pruning','native_live_MMA_rows','real_fragment_repetition','explicit_eligible_thread_domains','true_FP32_carry');sig='nchw64:'+str(X)+':'+str(p['weight_shape'])+':'+str(G);rule=Rule('m2.nchw64_gather_matrix','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),feats),(dt,dt)+( (dt,)if p['has_bias']else()),(dt,),'actual source stencil, group/channel/K flattening, FP32 retained matrix and bias/rounding','all global/shared/private paths; dead literal domains removed, actual vector widths and materialized views explicit','all2*K+1 CTA barriers retained for128 participants','source K domains/ordered unroll, eligible threads and native vector packing separated; no count from useful output or target time','fixed/1 proxies only; native live matrix row packing and helper counts from compiler evidence',a.source_all(),'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',feats,a.source_all()),'family')
 return ir,CatalogReceipt('ts-c500.production-rules/3',match,'nchw64_gather_matrix',feats,(rule,),(),(),('only original declared profiles, no new-shape capability','remaining spatial-tail activity uses explicit eligible-cohort envelope; not physical transactions or measured-path timing','native register allocation/FTZ and cache/bank schedule not certified; source scope temporaries remain separately named'))
