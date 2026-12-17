"""Actual Conv1d im2col gather, padded tiles, FP32 NN MMA and bias."""
import re,json
from dataclasses import replace
from .compiled import Assembly,c,s,e,CT
from .refinements import flat_address,add_codec
from ..conv1d_contract import model,RULE,VERSION as FRONTEND_VERSION
from ..parsers.copy_sites import named_storage_copy_sites,integer
from ..parsers.cta_coordinates import row_rasterization,substitute
from ..parsers.native_support import bf16_bias_round_pack_slice
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

def extract(bundle):
 data,p=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data);dt=p['dtype'];C=p['channels'];L=p['input_length'];O=p['outputs'];KW=p['kernel'];OL=p['output_length'];K=p['k_tiles'];Ktot=p['k_total'];stride=p['stride']
 proof=a.src('conv1d_impl','Conv1dKernel._get_weight_flat -> weight.permute(0,2,1).contiguous().view(O,KwCi)')+a.src('conv_common','_launch actual public/core arguments')
 a.buffer('public_weight',(O,C,KW),dt,'global','public_input',proof+a.src('inputs','/tensors/1'));b=a.buf('weight_flat');a.buffers[a.buffers.index(b)]=replace(b,identity='wrapper_materialized_kernel_input',lifetime='out-of-core contiguous OKwCi transform; separate allocation from original OCiKw public weight',sources=b.sources+proof)
 b=a.buf('out_shared');a.buffers[a.buffers.index(b)]=replace(b,alias_of='weight_shared',byte_offset=c(0),lifetime='after K operand lifetime, shared output tile reuses byte0 weight staging')
 arrays={v['buffer']:v for v in m['private_arrays']}
 for ident in ('A_local','B_local'):v=arrays[ident];a.buffer(ident,(v['elements'],),CT[v['ctype']],'private',sources=a.src('compile_input',v['line']))
 rows=named_storage_copy_sites(by['compile_input'].payload,{b.id for b in a.buffers});wload=next(v for v in rows if v['right']and v['right']['buffer']=='weight_flat');wdest=next(v for v in rows if v['left']and v['left']['buffer']=='weight_shared');fa=next(v for v in rows if v['left']and v['left']['buffer']=='A_local');W=wload['right']['bytes']//2
 for ident,shape,dtype in [('weight_zero',(W,),dt),('data_word',(1,),dt),('output_word',(1,),dt),('biased_value',(1,),'fp32')]:a.buffer(ident,shape,dtype,'private')
 a.sym('bz','i64','root','block')
 for ident,kind,n,dim in [('kk','serial',K,'source_K128'),('ki','serial',8,'native_MMA_K16'),('weight_group','vector',8192//(128*W),'native_weight_copy_groups'),('weight_lane','vector',W,'native_weight_vector_lanes'),('gather_k','vector',128,'native_gather_K_index'),('a_group','vector',2,'native_A_uint2_groups'),('b_group','vector',8,'native_B_scalar_groups'),('b_lane','vector',4,'native_B_scalar_lanes'),('zero_lane','vector',64,'native_accumulator_lanes'),('output_group','vector',32 if C==80 else 64,'native_output_copy_groups')]:
  a.sym(ident,'i64','root','loop'if kind=='serial'else'lane');a.domain(ident+'_domain','root',kind,ident,n,dim,'original source/native domain; never multiply source tile parallel work and hardware threads twice')
 normal=('threads',);kd=normal+('kk_domain',);wd=kd+('weight_group_domain',);gd=kd+('gather_k_domain',);md=kd+('ki_domain',);bx,bycoord=row_rasterization(p['grid'][0],p['grid'][1]);coords={'bx':bx,'by':bycoord,'bz':s('bz')}
 def move(key,src,dst,so,do,n,ds):return a.node(key,'write'if a.buf(dst).space=='global'else'read',address=flat_address(a,src,so),destination_address=flat_address(a,dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=a.work(n,'bytes',ds),semantic_role='actual issued lowered typed transfer; vector widths are explicitly scalarized only where declared')
 def math(key,expr,rs,dst,ds,index=None):return a.math(key,expr,rs,(dst,),domains=ds,dest_indices=flat_address(a,dst,c(0)if index is None else index).indices)
 def vector(key,it,kids):return a.node(key,'vector',children=tuple(kids),domain=it+'_domain')
 def cond(key,guard,kids):return a.node(key,'if',children=tuple(kids),condition=guard)
 initialize=math('zero_accumulator',c(0.,'fp32'),(),'out_local',normal+('zero_lane_domain',),s('zero_lane'));zero=vector('zero_accumulator_lanes','zero_lane',(initialize,))
 # Actual copy vectorization depends on K_total (uint4 versus uint1).
 wg=next(v['variable']for v in m['loops']if v['line']<wload['line']and v['line']>10 and v['extent']==8192//(128*W));nativewd=wdest['left']['offset'];wdst=substitute(nativewd,{**coords,wg:s('weight_group')})
 # A uint4 groups eight rows with16 lane groups; uint1 groups two rows
 # with64 lane groups. Both formulas cover all64×128 source weights once.
 wr=e('add',e('mul',bycoord,c(64)),e('add',e('mul',s('weight_group'),c(128//(128//W))),e('floordiv',s('tx'),c(128//W))))
 wc=e('add',e('mul',s('kk'),c(128)),e('mul',e('mod',s('tx'),c(128//W)),c(W)));waddr=e('add',e('mul',wr,c(Ktot)),wc);validw=e('and',e('lt',wr,c(O),dtype='bool'),e('le',e('add',wc,c(W)),c(Ktot),dtype='bool'),dtype='bool')
 loadw=move('load_weight','weight_flat','weight_shared',waddr,wdst,2*W,wd);truew=cond('valid_weight',validw,(loadw,));zw=math('zero_weight_word',c(0.,dt),(),'weight_zero',wd+('weight_lane_domain',),s('weight_lane'));zwv=vector('zero_weight_lanes','weight_lane',(zw,));zws=move('store_zero_weight','weight_zero','weight_shared',c(0),wdst,2*W,wd);falsew=cond('padded_weight',e('not',validw,dtype='bool'),(zwv,zws));weightgroups=vector('weight_copy_groups','weight_group',(truew,falsew))
 # Source fast and masked branches have identical addresses/effects. Retain
 # their predicate/SSA choice explicitly, factor the identical transfer at
 # the join after proving fast=>valid in the independent coordinate audit.
 kval=e('add',e('mul',s('kk'),c(128)),s('gather_k'));sp=e('add',e('mul',bx,c(128)),s('tx'));ci=e('mod',kval,c(C));kw=e('floordiv',kval,c(C));il=e('add',e('mul',sp,c(stride)),kw)
 validx=e('and',e('lt',kval,c(Ktot),dtype='bool'),e('and',e('lt',sp,c(OL),dtype='bool'),e('and',e('ge',il,c(0),dtype='bool'),e('lt',il,c(L),dtype='bool'),dtype='bool'),dtype='bool'),dtype='bool')
 tilebegin=e('mul',bx,c(128));tileend=e('sub',e('add',tilebegin,c(128)),c(1));fast=e('and',e('lt',tileend,c(OL),dtype='bool'),e('and',e('ge',e('mul',tilebegin,c(stride)),c(0),dtype='bool'),e('and',e('lt',e('add',e('mul',tileend,c(stride)),c(KW-1)),c(L),dtype='bool'),e('le',e('mul',e('add',s('kk'),c(1)),c(128)),c(Ktot),dtype='bool'),dtype='bool'),dtype='bool'),dtype='bool')
 a.sym('fastpath_choice','bool','root','phi');a.sym('fastpath_true','bool','root','phi');a.sym('fastpath_false','bool','root','phi');yesphi=a.node('fastpath_true_value','phi',outputs=('fastpath_true',),expression=c(True,'bool'));nophi=a.node('fastpath_false_value','phi',outputs=('fastpath_false',),expression=c(False,'bool'));fastyes=cond('source_fast_path',fast,(yesphi,));fastno=cond('source_masked_path',e('not',fast,dtype='bool'),(nophi,));merge=a.node('fastpath_join','phi',outputs=('fastpath_choice',),expression=Expr('phi','bool',(s('fastpath_true','bool'),s('fastpath_false','bool'))))
 a.deps.extend((Dependency('fastpath_true_edge','ssa',yesphi,merge,'fastpath_true',None,0,a.source_all()),Dependency('fastpath_false_edge','ssa',nophi,merge,'fastpath_false',None,0,a.source_all())))
 pattern=re.compile(r'\(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\] =');match=pattern.search(by['compile_input'].payload);assert match;sourceiter=next(v['variable']for v in m['loops']if v['extent']==128 and v['line']<by['compile_input'].payload[:match.start()].count('\n')+1);dstdata=substitute(integer(match[1]),{**coords,sourceiter:s('gather_k')})
 xoffset=e('add',e('mul',ci,c(L)),il);loadx=move('read_input','x','data_word',xoffset,c(0),2,gd);readif=cond('valid_input',validx,(loadx,));zerox=math('zero_input_word',c(0.,dt),(),'data_word',gd);paddingif=cond('padded_input',e('not',validx,dtype='bool'),(zerox,));writex=move('stage_input','data_word','data_shared',c(0),dstdata,2,gd);gathers=vector('im2col_gather','gather_k',(fastyes,fastno,merge,readif,paddingif,writex))
 native=[v for f in ll['reachable']for v in f['instructions']];bars=[v for v in native if 'llvm.mxc.barrier'in v['callees']]
 ready=a.sync('operands_ready',bars[0]['line'],('kk_domain',));reuse=a.sync('operands_reuse',bars[1]['line'],('kk_domain',))
 ap=substitute(fa['right']['offset'],{'i_3':s('a_group'),**coords});ad=substitute(fa['left']['offset'],{'i_3':s('a_group'),**coords});la=move('read_A_fragment','weight_shared','A_local',ap,ad,8,md+('a_group_domain',));av=vector('A_fragments','a_group',(la,))
 match=re.search(r'B_local\[(.*?)\] = \(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\];',by['compile_input'].payload);assert match;fromparts={'j':s('b_group'),'local_id':s('b_lane'),**coords};bp=substitute(integer(match[2]),fromparts);bd=substitute(integer(match[1]),fromparts);lb=move('read_B_fragment','data_shared','B_local',bp,bd,2,md+('b_group_domain','b_lane_domain'));bv=vector('B_fragment_lanes','b_lane',(lb,));bv=vector('B_fragments','b_group',(bv,))
 matrix=a.node('matrix_contract','macro',expression=Expr('gemm','fp32'),buffer_reads=('A_local','B_local','out_local'),buffer_writes=('out_local',),matrix=MatrixOperation(64,128,16,False,False,dt,'fp32','actual weight OKwCi × im2col NN tile; physical A once/B twice K16 fragments and native ABI qualified independently'),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',dt,'FP32 true accumulator'),work=a.work(2*64*128*16,'semantic_flops',('kk_domain','ki_domain')),semantic_role='matrix_explicit_physical_operands')
 inner=a.node('matrix_K16_loop','for',children=(av,bv,matrix),domain='ki_domain');outer=a.node('source_K128_loop','for',children=(weightgroups,gathers,ready,inner,reuse),domain='kk_domain');a.deps.extend((Dependency('inner_carry','carry',matrix,matrix,None,inner,1,a.source_all()),Dependency('outer_carry','carry',matrix,matrix,None,outer,1,a.source_all())))
 # Native bias reads are retained per actual SSA owner (32 paired loads for
 # S1,64 scalar loads for S2), not guessed from repeated scalar expressions.
 biasplan=p['bias'];biasbody=[];promoted={}
 for lane,owner in enumerate(biasplan['lane_load_ids']):
  localrow=e('add',e('add',e('mul',e('floordiv',s('tx'),c(64)),c(32)),c((lane//32)*16)),e('mod',s('tx'),c(16)));localcol=e('add',c(((lane%32)//4)*16+lane%4),e('mul',e('floordiv',e('mod',s('tx'),c(64)),c(16)),c(4)));oc=e('add',e('mul',bycoord,c(64)),localrow);ol=e('add',e('mul',bx,c(128)),localcol);guard=e('and',e('lt',oc,c(O),dtype='bool'),e('lt',ol,c(OL),dtype='bool'),dtype='bool');prefix='lane_'+str(lane);kids=[]
  if owner not in promoted:
   ident='bias_'+str(len(promoted));a.buffer(ident,(1,),dt,'private');a.buffer(ident+'_fp32',(1,),'fp32','private');load=move(prefix+'_read_bias','bias',ident,oc,c(0),2,normal);promote=math(prefix+'_promote_bias',e('cast',a.load(ident),dtype='fp32'),(ident,),ident+'_fp32',normal);promoted[owner]=ident+'_fp32'
   if C==80:biasbody.extend((load,promote))
   else:kids.extend((load,promote))
  add=math(prefix+'_add_bias',e('add',a.load('out_local',(c(lane),)),a.load(promoted[owner]),dtype='fp32'),('out_local',promoted[owner]),'biased_value',normal);rounding=math(prefix+'_round_output',e('cast',a.load('biased_value'),dtype=dt),('biased_value',),'output_word',normal);kids.extend((add,rounding));true=cond(prefix+'_valid_output',guard,kids);clear=math(prefix+'_zero_padding',c(0.,dt),(),'output_word',normal);false=cond(prefix+'_padded_output',e('not',guard,dtype='bool'),(clear,))
  outputphysical=e('add',e('add',e('add',e('mul',e('floordiv',s('tx'),c(64)),c(4096)),c((lane//32)*2048)),e('mul',e('mod',s('tx'),c(16)),c(128))),localcol);store=move(prefix+'_stage_output','output_word','out_shared',c(0),outputphysical,2,normal);biasbody.extend((true,false,store))
 biasregion=a.node('bias_and_rounding','sequence',children=tuple(biasbody));outputready=a.sync('output_ready',bars[-1]['line']);V=2 if C==80 else 1;row=e('add',e('mul',s('output_group'),c(V)),e('floordiv',s('tx'),c(128//V)));col=e('mul',e('mod',s('tx'),c(128//V)),c(V));outglobal=e('add',e('mul',e('add',e('mul',bycoord,c(64)),row),c(OL)),e('add',e('mul',bx,c(128)),col));readshared=e('add',e('mul',s('output_group'),c(128*V)),e('mul',s('tx'),c(V)));copy=move('store_output','out_shared','out',readshared,outglobal,2*V,normal+('output_group_domain',));outguard=e('le',e('add',e('add',e('mul',bx,c(128)),col),c(V)),c(OL),dtype='bool');copyguard=cond('output_tail',outguard,(copy,));copygroups=vector('output_copy_groups','output_group',(copyguard,))
 codec=None
 if C==1:
  intrinsic='llvm.convert.to.fp16.f32'if dt=='fp16'else'llvm.mxc.cvt.f32tobf16'
  defs={v['result']:v for v in native if v['result']};allconverts=[v for v in native if intrinsic in v['callees']];converts=[v for v in allconverts if len(v['operands'])==1 and defs[v['operands'][0]]['opcode']=='fadd'];assert len(converts)==64,'complete direct scalar output conversion required'
  from ..parsers.value_work import RULES
  assert RULES[intrinsic]['returns']=='i16'and RULES[intrinsic]['arguments']==['float']
  for lane,ins in enumerate(converts):
   add=next(v for v in native if v['opcode']=='fadd'and v['result']in ins['operands']);assert p['bias']['lane_load_ids'][lane]in p['bias']['load_ids']
   key='lane_'+str(lane)+'_round_output';node=next(n for n in a.nodes if n.id==key);ref=a.src('llvm',ins['line'])
   primitive=PrimitiveWork('direct_scalar_convert_'+str(lane),'native_convert','i16','fp32','cuda',1,1,'scalar_instruction_equivalent',ref,'one admitted source scalar FP32->storage conversion; no separate CSR/packed helper exists','conditional native output activity retained',Unknown('output mask suppresses some scalar conversions','full candidate envelope'),0.)
   a.nodes[a.nodes.index(node)]=replace(node,sources=node.sources+ref,types=replace(node.types,llvm_representation='i16',execution_work='FP32 to '+dt+' scalar conversion'),primitive_work=(primitive,))
 elif dt=='fp16':codec=add_codec(a,'root',normal)
 else:
  support=bf16_bias_round_pack_slice(native,64);assert support,'closed native BF16 biased rounding required';a.buffer('bf16_codec_token',(1,),'i32','private');codec=a.node('rounding_support','macro',buffer_writes=('bf16_codec_token',),work=a.work(len(support),'scalar_evaluations',normal),native_support=NativeSupport('bf16_rn_round_pack',tuple(v['id']for v in support),len(support),'complete native biased output conversion phase per thread','c500.native_bf16_bias_round_pack_proxy/1',('FP32 bias add excluded from codec','NaN canonicalization','RNE high-word extraction/pack')),types=MathTypes('i32/i64','bf16','native float/integer carriers','native codec support','fp32','explicit fixed positive proxy'))
 # Guarded source facts remain unknown actual work, even for deterministic
 # geometry. Program's full-bound envelope is explicitly distinct.
 nodes={n.id:n for n in a.nodes};under=set()
 def collect(id):
  under.add(id)
  for child in nodes[id].children:collect(child)
 for n in a.nodes:
  if n.kind=='if':collect(n.id)
 unknown=Unknown('CTA coordinate/tail or conditional path-dependent active work; exact input/kernel activity not sampled','declared full candidate/reachable-path envelope, not actual executed count or a latency upper bound')
 for i,n in enumerate(a.nodes):
  if n.id in under and n.work:a.nodes[i]=replace(n,work=replace(n.work,actual_executions=unknown))
 zero_convert=()
 if C==1 and dt=='bf16':
  z=[v for v in allconverts if v not in converts];assert len(z)==1 and 'float 0.000000e+00)'in z[0]['text'],'one native hoisted BF16 zero conversion required'
  a.buffer('bf16_zero_value',(1,),'bf16','private');zn=math('native_zero_conversion',e('cast',c(0.,'fp32'),dtype='bf16'),(),'bf16_zero_value',normal);node=a.nodes[-1];ref=a.src('llvm',z[0]['line']);pw=PrimitiveWork('native_bf16_zero','native_convert','i16','fp32','cuda',1,1,'scalar_instruction_equivalent',ref,'single hoisted scalar BF16 zero conversion, not repeated per masked assignment','unconditional per thread',c(1),0.);a.nodes[-1]=replace(node,sources=node.sources+ref,primitive_work=(pw,),types=replace(node.types,llvm_representation='i16',execution_work='FP32 to BF16 hoisted zero'));zero_convert=(zn,)
 root=a.node('thread_region','parallel',children=zero_convert+(zero,outer,biasregion,outputready,copygroups)+((codec,)if codec else()),domain='threads')
 a.links.extend((Alignment('weight_materialization','lowered',proof,tuple(n.id for n in a.nodes if 'weight'in n.id),'public weight[oc,ci,kw] -> separate weight_flat[oc,kw*C+ci]; outer wrapper copy excluded from measured core, no alias inferred'),Alignment('source_fastpath_factorization','multi_source_normalization',a.source_all(),(fastyes,fastno,merge,readif,paddingif,writex),'actual fast/slow choice kept with typed phi. Same addresses and shared effects factor to the join; geometry proof establishes fast=>valid, so normalized masked read/fill has identical source value/memory semantics without adding two source layers of work'),Alignment('native_swizzle','lowered',a.src('tl_swizzle_header','rasterization2DRow<2>')+a.source_all(),tuple(n.id for n in a.nodes),'physical bx/by mapped to logical row rasterization including partial panel'),Alignment('native_bias_CSE','optimized',a.source_all(),tuple(n.id for n in a.nodes if 'bias'in n.id),json.dumps(biasplan,sort_keys=True))))
 ir=a.finish((root,),'conv1d_im2col_bias');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=FRONTEND_VERSION,rule_versions=(RULE,));validate_ir(ir)
 feats=('original_conv1d','OKwCi_materialization','scalar_im2col','K128_padding','NN_MMA_FP32','actual_bias_CSE','shared_output_reuse');sig=f'conv1d:{C}:{L}:{O}:{KW}:{stride}';rule=Rule('m2.conv1d_im2col_bias','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),feats),(dt,dt,dt),(dt,),'original Conv1d K order, spatial strides, masked gathers, FP32 MMA/bias and explicit storage rounding','native weight vectors/data scalar gather/physical fragments/shared output/global copy; materialized weight is not public alias','2*K128+1 CTA barriers with true inner/outer FP32 carry','threads/vector/serial domains separated; actual mask counts unknown with declared full candidate envelope','existing fixed/1 proxies only; no target latency',a.source_all(),'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',feats,a.source_all()),'family')
 return ir,CatalogReceipt('ts-c500.production-rules/3',match,'conv1d_im2col_bias',feats,(rule,),(),(),('original two spatial profiles/dtypes only; no new shape capability','common-effect fast-path normalization explicitly proved; native full CFG retained','full-bound candidate and scalar/vector issue proxies; final ISA/cache/bank/FTZ costs not certified'))
