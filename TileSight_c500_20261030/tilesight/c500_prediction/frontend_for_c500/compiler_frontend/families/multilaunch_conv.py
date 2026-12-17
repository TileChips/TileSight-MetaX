"""Measured im2col/matrix core plus separately retained auxiliary context."""
import math,re,json
from dataclasses import replace,asdict
from .compiled import Assembly,c,s,e,CT
from .physical_address import flat
from ..pipeline_contract import model,RULE,VERSION as FRONTEND_VERSION
from ..pipeline_copies import staging
from ..native_thread_paths import thread_sets
from ..parsers.cta_coordinates import substitute
from ..parsers.c_coordinate_ir import typed_coordinate
from ..parsers.native_support import codec_slice,bf16_bias_round_pack_slice,bf16_round_pack_slice
from ..parsers.native_flow import once_on_all_completions
from ..cpu_memory_audit import value
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

def extract(bundle):
 data,p=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data);dt=p['dtype'];K=p['k_tiles'];O=p['weight_shape'][0];events,records,rows,bounds=staging(data,p);record={v.line:v for v in records};normal=('threads',);a.sym('k_iter','i64','root','loop');a.domain('main_K','root','serial','k_iter',K-1,'pipeline_main_K32','actual C main K-1; one separate tail, native literal loop/unroll proof retained');private={v['buffer']:v for v in m['private_arrays']}
 for v in m['private_arrays']:
  if not any(b.id==v['buffer']for b in a.buffers):a.buffer(v['buffer'],(v['elements'],),CT[v['ctype']],'private',sources=a.src('compile_input',v['line']))
 # Core pointer views retain exact host/TIR roots. Aux materializations are
 # independent buffers, never aliases inferred from equal element counts.
 for binding in p['selection'].core.ABI['bindings']:
  ident=binding['formal'];backing=binding['backing']
  if ident!=backing:
   if any(b.id==ident for b in a.buffers):raise ValueError('core view name already allocated')
   a.buffer(ident,binding['shape'],dt,'global','kernel_view',a.src('host','DLTensor data root '+backing)+a.src('tir',binding['line']));b=a.buf(ident);a.buffers[a.buffers.index(b)]=replace(b,alias_of=backing,byte_offset=c(0))
 for ident in(p['x_materialized'],p['weight_materialized']):
  b=a.buf(ident);a.buffers[a.buffers.index(b)]=replace(b,identity='auxiliary_materialized_kernel_input',alias_of=None,lifetime='separate outer-wrapper allocation, produced by preceding auxiliary layout kernel and consumed by measured core')
 if p['rank']==3:
  b=a.buf(p['output_backing']);a.buffers[a.buffers.index(b)]=replace(b,identity='core_output_before_auxiliary_layout',lifetime='measured core output in NDHWC; following auxiliary kernel writes separate public NCDHW out')
 offsets={v['buffer']:v['byte_offset']for v in m['shared']}
 for ident in('data_shared','weight_shared'):
  b=a.buf(ident);a.buffers[a.buffers.index(b)]=replace(b,alias_of='out_shared',byte_offset=c(offsets[ident]),lifetime='operand phase, disjoint physical intervals; full output arena reuses both after final operand barrier')
 native=ll['reachable'][0]['instructions'];zero=[v for v in native if'llvm.mxc.cvt.f32tobf16'in v['callees']and'float 0.000000e+00)'in v['text']];prefix=[];zero_proof=None
 if zero:
  if len(zero)!=1:raise ValueError('ambiguous hoisted BF16 zero')
  zero_proof=once_on_all_completions(ll['reachable'][0],zero[0]);a.buffer('native_bf16_zero',(1,),'bf16','private');z=a.math('native_bf16_zero_conversion',e('cast',c(0.,'fp32'),dtype='bf16'),(),('native_bf16_zero',),domains=normal,dest_indices=(c(0),));n=a.nodes[-1];refs=a.src('llvm',zero[0]['line']);a.nodes[-1]=replace(n,primitive_work=(PrimitiveWork('actual_single_bf16_zero','native_convert','i16','fp32','cuda',1,1,'scalar_instruction_equivalent',refs,'one retained literal-zero conversion','CFG once on all normal completions',c(1)),));prefix.append(z)
 zeroexpr=lambda dtype:a.load('native_bf16_zero')if dtype=='bf16'and zero else c(0.,dtype)
 zeroreads=lambda dtype:('native_bf16_zero',)if dtype=='bf16'and zero else()
 a.sym('init_lane','i64','root','lane');a.domain('init_lanes','root','vector','init_lane',64,'actual_private_accumulator_lanes','source float out_local[64], native literal zero initial carry');init=a.math('initialize_accumulator',c(0.,'fp32'),(),('out_local',),domains=normal+('init_lanes',),dest_indices=(s('init_lane'),));prefix.append(a.node('initialize_accumulator_lanes','vector',children=(init,),domain='init_lanes'))
 thread_receipts=[]
 def eligible(key,predicate):
  cohort=tuple(tx for tx in range(256)if bool(value(predicate,{'tx':tx,'bx':0,'by':0,'bz':0},None)));return cohort_domain(key,cohort,predicate)
 def cohort_domain(key,cohort,predicate=None):
  if len(cohort)==256:return normal
  thread_receipts.append({'id':key,'threads':cohort,'source':'complete256 thread evaluation of coordinate-only condition / conservative native CFG known-coordinate reachability'})
  if not cohort:return None
  if predicate is None:
   if cohort==tuple(range(cohort[0],cohort[-1]+1)):predicate=e('and',e('ge',s('tx'),c(cohort[0]),dtype='bool'),e('le',s('tx'),c(cohort[-1]),dtype='bool'),dtype='bool')
   else:
    predicate=e('eq',s('tx'),c(cohort[0]),dtype='bool')
    for tx in cohort[1:]:predicate=e('or',predicate,e('eq',s('tx'),c(tx),dtype='bool'),dtype='bool')
  a.domains.append(Domain(key,'root','parallel_group','tx',c(len(cohort)),predicate,'threadIdx.x','replaces full hardware threads for this instruction cohort, never an extra multiplier',a.source_all()));return(key,)
 def cond(key,test,kids):return a.node(key,'if',children=tuple(kids),condition=test)
 def combine(guards,sub):
  out=c(True,'bool')
  for expr,truth in guards:
   v=substitute(expr,sub);out=e('and',out,v if truth else e('not',v,dtype='bool'),dtype='bool')
  return out
 def copy(key,src,dst,so,do,bytes,ds):return a.node(key,'write'if a.buf(dst).space=='global'else'read',address=flat(a,src,so),destination_address=flat(a,dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=a.work(bytes,'bytes',ds,unknown=True),semantic_role='actual source scalar/vector byte transfer, original storage grouping retained')
 def assign(key,expr,reads,dst,index,ds):return a.math(key,expr,reads,(dst,),domains=ds,dest_indices=flat(a,dst,index).indices)
 def empty(key,why):
  a.sym(key+'_proof','bool','root','derived');return a.node(key,'phi',expression=c(False,'bool'),outputs=(key+'_proof',),semantic_role='proved static empty source domain: '+why)
 ops=[]
 for ordinal,event in enumerate(events):
  tag='input_'+str(ordinal);main=any(v=='k_iter'for v,n in event['loops']);serial=('main_K',)if main else();groups=[(v,n)for v,n in event['loops']if v!='k_iter']
  if len(groups)>1:raise ValueError('staging packet has unregistered nested copy groups')
  extent=groups[0][1]if groups else 1
  for group in range(extent):
   key=tag+'_'+str(group);sub={groups[0][0]:c(group)}if groups else{};V=event['width'];word=key+'_word';a.buffer(word,(V,),dt,'private',sources=a.src('compile_input',event['read_line']));test=combine(event['guards'],sub);ds=normal
   if event['source']=='weight_flat':ds=eligible(key+'_threads',test)
   read=copy(key+'_read',event['source'],word,substitute(event['source_offset'],sub),c(0),V*2,(ds or())+serial)if ds else empty(key+'_eliminated','source weight row outside declared O for every thread');yes=cond(key+'_valid',test,(read,));clears=[assign(key+'_zero_'+str(v),zeroexpr(dt),zeroreads(dt),word,c(v),normal+serial)for v in range(V)];no=cond(key+'_padding',e('not',test,dtype='bool'),clears);store=copy(key+'_stage',word,event['destination'],c(0),substitute(event['destination_offset'],sub),V*2,normal+serial);sequence=a.node(key+'_packet','sequence',children=(yes,no,store));ops.append((event['line'],main,sequence))
 bars=m['barrier_lines']
 for i,line in enumerate(bars[:4]):
  main=i<2;ops.append((line,main,a.sync(('main'if main else'tail')+('_operands_ready'if i%2==0 else'_operands_reuse'),line,('main_K',)if main else())))
 matrices=[]
 for phase,suffix in(('main',''),('tail','_1')):
  ar=next(v for v in rows if v['left']and v['left']['buffer']=='A_local'+suffix);br=next(v for v in rows if v['left']and v['left']['buffer']=='B_local'+suffix);avars=record[ar['line']].loops[-2:];bvars=record[br['line']].loops[-2:];serial=('main_K',)if phase=='main'else();ki=phase+'_ki';ag=phase+'_ag';bg=phase+'_bg'
  for ident,extent,kind in((ki,2,'serial'),(ag,2,'vector'),(bg,8,'vector')):a.sym(ident,'i64','root','loop'if kind=='serial'else'lane');a.domain(ident+'_domain','root',kind,ident,extent,'native_fragment_'+ident,'actual source fragment issue domain')
  sub={avars[0][0]:s(ki),avars[1][0]:s(ag)};ra=copy(phase+'_A_fragment','data_shared','A_local'+suffix,substitute(ar['right']['offset'],sub),substitute(ar['left']['offset'],sub),8,normal+serial+(ki+'_domain',ag+'_domain'));va=a.node(phase+'_A_groups','vector',children=(ra,),domain=ag+'_domain');sub={bvars[0][0]:s(ki),bvars[1][0]:s(bg)};rb=copy(phase+'_B_fragment','weight_shared','B_local'+suffix,substitute(br['right']['offset'],sub),substitute(br['left']['offset'],sub),8,normal+serial+(ki+'_domain',bg+'_domain'));vb=a.node(phase+'_B_groups','vector',children=(rb,),domain=bg+'_domain');mat=a.node(phase+'_matrix','macro',expression=Expr('gemm','fp32'),buffer_reads=('A_local'+suffix,'B_local'+suffix,'out_local'),buffer_writes=('out_local',),matrix=MatrixOperation(64,256,16,False,True,dt,'fp32','actual data M64xK16 and weight N256xK16 fragment maps; transpose belongs to semantic contraction, physical addresses independently audited'),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',dt,'native FP32 accumulation and carried outputs'),work=a.work(2*64*256*16,'semantic_flops',serial+(ki+'_domain',)),semantic_role='matrix_explicit_physical_operands');loop=a.node(phase+'_K16','for',children=(va,vb,mat),domain=ki+'_domain');a.deps.append(Dependency(phase+'_inner_carry','carry',mat,mat,None,loop,1,a.source_all()));ops.append((ar['line'],phase=='main',loop));matrices.append(mat)
 prefix.extend(key for line,main,key in sorted(ops)if not main and line<next(v['line']for v in m['loops']if v['variable']=='k_iter'));mainbody=tuple(key for line,main,key in sorted(ops)if main);mainloop=a.node('main_pipeline','for',children=mainbody,domain='main_K');tail=tuple(key for line,main,key in sorted(ops)if not main and line>=next(v['line']for v in m['loops']if v['variable']=='k_iter'));a.deps.extend((Dependency('main_K_carry','carry',matrices[0],matrices[0],None,mainloop,1,a.source_all()),Dependency('main_to_tail_carry','memory',matrices[0],matrices[1],None,None,0,a.source_all())))
 # Actual scalar or four-lane epilogue packets, including known shape masks.
 outstores=[v for v in rows if v['left']and v['left']['buffer']=='out_shared'];source=by['compile_input'].payload
 if outstores:
  st=outstores[0];rec=record[st['line']];V=st['left']['bytes']//2;destination=st['left']['offset']
 else:
  rec=next(v for v in records if bars[3]<v.line<bars[4]and re.search(r'\(\((?:half_t|bfloat16_t)\*\)out_shared\)\[',v.text));match=re.search(r'\(\((?:half_t|bfloat16_t)\*\)out_shared\)\[([^\]]+)\]',rec.text);destination=typed_coordinate(match[1],bounds).expression;V=1
 git,groups=rec.loops[-1];mathrecord=next((v for v in records if bars[3]<v.line<bars[4]and'out_local +'in v.text and'float4'in v.text),rec);mathguards=tuple((typed_coordinate(expr,bounds).expression,truth)for expr,truth in mathrecord.guards);biasrecord=next((v for v in records if bars[3]<v.line<bars[4]and re.search(r'\bbias(?:\[| \+)',v.text)),None);biasvector=next((v for v in rows if biasrecord and v['line']==biasrecord.line and v['right']and v['right']['buffer']=='bias'),None);biasoffset=biasvector['right']['offset']if biasvector else typed_coordinate(re.search(r'bias\[([^\]]+)\]',biasrecord.text)[1],bounds).expression if biasrecord else None;biasguards=tuple((typed_coordinate(expr,bounds).expression,truth)for expr,truth in biasrecord.guards)if biasrecord else();outbody=[]
 for group in range(groups):
  key='output_'+str(group);sub={git:c(group)};word=key+'_word';a.buffer(word,(V,),dt,'private');test=combine(mathguards,sub);ds=eligible(key+'_math_threads',test);valid=[]
  if biasrecord:
   bp=key+'_bias_fp32';a.buffer(bp,(V,),'fp32','private');bw=key+'_bias_word';a.buffer(bw,(V,),dt,'private');btest=combine(biasguards,sub);bd=eligible(key+'_bias_threads',btest);bk=[]
   if bd:
    bk.append(copy(key+'_read_bias','bias',bw,substitute(biasoffset,sub),c(0),V*2,bd));bk.extend(assign(key+'_bias_promote_'+str(v),e('cast',a.load(bw,(c(v),)),dtype='fp32'),(bw,),bp,c(v),bd)for v in range(V))
   else:bk.append(empty(key+'_bias_absent','source bias row outside O for all threads'))
   outbody.append(cond(key+'_bias_valid',btest,bk));outbody.append(cond(key+'_bias_zero',e('not',btest,dtype='bool'),tuple(assign(key+'_bias_zero_'+str(v),c(0.,'fp32'),(),bp,c(v),normal)for v in range(V))))
  if ds:
   for v in range(V):
    acc=a.load('out_local',(c(group*V+v),));reads=('out_local',)
    if biasrecord:
     addbuf=key+'_sum_'+str(v);a.buffer(addbuf,(1,),'fp32','private');valid.append(assign(key+'_sum_bias_'+str(v),e('add',acc,a.load(bp,(c(v),)),dtype='fp32'),('out_local',bp),addbuf,c(0),ds));acc=a.load(addbuf);reads=(addbuf,)
    valid.append(assign(key+'_round_'+str(v),e('cast',acc,dtype=dt),reads,word,c(v),ds))
  else:valid.append(empty(key+'_output_math_absent','entire output thread cohort masked'))
  outbody.append(cond(key+'_valid',test,valid));outbody.append(cond(key+'_padding',e('not',test,dtype='bool'),tuple(assign(key+'_zero_'+str(v),zeroexpr(dt),zeroreads(dt),word,c(v),normal)for v in range(V))));outbody.append(copy(key+'_stage',word,'out_shared',c(0),substitute(destination,sub),V*2,normal))
 epilogue=a.node('epilogue','sequence',children=tuple(outbody));ready=a.sync('output_ready',bars[4]);outcopies=[];outformal=next(v['formal']for v in p['selection'].core.ABI['bindings']if v['backing']==p['output_backing'])
 for row in rows:
  if not row['left']or row['left']['buffer']!=outformal:continue
  rec=record[row['line']];gvar,extent=rec.loops[-1];guards=tuple((typed_coordinate(expr,bounds).expression,truth)for expr,truth in rec.guards)
  for group in range(extent):
   key='copy_public_'+str(group);sub={gvar:c(group)};test=combine(guards,sub);ds=eligible(key+'_threads',test);child=copy(key,'out_shared',outformal,substitute(row['right']['offset'],sub),substitute(row['left']['offset'],sub),row['left']['bytes'],ds)if ds else empty(key+'_absent','static final output row/thread domain empty');outcopies.append(cond(key+'_valid',test,(child,)))
 if not outcopies:raise ValueError('actual core output vector copies absent')
 # Native codec may have duplicated sites in exclusive known-TX branches.
 # Charge only the corresponding thread cohorts; unknown floating predicates
 # retain a declared helper union envelope. No static-site×all-thread shortcut.
 nativepaths=thread_sets(ll['reachable'][0]);codec=codec_slice(native)if dt=='fp16'else(bf16_bias_round_pack_slice(native,64)if biasrecord else bf16_round_pack_slice(native,64));codec_nodes=[]
 if codec:
  cohorts={}
  for ins in codec:cohorts.setdefault(nativepaths[ins['block']],[]).append(ins)
  for i,(cohort,items)in enumerate(cohorts.items()):
   ds=cohort_domain('codec_cohort_'+str(i),cohort)
   if ds is None:continue
   token='codec_state_'+str(i);a.buffer(token,(1,),'i32','private');codec_nodes.append(a.node('native_output_codec_'+str(i),'macro',buffer_writes=(token,),native_support=NativeSupport('fp16_round_pack_csr'if dt=='fp16'else'bf16_rn_round_pack',tuple(v['id']for v in items),len(items),'actual instruction cohort: exact integer-coordinate reachability; unknown FP helper branches use union envelope','c500.native_codec.fp32_proxy/1'if dt=='fp16'else'c500.native_bf16_round_pack_proxy/2',('source FP32 math and storage casts separate','no arbitrary native floating/intrinsic interpreter','known shape/TX-exclusive clones never charged to every thread')),work=a.work(len(items),'scalar_evaluations',ds,unknown=True),types=MathTypes('i32/i64','i32','native output codec carriers','native codec support','fp32','positive capacity proxy; physical conversion schedule not certified')))
 root=a.node('thread_region','parallel',children=tuple(prefix+[mainloop]+list(tail)+[epilogue,ready]+outcopies+codec_nodes),domain='threads');a.links.extend((Alignment('multilaunch_public_context','lowered',a.source_all(),tuple(n.id for n in a.nodes),json.dumps({'schema':'ts-c500.multilaunch-core-context/1','measured_core':p['selection'].core.symbol,'stages':[asdict(v)for v in p['selection'].stages],'scope':'only measured core is priced; all auxiliary launch/native/host/public bindings remain evidence context. Materialized input/output roots stay distinct, aux transpose correspondence independently audited.'},sort_keys=True)),Alignment('pipeline_count_geometry','lowered',a.source_all(),tuple(n.id for n in a.nodes),json.dumps({'K_tiles':K,'main':K-1,'tail':1,'native_loop_proof':p['native_loop_proof'],'barriers':2*K+1,'A_fragment_repetition':2,'B_fragment_repetition':2,'threads':thread_receipts,'zero_conversion':zero_proof,'source_static_epilogue_groups':groups,'source_packet_lanes':V},sort_keys=True))))
 a.links.append(Alignment('rasterization_grid_x_one','lowered',a.src('tl_swizzle_header','rasterization2DRow<2>')+a.source_all(),tuple(n.id for n in a.nodes),'actual grid_x1: each panel width1, logical x0; panel2/last height1 map every physical y to the same logical y, including odd final panel. Full finite launch identity, not an origin-only assumption'))
 ir=a.finish((root,),'multilaunch_im2col_pipeline');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=FRONTEND_VERSION,rule_versions=(RULE,));validate_ir(ir)
 features=('joint_core_aux_host_binding','actual_input_packet_schedule','Kminus1_plus_tail','true_FP32_carry','exact_shared_arena_views','source_scalar_or_vector_epilogue','known_thread_cohorts');signature='multilaunch-im2col:'+str(p['input_shape'])+':'+str(p['weight_shape']);rule=Rule('m2.multilaunch_im2col_pipeline','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('cta',),features),(dt,dt),(dt,),'actual selected core gather/matrix/bias/rounding with full auxiliary provenance','materialized NHWC/KRSC inputs distinct; true per-stage pointers, layouts, vector widths, shared overlap and output views','all2*K+1 CTA barriers, actual main/tail source phases','source K serial, participants and vector lanes separate; native optimized clones use known-thread cohort proof','fixed1 projection, no target timing or legacy Program',a.source_all(),'implemented');registry=RuleRegistry();registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'cta',features,a.source_all()),'family');return ir,CatalogReceipt('ts-c500.production-rules/3',match,'multilaunch_im2col_pipeline',features,(rule,),(),(),('only original fixed profiles/dtypes','all auxiliary transformations retained as unpriced evidence context; measured core Program only','remaining geometry/FP helper path activity uses explicit candidate envelope, not exact ISA/transactions','current new-shape capability not claimed'))
