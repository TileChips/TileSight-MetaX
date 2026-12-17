"""Real nonpadded shifted2moment rows, two explicit128helpers and public views."""
from dataclasses import replace
import math,re
from .compiled import Assembly,c,s,e,DT,need
from .qualified_helper import emit as emit_helper
from ..shifted_norm_contract import validate_sources
from ..shifted_native_facts import describe
from ..row_norm_binding import proof as binding_proof
from ..literal_native_demands import demands_literal
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ..parsers.static import split_args
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.shifted_two_moment_affine/1'
def attach(a,parts,key,denominator,conditional_branches=()):
 work=demands_literal(a.by,a.ll,parts[key],denominator,conditional_branches)[0];node=a.nodes[-1];a.nodes[-1]=replace(node,primitive_work=work,types=replace(node.types,execution_work=';'.join(sorted({v.execution_dtype for v in work})),program_pricing='fp32'));return node.id

def assemble(a,f,native,binding):
 N=f['columns'];P=f['padded_columns'];W=f['width'];groups=W//4;dt=DT[f['dtype']];parts=native['parts'];padded=bool(f.get('padded_variant'));conditional=native.get('conditional_branches',());sources=a.src('inputs','actual original NCHW shape/stride/dtype')+tuple(v for key in binding['source_ids'] for v in a.src(key,'frozen forward row reshape/public argument binding'));pubx=a.buffer('public_x',binding['public_shape'],dt,'global','public_input',sources);puby=a.buffer('public_y',binding['public_shape'],dt,'global','public_output',sources)
 for key,parent in (('x',pubx.id),('y',puby.id)):
  b=a.buf(key);a.buffers[a.buffers.index(b)]=replace(b,identity='kernel_view',alias_of=parent,byte_offset=c(0),sources=b.sources+sources,lifetime='zero-offset contiguous row view of original public tensor, independently frozen-wrapper-proved')
 a.buffer('workspace_1',(128,),'fp32','shared');a.buffer('workspace',(128,),'fp32','shared')
 for key in ('workspace_1','workspace'):
  b=a.buf(key);a.buffers[a.buffers.index(b)]=replace(b,byte_offset=c(0),alias_of='workspace_1' if key=='workspace' else None,lifetime='same compiled scratch reused only after prior helper completes')
 if padded:
  # Exact active work domains are scalar/vector counts derived from the TIR
  # j<N predicate and the native (i*32+threadIdx.x/4)<49 vector guard.
  # Physical threads/groups remain in the IR tree and are recorded as
  # incorporated domains, never multiplied a second time.
  a.sym('active_input_vector','i64','root','lane');a.sym('active_input_value','i64','root','lane');a.sym('active_output_vector','i64','root','lane');a.sym('active_output_value','i64','root','lane')
  a.domain('active_input_vectors','root','vector','active_input_vector',N//4,'active_input_vector','N/4 active 8-byte copies from the source mask')
  a.domain('active_input_values','root','vector','active_input_value',N,'active_input_value','N valid center scalar values from j<N')
  a.sym('padded_square_value','i64','root','lane');a.domain('padded_square_values','root','vector','padded_square_value',P,'padded_square_value','padded square runs for all TIR lanes, including selected zero padding')
  a.domain('active_output_vectors','root','vector','active_output_vector',N//4,'active_output_vector','N/4 active 8-byte stores from the source output predicate')
  a.domain('active_output_values','root','vector','active_output_value',N,'active_output_value','N valid affine output scalar values from j<N')
 word=a.buffer('input_words',(4,),dt,'private');shiftword=a.buffer('shift_word',(1,),dt,'private');root=[]
 if f['instance']:
  sw=a.buffer('scale_word',(1,),dt,'private');bw=a.buffer('bias_word',(1,),dt,'private');channel=e('mod',s('bx'),c(f['channels']));root.append(a.move('load_row_scale','weight',sw.id,2,('threads',),source_indices=(channel,)));root.append(a.math('cast_row_scale',e('cast',a.load(sw.id),dtype='fp32'),(sw.id,),('scale',),domains=('threads',)));attach(a,parts,'weight',1,conditional);root.append(a.move('load_row_bias','bias',bw.id,2,('threads',),source_indices=(channel,)));root.append(a.math('cast_row_bias',e('cast',a.load(bw.id),dtype='fp32'),(bw.id,),('bias_row',),domains=('threads',)));attach(a,parts,'bias',1,conditional)
 root.append(a.move('load_row_shift','x',shiftword.id,2,('threads',),source_indices=(e('min',s('bx'),c(f['rows']-1)),c(0))));root.append(a.math('cast_row_shift',e('cast',a.load(shiftword.id),dtype='fp32'),(shiftword.id,),('shift',),domains=('threads',)));attach(a,parts,'shift',1,conditional)
 a.sym('ig','i64','root','lane');a.sym('iv','i64','root','lane');a.domain('input_groups','root','vector','ig',groups,'source_input_float4_groups','actual4storage words/thread/group');a.domain('input_lanes','root','vector','iv',4,'source_input_lanes','actual four values/group');col=e('add',e('mul',s('ig'),c(512)),e('mul',s('tx'),c(4)));index=e('add',e('mul',s('ig'),c(4)),s('iv'));load=a.move('load_input_group','x',word.id,8,('threads','input_groups'),source_indices=(s('bx'),col))
 if f.get('padded_variant'):
  group_active=e('lt',e('add',e('mul',s('ig'),c(32)),e('floordiv',s('tx'),c(4))),c(49),dtype='bool');li=next(i for i,n in enumerate(a.nodes) if n.id==load);a.nodes[li]=replace(a.nodes[li],address=replace(a.nodes[li].address,mask=group_active));center_expr=e('select',group_active,e('sub',e('cast',a.load(word.id,(s('iv'),)),dtype='fp32'),a.load('shift'),dtype='fp32'),c(0.,'fp32'),dtype='fp32')
 else:center_expr=e('sub',e('cast',a.load(word.id,(s('iv'),)),dtype='fp32'),a.load('shift'),dtype='fp32')
 active_input_domains=('active_input_values',) if padded else ('threads','input_groups','input_lanes');center=a.math('center_input',center_expr,(word.id,'shift'),('centered_row',),domains=active_input_domains,dest_indices=(index,));attach(a,parts,'center',W,conditional)
 if padded:
  ni=next(i for i,n in enumerate(a.nodes) if n.id==center);a.nodes[ni]=replace(a.nodes[ni],work=replace(a.nodes[ni].work,incorporated_domains=('threads','input_groups','input_lanes')))
 square_domains=('padded_square_values',) if padded else active_input_domains;v=a.load('centered_row',(index,));square=a.math('square_centered',e('mul',v,v,dtype='fp32'),('centered_row',),('squares',),domains=square_domains,dest_indices=(index,));attach(a,parts,'square',W,conditional)
 if padded:
  ni=next(i for i,n in enumerate(a.nodes) if n.id==square);a.nodes[ni]=replace(a.nodes[ni],work=replace(a.nodes[ni].work,incorporated_domains=('threads','input_groups','input_lanes')))
 vec=a.node('input_lane_vector','vector',children=(center,square),domain='input_lanes');root.append(a.node('input_group_vector','vector',children=(load,vec),domain='input_groups'))
 if padded:
  ni=next(i for i,n in enumerate(a.nodes) if n.id==load);a.nodes[ni]=replace(a.nodes[ni],work=replace(a.nodes[ni].work,domains=('active_input_vectors',),incorporated_domains=('threads','input_groups'),actual_executions=c(N//4)))
 for number,(source,acc,workspace) in enumerate((('centered_row','acc','workspace_1'),('squares','acc_squares','workspace')),1):
  prefix='p'+str(number)+'_';root.append(a.math(prefix+'initialize_sum',c(0.,'fp32'),(),(acc,),domains=('threads',)));sc=a.scope(prefix+'fold_scope','root','loop');it=prefix+'rv';domain=prefix+'private_fold';a.sym(it,'i64',sc,'loop');a.domain(domain,sc,'serial',it,W,'actual_private_fold','source C RV order and carried FP32dependency');ix=e('add',e('mul',e('bit_and',s(it),c(groups-1)),c(4)),e('shift_right',s(it),c(int(math.log2(groups)))));add=a.math(prefix+'private_add',e('add',a.load(acc),a.load(source,(ix,)),dtype='fp32'),(acc,source),(acc,),domains=('threads',domain),scope=sc,role='true source fold values; retained native FADD/CSE counts uniquely normalized, never another source-expression charge');attach(a,parts,'private'+str(number),W,conditional);lp=a.node(prefix+'private_loop','for',sc,children=(add,),domain=domain);root.append(lp);a.deps.append(Dependency(prefix+'carry','carry',add,add,None,lp,1,a.source_all()))
  if number==2:root.append(a.sync('p2_private_ready',native['barriers'][2]['line']))
  bars=native['barriers'][:2] if number==1 else native['barriers'][3:];root.extend(emit_helper(a,prefix=prefix,accumulator=acc,workspace=workspace,barriers=bars,calls=native['calls'][number-1],lane_sites=native['lanes'][number-1],threads=128))
 root.append(a.math('compute_mean',e('mul',a.load('acc'),c(1./N,'fp32'),dtype='fp32'),('acc',),('mean_val',),domains=('threads',)));attach(a,parts,'mean',1,conditional);mean=a.load('mean_val');arg=e('add',e('sub',e('div',a.load('acc_squares'),c(float(N),'fp32'),dtype='fp32'),e('mul',mean,mean,dtype='fp32'),dtype='fp32'),c(1e-5,'fp32'),dtype='fp32');root.append(a.math('compute_rstd',e('rsqrt',arg,dtype='fp32'),('acc_squares','mean_val'),('rstd',),domains=('threads',)));attach(a,parts,'rstd',1,conditional)
 if f['instance']:
  root.append(a.math('scale_rstd',e('mul',a.load('scale'),a.load('rstd'),dtype='fp32'),('scale','rstd'),('scale',),domains=('threads',)));attach(a,parts,'scale',1,conditional)
 a.sym('og','i64','root','lane');a.sym('ov','i64','root','lane');a.domain('output_groups','root','vector','og',groups,'actual_output_uint2_groups','compiled4outputwords perthread/group');a.domain('output_lanes','root','vector','ov',4,'output_scalar_lanes','four true storage results/group');out=a.buffer('y_local_cast',(4,),dt,'private');local=e('add',e('mul',s('og'),c(4)),s('ov'));col=e('add',e('mul',s('og'),c(512)),e('mul',s('tx'),c(4)));x=e('sub',a.load('centered_row',(local,)),a.load('mean_val'),dtype='fp32');body=[]
 if f['instance']:expr=e('cast',e('add',e('mul',x,a.load('scale'),dtype='fp32'),a.load('bias_row'),dtype='fp32'),dtype=dt);reads=('centered_row','mean_val','scale','bias_row')
 else:
  weight=a.buffer('weight_local_cast_1',(4,),dt,'private');bias=a.buffer('bias_local_cast_2',(4,),dt,'private');channel=e('add',e('mul',e('mod',s('bx'),c(32)),c(4)),e('floordiv',col,c(1024)));body.extend((a.move('load_output_weight','weight',weight.id,2,('threads','output_groups'),source_indices=(channel,)),a.move('load_output_bias','bias',bias.id,2,('threads','output_groups'),source_indices=(channel,))));w=e('cast',a.load(weight.id,(c(0),)),dtype='fp32');b=e('cast',a.load(bias.id,(c(0),)),dtype='fp32');expr=e('cast',e('add',e('mul',e('mul',x,a.load('rstd'),dtype='fp32'),w,dtype='fp32'),b,dtype='fp32'),dtype=dt);reads=('centered_row','mean_val','rstd',weight.id,bias.id)
 output_domains=('active_output_values',) if padded else ('threads','output_groups','output_lanes');value=a.math('output_value',expr,reads,(out.id,),domains=output_domains,dest_indices=(s('ov'),));attach(a,parts,'output',W,conditional)
 if padded:
  ni=next(i for i,n in enumerate(a.nodes) if n.id==value);a.nodes[ni]=replace(a.nodes[ni],work=replace(a.nodes[ni].work,incorporated_domains=('threads','output_groups','output_lanes')))
 vec=a.node('output_lane_vector','vector',children=(value,),domain='output_lanes');store=a.move('store_output',out.id,'y',8,('threads','output_groups'),dest_indices=(s('bx'),col))
 if padded:
  group_active=e('lt',e('add',e('mul',s('og'),c(32)),e('floordiv',s('tx'),c(4))),c(49),dtype='bool');si=next(i for i,n in enumerate(a.nodes) if n.id==store);a.nodes[si]=replace(a.nodes[si],destination_address=replace(a.nodes[si].destination_address,mask=group_active));a.nodes[si]=replace(a.nodes[si],work=replace(a.nodes[si].work,domains=('active_output_vectors',),incorporated_domains=('threads','output_groups'),actual_executions=c(N//4)));active_if=a.node('output_group_active','if',children=(vec,store),condition=group_active);root.append(a.node('output_group_vector','vector',children=(active_if,),domain='output_groups'))
 else:
  body.extend((vec,store));root.append(a.node('output_group_vector','vector',children=tuple(body),domain='output_groups'))
 a.links.append(Alignment('original_public_row_views','proved_optimization',sources,('load_input_group','store_output'),'frozen operator contiguous identity, selected/inherited kernel reshape(-1,D) and returnoriginalshape, actual NCHW metadata and core M/D; distinct public roots and zerooffset core views.'))
 if padded:a.links.append(Alignment('masked_784_activity','source_projection',a.src('tir','j < 784 masked row loop')+a.src('compile_input','(i*32+threadIdx.x/4)<49'),('load_input_group','center_input','square_centered','output_value','store_output'),'Exactly 196 active 8-byte vector loads/stores, 784 valid center/output scalars and 1024 square operations (including padded selected zeros) per row are separately represented. Physical thread/group/vector domains remain in the execution tree and are recorded as incorporated into active-count domains, so neither padding nor participants are multiplied into work twice.'))
 a.links.append(Alignment('shifted_two_moments_native','multi_source_normalization',a.source_all(),tuple(n.id for n in a.nodes),'Complete source centered/square/FP32fold/control retained. Private square first0+value eliminated in LLVM and only retained native instructions priced; two shared helpers alias scratch, disjoint lane/primitive ownership, publicrsqrt and finalcodec uniquely owned. Identical per4vector affine channel is scalar-loaded into slot0, broadcast via same scalar load in all four value lanes; original four-slot source allocations remain, no adjacent-channel vector load is invented. Compiler may hoist/CSE affine loads and independent scalar prep; canonical source schedule is an explicit projection.'));return a.finish((a.node('thread_region','parallel',children=tuple(root),domain='threads'),),'shifted_two_moment_affine')

def extract(bundle):
 try:data,f=validate_sources(bundle);by,t,m,h,ll,r=data;binding=binding_proof(by,t,f['instance']);native=describe(ll,m['parameters'],f['columns'],f['padded_columns'])
 except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
  from ..parsers.static import UnsupportedSyntax
  raise UnsupportedSyntax(str(ex)) from ex
 a=Assembly(bundle,data);ir=assemble(a,f,native,binding);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-shifted-two-moment-affine/1',rule_versions=(RULE,));dt=DT[f['dtype']];features=('closed_shifted2moment_source_native','true_public_row_views','two_disjoint128helpers','true_privatecarry_and_RVlayout','SDK_publicrsqrt','unique_native_primitive_ownership');sig='shifted2moment:'+dt+':'+str(f['columns'])+':'+str(f['instance']);refs=a.source_all();rule=Rule('m2.shifted_two_moment_affine','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),(dt,),'row shift, two centered moments, FP32mean/variance+eps/publicrsqrt, true channel affine association','explicit typed global/private paths, NCHW/corezerooffset aliases, aliased shared scratch with two helper lifetimes','two128helpers/14native exchanges/5CTA rounds, all results live on128threads','source RV carry and retained native CSE/count normalization; no targettimes','LLVM lane-equivalents and explicit source/private/thread domains',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family');decl={}
 for line in by['llvm'].payload.splitlines():
  found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
  if found:decl[found[2]]=(re.findall(TYPE_RE,found[1])[-1],tuple(re.match(TYPE_RE,x)[0] for x in split_args(found[3]) if x))
 intr=[]
 for symbol in sorted({c for fn in ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
  need(symbol in decl,'unknown shifted-normalization target signature');ret,args=decl[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']];intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified complete source/native/header/publichelper data graph','actual byte/codec/exchange effects','unique retained native ownership, no layer/site/thread duplication','independent complete IR/Program/value audit mandatory',tuple(a.src('llvm',i['line'])[0] for i in sites)))
 validate_ir(ir);return ir,CatalogReceipt('ts-c500.production-rules/3',match,'shifted_two_moment_affine',features,(rule,),(),tuple(intr),('original nonpadded support only; S2masks/correction need separateadaptation','source math/precision versus actual native work/pricing separated','synthetic bounded values not originalinputs/deviceULP/FTZ/finalISA/physicalcost proof'))
