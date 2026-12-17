"""Actual private or shared/serial two-pass LayerNorm -> faithful typed IR."""
from dataclasses import replace
import math
from .compiled import Assembly,c,s,e,DT
from .qualified_helper import emit as emit_helper
from .native_group import close
from .receipts import scalar_catalog
from ..layer_norm_contract import validate_sources
from ..two_pass_native_facts import describe
from ..literal_native_demands import demands_literal
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.two_pass_layer_norm/1'
def attach(a,parts,key,denom):
 work=demands_literal(a.by,a.ll,parts[key],denom)[0];n=a.nodes[-1];a.nodes[-1]=replace(n,primitive_work=work,types=replace(n.types,execution_work=';'.join(sorted({v.execution_dtype for v in work})),program_pricing='fp32'));return n.id

def assemble(a,f,native):
 N=f['columns'];W=f['width'];staged=f['staged'];G=W//8;dt=DT[f['dtype']];parts=native['parts'];root=[]
 for key in ('workspace_1','workspace'):
  a.buffer(key,(128,),'fp32','shared');b=a.buf(key);a.buffers[a.buffers.index(b)]=replace(b,byte_offset=c(N*2 if staged and key=='workspace_1' else 0),alias_of='workspace_1' if key=='workspace' else None,lifetime='two nonoverlapping helper scratch lifetimes; separate live shared input if staged')
 a.sym('ig','i64','root','lane');a.domain('input_groups','root','vector','ig',G,'actual_uint4_input_groups','8storage words per128thread/group');col=e('add',e('mul',s('ig'),c(1024)),e('mul',s('tx'),c(8)));dst='shared_buf' if staged else 'x_local';copy=a.move('load_input','x',dst,16,('threads','input_groups'),source_indices=(s('bx'),col),dest_indices=(c(0),col) if staged else (e('mul',s('ig'),c(8)),));root.append(a.node('input_copy_vector','vector',children=(copy,),domain='input_groups'))
 if staged:
  root.append(a.sync('input_ready',native['barriers'][0]['line']));a.buffer('fold_word',(1,),dt,'private');a.buffer('fold_value',(1,),'fp32','private')
 else:
  a.sym('cg','i64','root','lane');a.sym('cv','i64','root','lane');a.domain('cast_groups','root','vector','cg',W//4,'float4_cast_groups','compiled source private cast groups');a.domain('cast_lanes','root','vector','cv',4,'cast_lanes','4scalar words');ix=e('add',e('mul',s('cg'),c(4)),s('cv'));cast=a.math('cast_input',e('cast',a.load('x_local',(ix,)),dtype='fp32'),('x_local',),('x_f32',),domains=('threads','cast_groups','cast_lanes'),dest_indices=(ix,));attach(a,parts,'input1',W);root.append(a.node('cast_group_vector','vector',children=(a.node('cast_lane_vector','vector',children=(cast,),domain='cast_lanes'),),domain='cast_groups'))
 for number in (1,2):
  p='p'+str(number)+'_';sc=a.scope(p+'fold_scope','root','loop');it=p+'rv';dom=p+'private_fold';a.sym(it,'i64',sc,'loop');a.domain(dom,sc,'serial',it,W,'source_private_fold','actual64 serial shared loads or privateRV recurrence');expanded=[];children=[]
  if number==2:
   if staged:root.append(a.sync('p2_start',native['barriers'][4]['line']))
   else:
    a.sym('sq','i64','root','lane');a.domain('square_lanes','root','vector','sq',W,'private_square_transform','source elementwise variance about firstpass mean');v=e('sub',a.load('x_f32',(s('sq'),)),a.load('mean_val'),dtype='fp32');square=a.math('square_deviation',e('mul',v,v,dtype='fp32'),('x_f32','mean_val'),('x_f32',),domains=('threads','square_lanes'),dest_indices=(s('sq'),));attach(a,parts,'squares',W);root.append(a.node('square_vector','vector',children=(square,),domain='square_lanes'))
  target='x_f32' if staged else 'acc';init=a.math(p+'initialize_sum',c(0.,'fp32'),(),(target,),domains=('threads',));expanded.append(init);children.append(init);body=[]
  if staged:
   ix=e('add',e('mul',s(it),c(128)),s('tx'));body.append(a.move(p+'read_word','shared_buf','fold_word',2,('threads',dom),sc,source_indices=(c(0),ix)));cast=a.math(p+'cast_word',e('cast',a.load('fold_word'),dtype='fp32'),('fold_word',),('fold_value',),domains=('threads',dom),scope=sc);expanded.append(cast);body.append(cast);v=a.load('fold_value')
   if number==2:v=e('sub',v,a.load('mean_val'),dtype='fp32');v=e('mul',v,v,dtype='fp32')
   reads=(target,'fold_value')+(('mean_val',) if number==2 else ())
  else:ix=e('add',e('mul',e('bit_and',s(it),c(G-1)),c(8)),e('shift_right',s(it),c(int(math.log2(G)))));v=a.load('x_f32',(ix,));reads=('acc','x_f32')
  add=a.math(p+'private_add',e('add',a.load(target),v,dtype='fp32'),reads,(target,),domains=('threads',dom),scope=sc);expanded.append(add);body.append(add);lp=a.node(p+'private_loop','for',sc,children=tuple(body),domain=dom);children.append(lp);a.deps.append(Dependency(p+'carry','carry',add,add,None,lp,1,a.source_all()))
  if staged:
   init=a.math(p+'initialize_acc',c(0.,'fp32'),(),('acc',),domains=('threads',));seed=a.math(p+'seed_acc',e('add',a.load('acc'),a.load('x_f32'),dtype='fp32'),('acc','x_f32'),('acc',),domains=('threads',));expanded.extend((init,seed));children.extend((init,seed))
  selected=parts['private'+str(number)]+(parts['input1'] if staged and number==1 else parts['squares'] if staged else []);primitive=demands_literal(a.by,a.ll,selected,1)[0];root.append(close(a,p+'native_fold',expanded,children,primitive));bars=native['barriers'][2:4] if staged and number==1 else native['barriers'][6:8] if staged else native['barriers'][:2] if number==1 else native['barriers'][3:]
  if staged or number==2:root.append(a.sync(p+'private_ready',native['barriers'][1 if number==1 else 5]['line'] if staged else native['barriers'][2]['line']))
  root.extend(emit_helper(a,prefix=p,accumulator='acc',workspace='workspace_1' if number==1 else 'workspace',barriers=bars,calls=native['calls'][number-1],lane_sites=native['lanes'][number-1],threads=128))
  if number==1:root.append(a.math('compute_mean',e('mul',a.load('acc'),c(1./N,'fp32'),dtype='fp32'),('acc',),('mean_val',),domains=('threads',)));attach(a,parts,'mean',1)
 root.append(a.math('compute_rstd',e('rsqrt',e('add',e('div',a.load('acc'),c(float(N),'fp32'),dtype='fp32'),c(1e-5,'fp32'),dtype='fp32'),dtype='fp32'),('acc',),('rstd',),domains=('threads',)));attach(a,parts,'rstd',1)
 if staged:
  root.append(a.sync('output_ready',native['barriers'][8]['line']));a.sym('lc','i64','root','lane');a.domain('local_copy_groups','root','vector','lc',G,'actual_shared_to_local_copy','separate source shared read and local storage');col=e('add',e('mul',s('lc'),c(1024)),e('mul',s('tx'),c(8)));cp=a.move('shared_to_local','shared_buf','x_local',16,('threads','local_copy_groups'),source_indices=(c(0),col),dest_indices=(e('mul',s('lc'),c(8)),));root.append(a.node('local_copy_vector','vector',children=(cp,),domain='local_copy_groups'))
 a.buffer('weight_local_cast_1',(8,),dt,'private');a.buffer('bias_local_cast_2',(8,),dt,'private');a.buffer('y_local_cast',(8,),dt,'private');a.sym('og','i64','root','lane');a.sym('ov','i64','root','lane');a.domain('output_groups','root','vector','og',G,'actual_uint4_output_groups','8output values');a.domain('output_lanes','root','vector','ov',8,'output_lanes','true output scalars');col=e('add',e('mul',s('og'),c(1024)),e('mul',s('tx'),c(8)));body=[a.move('load_weight','weight','weight_local_cast_1',16,('threads','output_groups'),source_indices=(col,)),a.move('load_bias','bias','bias_local_cast_2',16,('threads','output_groups'),source_indices=(col,))];ix=e('add',e('mul',s('og'),c(8)),s('ov'));x=e('sub',e('cast',a.load('x_local',(ix,)),dtype='fp32'),a.load('mean_val'),dtype='fp32');w=e('cast',a.load('weight_local_cast_1',(s('ov'),)),dtype='fp32');b=e('cast',a.load('bias_local_cast_2',(s('ov'),)),dtype='fp32');out=a.math('output_value',e('cast',e('add',e('mul',e('mul',x,a.load('rstd'),dtype='fp32'),w,dtype='fp32'),b,dtype='fp32'),dtype=dt),('x_local','mean_val','rstd','weight_local_cast_1','bias_local_cast_2'),('y_local_cast',),domains=('threads','output_groups','output_lanes'),dest_indices=(s('ov'),));attach(a,parts,'output',W);body.extend((a.node('output_lane_vector','vector',children=(out,),domain='output_lanes'),a.move('store_output','y_local_cast','y',16,('threads','output_groups'),dest_indices=(s('bx'),col))));root.append(a.node('output_group_vector','vector',children=tuple(body),domain='output_groups'));a.links.append(Alignment('two_pass_native_CSE_and_literal_loops','expanded',a.source_all(),tuple(n.id for n in a.nodes),'Actual two source reductions and dependent mean/variance phases, privateRV versus64step shared carries, two shared helpers, native CSE and weighted literal loops. Each private phase expanded full math is noncharging only through versioned explicit unique native group. Public rsqrt and final codec primitive work uniquely owned, source copy/collective bytes/rounds separate. End-of-private-phase native-cost scheduling is an explicit performance projection.'));return a.finish((a.node('thread_region','parallel',children=tuple(root),domain='threads'),),'two_pass_layer_norm')

def extract(bundle):
 try:data,f=validate_sources(bundle);by,t,m,h,ll,r=data;native=describe(ll,m['parameters'],f['columns'])
 except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
  from ..parsers.static import UnsupportedSyntax
  raise UnsupportedSyntax(str(ex)) from ex
 a=Assembly(bundle,data);ir=assemble(a,f,native);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-two-pass-layer-norm/1',rule_versions=(RULE,));dt=DT[f['dtype']];receipt=scalar_catalog(a,name='two_pass_layer_norm',signature='two-pass-layer:'+dt+':'+str(f['columns']),dtype=dt,features=('full_source_native_macro','private_or_shared_two_pass','two128helpers','true_serialcarry','unique_native_groups','whole_publicrsqrt'),math='FP32 first sum/mean then centered second sum/variance+eps/rsqrt and per-column affine',memory='actual private4096 or shared8192 strided64 scalar folds, separate shared/xlocal/input/output bytes, true scratch alias offset',sync='two128helpers/14exchange,5private or9shared CTA rounds',count='true source loop domains and literal native block weights, exclusive native phase cost groups, no duplicated source ops',limits=('original4096/8192 FP16/BF16 only; no newshape domain promised','source work and weighted native cost distinct; explicit grouped cost scheduling projection','requires independent complete raw-source/IR/value/Program/export gates; no originalinput/deviceULP/FTZ/finalISA/physicalcost proof'));validate_ir(ir);return ir,receipt
