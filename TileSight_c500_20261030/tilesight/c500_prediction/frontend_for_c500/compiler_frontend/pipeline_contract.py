"""Original multilaunch convolution: measured core and exact auxiliary context."""
import ast,re,json,math,hashlib
from .contract_paths import CONTRACTS_DIR, frozen_conv_contract
from dataclasses import asdict
from .parsers.static import UnsupportedSyntax,name,literal
from .parsers.stage_selection import select
from .parsers.stage_projection import models
from .parsers.launch_regions import c_kernel_definitions
from .parsers.public_abi import tir_views
from .nchw64_contract import wrapper_functions
from .prod_contract import native_graph
from .literal_native_demands import function
from .native_loop_domains import prove_loop_domains
from .depthwise_contract import dump_ast
from .additive_contract import c_tokens
RULE='m2.multilaunch_im2col_pipeline/1';VERSION='compiled-multilaunch-im2col-pipeline/1'
def need(ok,why):
 if not ok:raise UnsupportedSyntax('multilaunch convolution: '+why)
def fixture_path(p):return frozen_conv_contract(CONTRACTS_DIR/('pipeline_'+'_'.join(map(str,p['input_shape']))+'_'+p['dtype']+'.json'))
def model(bundle,reference_required=True):
 need(bundle.status=='ready','reader blocked');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});need(all(k in by for k in('pipeline_impl','conv_common','tl_swizzle_header')),'frozen pipeline wrapper/common/swizzle absent');selection=select(bundle);need(len(selection.stages)in(2,4),'original two/four launch domain');data,projection=models(bundle,selection);by,t,m,h,ll,r=data;X=t['buffers']['x']['shape'];W=t['buffers']['weight']['shape'];Y=t['buffers']['out']['shape'];D=len(X)-2;dtype=t['buffers']['x']['dtype'];dt='fp16'if dtype=='float16'else'bf16';need(dtype in('float16','bfloat16')and X[1]==W[1],'original ungrouped storage');need((X,W)in(((2,64,56,56),(64,64,3,3)),((1,64,8,56,56),(128,64,3,3,3)),((1,2048,32,32),(256,2048,3,3))),'closed original multilaunch shapes');Ktot=math.prod(W[1:]);K=Ktot//32;need(Ktot%32==0,'whole original K32 tiles')
 for ident,shape in(('data_shared',(64,32)),('weight_shared',(256,32)),('out_local',(64,256))):need(t['buffers'][ident]['shape']==shape,'actual source tile '+ident)
 need(selection.core.grid==(1,math.prod(Y[0:1]+Y[2:])//64,1)and selection.core.block==(256,1,1)and selection.core.dynamic_shared_bytes==32768,'actual measured core geometry');need(len(m['barrier_lines'])==5 and next(v for v in m['private_arrays']if v['buffer']=='out_local')['elements']==64,'two kernel-body matrix phases / pipeline barriers')
 counters=[v for v in m['loops']if v['variable']=='k_iter'];need(len(counters)==1 and counters[0]['extent']==K-1,'literal main K-1 and tail');gemm=[n for n in t['calls']if name(n.func)=='T.gemm'];need(len(gemm)==1 and[literal(v)for v in gemm[0].args[5:8]]==[64,256,32]and literal(gemm[0].args[3].args[0])is False and literal(gemm[0].args[4].args[0])is True,'source measured core matrix orientation')
 sourceflat='weight_kdrsc'if D==3 else'weight_krsc';xflat='x_ndhwc'if D==3 else'x_nhwc';outflat='out_ndhwc'if D==3 else'out';public,views,workspace=tir_views(by['tir'].payload);need(not workspace and set(public)==set(v for v,b in t['buffers'].items()if b['scope']=='global'),'complete launch buffer set; outer wrapper materialization checked separately')
 tensors=by['inputs'].payload['tensors'];need([v['name']for v in tensors]==['x','weight']+(['bias']if'bias'in t['buffers']else[]),'actual public argument identities')
 for meta in tensors:
  expected=t['buffers'][meta['name']];shape=tuple(expected['shape']);need(tuple(meta['shape'])==shape and meta['dtype']==expected['dtype']==dtype and tuple(meta['stride'])==tuple(math.prod(shape[i+1:])for i in range(len(shape))),'public dtype/shape/stride')
 ctor=by['invocation'].payload['constructor']
 def dims(k,default):
  v=ctor.get(k,default);return(v,)*D if type(v)is int else tuple(v)
 stride=dims('stride',1);padding=dims('padding',0);dilation=dims('dilation',1);need(ctor.get('groups',1)==1,'original ungrouped constructor')
 for d in range(D):need((X[d+2]+2*padding[d]-dilation[d]*(W[d+2]-1)-1)//stride[d]+1==Y[d+2],'recorded output geometry')
 file='conv3d.py'if D==3 else'conv2d.py';need(by['source_hashes'].payload['src/tileops/kernels/convolution/'+file]==by['pipeline_impl'].receipt.sha256==hashlib.sha256(by['pipeline_impl'].payload.encode()).hexdigest(),'frozen wrapper hash');need(by['source_hashes'].payload['src/tileops/kernels/convolution/_common.py']==by['conv_common'].receipt.sha256==hashlib.sha256(by['conv_common'].payload.encode()).hexdigest(),'frozen common hash');need(len(by['resolved'].payload)==1 and by['resolved'].payload[0]['source_sha256']==by['pipeline_impl'].receipt.sha256,'actual resolved wrapper')
 # wrapper_functions expects the role name of the equivalent NN64 proof;
 # no EvidenceBundle bytes or receipts are rewritten.
 wrapper=wrapper_functions({**by,'nchw_impl':by['pipeline_impl']},by['resolved'].payload[0]['class'].split('.')[-1]);need(by['tl_swizzle_header'].receipt.sha256==hashlib.sha256(by['tl_swizzle_header'].payload.encode()).hexdigest()=='a6eb2beec1fcf353ecef286de31c06114a250894e6160fc1dfed8201e92a20dc','rasterization provider identity');need(by['compile_input'].payload==by['generated'].payload,'actual/generated conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66'and'LLVM version 19.1.3'in by['extraction'].payload['tools']['dis']['version'],'fixed compiler domain')
 native=ll['reachable'][0]['instructions'];proof=prove_loop_domains(function(by,ll['reachable'][0]));need(not proof.diagnostics,'native loop counter proof: '+str(proof.diagnostics));weights=dict(proof.block_multiplicity_envelope);mma=sum(weights.get(i['block'],1)for i in native if any('llvm.mxc.mma.'in c for c in i['callees']));barriers=sum(weights.get(i['block'],1)for i in native if'llvm.mxc.barrier'in i['callees']);need(mma==32*K and barriers==2*K+1,'native full K32 matrix/barrier execution envelope')
 p={'input_shape':X,'weight_shape':W,'output_shape':Y,'rank':D,'dtype':dt,'k_total':Ktot,'k_tiles':K,'stride':stride,'padding':padding,'dilation':dilation,'has_bias':'bias'in t['buffers'],'x_materialized':xflat,'weight_materialized':sourceflat,'output_backing':outflat,'selection':selection,'projection':projection,'native_loop_proof':asdict(proof)}
 graphs={'TIR_AST':dump_ast(by['tir'].payload),'C_tokens':[c_tokens(d.source,d.symbol)for d in c_kernel_definitions(by['compile_input'].payload)],'native_graphs':[{s.symbol:[native_graph(fn)for fn in s.native['reachable']]}for s in selection.stages],'host_source':re.sub(r'\s+',' ',by['host'].payload).strip(),'wrapper_functions':wrapper,'stage_ABI':[asdict(s)for s in selection.stages]}
 if reference_required:
  f=json.loads(fixture_path(p).read_text());need(all(f[k]==json.loads(json.dumps(v))for k,v in graphs.items()),'complete original core/aux/public/native/host compiler graph conflict')
 p['graphs']=graphs;return data,p
