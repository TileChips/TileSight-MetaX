"""Closed source/compiled nonzero->0/1 float reducer with int64 output."""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .additive_contract import c_tokens
from .prod_contract import native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module,UnsupportedSyntax

def need(ok,msg):
 if not ok:raise UnsupportedSyntax('closed nonzero count: '+msg)
from .boolean_contract import source_template as boolean_template
def source_template(M,N,dt,reducer):
 text=boolean_template(M,N,dt,'max').replace('"int8"','"int64"').replace('"max", 1, T.bool(True)','"sum", 1, T.bool(True)').replace('acc[i] = T.max(acc[i], tile_acc[i])','acc[i] = acc[i] + tile_acc[i]')
 return text.replace(' > T.float32(0.5)','')

def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted compilation required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(set(k for k,b in t['buffers'].items() if b['scope']=='global')=={'x','out'} and t['buffers']['out']['dtype']=='int64','int64 reduction output domain');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];need(N in (4096,32768) and dt in ('float16','bfloat16'),'registered source dimension/storage domain');reductions=[n for n in t['calls'] if getattr(n.func,'attr',None)=='reduce'];need(len(reductions)==1,'one source exact0/1 sum tile reducer');reducer=ast.literal_eval(reductions[0].args[2]);need(reducer in ('sum',),'FP32count sum domain');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt,reducer)),include_attributes=False),'complete TIR value/control/address/type template conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(m['threads']==256 and t['grid']==(M,1,1) and t['block']==(256,1,1) and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)),'public/host/core ABI conflict');need([v for _,v in h['launch_integers']]==[M,256,1,1,r['dynamic_shared_memory_bytes']],'host launch/config resource conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'compiler dialect/version domain');need(len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'helper/source closure');f={'rows':M,'columns':N,'dtype':dt,'operation':'add','all':False,'multi':N>4096,'tiles':N//4096,'dynamic_shared':r['dynamic_shared_memory_bytes'],'native_barrier_sites':7 if N>4096 else 6,'barrier_rounds':56 if N>4096 else 6}
 if reference_required:
  path=CONTRACTS_DIR/('count_nonzero_'+dt+'_'+str(f['tiles'])+'.json');need(path.is_file(),'unregistered complete count compiler macro');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual C value/control/address token conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete target typed SSA/CFG/memory/control/value conflict')
 return (by,t,m,h,ll,r),f
