"""Closed NN grouped GEMM compiler domain; metadata values remain unknown."""
import ast,json,re,math,hashlib
from .contract_paths import CONTRACTS_DIR
from .parsers.static import tir_model,maca_model,host_model,UnsupportedSyntax
from .parsers.stage_selection import select
from .prod_contract import native_graph
from .additive_contract import c_tokens
from .depthwise_contract import dump_ast
from .literal_native_demands import function
from .native_loop_domains import prove_loop_domains
from .parsers.value_work import demands
RULE='m2.grouped_nn_pipeline/1';VERSION='compiled-grouped-nn-pipeline/1'
def need(ok,why):
 if not ok:raise UnsupportedSyntax('Grouped NN: '+why)
def fixture_path(dt):return CONTRACTS_DIR/('grouped_nn_'+dt+'.json')
def functions(text):
 tree=ast.parse(text);return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in {'forward','_eager_forward','_launch'}}
def scalar_prefix_demands(by,ll,low,high):
 # Closed native acyclic phase. This pricing view does not mutate saved CFG.
 fn=ll['reachable'][0];parts=[{**i,'successors':()} for i in fn['instructions'] if low<i['line']<high and i['opcode']!='br'];blocks=tuple(dict.fromkeys(i['block'] for i in parts));return demands(by,{'reachable':[{**fn,'blocks':blocks,'instructions':parts}]},1)
def model(bundle,reference_required=True):
 need(bundle.status=='ready','reader is blocked');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});need('grouped_impl' in by,'frozen actual grouped wrapper absent')
 st=select(bundle);need(len(st.stages)==1,'only the measured single core NN pipeline is admitted');t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=st.core.native;r=by['actual_config'].payload['resources'];dt=t['buffers']['A']['dtype'];need(dt in {'float16','bfloat16'},'storage dtype')
 shapes={'A':(4096,4096),'B':(16,4096,4096),'C':(4096,4096),'batch_sizes':(16,),'batch_offsets':(16,),'batch_padded_offsets':(16,)}
 for ident,shape in shapes.items():need(t['buffers'][ident]['shape']==shape and t['buffers'][ident]['dtype']==('int32' if ident.startswith('batch_') else dt),'typed original public extents differ '+ident)
 tensors=by['inputs'].payload['tensors'];need([x['name'] for x in tensors]==['a','b','batch_sizes','batch_offsets','batch_padded_offsets'],'public input order')
 for x in tensors:
  ident={'a':'A','b':'B'}.get(x['name'],x['name']);shape=shapes[ident];need(tuple(x['shape'])==shape and x['dtype']==('int32' if ident.startswith('batch_') else dt) and tuple(x['stride'])==tuple(math.prod(shape[i+1:]) for i in range(len(shape))),'public shape/dtype/stride '+ident)
 need(h['bindings']==(('A','A',0),('B','B',1),('C','C',2),('batch_offsets','batch_offsets',3),('batch_sizes','batch_sizes',4)) and st.core.grid==(1536,1,1) and st.core.block==(128,1,1),'actual launch/host metadata binding')
 need(len(m['barrier_lines'])==7 and r['dynamic_shared_memory_bytes']==24656,'pipeline sync/resource signature')
 need(by['compile_input'].payload==by['generated'].payload and len(ll['reachable'])==1,'actual/generated/helper disagreement')
 rel='src/tileops/kernels/grouped_gemm/grouped_gemm.py';need(by['source_hashes'].payload.get(rel)==by['grouped_impl'].receipt.sha256==hashlib.sha256(by['grouped_impl'].payload.encode()).hexdigest(),'grouped archived wrapper identity conflict')
 need(len(by['resolved'].payload)==1 and by['resolved'].payload[0]['class'].endswith('.GroupedGemmKernel') and by['resolved'].payload[0]['source_sha256']==by['grouped_impl'].receipt.sha256,'resolved kernel source identity')
 kernel=ast.parse(by['grouped_impl'].payload);forward=next(n for n in ast.walk(kernel) if isinstance(n,ast.FunctionDef) and n.name=='forward');ret=forward.body[-1];need(isinstance(ret,ast.Return) and ast.unparse(ret.value)=='kernel(A, B, batch_sizes, batch_offsets, batch_padded_offsets)','kernel/public metadata positional call')
 need('return self.kernel(a, b, batch_sizes, batch_offsets, batch_padded_offsets)' in by['wrapper_operator_leaf'].payload or 'self.kernel(a, b, batch_sizes, batch_offsets, batch_padded_offsets)' in by['wrapper_operator_leaf'].payload,'public a/b wrapper identity')
 # Public padded offsets is retained but compiler has eliminated its device use.
 use=[n for n in ast.walk(ast.parse(by['tir'].payload)) if isinstance(n,ast.Name) and n.id=='batch_padded_offsets'];need(len(use)==1 and isinstance(use[0].ctx,ast.Store),'padded_offsets has unexpected execution use')
 loops=prove_loop_domains(function(by,ll['reachable'][0]));need(not loops.diagnostics and len(loops.loops)==1 and loops.loops[0].iterations_per_entry==127,'127+tail native pipeline counter not proved')
 native=ll['reachable'][0]['instructions'];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];need(len(bars)==7,'native barrier schedule mismatch');weights=dict(loops.block_multiplicity_envelope)
 mma='llvm.mxc.mma.f32.16x16x16f16' if dt=='float16' else 'llvm.mxc.mma.f32.16x16x2bf16';need(sum(weights[i['block']] for i in native if mma in i['callees'])==128*2*4*8,'native MMA per pipeline entry differs')
 need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'compiler domain')
 graphs={'TIR_AST':dump_ast(by['tir'].payload),'C_tokens':c_tokens(by['compile_input'].payload,m['symbol']),'native_graph':native_graph(ll['reachable'][0]),'host_source':re.sub(r'\s+',' ',by['host'].payload).strip(),'kernel_functions':functions(by['grouped_impl'].payload),'operator_functions':functions(by['wrapper_operator_leaf'].payload)}
 if reference_required:
  fixture=json.loads(fixture_path(dt).read_text());need(fixture['schema']=='ts-c500.grouped-compiler-contract/1','fixture version');need(all(graphs[k]==fixture[k] for k in graphs),'complete TIR/C/native/host/wrapper execution contract differs')
 prefix,pr=scalar_prefix_demands(by,ll,bars[0]['line'],bars[1]['line']);search,sr=scalar_prefix_demands(by,ll,bars[1]['line'],bars[2]['line'])
 return (by,t,m,h,ll,r),{'dtype':'fp16' if dt=='float16' else 'bf16','bars':bars,'prefix_work':prefix,'prefix_receipt':pr,'search_work':search,'search_receipt':sr,'graphs':graphs}
