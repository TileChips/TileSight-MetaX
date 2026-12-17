"""Closed original Pow compiler domain and fixed finite-path helper projection."""
import json,ast,re,math
from .contract_paths import CONTRACTS_DIR
from dataclasses import replace
from .parsers.pointwise import model as scalar_model
from .parsers.static import UnsupportedSyntax,tir_model
from .parsers.direct import model as direct_model
from .parsers.value_work import demands
from .prod_contract import native_graph
from .depthwise_contract import dump_ast
from .additive_contract import c_tokens
RULE='m2.conditional_pow_public_helpers/1';VERSION='compiled-conditional-pow-public-helpers/1'
def need(x,why):
 if not x:raise UnsupportedSyntax('conditional Pow: '+why)
def fixture_path(dtype,n):return CONTRACTS_DIR/('conditional_pow_'+dtype+'_'+str(n)+'.json')
def loop_projection(ll,dtype):
 """Exact retained loops; a registered finite-input work path, not actual trips.

 get.exp(y=2) is2 in actual specialized IR. Maximum finite input b exponent
 gives get.exp <=16 (FP16),128(BF16), nb<=14/126. Each trip subtracts12.
 Hence finite-input maxima1/10. Nonfinite inputs retain unknown actual trips;
 this is an explicit finite-path envelope, never an all-input upper bound.
 """
 out=[];bound=1 if dtype=='fp16'else 10
 for fn in ll['reachable']:
  table={b:[]for b in fn['blocks']}
  for i in fn['instructions']:table[i['block']].append(i)
  for block,items in table.items():
   backs=[i for i in items if block in i['successors']]
   if not backs:continue
   need(len(backs)==1 and backs[0]['opcode']=='br','single-block fmod loop only');need([i['opcode']for i in items]==['phi','phi','fmul','call','fneg','call','fcmp','fadd','select','call','add','icmp','br'],'full specialized public fmod loop body')
   a,nb,mul,rnd,neg,fma,cmp,add,sel,scale,step,end,br=items
   need(a['representation_type']=='float'and nb['representation_type']=='i32'and mul['operands'][-1]==a['result']and rnd['callees']==('llvm.rint.f32',)and rnd['operands']==(mul['result'],)and neg['operands']==(rnd['result'],),'fmod reciprocal/round/carry value edges')
   need(fma['callees']==('llvm.fma.f32',)and fma['operands'][0]==neg['result']and fma['operands'][-1]==a['result']and cmp['operands']==(fma['result'],)and'olt float'in cmp['text']and'0.000000e+00'in cmp['text'],'fmod residual and negative correction')
   need(sel['operands']==(cmp['result'],add['result'],fma['result'])and scale['callees']==('llvm.mxc.expadd.f32.i32',)and scale['operands']==(sel['result'],)and'i32 12)'in scale['text'],'fmod correction/scaling closure')
   need(step['operands']==(nb['result'],)and', -12'in step['text']and end['operands']==(nb['result'],)and'sgt i32'in end['text']and', 24'in end['text']and br['operands'][0]==end['result'],'fmod exact -12 progress and24 exit')
   need(scale['result']in a['operands']and step['result']in nb['operands'],'fmod two genuine loop-carried phi edges')
   out.append({'function':fn['symbol'],'block':block,'instruction_ids':[i['id']for i in items],'lines':[i['line']for i in items],'backedge':block,'exit':next(b for b in br['successors']if b!=block),'phi':[a['id'],nb['id']],'condition':end['id'],'nominal_finite_path_trips':bound,'actual_trips':'unknown: original b values unavailable, including nonfinite input paths','basis':'public SDK fmodf denominator2 specialization; nb=get.exp(abs(round(b)))-2, subtract12 while nb>12; finite storage exponent bound','not_claimed':'all-input execution upper bound, restored original inputs or hardware latency'})
 need(len(out)in(1,4),'registered one CSE broadcast or four separate logical-lane fmod loops')
 return out

def value_demands(by,ll,lanes,loops):
 # Acyclic view is only used to enumerate one occurrence per native site.
 # Original native CFG is retained unmodified in ExecutionIR. Loop work is
 # then weighted by the explicit registered finite work-path rule above.
 roots={(v['function'],v['block']):v for v in loops};functions=[]
 for fn in ll['reachable']:
  ins=[{**i,'successors':tuple(s for s in i['successors']if not((fn['symbol'],i['block'])in roots and s==i['block']))}for i in fn['instructions']];functions.append({**fn,'instructions':ins})
 base,coverage=demands(by,{**ll,'reachable':tuple(functions)},lanes);byline={i['line']:(fn['symbol'],i)for fn in ll['reachable']for i in fn['instructions']};out=[]
 from .parsers.value_work import type_info
 from ..execution_ir.schema import Unknown
 for item in base:
  count=item.numerator
  for ref in item.source_instructions:
   symbol,ins=byline[int(ref.locator)];lp=roots.get((symbol,ins['block']))
   if lp:count+=(lp['nominal_finite_path_trips']-1)*type_info(ins['text'])[1]
  out.append(replace(item,numerator=count,actual_count=Unknown('conditional native work and fmod input-dependent loop trips unknown','registered finite-input full-trip union path; nonfinite actual trip count not certified'),path_policy=item.path_policy+'; each qualified fmod body site weighted by finite storage exponent full-trip path'))
 coverage['loop_path_projection']=loops;coverage['path_count']='explicit finite-input full-trip/branch-union assumption, not actual or all-input upper bound'
 return tuple(out),coverage

def model(bundle,reference_required=True):
 raw={a.id:a for a in bundle.artifacts};pre=tir_model(raw['tir'].payload);need(all(any(isinstance(n,ast.Call)and ast.unparse(n.func)=='T.'+fn for n in pre['calls'])for fn in('fmod','log2','exp2','copysign','round')),'qualified conditional math signature absent');direct=all(pre['buffers'][ast.unparse(n.targets[0].value)]['scope']=='global'for n in pre['stores']);data,p=(direct_model if direct else scalar_model)(bundle);by,t,m,h,ll,r=data;dt='fp16'if t['buffers']['a']['dtype']=='float16'else'bf16';N=math.prod(t['buffers']['a']['shape']);need(dt in('fp16','bf16')and N in(8388608,12845056)and p['lanes']==4 and m['threads']==128,'original two-shape/four-lane storage domain')
 calls=[n for n in ast.walk(p['store'].value)if isinstance(n,ast.Call)];names=[ast.unparse(n.func)for n in calls];need(all(k in names for k in('T.fmod','T.round','T.copysign','T.log2','T.exp2','T.if_then_else')),'complete conditional source Pow structure')
 native=[i for fn in ll['reachable']for i in fn['instructions']];classes=[i for i in native if'llvm.mxc.kindof.f32.i32'in i['callees']];need(len(classes)==4 and all('i32 504)'in i['text']for i in classes),'only complete qualified finite-test fmod context')
 loops=loop_projection(ll,dt);graphs={'TIR_AST':dump_ast(by['tir'].payload),'C_tokens':c_tokens(by['compile_input'].payload,m['symbol']),'native_graph':native_graph(ll['reachable'][0]),'host':re.sub(r'\s+',' ',by['host'].payload).strip()}
 if reference_required:
  fixture=json.loads(fixture_path(dt,N).read_text());need(all(fixture[k]==v for k,v in graphs.items()),'original complete multi-source graph conflict')
 need(len(loops)==4,'four actual lane-local fmod loops; shared broadcast b does not imply helper CSE');from .public_pow_helpers import qualify
 provider=json.loads((CONTRACTS_DIR / "public_pow_helpers.json").read_text());need('tl_common_header'in by and by['tl_common_header'].receipt.sha256==provider['tl_common_header']['sha256']and all(meaning in by['tl_common_header'].payload for meaning in('__int_as_float(0x7f800000)','__int_as_float(0x7fffffff)')),'qualified source constant macro provider');qualification=qualify(ll['reachable'][0],provider);need(len(qualification['log2f'])==len(qualification['exp2f'])==12,'all12 source log2/exp2 paths must close');p.update(dtype=dt,n=N,loops=loops,graphs=graphs,style='direct'if direct else'register',qualification=qualification);return data,p
