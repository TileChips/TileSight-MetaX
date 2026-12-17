"""Independent predicate SSA-edge and native loop/precision/count reconciliation.

Does not import the IR family's primitive collector or assembler. Select value
precision is taken from its value operands, separately from its i1 condition.
"""
import re
from .native_loop_domains import prove_loop_domains
from ..execution_ir.schema import *

def predicate_spec(by,ll,dtype,*,stop_mode='extreme'):
 instructions=[i for fn in ll['reachable'] for i in fn['instructions']];stop=min(i['line'] for i in instructions if (i['opcode']=='fadd' if stop_mode=='sum' else bool(set(i['callees'])&{'llvm.maxnum.f32','llvm.minnum.f32'})));raw=[i for i in instructions if i['line']<stop];by_result={i['result']:i for i in raw if i['result']};pairs=[];a=[];b=[];z=[]
 for ins in raw:
  body=ins['text'].split(' = ',1)[-1]
  select=re.fullmatch(r'select i1 %([\w.$-]+), float (1\.000000e\+00|0\.000000e\+00), float (1\.000000e\+00|0\.000000e\+00)',body)
  if select is None:continue
  cond=by_result.get(select[1]);cond_body=cond['text'].split(' = ',1)[-1] if cond else ''
  if dtype=='float16':
   compare=re.fullmatch(r'fcmp(?: contract)? une float %([\w.$-]+), 0\.000000e\+00',cond_body)
   if not compare or (select[2],select[3])!=('1.000000e+00','0.000000e+00'):raise ValueError('FP16 nonzero/select predicate mismatch')
   source=by_result.get(compare[1]);operand=re.search(r'@llvm.convert.from.fp16.f32\(i16 %([\w.$-]+)\)',source['text']) if source else None
   if not operand:raise ValueError('FP16 predicate source is not retained widening')
  else:
   compare=re.fullmatch(r'icmp eq i16 %([\w.$-]+), 0',cond_body)
   if not compare or (select[2],select[3])!=('0.000000e+00','1.000000e+00'):raise ValueError('BF16 reversed zero/select predicate mismatch')
   source=by_result.get(compare[1]);operand=re.fullmatch(r'and i16 %([\w.$-]+), 32767',source['text'].split(' = ',1)[-1]) if source else None
   if not operand:raise ValueError('BF16 signmask must clear only sign bit; no conversion guessed')
  load=by_result.get(operand[1])
  if not load or load['opcode']!='load' or not load['text'].split(' = ',1)[-1].startswith('load i16, ptr addrspace(3)'):raise ValueError('predicate operand not actual16bit shared input load')
  a.append(source);b.append(cond);z.append(ins);pairs.append((source['id'],cond['id'],ins['id']))
 if len(pairs)!=16 or len({v for p in pairs for v in p})!=48:raise ValueError('predicate complete16lane native ownership not proved')
 if dtype=='bfloat16' and any('llvm.convert.from.fp16.f32' in i['callees'] or i['opcode']=='fpext' for i in raw):raise ValueError('unproved BF16 widening work outside zero-test macro')
 groups=[('native_llvm_convert_from_fp16_f32','fp32',a),('native_compare','fp32',b),('native_select','fp32',z)] if dtype=='float16' else [('native_and','i16',a),('native_icmp','i16',b),('native_select','fp32',z)];result=[]
 for label,execution,sites in groups:
  # Independent target order, not a list returned by the frontend collector.
  sites=sorted(sites,key=lambda i:i['line']);refs=tuple(SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(i['line']),'compile_00/jit_00') for i in sites);result.append(PrimitiveWork('predicate.'+label,label,execution,'fp32','cuda',16,16,'scalar_instruction_equivalent',refs,'one complete input nonzero->FP32 0/1 compiler macro; codec/mask/compare/select uniquely owned','per-entered-source-tile16native predicate sites /16 per-thread logical values',Expr('const','i64',value=16),0.))
 return tuple(result),{'status':'pass','source_rows':16,'native_owned_sites':48,'operation_pairs':pairs,'precision':'FP16 codec/fcmp/select' if dtype=='float16' else 'BF16 signmask/icmp_i16/select_f32; source widening eliminated'}

def check_counts(ir,tiles,all_values):
 fn=ir.native_functions[0];report=prove_loop_domains(fn);weights=dict(report.block_multiplicity_envelope)
 if report.diagnostics or any(not isinstance(v,int) for v in weights.values()):raise ValueError('native multiplicity not proved')
 if (len(report.loops)!=1 or report.loops[0].iterations_per_entry!=8) if tiles>1 else bool(report.loops):raise ValueError('boolean native source8loop counter mismatch')
 # Native data predicate compares and output flag are distinct typed sites.
 by={v.result:v for v in fn.instructions if v.result};threads={v.result for v in fn.instructions if 'llvm.mxc.thread.id.x' in v.callees};edges={b:set() for b in fn.blocks};branches=[]
 for ins in fn.instructions:
  edges[ins.block].update(ins.successors)
  if ins.opcode!='br' or len(ins.successors)!=2:continue
  m=re.fullmatch(r'br i1 %([\w.$-]+), label %[\w.$-]+, label %[\w.$-]+',ins.expression_syntax.split(' = ',1)[-1]);cond=by.get(m[1]) if m else None
  match=re.fullmatch(r'icmp eq i32 %([\w.$-]+), 0',cond.expression_syntax.split(' = ',1)[-1]) if cond else None
  if match and match[1] in threads:branches.append(ins)
 if len(branches)!=1:raise ValueError('unique actual output leader predicate absent')
 branch=branches[0]
 def reach(skip):
  seen=set();todo=[fn.blocks[0]]
  while todo:
   b=todo.pop()
   if b in seen:continue
   seen.add(b);todo.extend(v for v in edges[b] if (b,v)!=skip)
  return seen
 leaders=reach(None)-reach((branch.block,branch.successors[0]));wanted='llvm.minnum.f32' if all_values else 'llvm.maxnum.f32';opposite='llvm.maxnum.f32' if all_values else 'llvm.minnum.f32';math_count=0;barriers=0;exchanges=0
 for ins in fn.instructions:
  if opposite in ins.callees:raise ValueError('opposite boolean reducer in native graph')
  if wanted in ins.callees:math_count+=weights[ins.block]*(1 if ins.block in leaders else 256)
  if 'llvm.mxc.barrier' in ins.callees:barriers+=weights[ins.block]
  if set(ins.callees)&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}:exchanges+=weights[ins.block]
 expected_math=25*256*8 if tiles>1 else 23*256+1
 if math_count!=expected_math or barriers!=(56 if tiles>1 else 6) or exchanges!=7*tiles:raise ValueError('actual native conditional/serial/participant counts mismatch '+str((math_count,barriers,exchanges)))
 return {'status':'pass','native_reducer_perCTA':math_count,'barrier_rounds':barriers,'native_exchange_rounds':exchanges,'loop_iterations':[v.iterations_per_entry for v in report.loops],'leader_blocks':sorted(leaders),'scope':'actual literal-loop multiplicity and tx0 branch; carried multi lasthelper/row merge all256threads, source sites and execution count separate'}
