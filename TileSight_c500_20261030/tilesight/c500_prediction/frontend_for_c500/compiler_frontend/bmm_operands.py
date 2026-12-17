"""Independent compiled operand/dependency and whole-Program audits."""
import re,copy,hashlib
from tilesight import program_to_snapshot
from .parsers.static import llvm_module,split_args
from ..program_builder.api import build
from ..program_builder.contracts import BuildConfig
from ..program_builder.lowering import RULES_M2

def source_audit(bundle,ir):
 source=bundle.artifact('compile_input').payload;llvm=bundle.artifact('llvm').payload;tir=bundle.artifact('tir').payload
 if not all(x in tir for x in('a_smem_1','b_smem_1','T.gemm(')):raise ValueError('TIR shared GEMM operands missing before lowering')
 if source.count('*(uint2*)(A_local')!=2 or not re.search(r'for \(int j\w* = 0; j\w* < 8;',source)or source.count('< 4; ++local_id')!=2:raise ValueError('MACA A vector/B scalar32 pattern')
 fn=llvm_module(llvm,'_bmm_main_kernel')['reachable'][0];ins={i['id']:i for i in fn['instructions']};loads={i['id']:i for i in fn['instructions']if i['opcode']=='load'and'ptr addrspace(3)'in i['text']};A={k for k,i in loads.items()if'load <4 x half>'in i['text']};B={k for k,i in loads.items()if'load half,'in i['text']}
 if len(A)!=8 or len(B)!=256 or set(loads)!=A|B:raise ValueError('LLVM 8 A-vector/256 B-scalar static sites required')
 def closure(ident,stop_load=True,seen=None):
  seen=set()if seen is None else seen
  if ident in seen:return set()
  seen.add(ident);i=ins.get(ident)
  if i is None:return set()
  if i['opcode']=='load'and stop_load:return{ident}
  return set().union(*(closure(x,stop_load,seen)for x in i['operands']))if i['operands']else set()
 groups={k:[]for k in A};usedB=set();mmacount=0
 for i in fn['instructions']:
  if not any('mma.'in c for c in i['callees']):continue
  args=split_args(i['text'][i['text'].index('(',i['text'].index('@'))+1:i['text'].rindex(')')]);assert len(args)==3
  vals=[]
  for arg in args[:2]:
   refs=re.findall(r'%([\w.$-]+)',arg);found=set().union(*(closure(x)for x in refs));vals.append(found)
  left,right=vals
  if len(left&A)==1 and len(right&B)==4:left,right=right,left
  if len(left&B)!=4 or len(right&A)!=1 or left-A-B or right-A-B:raise ValueError('MMA operand closure does not read4 B scalars+1 A vector')
  aid=next(iter(right&A));groups[aid].append(i['id']);usedB|=left&B;mmacount+=1
 if mmacount!=64 or any(len(v)!=8 for v in groups.values())or usedB!=B:raise ValueError('source A reused by8 MMAs/B coverage incomplete')
 # A/B address/control closures must not depend on another shared data load.
 for name in A|B:
  if set().union(*(closure(x)for x in ins[name]['operands']))&(A|B):raise ValueError('inter-load data address dependency')
 ns={n.id:n for n in ir.nodes}
 for suffix in('loop','final'):
  a=ns['shared_fragment_a_'+suffix];b=ns['shared_fragment_b_'+suffix];m=ns['matrix_contract_'+suffix]
  if a.address.buffer!='a_smem_1'or b.address.buffer!='b_smem_1'or a.work.per_invocation.value!=8 or b.work.per_invocation.value!=2:raise ValueError('typed IR operand source or per-lane bytes')
  if not set(a.buffer_writes+b.buffer_writes)<=set(m.buffer_reads):raise ValueError('IR matrix readiness dependency lost')
 return {'status':'pass','compiled_source_sha256':bundle.artifact('compile_input').receipt.sha256,'LLVM_sha256':bundle.artifact('llvm').receipt.sha256,'TIR_sha256':bundle.artifact('tir').receipt.sha256,'threads':256,'per_K16_per_thread':{'A_vector_loads':1,'A_bytes':8,'B_scalar_loads':32,'B_bytes':64,'MMA_calls':8},'static_LLVM':{'A_vector_loads':len(A),'B_scalar_loads':len(B),'MMA_calls':mmacount},'MMA_A_groups':groups,'A_MMA_reuse':8,'B_MMA_vector4_components':True,'inter_operand_data_load_dependencies':False,'timing_scope':'uniform two source operand groups with existing per-group flat SMEM completion proxy; scalar issue/partial waits not certified; not32x60cycles'}

def program_audit(ir,original,candidate):
 old=program_to_snapshot(original);new=copy.deepcopy(program_to_snapshot(candidate));meta=new['launches'][0]['metadata']
 if meta.pop('bmm_operand_policy',None)!='source_separate_operand_groups/1':raise ValueError('explicit source operand policy missing')
 raw=build(ir,BuildConfig(projection_rules=RULES_M2,cost_policy_version='c500.m2.fixed/1')).program;wanted={s.op.op_id:s.op for s in raw.op_sites()if s.op.op_id.startswith('shared_fragment_')};actual={s.op.op_id:s.op for s in candidate.op_sites()}
 if set(wanted)!={'shared_fragment_'+t+'_'+s for t in('a','b')for s in('loop','final')}:raise ValueError('expected four source operand groups')
 for name,op in wanted.items():
  if actual.get(name)!=op:raise ValueError('new operand does not match full source IR lowering')
 old_ops={s.op.op_id:s.op for s in original.op_sites()};old_snap={}
 def collect(n):
  if n.get('op_id'):old_snap[n['op_id']]=n
  for c in n.get('children',[]):collect(c)
  if n['type']=='Loop':collect(n['body'])
 collect(old['launches'][0]['body']);seen=[]
 def restore(n):
  if n['type']=='Sequence':
   out=[];i=0
   while i<len(n['children']):
    child=n['children'][i];ident=child.get('op_id','');suffix='loop'if ident.endswith('_loop')else'final';phase='matrix_contract_'+suffix+'__operand_phase'
    if ident=='shared_fragment_a_'+suffix and phase in old_snap:
     if i+1>=len(n['children'])or n['children'][i+1].get('op_id')!='shared_fragment_b_'+suffix:raise ValueError('A/B source order not contiguous')
     if child['bytes']+n['children'][i+1]['bytes']!=old_snap[phase]['bytes']:raise ValueError('shared logical bytes changed')
     out.append(copy.deepcopy(old_snap[phase]));seen.append(phase);i+=2;continue
    out.append(restore(child));i+=1
   n['children']=out
  elif n['type']=='Loop':n['body']=restore(n['body'])
  return n
 new['launches'][0]['body']=restore(new['launches'][0]['body'])
 if new!=old:raise ValueError('nonoperand Program/mapping/math/carry/sync change')
 return {'status':'pass','source_A_B_groups':4,'removed_s1_only_merged_phases':seen,'whole_Program_equal_after_only_source_phase_normalisation':True,'logical_shared_bytes_unchanged':18432,'same_mathematics_loops_barriers_dependencies_and_cache_mapping':True,'no_new_numeric_cost_or32_completion_multiplier':True}
