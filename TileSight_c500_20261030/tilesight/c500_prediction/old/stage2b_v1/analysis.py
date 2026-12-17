"""Implementation-specific first-pass obligations and bounded official interface probes."""
import ast,re,math
from collections import Counter
from .common import *

def analyze_structure(base,g,category):
 tree=ast.parse((base/'evidence/compilation/jit_00/tir.py').read_text());calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)];buf=g['buffers'];reductions=[];gemms=[];copies=[];conditionals=[]
 for c in calls:
  f=fn(c.func)
  if f=='reduce':
   regions=[]
   for x in c.args[:2]:
    if isinstance(x,ast.Call) and fn(x.func)=='region':regions.append({'buffer':fn(x.args[0].value),'start':expr(x.args[0].slice),'region_shape':[literal(a) if literal(a) is not None else expr(a) for a in x.args[2:]]})
   reductions.append({'line':c.lineno,'expression':expr(c),'reducer':literal(c.args[2]),'axis':literal(c.args[3]),'regions':regions,'initialization':expr(c.args[4]) if len(c.args)>4 else None,'work_obligation':'derive local/lane/tree/exchange stages from target SSA CFG, padding and init separately; source site count is not execution count'})
  elif f=='gemm':gemms.append({'line':c.lineno,'expression':expr(c),'transposeA':expr(c.args[3]),'transposeB':expr(c.args[4]),'mnk':[literal(x) for x in c.args[5:8]],'precision':'source buffers plus fp32 accumulator and actual MACA IR intrinsic','dynamic_domain':'enclosing serial loops, full tiles including padding; no FMA/minimal-ISA assumption'})
  elif f=='copy':copies.append({'line':c.lineno,'expression':expr(c)})
  elif f=='if_then_else':conditionals.append({'line':c.lineno,'condition':expr(c.args[0]),'true':expr(c.args[1]),'false':expr(c.args[2])})
 src='\n'.join(n['expression'] for n in g['nodes']);cpp=(base/'evidence/compilation/compile_00/compile_input.maca').read_text();mathcalls=g['IR']['source_intrinsic_calls'];special=[]
 if category in ('Reduction','Normalization'):
  special += ['retain each reduction/scan stage and outputs/statistics, exact initialization/accumulation dtype, inter-thread exchanges and shared/barrier dependencies','source parallel domain is logical data domain; do not multiply by physical threads again']
 if any('indices'==x or 'indice' in x or 'index' in x for x in buf):special+=['indices are outputs/state; strict tie and NaN predicates retained, not replaced with value-only max/min']
 if category=='Conv':special+=['global input/window gather remains physical tensor access; no materialized im2col surrogate','trace public NCHW/NDHWC, real contiguous workspace materialization and output transform separately from core']
 if category=='GEMM':special+=['actual MACA MMA intrinsic and pipeline retained; no CUDA TMA/WGMMA substitution','scale, packing/unpacking and per-group metadata are separate from contraction']
 if category=='Pool':special+=['retain actual kernel-window loops, valid padding predicate and average denominator','max/argmax strict comparison, NaN and original index order must be matched, not generic max macro']
 if category=='Elementwise':special+=['actual intrinsic/helper path extracted from compiled kernel, not inferred from operator name','comparison/select/logical/integer execution dtype and pricing dtype must be separately certified']
 comm=[{'id':x['id'],'line':x['line'],'text':x['text'],'source':x['file'],'sha256':x['sha256']} for x in g['communication_IR']]
 aux=[]
 for w in g['bindings']['wrapper_functions']:
  for i,l in enumerate(w['text'].splitlines()):
   if re.search(r'\.(contiguous|permute|transpose|reshape|view|to|float|half|clone|copy_)\(',l):aux.append({'line':w['line']+i,'file':w['file'],'sha256':w['sha256'],'statement':l.strip(),'identity':'contiguous/clone/to/copy may materialize; reshape/view needs stride proof; permute/transpose is view unless materialized','core_vs_aux':'auxiliary wrapper activity candidate; allocation/dispatch must be resolved before full admission; no time computed'})
 return {'category':category,'actual_implementation':g['actual_kernels'],'resources':g['resources'],'reductions':reductions,'gemms':gemms,'copy_stages':copies,'conditional_values':conditionals,'native_math_calls':mathcalls,'communication':comm,'auxiliary_activity_candidates':aux,'explicit_proof_obligations':special,'units':{'source':'source-expression-v1, logical loop evaluations, padding separately','LLVM':'target kernel SSA/CFG sites; dynamic multiplicity unresolved unless separately proved','tensor':'2*m*n*k semantic FLOPs per actual MMA tile, not cuda instruction units','CUDA':'scalar instruction-equivalent, generic FMA-peak FLOP/s divided by 2, never semanticFLOPs substituted','SFU':'function evaluation/sfu_op under explicitly covered macro only','converts':'normalized conversion independent of integer packing; macro+expanded nodes cannot double charge'},'historical_headers':'unproven historical dependencies retained unknown; current checkout not substituted','occupancy':'resource records preserved, no registers*threads residency derivation'}

def interface_probes(base,g,structure):
 from tilesight import KernelBuilder,program_to_snapshot
 from tilesight.modeling.program.contract import Projection,TileAccess,ExplicitOrder
 trials=[]
 # Reduction public interface succeeds for actual tile geometry but omits native communication.
 if structure['reductions']:
  for r in structure['reductions']:
   if len(r['regions'])!=2:continue
   a,b=r['regions'];sa=a['region_shape'];sb=b['region_shape'];axis=r['axis']
   if not(all(isinstance(x,int) and x>0 for x in sa+sb) and isinstance(axis,int)):continue
   kb=KernelBuilder('reduce_probe',grid={'bx':g['resources']['grid_x']},threads=g['resources']['threads']);x=kb.fragment('source',sa,dt(g['buffers'][a['buffer']]['dtype']));y=kb.fragment('result',sb,dt(g['buffers'][b['buffer']]['dtype']));reducer=r['reducer'];op=kb.reduce('native_region_probe',x,y,axis=axis,reducer=reducer,ops=(({'sum':'add','max':'max','min':'min','abssum':'add','abssum_sq':'add'}.get(reducer,'native_'+str(reducer)),1,'cuda'),));p=kb.program();snap=program_to_snapshot(p)
   trials.append({'kind':'official_reduce_region','TIR_line':r['line'],'result':'contract_accepts_geometry','probe_snapshot':snap,'proves':'actual source/output tile shapes and reduction axis can be passed to public reduce','does_not_prove':'native tree/count/indices/tie/exchange/identity and costs; probe not full case Program','remaining_adapter_work':'lower specific generated reduction tree including local updates/shuffles/shared/barriers; source reduction macro alone insufficient'})
 # MappedOperand is legal metadata for local gathers, but not a global physical TileAccess map.
 if structure['category'] in ('Conv','Pool') or structure['gemms']:
  kb=KernelBuilder('address_probe',grid={'bx':g['resources']['grid_x']},threads=g['resources']['threads']);x=kb.fragment('source',(4,),'fp32');y=kb.fragment('target',(4,),'fp32');mapped=kb.mapped(x,{'kind':'native_index_expression','source_TIR_sha256':sha(base/'evidence/compilation/jit_00/tir.py'),'native_subscript_expressions':';'.join(s['expression'] for n in g['nodes'] for s in n['sites'] if s['AST']=='Subscript' and s['category']=='data')});kb.elementwise('mapped_metadata_probe',[mapped],y,ops=(('identity',1,'cuda'),));p=kb.program();trials.append({'kind':'official_mapped_operand','result':'contract_accepts_local_mapping_metadata','probe_snapshot':program_to_snapshot(p),'proves':'local operand mapping metadata is accepted','does_not_prove':'cache/global identity or physical gather addresses; does not substitute transformed or expanded virtual global tensors','next_condition':'translate actual global CTA/window map into valid physical accesses with reuse and tails, plus exact local MMA/pool layout'})
 # ExplicitOrder prevents a finite Projection failure becoming a universal swizzle impossibility claim.
 if any('rasterization' in n['expression'] for n in g['nodes']):
  order=ExplicitOrder.from_function('bounded_identity',lambda ext:((i,j) for i in range(ext[0]) for j in range(ext[1])),(2,3));assert len(order.coordinates((2,3)))==6
  trials.append({'kind':'ExplicitOrder','result':'arbitrary finite CTA permutation interface available','bounded_probe_extents':[2,3],'does_not_prove':'actual rasterization mapping has been derived; kernel CTA swizzle needs independent derivation, not grid alteration'})
 return {'trials':trials,'scope':'bounded official public interface attempts, never a universal impossibility proof; snapshots are probes not complete case Programs'}

def next_work(structure,graph,reason=None):
 cat=structure['category'];out=[]
 if cat=='Elementwise':out+=['complete exact physical input aliases/broadcast/gated load maps without virtual tensors','complete supported helper expression frontend and target SSA conversion/CSE/FMA normalization']
 if structure['reductions']:out+=['implement each native local/warp/shared reduction stage and multiple stats outputs using actual target CFG, not one input-size reduce macro']
 if cat=='Reduction' and not structure['reductions']:out+=['implement sequential prefix carry/tile order and exact conversion schedule; validate Program vs source and reference']
 if cat=='Normalization':out+=['implement fused intermediates, rounded residual output and statistics dependencies, parameter/stat bindings and real auxiliary workspace']
 if structure['gemms']:out+=['derive actual tensor-fragment lane/swizzle/pipeline mapping, accumulate precision and complete epilogue/quant unpack/scale','verify physical input/layout/gather and rasterized CTA identity without altering native launch']
 if cat=='Pool':out+=['implement full window scan, padding, tie/NaN/index update and divisor semantics with actual source state dependencies']
 if graph['communication_IR']:out+=['obtain independent matching communication/barrier/shuffle capacity/cost or approved macro coverage; retain costs unresolved, never default zero']
 return {'adapter_status':'not_complete_for_this_implementation','reason':reason,'specific_remaining_steps':out,'proven_TS_impossibility':False,'cost_gaps':[x for x in out if x.startswith('obtain independent')],'source_modeling_stage':'full source execution graph extracted, implementation-specific obligations and bounded official interface probes; no complete Program claimed'}
