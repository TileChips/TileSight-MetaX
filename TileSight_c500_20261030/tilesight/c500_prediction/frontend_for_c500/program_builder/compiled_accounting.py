"""IR-only optional compiled accounting, using official Builder and contracts."""
import ast,json,math
from dataclasses import dataclass,replace
from .api import build
from .contracts import BuildConfig,ProgramNodeMapping,Projection
from .lowering import RULES_GROUP
from ..execution_ir.schema import Expr,Node,Work,Coverage,Alignment,decode,encode
from ..execution_ir.native_groups import RULE,ROLE,groups
from ..execution_ir.validation import validate_ir
from ..execution_ir.compiled_accounting import digest,split_output_chunks

@dataclass(frozen=True)
class AccountedBuild:
 original_ir:object
 billing_ir:object
 built:object
 baseline:object
 configuration:object
 plan:dict


def native_view(ir,plan):
 if plan['source_IR_sha256']!=digest(ir)or plan['case']!=ir.case_id or plan['schema']!='ts-c500.compiled-accounting-plan/1':raise ValueError('original IR/plan identity mismatch')
 guards={r['node']for r in plan['guards']};view=replace(ir,nodes=tuple(replace(n,kind='sequence',condition=None)if n.id in guards else n for n in ir.nodes));view,chunks=split_output_chunks(view)
 if json.loads(json.dumps(chunks))!=json.loads(json.dumps(plan['chunks'])):raise ValueError('chunk proof/plan mismatch')
 nodes=list(view.nodes);coverage=list(view.coverage);links=list(view.alignments)
 def index(k):return next(j for j,n in enumerate(nodes)if n.id==k)
 for r in plan['native_regions']:
  p=index(r['parent']);parent=nodes[p];members=[nodes[index(k)]for k in r['members']]
  for n in members:
   if n.kind!='math'or n.native_support or n.children or not n.work:raise ValueError('pure expanded math leaf required')
   nodes[index(n.id)]=replace(n,primitive_work=(),work=replace(n.work,billed_amount=Expr('const','i64',value=0),billing_unit='included_native_group',conversion_rule=RULE))
  pw=decode(r['primitive_work']);refs=tuple(s for w in pw for s in w.source_instructions);amount=sum(w.numerator/w.denominator for w in pw)*r['participants'];owner=r['id'];region=owner+'__region'
  reads=tuple(sorted({b for n in members for b in n.buffer_reads}));writes=tuple(sorted({b for n in members for b in n.buffer_writes}))
  nodes.extend((Node(owner,'macro',parent.scope,refs,work=Work(0,Expr('const','i64',value=1),'scalar_evaluations',tuple(r['domains']),(),Expr('const','i64',value=r['participants']),Expr('const','fp64',value=amount),'native_lane_equivalents',RULE),buffer_reads=reads,buffer_writes=writes,semantic_role=ROLE,primitive_work=pw),Node(region,'sequence',parent.scope,refs,children=parent.children+(owner,))))
  nodes[p]=replace(parent,children=(region,));coverage.append(Coverage(owner+'__coverage',owner,tuple(r['members']),'macro',RULE));links.append(Alignment(owner+'__native_owner','unique_native_owner',refs,tuple(r['members'])+(owner,),'Actual output-value SSA closure owns canonical compute once. Full source expressions/carries remain; cost at end of this closed value region is an explicit scheduling approximation, not physical overlap proof.'))
 out=replace(view,nodes=tuple(nodes),coverage=tuple(coverage),alignments=tuple(links));validate_ir(out)
 if plan['native_regions']:groups(out)
 return out


def phase_metadata(ir,entry,first,second):
 ns={n.id:n for n in ir.nodes}
 return {'rule_id':entry['rule'],'ir_nodes':list(entry['nodes']),'matrix_consumer':entry['matrix'],'segments':[{'ir_node':key,'source_address':encode(ns[key].address),'destination_address':encode(ns[key].destination_address),'logical_bytes':op.bytes,'original_metadata':dict(op.metadata)}for key,op in zip(entry['nodes'],(first,second))],'total_logical_bytes':first.bytes+second.bytes,'completion_assumption':'one conservative completion boundary for an independently addressed matrix operand acquisition phase; total service bytes retained; actual machine pipelining and exact partial-wait timing not certified'}

PHASE_HELPER='''
def _compiled_operand_phase(kb, moves, ident, sources, destinations, nbytes, metadata):
    active = destinations[0]
    carrier = _scalar(kb, ident, sources, destinations, active.shape, active.dtype,
                      (("identity", 1., "fp32", 0.),), metadata)
    moves[carrier.op_id] = Load(carrier.op_id, "smem", "register", engine="ldst", bytes=nbytes,
        actor="compute", reads=tuple(b.name for b in sources),
        writes=tuple(b.name for b in destinations), metadata=metadata)
'''

def build_accounted(ir,configuration,plan):
 view=native_view(ir,plan)
 if plan['native_regions']:configuration=BuildConfig(projection_rules=RULES_GROUP,cost_policy_version='c500.m2.fixed/2')
 base=build(view,configuration)
 if not plan['matrix_phases']:return AccountedBuild(ir,view,base,None,configuration,plan)
 if plan['native_regions']or plan['guards']or plan['chunks']:raise ValueError('matrix phase cannot hide scalar transformation')
 sites={s.op.op_id:s for s in base.program.op_sites()};tree=ast.parse(base.export_source);plans=[]
 for entry in plan['matrix_phases']:
  first,second=(sites[k].op for k in entry['nodes']);metadata=phase_metadata(ir,entry,first,second);found=[]
  for block in ast.walk(tree):
   body=getattr(block,'body',None)
   if not isinstance(body,list):continue
   for j,stmt in enumerate(body):
    call=stmt.value if isinstance(stmt,ast.Expr)else None
    if isinstance(call,ast.Call)and isinstance(call.func,ast.Name)and call.func.id=='_move'and len(call.args)==9 and isinstance(call.args[2],ast.Constant)and call.args[2].value in entry['nodes']:found.append((body,j,call))
  if len(found)!=2 or found[0][0]is not found[1][0]or found[1][1]!=found[0][1]+1:raise ValueError('actual exported operands must be adjacent pure requests')
  body,j,call=found[0];other=found[1][2]
  if [ast.literal_eval(call.args[k])for k in (5,6)]!=['smem','register']or[ast.literal_eval(other.args[k])for k in (5,6)]!=['smem','register']:raise ValueError('phase requires shared operand reads')
  body[j]=ast.Expr(ast.Call(ast.Name('_compiled_operand_phase',ast.Load()),[call.args[0],call.args[1],ast.Constant(entry['id']),ast.Tuple([call.args[3],other.args[3]],ast.Load()),ast.Tuple([call.args[4],other.args[4]],ast.Load()),ast.Constant(first.bytes+second.bytes),ast.parse(repr(metadata),mode='eval').body],[]));body.pop(j+1);plans.append((entry,metadata))
 tree.body.extend(ast.parse(PHASE_HELPER).body);source=ast.unparse(ast.fix_missing_locations(tree))+'\n';env={};exec(compile(source,'<official-compiled-accounting-export>','exec'),env);program=env['build_program']()
 paths={s.op.op_id:s.path for s in program.op_sites()};removed={k for entry,_ in plans for k in entry['nodes']};mapping=[m for m in base.node_mapping if not set(m.ir_nodes)&removed];projections=[p for p in base.projections if not set(p.ir_nodes)&removed];ns={n.id:n for n in ir.nodes}
 for entry,metadata in plans:
  ids=tuple(entry['nodes']);path=paths[entry['id']];mapping.append(ProgramNodeMapping(ids,(path,),'independent_operand_requests_to_one_phase',entry['rule']));projections.append(Projection(entry['rule'],'1',ids,(path,),('adjacent shared-to-private requests','no inter-request data dependency or barrier','common actual matrix consumer','same existing logical bytes and buffer/address contracts'),metadata['completion_assumption'],('individual request completion boundaries aggregated; all source addresses/buffers retained',),Expr('const','i64',value=int(metadata['total_logical_bytes'])),'logical_bytes',tuple(s for k in ids for s in ns[k].sources),ids))
 built=replace(base,program=program,export_source=source,node_mapping=tuple(mapping),projections=tuple(projections))
 return AccountedBuild(ir,view,built,base,configuration,plan)
