"""IR-only optional normalization native billing. No files or evidence parser."""
from dataclasses import replace
import hashlib,json
from tilesight.c500_prediction.execution_ir.schema import *
from tilesight.c500_prediction.execution_ir.native_groups import RULE,ROLE,groups
from tilesight.c500_prediction.execution_ir.validation import validate_ir

def project(ir,plan):
 pin=hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if plan['source_IR_sha256']!=pin or plan['case']!=ir.case_id or plan['schema']!='normalization.native_value_ownership/1':raise ValueError('plan/original IR identity mismatch')
 nodes=list(ir.nodes);coverage=list(ir.coverage);links=list(ir.alignments);ds={d.id:d for d in ir.domains}
 def index(key):return next(i for i,n in enumerate(nodes)if n.id==key)
 for spec in plan['plans']:
  if spec['kind']=='move_codec':
   a=index(spec['source_owner']);b=index(spec['target_owner']);assert nodes[a].primitive_work and not nodes[b].primitive_work
   nodes[a]=replace(nodes[a],primitive_work=decode(spec['retained']));nodes[b]=replace(nodes[b],primitive_work=decode(spec['moved']))
   links.append(Alignment('normalization_residual_codec_ownership','unique_native_owner',tuple(r for w in nodes[b].primitive_work for r in w.source_instructions),(nodes[a].id,nodes[b].id),'Storage-rounded residual value remains numeric math; exact residual-store codec SSA owns its one charge here, removed from affine owner. No second generic source cast charge.'))
  elif spec['kind']=='native_group':
   p=index(spec['parent']);old=nodes[p];segment=tuple(spec['replace_children']);at=old.children.index(segment[0]);assert old.children[at:at+len(segment)]==segment
   members=[nodes[index(k)]for k in spec['members']];assert members and len(members)==len(set(spec['members']))
   for n in members:
    assert n.kind=='math'and not n.primitive_work
    nodes[index(n.id)]=replace(n,work=replace(n.work,billed_amount=Expr('const','i64',value=0),billing_unit='included_native_group',conversion_rule=RULE))
   work=decode(spec['primitive_work']);count=1
   for did in spec['domains']:count*=ds[did].extent.value
   billed=sum(v.numerator/v.denominator for v in work)*count
   own=spec['id'];region=own+'_region';assert own not in {n.id for n in nodes}and region not in {n.id for n in nodes}
   refs=tuple(r for w in work for r in w.source_instructions);reads=tuple(sorted({b for n in members for b in n.buffer_reads}));writes=tuple(sorted({b for n in members for b in n.buffer_writes}))
   macro=Node(own,'macro',old.scope,refs,work=Work(0,Expr('const','i64',value=1),'scalar_evaluations',tuple(spec['domains']),(),Expr('const','i64',value=count),Expr('const','fp64',value=billed),'native_lane_equivalents',RULE),buffer_reads=reads,buffer_writes=writes,semantic_role=ROLE,primitive_work=work)
   nodes.extend((macro,Node(region,'sequence',old.scope,refs,children=segment+(own,))))
   nodes[p]=replace(old,children=old.children[:at]+(region,)+old.children[at+len(segment):]);coverage.append(Coverage(own+'_coverage',own,tuple(spec['members']),'macro',RULE))
   links.append(Alignment(own+'_ownership','unique_native_owner',refs,tuple(spec['members'])+(own,),'Complete numeric expressions/carries and ordered loops retained. Only explicit cost owner consumes weighted LLVM value work. Cost at end of value phase is an approximation; no physical co-issue or overlap proof.'))
  else:raise ValueError('unsupported native ownership plan')
 out=replace(ir,nodes=tuple(nodes),coverage=tuple(coverage),alignments=tuple(links))
 validate_ir(out);groups(out);return out
