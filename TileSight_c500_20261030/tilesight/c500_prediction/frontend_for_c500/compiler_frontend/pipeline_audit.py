"""Independent measured-core and auxiliary-layout original-domain audit.

No extractor, Assembly or Builder call. Complete finite auxiliary/core
coordinates and physical bijections are checked independently of typed-field
certificates, followed by bounded cooperative original-K checkpoint witnesses.
"""
import json,hashlib,re,math
from .pipeline_contract import model,fixture_path,RULE,VERSION
from .pipeline_auxiliary import prove as prove_aux
from .pipeline_spatial import packet_coordinates,fragments_and_output
from .pipeline_cpu import check as cooperative
from .native_thread_paths import thread_sets
from .parsers.value_work import type_info
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed
from .value_machine import size
from .grouped_audit import canonical_fields,reviewed_fields_match
from .depthwise_audit import source_refs
from ..execution_ir import schema as I
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit

def epilogue_counts(ir,data,p):
 by,t,m,h,ll,r=data;fn=ll['reachable'][0];paths=thread_sets(fn);domains={d.id:d for d in ir.domains};native_adds=[i for i in fn['instructions']if i['opcode']=='fadd'];actual=sum(len(paths[i['block']])*type_info(i['text'])[1]for i in native_adds);expected=sum(n.work.per_invocation.value*math.prod(domains[d].extent.value for d in n.work.domains)for n in ir.nodes if re.fullmatch(r'output_\d+_sum_bias_\d+',n.id))
 if actual!=expected:raise ValueError('native static add clones vs actual known thread-cohort evaluations differ from IR')
 defs={i['result']:i for i in fn['instructions']if i['result']};bias=fn['parameters'][m['parameters'].index('bias')]if'bias'in m['parameters']else None
 def root(v,seen=()):
  if v==bias:return True
  if v in seen or v not in defs or defs[v]['opcode']not in('getelementptr','bitcast','addrspacecast'):return False
  return any(root(o,seen+(v,))for o in defs[v]['operands'])
 loads=[i for i in fn['instructions']if i['opcode']=='load'and any(root(v)for v in i['operands'])];bytes_=0
 for i in loads:
  body=i['text'].split(' = ',1)[-1];dtype=split_args(body[len('load '):])[0];bytes_+=size(dtype)*len(paths[i['block']])
 want=sum(n.work.per_invocation.value*math.prod(domains[d].extent.value for d in n.work.domains)for n in ir.nodes if re.fullmatch(r'output_\d+_read_bias',n.id))
 if bytes_!=want:raise ValueError('actual native bias scalar/vector bytes and thread cohorts differ from IR')
 return{'status':'pass','native_fadd_static_sites':len(native_adds),'native_fadd_thread_evaluations':actual,'IR_fadd_thread_evaluations':expected,'actual_native_bias_bytes_per_CTA':bytes_,'IR_bias_bytes_per_CTA':want,'claim':'known integer-coordinate CFG reachability only; unknown floating predicates keep both paths. Duplicated add sites in mutually exclusive thread branches are not all billed to every thread.'}

_WITNESSES={}
def witness(ir,data,p):
 key=hashlib.sha256(ir.to_json().encode()).hexdigest()
 if key not in _WITNESSES:
  aux=prove_aux(data,p);A,B,geometry=packet_coordinates(data,p);owners,physical=fragments_and_output(data,p,A,B);counts=epilogue_counts(ir,data,p);cpu=cooperative(ir,data,p,A,B,owners);_WITNESSES[key]={'status':'pass','auxiliary':aux,'core_geometry':geometry,'physical_fragments_output':physical,'native_epilogue_counts':counts,'cooperative_CPU':cpu}
 return _WITNESSES[key]

def audit(bundle,ir,alignment):
 lines=[];diagnostics=[]
 def check(key,ok,why):
  refs=tuple(I.SourceRef(a.id,a.receipt.sha256,a.role,'independent original measured-core/auxiliary fact','compile_00/jit_00')for a in bundle.artifacts if a.role in{'tir','compile_input','llvm','host','inputs','actual_config'});lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else'missing','original multilaunch im2col profiles',why,tuple(n.id for n in ir.nodes),None,'complete finite source coordinates/auxiliary copy identity, real physical fragments and bounded cooperative CPU; reviewed original-domain typed certificate','mapped'if ok else'conflict',''if ok else why))
  if not ok:diagnostics.append(I.Diagnostic('PIPELINE_'+key.upper(),'error',why,(),'blocks static completion'))
 try:
  validate_ir(ir);data,p=model(bundle);check('identity',ir.case_id==bundle.identity.case_id and ir.frontend_version==VERSION and ir.rule_versions==(RULE,)and ir.fixture_kind=='compiler_extraction'and tuple(alignment)==ir.alignments and not ir.diagnostics,'actual source/case/rule and core-only pricing scope')
  record=json.loads(fixture_path(p).read_text());check('typed_execution_contract',reviewed_fields_match(ir,record['reviewed_execution_fields']),'all typed facts; distinct public/materialized/output roots, real main/prefill/tail packets, scalar/vector epilogue, FP32 carry/precision, shape masks and native CFG; no unmatched Compute')
  arts={a.id:a for a in bundle.artifacts};check('source_identity',all(s.artifact_id in arts and arts[s.artifact_id].receipt.sha256==s.sha256 for s in source_refs(ir))and all(n.sources for n in ir.nodes)and all(b.sources for b in ir.buffers),'every retained execution/storage fact bound to selected artifacts')
  if not diagnostics:check('independent_complete_geometry_and_bounded_values',True,json.dumps(witness(ir,data,p),sort_keys=True))
 except Exception as e:check('reparse_or_proof',False,type(e).__name__+': '+str(e))
 return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed'if diagnostics else'pass','independent-multilaunch-im2col/1','does not call extractor/Assembly/Builder; complete auxiliary/core address, physical and native cohort proofs plus bounded numerical checkpoints',tuple(lines),tuple(diagnostics),'original profiles only; auxiliary stages remain unpriced evidence context. Four original K checkpoints per CTA, not full-K numerical/all-input/ISA or hardware latency certification'))
