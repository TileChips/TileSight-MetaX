"""Independent static/CPU reviewer. Does not import extractors or builders.

The source grammar is shared; expected facts below are derived afresh from
archived syntax/SSA, not from frontend self-reported alignments. Bounded CPU
checks do not prove device rounding, races, or original-input path length.
"""
import ast
import math
import struct
import re,json
from .rich_audit import inventory,require_work,check_codec,bounded
from dataclasses import replace
from .parsers.static import tir_model,maca_model,llvm_module,host_model,call,literal,name
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import *

DT={'bfloat16':'bf16','float16':'fp16','float32':'fp32','int64':'i64','int32':'i32','bool':'bool'}

def evaluate(expr, values, arrays):
    args=lambda:[evaluate(a,values,arrays) for a in expr.args]
    if expr.op=='const':return expr.value
    if expr.op=='symbol':return values[expr.symbol]
    if expr.op=='load':return arrays[expr.buffer][tuple(args())]
    if expr.op=='negative_infinity':return -math.inf
    if expr.op=='positive_infinity':return math.inf
    a=args()
    if expr.op=='cast':
        return struct.unpack('<e',struct.pack('<e',a[0]))[0] if expr.dtype=='bf16' else struct.unpack('<f',struct.pack('<f',a[0]))[0] if expr.dtype=='fp32' else int(a[0])
    if expr.op=='select':return a[1] if a[0] else a[2]
    if expr.op=='isnan':return math.isnan(a[0])
    funcs={'add':lambda:a[0]+a[1],'sub':lambda:a[0]-a[1],'mul':lambda:a[0]*a[1],
        'eq':lambda:a[0]==a[1],'ne':lambda:a[0]!=a[1],'lt':lambda:a[0]<a[1],'gt':lambda:a[0]>a[1],
        'bit_and':lambda:a[0]&a[1],'shift_right':lambda:a[0]>>a[1], 'max':lambda:max(a)}
    if expr.op not in funcs:raise ValueError('CPU evaluator unsupported '+expr.op)
    result=funcs[expr.op]()
    return struct.unpack('<f',struct.pack('<f',result))[0] if expr.dtype=='fp32' else result


from .cpu_memory_audit import Execution,quantize
from .m1_value_alignment import expression,as_c

def check_product(ir,input_name,output_name,row_width,tile_width):
    operation=next(n for n in ir.nodes if n.id=='prefix_update').expression.op
    identity=1. if operation=='mul' else 0.
    def inputs(i):return (1.,-1.,.5,2.,1.0078125,.9921875)[i%6]
    execution=Execution(ir,{input_name:inputs},limits={'tiles':2}).run()
    running=identity
    for j in range(2*tile_width):
        factor=quantize(inputs(j),'bf16');running=quantize(running*factor if operation=='mul' else running+factor,'fp32');observed=execution.mem.read(output_name,(0,j),{'tx':0})
        if observed!=quantize(running,'bf16'):raise ValueError('ordered product prefix/carry/writeback mismatch '+str(j))
    if execution.barriers!=4:raise ValueError('two rounds per tile lost')
    return {'status':'pass','elements':2*tile_width,'all_threads':ir.stages[0].block[0].value,'tiles':2,'barriers':4,'reference':'independent sequential FP32 round after each multiply, original BF16 storage; original full input not restored'}

def audit_prefix(t,m,ll,ir,check):
    nodes={n.id:n for n in ir.nodes};doms={d.id:d for d in ir.domains};bufs={b.id:b for b in ir.buffers};allids=tuple(nodes)
    updates=[st for st in t['stores'] if isinstance(st.value,ast.BinOp) and isinstance(st.value.op,(ast.Add,ast.Mult)) and isinstance(st.value.left,ast.Subscript) and name(st.targets[0].value)==name(st.value.left.value)]
    update=updates[0];operation='mul' if isinstance(update.value.op,ast.Mult) else 'add';opcode='fmul' if operation=='mul' else 'fadd';acc=name(update.targets[0].value);private=name(update.value.right.value)
    loops=sorted([l for l in t['loops'] if l['kind']=='range' and l['line']<update.lineno<=l['end_line']],key=lambda x:x['line']);tiles,width=[l['extent'] for l in loops]
    prefix=nodes.get('prefix_update');copy=nodes.get('prefix_copy');tile=nodes.get('tile_loop');inner=nodes.get('prefix_loop')
    native=[i for f in ll['reachable'] for i in f['instructions']];adds=[i for i in native if i['opcode']==opcode]
    source_out=next(name(st.targets[0].value) for st in t['stores'] if isinstance(st.value,ast.Subscript) and name(st.value.value)==acc and name(st.targets[0].value)!=acc)
    check('prefix_value_store',bool(prefix and copy and prefix.expression.op==operation and prefix.expression.dtype=='fp32' and tuple(x.buffer for x in prefix.expression.args)==(acc,private) and prefix.buffer_writes==(acc,) and copy.address.buffer==acc and copy.destination_address.buffer==source_out and copy.destination_address.indices[0].op=='symbol' and copy.destination_address.indices[0].symbol==doms[inner.domain].iterator),('tir','compile_input','llvm'),('every ordered prefix value and destination',allids,'independent source accumulator update and out[j]=acc, explicit typed copy'))
    check('prefix_serial_native',bool(tile and inner and doms[tile.domain].extent.value==tiles and doms[inner.domain].extent.value==width==len(adds) and inner.children==(prefix.id,copy.id) and all(adds[j-1]['result'] in adds[j]['operands'] for j in range(1,len(adds)))),('tir','llvm'),('serial depth and LLVM expansion',allids,'source tiles/prefix extents and dependent optimized FMUL chain'))
    carried={(d.source,d.target,d.loop,d.distance) for d in ir.dependencies if d.kind=='carry'}
    check('prefix_and_tile_carry',bool(prefix and (prefix.id,prefix.id,inner.id,1) in carried and (prefix.id,'tile_phi',tile.id,1) in carried and any(i['opcode']=='phi' and adds[-1]['result'] in i['operands'] for i in native)),('tir','llvm'),('two distinct recurrences',allids,'prefix recurrence plus cross-tile phi, not just dependency count'))
    check('scan_participation',bool(prefix and set(prefix.work.domains)=={tile.domain,inner.domain,'threads'} and doms['threads'].extent.value==m['threads']==width and copy.work.per_invocation.value==4 and set(copy.work.domains)==set(prefix.work.domains)),('compile_input','llvm'),('repeated full prefix per thread',allids,'all source threads, scalar count once, explicit copy bytes'))
    expected_exec=('global_to_shared','shared_ready','shared_to_private','promote_tile','prefix_update','prefix_copy','round_output','round_to_shared','output_ready','shared_to_global','init_carry')
    check('scan_canonical_inventory',inventory(ir,expected_exec),('tir','compile_input','llvm'),('bounded supported canonical source phases',allids,'no extra unproven executable leaf; source ordered copy/cast/prefix/output and native support exactly once'))
    check('scan_phase_order',nodes['tile_loop'].children==('tile_phi','global_to_shared','shared_ready','shared_to_private','promote_vector','prefix_loop','thread0_output','output_ready','shared_to_global'),('compile_input',),('barrier and phase order',allids,'source tile copy, barrier, prefix, leader output, barrier, global store'))
    expected_domains={'threads':m['threads'],'tiles':tiles,'prefix':width,'phase_lanes':width}
    check('scan_source_counts',set(doms)==set(expected_domains) and all(doms[k].extent.value==v for k,v in expected_domains.items()) and require_work(nodes,{
      'global_to_shared':(2,'bytes',('threads','tiles')),'shared_to_global':(2,'bytes',('threads','tiles')),
      'shared_to_private':(2*width,'bytes',('threads','tiles')),'round_to_shared':(2*width,'bytes',('tiles',)),
      'promote_tile':(1,'scalar_evaluations',('threads','tiles','phase_lanes')),'round_output':(1,'scalar_evaluations',('tiles','phase_lanes')),
      'prefix_update':(1,'scalar_evaluations',('threads','tiles','prefix')),'prefix_copy':(4,'bytes',('threads','tiles','prefix')),
      'shared_ready':(1,'barrier_rounds',('tiles',)),'output_ready':(1,'barrier_rounds',('tiles',))}),('tir','compile_input','llvm'),('all source phase units and domains',allids,'source byte widths, scalar lanes, serial bounds and two collective rounds independently separated'))
    leader=nodes.get('thread0_output')
    check('scan_output_leader',bool(leader and leader.condition.op=='eq' and leader.condition.args[0].op=='symbol' and leader.condition.args[0].symbol=='tx' and leader.condition.args[1].value==0),('compile_input',),('real single output participant',allids,'actual source threadIdx.x==0 guard, not an unproved participating thread count'))
    promote=nodes.get('promote_tile');rounding=nodes.get('round_output');read=nodes.get('shared_to_private');write=nodes.get('round_to_shared')
    check('scan_conversion_boundaries',bool(promote and rounding and read and write and promote.expression.op=='cast' and promote.expression.args[0].dtype=='bf16' and promote.expression.dtype=='fp32' and bufs[promote.destination_address.buffer].space=='private' and rounding.expression.op=='cast' and rounding.expression.args[0].dtype=='fp32' and rounding.expression.dtype=='bf16' and bufs[rounding.destination_address.buffer].space=='private' and write.address.buffer==rounding.destination_address.buffer and write.destination_address.space=='shared' and read.work.per_invocation.value==width*2 and write.work.per_invocation.value==width*2 and set(read.work.domains)=={'tiles','threads'} and set(write.work.domains)=={'tiles'}),('tir','compile_input','llvm'),('cast and priced memory boundaries',allids,'full tile repeated reads, private casts, explicit leader shared write; no Compute-internal shared traffic assumption'))
    x,y=[k for k,b in t['buffers'].items() if b['scope']=='global']
    try:receipt=bounded(check_product,ir,x,y,t['buffers'][x]['shape'][1],width);ok=True
    except (ValueError,KeyError,IndexError,TypeError) as error:receipt={'error':str(error)};ok=False
    check('bounded_scan_memory_semantics',ok,('tir','compile_input','llvm'),('real copy/shared/prefix/carry/output CPU path',allids,str(receipt)))


def audit_format(ir,ll,flow,width,by,check,allids):
    from collections import defaultdict
    defs={i['result']:i for f in ll['reachable'] for i in f['instructions'] if i['result']}
    allowed={'trunc','zext','shl','lshr','and','or','add','select','fcmp'}
    owned=set()
    for ident,key in (('promote_tile','factor_sites'),('round_output','round_and_pack_sites')):
        groups=defaultdict(list)
        for site in flow[key]:
            i=defs[site];op=i['opcode']
            if op in ('load','bitcast'):continue
            if op not in allowed:raise ValueError('unpriced BF16 format opcode '+op)
            if site in owned:raise ValueError('BF16 format counted in multiple domains')
            owned.add(site)
            dt='fp32' if op in ('fcmp','select') else next((d for d in ('i64','i32','i16') if re.search(r'\b'+d+r'\b',i['representation_type'])),None)
            groups['native_compare' if op=='fcmp' else 'native_'+op,dt].append(i)
        expected={(kind,dt,'fp32','cuda',len(items),width,'scalar_instruction_equivalent',len(items),tuple(sorted(str(i['line']) for i in items))) for (kind,dt),items in groups.items()}
        n=next(n for n in ir.nodes if n.id==ident)
        actual={(w.op_class,w.execution_dtype,w.pricing_dtype,w.engine,w.numerator,w.denominator,w.unit,w.actual_count.value,tuple(sorted(s.locator for s in w.source_instructions))) for w in n.primitive_work}
        if len(actual)!=len(n.primitive_work) or actual!=expected:raise ValueError('BF16 format work count/type/pricing/source ownership differs '+ident)
        if any(w.actual_count.op!='const' or w.semantic_flops_per_op!=0 or any(s.artifact_id!=by['llvm'].id or s.sha256!=by['llvm'].receipt.sha256 for s in w.source_instructions) for w in n.primitive_work):raise ValueError('BF16 format work provenance/unit')
    if any(n.primitive_work for n in ir.nodes if n.id not in ('promote_tile','round_output')) or any(n.native_support for n in ir.nodes):raise ValueError('duplicate format/native support charge outside owned phases')
    check('BF16_native_format_work',True,('llvm','compile_input'),('unique input/output bit-format work',allids,'independent full factor/RNE/canonical-NaN/packing graph, exact SSA line/type/count/domain ownership; mathematical cast not additionally charged'))

def audit(bundle,ir,alignment=()):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};buffers={b.id:b for b in ir.buffers}
    lines=[];diagnostics=[]
    def check(id,ok,refs,description):
        sources=tuple(SourceRef(by[r].id,by[r].receipt.sha256,r,'independent '+id,'compile_00/jit_00') for r in refs)
        mapped=tuple(x for x in nodes if x in description[1])
        lines.append(AuditLine(id,sources,ir.stages[0].symbol,'one selected core compilation',description[0],mapped,None,'independent AST/SSA/CPU checks: '+description[2], 'mapped' if ok else 'conflict','' if ok else description[2]))
        if not ok:diagnostics.append(Diagnostic('EVIDENCE_MISMATCH_'+id,'error',description[2],mapped,'cannot build accepted Program'))
    validate_ir(ir)
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);ll=llvm_module(by['llvm'].payload,m['symbol']);h=host_model(by['host'].payload,m['symbol'],m['parameters']);r=by['actual_config'].payload['resources'];stage=ir.stages[0]
    allids=tuple(nodes)
    check('launch', tuple(f.value for f in stage.grid)==tuple(r['grid_'+x] for x in 'xyz')==t['grid'] and tuple(f.value for f in stage.block)==tuple(r['block_'+x] for x in 'xyz')==t['block'] and math.prod(f.value for f in stage.block)==m['threads'],('actual_config','host','tir','compile_input'),('launch',allids,'grid/block from actual resource record, TIR launch and MACA launch bounds'))
    check('identity_binding',stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((b.formal,b.actual,b.position) for b in stage.bindings)==h['bindings'],('binary','host'),('device and host identity',allids,'separate binary/host hashes and ordered packed pointer bindings'))
    expected_public=tuple((next(key for key,b in t['buffers'].items() if b['handle']==handle),i) for i,handle in enumerate(t['args']))
    check('public_handle_order',h['public_order']==expected_public,('tir','host'),('public handle order',allids,'independent ordered public ABI handles'))
    source_hashes={a.id:a.receipt.sha256 for a in bundle.artifacts}
    check('source_hashes',all(source_hashes.get(s.artifact_id)==s.sha256 for n in ir.nodes for s in n.sources),('tir','compile_input','llvm'),('provenance',allids,'every canonical node source hash equals admitted evidence'))
    actual=[(f.symbol,f.parameters,f.blocks,f.reachable_from,i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for f in ir.native_functions for i in f.instructions]
    expected=[(f['symbol'],f['parameters'],tuple(f['blocks']),m['symbol'],i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for f in ll['reachable'] for i in f['instructions']]
    check('native_complete',actual==expected and ir.excluded_functions==ll['excluded_functions'],('llvm',),('reachable SSA/CFG instruction coverage',allids,'full reachable instruction inventory and exact native expression/order preserved once'))
    check('buffer_types',all(k in buffers and buffers[k].storage_dtype==DT[b['dtype']] for k,b in t['buffers'].items()),('tir','compile_input'),('storage dtype',allids,'TIR buffer storage precision retained independently of LLVM/pricing'))
    from .buffer_audit import check_buffers
    try:
        buffer_errors,expected_buffer_contract=check_buffers({**by,**{a.id:a for a in bundle.artifacts}},t,m,ir)
    except (ValueError,KeyError,StopIteration) as error:
        buffer_errors=[str(error)];expected_buffer_contract={}
    check('buffer_view_contract',not buffer_errors,('tir','compile_input','inputs'),('shape stride public alias and lowering',allids,repr(buffer_errors) if buffer_errors else 'independent TIR/MACA/private-normalization and frozen-wrapper binding'))
    # Shared byte offsets are independently parsed from lowered pointer casts.
    offsets={x['buffer']:x['byte_offset'] for x in m['shared']}
    check('shared_offsets',all(k not in offsets or buffers[k].byte_offset and buffers[k].byte_offset.value==offsets[k] for k in buffers),('compile_input',),('shared address identity',allids,'known same-name lowered shared pointer byte offsets'))
    from .address_audit import check_addresses
    address_errors=check_addresses(ir)
    check('typed_address_ranges',not address_errors,('tir','compile_input'),('typed byte/index/stride/mask and view bounds',allids,str(address_errors)))
    native=[i for f in ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];irbars=[n for n in ir.nodes if n.sync and n.sync.kind=='barrier']
    from .rich_audit import bounded
    try:
        stores=[n for n in t['stores'] if isinstance(n.value,ast.BinOp) and isinstance(n.value.op,(ast.Add,ast.Mult)) and isinstance(n.value.left,ast.Subscript) and name(n.targets[0].value)==name(n.value.left.value)]
        if len(stores)!=1:raise ValueError('one source multiply prefix required')
        source=stores[0];operation='mul' if isinstance(source.value.op,ast.Mult) else 'add';opcode='fmul' if operation=='mul' else 'fadd';identity=1. if operation=='mul' else 0.;acc=name(source.targets[0].value);unit={l['variable'] for l in t['loops'] if l['extent']==1 and not l.get('binding')}
        raw=re.sub(r'/\*.*?\*/|//[^\n]*','',by['compile_input'].payload,flags=re.S)
        assignments=re.findall(r'^\s*'+re.escape(acc)+r'\[0\]\s*=\s*(.*);\s*$',raw,re.M)
        if len(assignments)!=2 or expression(assignments[0])[0]!='constant' or expression(assignments[0])[2]!=identity or expression(assignments[1])!=expression(as_c(source.value,unit)):raise ValueError('actual MACA identity/multiply operands differ from TIR')
        operations=[i for i in native if i['opcode']==opcode]
        if len(operations)!=m['threads']:raise ValueError('native BF16 prefix width not proved')
        phi=next(i for i in native if i['opcode']=='phi' and operations[-1]['result'] in i['operands'])
        expected_initial='1.000000e+00' if identity else '0.000000e+00'
        if '[ '+expected_initial+',' not in phi['text']:raise ValueError('LLVM tile carry identity differs')
        for index,op in enumerate(operations):
            if len(op['operands'])!=2 or op['operands'][0]!=(operations[index-1]['result'] if index else phi['result']):raise ValueError('native ordered prefix carry operand mismatch')
        if any(i['opcode'] in ({'fadd','fsub','fmul','fdiv','frem'}-{opcode}) for i in native):raise ValueError('unmapped floating operation outside BF16 prefix')
        from .bf16_prefix_native import source_control,verify_native
        from .prefix_c_contract import check_c
        source_out=next(name(st.targets[0].value) for st in t['stores'] if isinstance(st.value,ast.Subscript) and name(st.value.value)==acc and name(st.targets[0].value)!=acc)
        rounding=next(st for st in t['stores'] if call(st.value,'Cast') and isinstance(st.value.args[1],ast.Subscript) and name(st.value.args[1].value)==source_out)
        control=source_control(t,m,source,rounding,identity)
        relations=[a for a in ir.alignments if a.id.startswith('copy_bound_')]
        expected_predicates={f['predicate'] for f in control['source_copy_predicates']}
        if len(relations)!=2 or {json.loads(a.proof)['predicate'] for a in relations}!=expected_predicates or any(a.relation!='eliminated' or json.loads(a.proof)['bx_range']!=[0,t['grid'][0]-1] for a in relations):raise ValueError('prefix original source predicates/optimization relations missing')
        loops=sorted([l for l in t['loops'] if l['kind']=='range' and l['line']<source.lineno<=l['end_line']],key=lambda x:x['line']);tiles,width=[l['extent'] for l in loops]
        x,y=[k for k,b in t['buffers'].items() if b['scope']=='global'];private=name(source.value.right.value)
        promote=next(st for st in t['stores'] if name(st.targets[0].value)==private and call(st.value,'Cast'));shared=name(promote.value.args[1].value);sharedout=name(rounding.targets[0].value)
        native_receipt=verify_native(by,t,m,ll,operations,phi,tiles,width,x,y,shared,sharedout)
        c_receipt=check_c(by,t,m,ir,tiles,width,x,y,shared,sharedout,storage='bf16',operation=operation,identity=identity)
        check('cooperative_value_and_space_contract',True,('tir','compile_input','llvm'),('full address/control/native bits and actual C cooperative memory',allids,json.dumps({'TIR_control':control,'LLVM':native_receipt,'MACA':c_receipt},sort_keys=True)))
        n=nodes['init_carry'];p=nodes['tile_phi']
        if n.expression.value!=identity or p.expression.args[0].value!=identity:raise ValueError('candidate initial/tile phi identity not one')
        check('actual_multiply_value_edges',True,('tir','compile_input','llvm'),('independent source/native operands',allids,'actual C initial one and exact update vs TIR; native ordered converted factors, exact phi initial one and recurrence'))
        audit_format(ir,ll,native_receipt['bitflow'],width,by,check,allids)
        audit_prefix(t,m,ll,ir,check)
    except (ValueError,KeyError,StopIteration,IndexError,TypeError,AssertionError) as error:
        check('ordered_prefix_contract',False,('tir','compile_input','llvm'),('unsupported/conflict',allids,type(error).__name__+': '+str(error)))
    return validate_audit(EvidenceAudit(AUDIT_VERSION,'pass' if not diagnostics else 'partial','independent-bf16-prefix/1','independent raw TIR/C/LLVM operands, domains and actual CPU byte paths; not extraction/build expected facts',tuple(lines),tuple(diagnostics),'bounded cooperative prefix contract, not all-input/final ISA certification'))
