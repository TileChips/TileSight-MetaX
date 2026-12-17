"""Independent static/CPU reviewer. Does not import extractors or builders.

The source grammar is shared; expected facts below are derived afresh from
archived syntax/SSA, not from frontend self-reported alignments. Bounded CPU
checks do not prove device rounding, races, or original-input path length.
"""
import ast
import math
import struct
from dataclasses import replace
from .parsers.static import tir_model,maca_model,llvm_module,host_model,call,literal,name
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import *

DT={'float16':'fp16','bfloat16':'bf16','float32':'fp32','int64':'i64','int32':'i32','bool':'bool'}

def evaluate(expr, values, arrays):
    args=lambda:[evaluate(a,values,arrays) for a in expr.args]
    if expr.op=='const':return expr.value
    if expr.op=='symbol':return values[expr.symbol]
    if expr.op=='load':return arrays[expr.buffer][tuple(args())]
    if expr.op=='negative_infinity':return -math.inf
    if expr.op=='positive_infinity':return math.inf
    a=args()
    if expr.op=='cast':
        return struct.unpack('<e',struct.pack('<e',a[0]))[0] if expr.dtype=='fp16' else struct.unpack('<f',struct.pack('<f',a[0]))[0] if expr.dtype=='fp32' else int(a[0])
    if expr.op=='select':return a[1] if a[0] else a[2]
    if expr.op=='isnan':return math.isnan(a[0])
    funcs={'add':lambda:a[0]+a[1],'sub':lambda:a[0]-a[1],'mul':lambda:a[0]*a[1],
        'eq':lambda:a[0]==a[1],'ne':lambda:a[0]!=a[1],'lt':lambda:a[0]<a[1],'gt':lambda:a[0]>a[1],
        'bit_and':lambda:a[0]&a[1],'shift_right':lambda:a[0]>>a[1], 'max':lambda:max(a)}
    if expr.op not in funcs:raise ValueError('CPU evaluator unsupported '+expr.op)
    result=funcs[expr.op]()
    return struct.unpack('<f',struct.pack('<f',result))[0] if expr.dtype=='fp32' else result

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
    actual=[(f.symbol,i.id,i.expression_syntax,i.source.locator) for f in ir.native_functions for i in f.instructions]
    expected=[(f['symbol'],i['id'],i['text'],str(i['line'])) for f in ll['reachable'] for i in f['instructions']]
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
    matrix=any(call(x,'gemm') for x in t['calls']);arg=any(call(x,'loop_break') for x in t['calls']);scan=not arg and any(n.kind=='phi' for n in ir.nodes)
    normalization=1
    if matrix or arg or scan:
        from .m1_value_alignment import check_sources
        try:
            source_math=check_sources(by,t,m,ll,'matrix' if matrix else 'arg' if arg else 'scan');source_ok=True
        except (ValueError,KeyError,StopIteration,IndexError) as error:source_math={'error':str(error)};source_ok=False
        check('closed_C_value_edges',source_ok,('tir','compile_input','llvm'),('multi-source closed value macro',allids,str(source_math)))
    if matrix:
        source_mma=math.prod(x['extent'] for x in m['loops'] if x['variable'] in {'ki','j_1'})
        public=[b for b in t['buffers'].values() if b['scope']=='global']
        storage=public[0]['dtype'] if public else ''
        symbol={'float16':'llvm.mxc.mma.f32.16x16x16f16','bfloat16':'llvm.mxc.mma.f32.16x16x2bf16'}.get(storage,'')
        mma=[i for i in native if symbol and symbol in i['callees']];normalization=len(mma)//source_mma
    check('barriers',len(irbars)*normalization==len(bars) and all(n.work.unit=='barrier_rounds' and n.work.per_invocation.value==1 and not any(domains[d].kind in {'threads','vector'} for d in n.work.domains) for n in irbars),('compile_input','llvm'),('collective rounds and lowering',tuple(n.id for n in irbars) or allids,'reachable LLVM barriers normalized only by proved native unroll; participants never multiply rounds'))
    from .rich_audit import audit_scan,audit_arg,audit_matrix,check_codec
    if matrix:
        audit_matrix(t,m,ll,ir,by['compile_input'].payload,check)
    elif scan:
        audit_scan(t,m,ll,ir,check)
    elif arg:
        audit_arg(t,m,ll,ir,by,check)
    else:
        fadds=[i for i in native if i['opcode']=='fadd'];maths=[n for n in ir.nodes if n.kind=='math']
        check('elementwise_math',all(isinstance(st.value.op,ast.Add) for st in t['stores'] if isinstance(st.value,ast.BinOp)) and len(maths)==1 and maths[0].expression.op=='add' and maths[0].expression.dtype=='fp16' and all('half' in i['representation_type'] for i in fadds),('tir','llvm'),('native optimized arithmetic',allids,'native FP16 add; no invented FP32 roundtrip'))
        source_store=next(x for x in t['stores'] if isinstance(x.value,ast.BinOp))
        source_operands=tuple(name(v.value) for v in (source_store.value.left,source_store.value.right))
        source_result=name(source_store.targets[0].value)
        native_lanes=sum(int(__import__('re').search(r'<(\d+) x half>',i['representation_type'])[1]) if '<' in i['representation_type'] else 1 for i in fadds)
        # M2 may reject a source statement and fall back to this bounded Add
        # family. That route must not exempt scalar register kernels from
        # spatial closure. Cooperative scan/arg/matrix above stay separate.
        from .spatial_value_audit import verify_spatial
        try:
            spatial_edges=[(name(x.args[0].args[0].value),name(x.args[1].args[0].value),x) for x in t['calls'] if call(x,'copy')]
            spatial_receipt=verify_spatial(by,t,m,ll,spatial_edges,native_lanes);spatial_ok=True
        except (ValueError,KeyError,StopIteration,IndexError) as error:
            spatial_receipt={'error':type(error).__name__+': '+str(error)};spatial_ok=False
        check('elementwise_spatial_value_domain',spatial_ok,('tir','compile_input','llvm'),('scalar spatial closure including fallback',allids,__import__('json').dumps(spatial_receipt,sort_keys=True)))
        mathnode=maths[0] if len(maths)==1 else None
        check('elementwise_operands',bool(mathnode and tuple(a.buffer for a in mathnode.expression.args)==source_operands and mathnode.buffer_reads==source_operands and mathnode.buffer_writes==(source_result,)),('tir','compile_input'),('ordered operands and result',allids,'independent TIR store operands/result, not case-name template'))
        copies=[]
        for x in t['calls']:
            if call(x,'copy'):copies.append((name(x.args[0].args[0].value),name(x.args[1].args[0].value)))
        moves=[n for n in ir.nodes if n.kind in {'read','write'}]
        check('elementwise_moves',len(moves)==len(copies)==3 and sorted((n.address.buffer,n.destination_address.buffer) for n in moves)==sorted(copies),('tir','compile_input'),('all source copies',allids,'two real input loads and one real output store; no omitted move'))
        count=0 if not mathnode else mathnode.work.per_invocation.value*math.prod(domains[d].extent.value for d in mathnode.work.domains)
        check('elementwise_counts',count==native_lanes*m['threads'] and all(n.work.unit=='bytes' and n.work.per_invocation.value*math.prod(domains[d].extent.value for d in n.work.domains)==native_lanes*m['threads']*2 for n in moves),('compile_input','llvm'),('issued lane and byte counts',allids,'native half-vector lane count times actual thread count exactly once'))
        def affine(expr):
            if expr.op=='const':return {'':expr.value}
            if expr.op=='symbol':return {expr.symbol:1}
            if expr.op in {'add','sub'}:
                result=affine(expr.args[0]);right=affine(expr.args[1]);sign=1 if expr.op=='add' else -1
                for key,value in right.items():result[key]=result.get(key,0)+sign*value
                return {k:v for k,v in result.items() if v}
            if expr.op=='mul':
                left,right=expr.args
                if left.op=='const':scale=left.value;inner=right
                elif right.op=='const':scale=right.value;inner=left
                else:raise ValueError('nonlinear address outside independently proved affine domain')
                return {k:v*scale for k,v in affine(inner).items() if v*scale}
            raise ValueError('unproved address operator '+expr.op)
        address_ok=True
        for n in moves:
            global_addr=n.address if buffers[n.address.buffer].space=='global' else n.destination_address
            try:
                expected_terms={'bx':m['threads']*native_lanes*2,'tx':native_lanes*2}
                address_ok &= affine(global_addr.byte_offset)==expected_terms
                address_ok &= len(global_addr.indices)==1 and {k:v*2 for k,v in affine(global_addr.indices[0]).items()}==expected_terms
                address_ok &= global_addr.mask.op=='const' and global_addr.mask.value is True
            except ValueError:address_ok=False
        check('elementwise_addresses',address_ok,('tir','compile_input','llvm'),('global addresses and masks',allids,'symbolic affine coefficient equality for every CTA/thread, integral unmasked domain'))
        bounded=True
        if mathnode and mathnode.expression.op=='add' and len(mathnode.expression.args)==2 and all(a.op=='load' for a in mathnode.expression.args):
            for x,y in ((1.,2.),(-2.,.5),(0.,-0.),(65504.,-65504.)):
                vals={mathnode.expression.args[0].buffer:{(0,):x},mathnode.expression.args[1].buffer:{(0,):y}}
                observed=evaluate(mathnode.expression,{'lane':0},vals)
                expected=x+y
                bounded &= observed==expected
        check('bounded_elementwise_values',bounded and mathnode is not None and mathnode.expression.op=='add',('tir','llvm'),('bounded CPU reference',allids,'four exactly representable FP16 additions; no claim about device denorm/NaN payload behavior'))
        from .cpu_memory_audit import check_elementwise
        try:
            memory_receipt=check_elementwise(ir,expected_buffer_contract);memory_ok=True
        except (ValueError,KeyError,IndexError,TypeError) as error:
            memory_receipt={'error':str(error)};memory_ok=False
        check('bounded_public_copy_path',memory_ok,('tir','compile_input','inputs'),('alias/copy/read/write CPU path',allids,str(memory_receipt)))
    coverage='independent static execution facts plus bounded actual memory/alias/copy/control reference; no device bit-level, final ISA or original-input certification'
    result=EvidenceAudit(AUDIT_VERSION,'pass' if not diagnostics else 'partial','independent-static-cpu/3','no import or call of extract/build; basic syntax parsers shared; scalar Add fallback also requires spatial closure',tuple(lines),tuple(diagnostics),coverage)
    return validate_audit(result)
