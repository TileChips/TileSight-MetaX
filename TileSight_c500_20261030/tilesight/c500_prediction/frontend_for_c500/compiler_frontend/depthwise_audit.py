"""Independent depthwise evidence -> IR checker; never calls the extractor.

The closed compiler grammar is shared with admission. Expected IR fields,
spatial arithmetic, swizzle bijection and synthetic numerical reference are
independently stated here. Full C/native fixtures are not timing evidence.
"""
from dataclasses import fields,is_dataclass,replace
from functools import lru_cache
import math
import json
from .depthwise_contract import model,RULE,VERSION as FRONTEND_VERSION
from .maca_value_audit import CParser
from .cpu_memory_audit import Execution,quantize
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit

C=lambda v,dt='i64':Expr('const',dt,value=v)
S=lambda v:Expr('symbol','i64',symbol=v)
def E(op,*args,dt='i64'):return Expr(op,dt,tuple(args))
def L(ident,dt):return Expr('load',dt,(C(0),),buffer=ident)

def scrub(x):
    if is_dataclass(x):return (type(x).__name__,tuple((f.name,scrub(getattr(x,f.name))) for f in fields(x) if f.name not in {'sources','source'}))
    if isinstance(x,tuple):return tuple(scrub(v) for v in x)
    return x

def source_refs(x):
    if isinstance(x,SourceRef):yield x
    elif is_dataclass(x):
        for f in fields(x):yield from source_refs(getattr(x,f.name))
    elif isinstance(x,(tuple,list)):
        for v in x:yield from source_refs(v)

def expected_coordinates():
    linear=E('add',S('bx'),E('mul',S('by'),C(25)))
    panel=E('floordiv',linear,C(50));offset=E('mod',linear,C(50));col=E('floordiv',offset,C(2))
    x=E('select',E('eq',E('mod',panel,C(2)),C(1),dt='bool'),E('sub',C(24),col),col)
    y=E('add',E('mod',offset,C(2)),E('mul',panel,C(2)))
    idx=E('add',E('mul',x,C(128)),S('tx'))
    ih=E('sub',E('add',E('floordiv',idx,C(56)),S('kh')),C(1));iw=E('sub',E('add',E('mod',idx,C(56)),S('kw')),C(1))
    valid=E('and',E('lt',idx,C(3136),dt='bool'),E('and',E('ge',ih,C(0),dt='bool'),E('and',E('lt',ih,C(56),dt='bool'),E('and',E('ge',iw,C(0),dt='bool'),E('lt',iw,C(56),dt='bool'),dt='bool'),dt='bool'),dt='bool'),dt='bool')
    return idx,y,ih,iw,valid

def swizzle(bx,by):
    panel,offset=divmod(bx+by*25,50)
    col=offset//2
    return (24-col if panel%2 else col),offset%2+panel*2

def _walk(x):
    if isinstance(x,tuple):
        if x and isinstance(x[0],str):yield x
        for v in x:yield from _walk(v)

def integer(n,env):
    op=n[0]
    if op=='constant':return n[2]
    if op=='name':return env[n[1]]
    if op=='cast':return bool(integer(n[2],env)) if n[1]=='i1' else int(integer(n[2],env))
    if op=='member':return env[n[1][1]+'.'+n[2]]
    if op=='binary':
        a,b=integer(n[2],env),integer(n[3],env)
        ops={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:math.trunc(a/b),'%':lambda:a-math.trunc(a/b)*b,'>>':lambda:a>>b,'<<':lambda:a<<b,'&':lambda:a&b,'|':lambda:a|b,'<':lambda:a<b,'<=':lambda:a<=b,'>':lambda:a>b,'>=':lambda:a>=b,'==':lambda:a==b,'!=':lambda:a!=b,'&&':lambda:bool(a and b),'||':lambda:bool(a or b)}
        if n[1] in ops:return ops[n[1]]()
    raise ValueError('closed C integer expression gap '+str(n))

def spatial_closure(by,symbol):
    return _spatial_closure(by['compile_input'].payload,symbol)

@lru_cache(maxsize=16)
def _spatial_closure(text,symbol):
    declaration='const dim3 blockIdx = tl::rasterization2DRow<2>();'
    if text.count(declaration)!=1:raise ValueError('one registered row-rasterization call required')
    tree=CParser(text.replace(declaration,''),symbol).tree
    conditions=[n[1] for n in _walk(tree) if n[0]=='if']
    access={name:[n[2] for n in _walk(tree) if n[0]=='index' and n[1]==('name',name)] for name in ('x','weight','out_flat')}
    if len(conditions)!=2 or any(len(v)!=1 for v in access.values()):raise ValueError('unowned C conditional/memory site')
    # Enumerate every logical spatial/thread/window point. Channel arithmetic
    # in the complete token contract is affine; checking both endpoint channels
    # retains its coefficient and offset while guards do not depend on channel.
    checked=active=0
    for bx in range(25):
        for tx in range(128):
            idx=bx*128+tx;oh,ow=divmod(idx,56)
            for kh in range(3):
                for kw in range(3):
                    valid=idx<3136 and 0<=oh+kh-1<56 and 0<=ow+kw-1<56
                    for channel in (0,31):
                        env={'blockIdx.x':bx,'blockIdx.y':channel,'threadIdx.x':tx,'kh':kh,'kw':kw}
                        if bool(integer(conditions[0],env))!=valid or bool(integer(conditions[1],env))!=(idx<3136):raise ValueError('C/TIR spatial guard mismatch')
                        if valid:
                            expected={'x':channel*3136+(oh+kh-1)*56+ow+kw-1,'weight':channel*9+kh*3+kw,'out_flat':channel*3136+idx}
                            if any(integer(access[k][0],env)!=v for k,v in expected.items()):raise ValueError('C/TIR affine address mismatch')
                            active+=1
                        checked+=1
    mapping=[swizzle(bx,by) for by in range(32) for bx in range(25)]
    if len(set(mapping))!=800 or set(mapping)!={(x,y) for x in range(25) for y in range(32)}:raise ValueError('swizzle not a full logical-grid bijection')
    return {'status':'pass','spatial_window_channel_endpoint_checks':checked,'active_checks':active,'physical_CTA_bijection':800,'scope':'all logical spatial/thread/window coordinates, both affine channel endpoints; complete C graph pins all channel arithmetic; header row-rasterization and retained native dispatch graph qualify physical mapping'}

def cpu_witness(ir):
    dtype=next(b.storage_dtype for b in ir.buffers if b.id=='x')
    xf=lambda i:((i*7+3)%47-23)/16
    wf=lambda i:((i*5+2)%19-9)/16
    outputs=0
    for by in (0,1,31):
        for bx in (0,12,24):
            ex=Execution(ir,{'x':xf,'weight':wf});lx,ch=swizzle(bx,by)
            for tx in range(128):
                env={'bx':bx,'by':by,'tx':tx}
                for root in ir.stages[0].roots:
                    if list(ex.execute(root,env)):raise ValueError('unexpected collective in independent window')
                idx=lx*128+tx
                if idx>=3136:continue
                oh,ow=divmod(idx,56);acc=quantize(0.,'fp32')
                for kh in range(3):
                    for kw in range(3):
                        prod=0.
                        if 0<=oh+kh-1<56 and 0<=ow+kw-1<56:
                            x=quantize(xf(ch*3136+(oh+kh-1)*56+ow+kw-1),dtype)
                            w=quantize(wf(ch*9+kh*3+kw),dtype)
                            prod=quantize(x*w,'fp32')
                        acc=quantize(acc+prod,'fp32')
                observed=ex.mem.read('out',(0,ch,oh,ow),env)
                if observed!=quantize(acc,dtype):raise ValueError('IR/reference value mismatch '+str((bx,by,tx)))
                outputs+=1
            cells=[k for k in ex.mem.cells if k[0]=='out']
            expected_count=min(128,3136-lx*128)
            if len(cells)!=expected_count or any(k[0] in {'x','weight'} for k in ex.mem.cells):raise ValueError('IR output ownership/input mutation/tail mismatch')
    return {'status':'pass','outputs':outputs,'scope':'nine physical CTA corners/interior, all 128 threads; source-order FP32 and exact public output/tail, synthetic values only; final ISA contraction/FTZ not claimed'}

def audit(bundle,ir,alignment):
    artifacts={a.id:a for a in bundle.artifacts};lines=[];diagnostics=[]
    def check(key,ok,detail):
        refs=tuple(SourceRef(a.id,a.receipt.sha256,a.role,'independent full compiled fact','compile_00/jit_00') for a in bundle.artifacts if a.role in {'tir','compile_input','llvm','host','inputs','actual_config','frozen_header'})
        lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else 'depthwise core','original configuration',detail,tuple(n.id for n in ir.nodes),None,'independent typed field comparison and static/bounded CPU proof','mapped' if ok else 'conflict','' if ok else detail))
        if not ok:diagnostics.append(Diagnostic('DEPTHWISE_'+key.upper(),'error',detail,(),'blocks static completion'))
    try:
        validate_ir(ir);data,p=model(bundle);by,t,m,h,ll,r=data
        check('identity',ir.case_id==bundle.identity.case_id and ir.fixture_kind=='compiler_extraction' and ir.schema=='ts-c500.execution-ir/1.3' and ir.frontend_version==FRONTEND_VERSION and ir.rule_versions==(RULE,) and tuple(alignment)==ir.alignments and not ir.diagnostics,'selected case, source extraction kind and rule version')
        dt={'float16':'fp16','bfloat16':'bf16'}[p['dtype']];buffers={b.id:b for b in ir.buffers}
        specs={'x':((1,32,56,56),dt,'global','public_input',None,None,''),'weight':((32,1,3,3),dt,'global','public_input',None,None,''),'out':((1,32,56,56),dt,'global','public_output',None,None,''),'out_flat':((1,32,3136),dt,'global','kernel_output_view','out',C(0),''),'out_local':((1,),'fp32','private','workspace',None,None,'thread-private logical array, not physical register allocation')}
        for key in ('input_word','weight_word','input_f32','weight_f32','product','output_word'):specs[key]=((1,),dt if key in {'input_word','weight_word','output_word'} else 'fp32','private','workspace',None,None,'')
        want=[]
        for key,(shape,dtype,space,identity,alias,off,life) in specs.items():want.append(Buffer(key,'root',space,dtype,tuple(C(v) for v in shape),tuple(C(math.prod(shape[i+1:])) for i in range(len(shape))),'row_major logical view; native LLVM GEP graph retained',identity=identity,alias_of=alias,byte_offset=off,lifetime=life))
        check('buffers',set(buffers)==set(specs) and all(scrub(buffers[b.id])==scrub(b) for b in want),'complete public roots, independent output, exact typed view/offset/stride and private lifetimes')
        stage=ir.stages[0]
        check('launch_binding',len(ir.stages)==1 and (stage.id,stage.ordinal,stage.role,stage.symbol,stage.compile_instance,stage.device_sha256,stage.host_sha256,stage.roots)==('core',0,'core',m['symbol'],'compile_00/jit_00',by['binary'].receipt.sha256,by['host'].receipt.sha256,('thread_region',)) and tuple((f.origin,f.value,f.unit) for f in stage.grid)==tuple(('direct_record',v,'count') for v in (25,32,1)) and tuple((f.origin,f.value,f.unit) for f in stage.block)==tuple(('direct_record',v,'count') for v in (128,1,1)) and tuple((b.formal,b.actual,b.position,b.identity) for b in stage.bindings)==(('out_flat','out_flat',0,'kernel_output_view'),('weight','weight',1,'public_input'),('x','x',2,'public_input')),'device/host identities and public handle/data binding with actual launch')
        domains={d.id:d for d in ir.domains}
        want_domains=(Domain('threads','root','threads','tx',C(128),None,'threadIdx.x','actual participating threads',()),Domain('kh_domain','root','serial','kh',C(3),None,'kernel_height','three ordered source window rows',()),Domain('kw_domain','root','serial','kw',C(3),None,'kernel_width','three ordered source window columns',()))
        check('domains',ir.scopes==(Scope('root',None,'kernel'),) and {scrub(d) for d in ir.domains}=={scrub(d) for d in want_domains} and {(s.id,s.dtype,s.scope,s.role) for s in ir.symbols}=={('bx','i64','root','block'),('by','i64','root','block'),('tx','i64','root','thread'),('kh','i64','root','loop'),('kw','i64','root','loop'),('sum_carry','fp32','root','loop_carried')},'serial row/column and actual thread domains are not multiplied twice')
        idx,ch,ih,iw,valid=expected_coordinates();expected=[]
        def addr(ident,indices):
            b=buffers[ident];off=C(0)
            for index,stride in zip(indices,b.strides):off=E('add',off,E('mul',index,stride))
            return Address(ident,indices,E('mul',off,C(2 if b.storage_dtype in {'fp16','bf16'} else 4)),C(True,'bool'),b.space)
        def work(count,unit,ds,conditional=False):
            actual=Unknown('active lanes and padded taps vary across physical CTA coordinates','IR retains exact predicate; Program uses the registered full-bound work-path projection, not an actual-count claim') if conditional else C(math.prod(domains[d].extent.value for d in ds))
            return Work(1,C(count),unit,ds,(),actual,Unknown('no target-input dynamic path or physical cost proof','explicit projection or later audit required'),'unbound',Unknown('no target-input dynamic path or physical cost proof','explicit projection or later audit required'))
        normal=('threads',);serial=normal+('kh_domain','kw_domain')
        def math_node(ident,expr,reads,writes,ds,conditional=False):
            ty=MathTypes(expr.dtype,buffers[writes[0]].storage_dtype,'see typed native SSA',expr.dtype,expr.dtype if expr.op in {'add','mul'} and expr.dtype in {'fp16','fp32'} else 'fp32','source and LLVM rounding retained')
            expected.append(Node(ident,'math','root',(),expression=expr,buffer_reads=reads,buffer_writes=writes,destination_address=addr(writes[0],(C(0),)),types=ty,work=work(1,'scalar_evaluations',ds,conditional)))
        def move(ident,src,dst,si,di,ds):expected.append(Node(ident,'write' if dst=='out_flat' else 'read','root',(),address=addr(src,si),destination_address=addr(dst,di),buffer_reads=(src,),buffer_writes=(dst,),work=work(2,'bytes',ds,True)))
        def control(ident,kind,kids,domain=None,condition=None):expected.append(Node(ident,kind,'root',(),children=kids,domain=domain,condition=condition))
        math_node('initialize_sum',C(0.,'fp32'),(),('out_local',),normal)
        math_node('padding_zero',C(0.,'fp32'),(),('product',),serial)
        move('read_input','x','input_word',(C(0),ch,ih,iw),(C(0),),serial)
        move('read_weight','weight','weight_word',(ch,C(0),S('kh'),S('kw')),(C(0),),serial)
        math_node('promote_input',E('cast',L('input_word',dt),dt='fp32'),('input_word',),('input_f32',),serial,True)
        math_node('promote_weight',E('cast',L('weight_word',dt),dt='fp32'),('weight_word',),('weight_f32',),serial,True)
        math_node('multiply_tap',E('mul',L('input_f32','fp32'),L('weight_f32','fp32'),dt='fp32'),('input_f32','weight_f32'),('product',),serial,True)
        control('valid_tap','if',('read_input','read_weight','promote_input','promote_weight','multiply_tap'),condition=valid)
        math_node('accumulate',E('add',L('out_local','fp32'),L('product','fp32'),dt='fp32'),('out_local','product'),('out_local',),serial)
        control('window_width','for',('padding_zero','valid_tap','accumulate'),'kw_domain');control('window_height','for',('window_width',),'kh_domain')
        math_node('round_output',E('cast',L('out_local','fp32'),dt=dt),('out_local',),('output_word',),normal,True)
        move('store_output','output_word','out_flat',(C(0),),(C(0),ch,idx),normal)
        control('valid_output','if',('round_output','store_output'),condition=E('lt',idx,C(3136),dt='bool'))
        control('thread_region','parallel',('initialize_sum','window_height','valid_output'),'threads')
        actual=tuple(replace(n,sources=(),semantic_role='') for n in ir.nodes)
        check('all_execution_nodes',actual==tuple(expected),'every node/control/address/mask/math precision/store/work field is accounted for; no extra Compute or source-layer duplicates')
        deps=tuple((d.id,d.kind,d.source,d.target,d.value,d.loop,d.distance) for d in ir.dependencies)
        check('carry',deps==(('row_carry','carry','accumulate','accumulate','sum_carry','window_height',1),('column_carry','carry','accumulate','accumulate','sum_carry','window_width',1)) and not ir.coverage,'both window carry relations retained, no hidden macro billing')
        parsed=[(f['symbol'],f['parameters'],tuple(f['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in f['instructions']]) for f in ll['reachable']]
        retained=[(f.symbol,f.parameters,f.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in f.instructions]) for f in ir.native_functions]
        check('native_graph',parsed==retained and ir.excluded_functions==ll['excluded_functions'] and all(f.reachable_from==m['symbol'] for f in ir.native_functions),'all reachable typed native SSA/CFG and optimized/unrolled operations retained')
        resources={v.name:v for v in ir.resources};keys={k for k,v in r.items() if type(v) is int}
        resource_ok=set(resources)==keys|{'TIR_logical_shape_out_local'}
        for k in keys:
            rr=resources.get(k);resource_ok &= rr is not None and rr.fact.value==r[k] and rr.fact.origin=='direct_record' and not rr.model_consumed
        check('resource_basis',resource_ok,'direct resource fields kept separate from logical CTA fragment shape; no claimed physical register allocation')
        refs=tuple(source_refs(ir));check('source_pins',bool(refs) and all(x.artifact_id in artifacts and artifacts[x.artifact_id].receipt.sha256==x.sha256 for x in refs),'all IR field sources retain original whole-artifact hash identity')
        links={v.id:v for v in ir.alignments};check('relations',set(links)=={'host_output_view','native_swizzle','closed_compiler_graph','canonical_native_projection'} and links['host_output_view'].relation=='host_bound' and links['native_swizzle'].relation=='lowered' and json.loads(links['native_swizzle'].proof)=={'physical_grid':[25,32,1],'panel_width':2,'logical_grid':[25,32,1],'index_space':'physical bx/by; every memory coordinate uses the explicit row-rasterization expression','bijection':True} and set(links['closed_compiler_graph'].nodes)=={n.id for n in ir.nodes},'host alias, native swizzle and cross-layer graph coverage are explicit')
        for key,run in ([] if diagnostics else [('full_C_spatial',lambda:spatial_closure(by,m['symbol'])),('bounded_values',lambda:cpu_witness(ir))]):
            result=run();check(key,result['status']=='pass',json.dumps(result,sort_keys=True))
    except Exception as error:check('reparse_or_proof',False,type(error).__name__+': '+str(error))
    report=EvidenceAudit(AUDIT_VERSION,'failed' if diagnostics else 'pass','independent-depthwise-3x3/1','does not import or call family extractor, builder or exporter; independently specified typed graph, C coordinate proof and CPU reference',tuple(lines),tuple(diagnostics),'closed original shape/dtype compiler grammar, exact host view and source/native coordinates; bounded source numerical semantics, not final ISA or performance')
    return validate_audit(report)
