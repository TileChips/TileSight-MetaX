"""Independent fixed-window evidence->IR audit. No family/extractor/Builder.

Low-level static syntax/address grammar is shared. Expected value topology,
all buffers/domains/dependencies/traffic, and candidate execution are checked
here without asking the extractor for its output.
"""
import json,math
from .parsers.static import tir_model,maca_model,host_model,llvm_module
from .parsers.window import public_view
from .window_source import choose_native
from .window_values import cross_values
from .register_audit import expected_native_type
from .direct_audit import address,work
from .direct_address import const,var,value as qvalue
from .cpu_memory_audit import Execution,quantize,SIZE
from .native_value_audit import equal_value
from .value_work_audit import check_native_work
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..execution_ir.native_groups import RULE,ROLE,groups
from ..unified_workflow.contracts import *

def require(ok,msg):
    if not ok:raise ValueError(msg)
def C(v,dt='i64'):return Expr('const',dt,value=v)
def E(op,*xs,dt):return Expr(op,dt,tuple(xs))
def L(b,dt):return Expr('load',dt,(C(0),),buffer=b)

def audit(bundle,ir,alignment):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});lines=[];diagnostics=[]
    def refs(roles):return tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent full source fact','compile_00/jit_00') for k in roles)
    def check(label,ok,roles,meaning):
        lines.append(AuditLine(label,refs(roles),'selected core','actual original launch',meaning,tuple(n.id for n in ir.nodes),None,'independent static grammar/actual fields and CPU values','mapped' if ok else 'conflict','' if ok else meaning))
        if not ok:diagnostics.append(Diagnostic('WINDOW_'+label.upper(),'error',meaning,(),'blocks candidate freeze/analyze'))
    try:
        validate_ir(ir);require(tuple(alignment)==ir.alignments,'alignment argument changed');require(bundle.status=='ready' and not any(d.severity in {'error','conflict'} for d in ir.diagnostics),'unresolved input/IR diagnostic');t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];maps,native=choose_native(by,t,m,ll);tensor,binding=public_view(by,t,m,h,maps);maps['public_binding']=binding
        nodes={n.id:n for n in ir.nodes};buffers={b.id:b for b in ir.buffers};domains={d.id:d for d in ir.domains};stage=ir.stages[0];x,y,mx,flag=(maps[k] for k in ('input','out','maximum','flag'));dt={'float16':'fp16','bfloat16':'bf16'}[t['buffers'][x]['dtype']];threads=m['threads'];lanes=maps['lanes'];K=maps['window'];normal=('threads','lanes');serial=normal+('window',)
        require(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and '"target-cpu"="xcore1000"' in by['llvm'].payload,'compiler/target identity')
        require(len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256,'separate core device/host identity')
        require(tuple(f.value for f in stage.grid)==t['grid']==tuple(r['grid_'+a] for a in 'xyz') and tuple(f.value for f in stage.block)==t['block']==tuple(r['block_'+a] for a in 'xyz') and math.prod(t['block'])==threads and not m['shared'] and r['dynamic_shared_memory_bytes']==0,'actual grid/block/shared')
        require([(b.formal,b.actual,b.position) for b in stage.bindings]==list(h['bindings']) and all(b.identity==buffers[b.actual].identity for b in stage.bindings),'host/public/kernel parameter binding')
        require([v for _,v in h['launch_integers']]==[t['grid'][0],*t['block']],'host launch integers')
        check('actual_launch_abi',True,('host','actual_config','tir','binary'),'separate core binary/host identities and actual launch, not planned configuration')
        expected_buffers={}
        def buffer(k,shape,dtype,space,identity,alias=None,offset=None,life=''):expected_buffers[k]=(tuple(shape),tuple(math.prod(shape[i+1:]) for i in range(len(shape))),dtype,space,identity,alias,offset,life)
        buffer(x,t['buffers'][x]['shape'],dt,'global','kernel_view','public_'+x,0);buffer(y,t['buffers'][y]['shape'],dt,'global','public_output');buffer('public_'+x,tensor['shape'],dt,'global','public_input')
        for key,dtype in ((mx,'fp32'),(flag,'bool')):buffer(key,(1,),dtype,'private','workspace',life='per output lane, reset before source window and carried across its steps')
        for key,dtype,life in [('window_input',dt,'one source input word per lane and window step'),('window_value','fp32','typed source val SSA, one window iteration'),('window_output',dt,'one output scalar per logical source parallel lane')]:buffer(key,(1,),dtype,'private','workspace',life=life)
        require(set(buffers)==set(expected_buffers),'all public/private/view buffers must be inventoried exactly')
        for k,want in expected_buffers.items():
            b=buffers[k];got=(tuple(a.value for a in b.shape),tuple(a.value for a in b.strides),b.storage_dtype,b.space,b.identity,b.alias_of,None if b.byte_offset is None else b.byte_offset.value,b.lifetime);require(got==want and b.scope=='root' and b.layout=='row_major logical view; native LLVM GEP graph retained','all root/alias/offset/shape/stride/type/lifetime fields: '+k)
        check('all_storage_views',True,('tir','inputs','wrapper_window_kernel','compile_input'),'complete buffer roots, zero-offset contiguous NCL view, true per-lane state and logical source SSA storage')
        require(ir.scopes==(Scope('root',None,'kernel'),) and {(s.id,s.dtype,s.scope,s.role) for s in ir.symbols}=={('bx','i64','root','block'),('by','i64','root','block'),('tx','i64','root','thread'),('lane','i64','root','lane'),('kw','i64','root','serial'),('maximum_carry','fp32','root','loop_carried'),('nan_carry','bool','root','loop_carried')},'source scopes/symbols changed')
        require(set(domains)=={'threads','lanes','window'} and all(d.scope=='root' and d.active is None for d in domains.values()),'hidden/incorrect active domain')
        for key,kind,it,n,dimension in [('threads','threads','tx',threads,'threadIdx.x'),('lanes','vector','lane',lanes,'native_output_lanes'),('window','serial','kw',K,'source_window')]:
            d=domains[key];require((d.kind,d.iterator,d.extent,d.dimension)==(kind,it,C(n),dimension),'source serial/thread/vector domain: '+key)
        children={'thread_region':('parallel','threads',('window_lanes',)),'window_lanes':('vector','lanes',('window_value_region','store_window_output')),'window_value_region':('sequence',None,('init_maximum','init_nan','window_loop','select_round_output','native_window_values')),'window_loop':('for','window',('load_window_word','promote_window','update_nan','update_maximum'))};maths={'init_maximum':(E('negative_infinity',dt='fp32'),(),(mx,),normal),'init_nan':(C(False,'bool'),(),(flag,),normal),'promote_window':(E('cast',L('window_input',dt),dt='fp32'),('window_input',),('window_value',),serial),'update_nan':(E('or',L(flag,'bool'),E('isnan',L('window_value','fp32'),dt='bool'),dt='bool'),(flag,'window_value'),(flag,),serial),'update_maximum':(E('max',L(mx,'fp32'),L('window_value','fp32'),dt='fp32'),(mx,'window_value'),(mx,),serial),'select_round_output':(E('cast',E('select',L(flag,'bool'),E('nan',dt='fp32'),L(mx,'fp32'),dt='fp32'),dt=dt),(flag,mx),('window_output',),normal)}
        require(set(nodes)==set(children)|set(maths)|{'load_window_word','store_window_output','native_window_values'} and stage.roots==('thread_region',),'missing/extra canonical execution nodes')
        for key,(kind,domain,kids) in children.items():
            n=nodes[key];require((n.kind,n.domain,n.children)==(kind,domain,kids) and n.work is None and n.expression is None and n.address is None and n.destination_address is None and n.types is None and not n.buffer_reads and not n.buffer_writes and not n.primitive_work,'hidden control-node work or topology drift: '+key)
        for n in ir.nodes:require(n.scope=='root' and n.condition is None and n.matrix is None and n.sync is None and n.exchange is None and n.native_support is None and not n.inputs and not n.outputs,'unowned value/control/sync fields')
        for key,(expr,reads,writes,ds) in maths.items():
            n=nodes[key];require(n.kind=='math' and n.expression==expr and n.buffer_reads==reads and n.buffer_writes==writes and not n.children and n.domain is None and n.address is None and not n.primitive_work,'ordered typed source value/store: '+key);work(n,1,'scalar_evaluations',ds,domains);address(n.destination_address,writes[0],(const(0),),t,buffers,maps);require(n.types==MathTypes(expr.dtype,buffers[writes[0]].storage_dtype,'see typed native SSA',expr.dtype,expr.dtype if expr.dtype in {'fp16','fp32'} and expr.op in {'add','mul'} else 'fp32','source and LLVM rounding retained'),'all math/storage/native/pricing precision fields')
        for key,src,dst,si,di,ds in [('load_window_word',x,'window_input',maps['input_indices'],(const(0),),serial),('store_window_output','window_output',y,(const(0),),maps['output_indices'],normal)]:
            n=nodes[key];require(n.kind==('read' if key.startswith('load') else 'write') and n.buffer_reads==(src,) and n.buffer_writes==(dst,) and not n.children and n.domain is None and n.expression is None and n.types is None and not n.primitive_work,'memory transfer topology');work(n,SIZE[dt],'bytes',ds,domains);address(n.address,src,si,t,buffers,maps);address(n.destination_address,dst,di,t,buffers,maps)
        require([(d.id,d.kind,d.source,d.target,d.value,d.loop,d.distance) for d in ir.dependencies]==[('maximum_recurrence','carry','update_maximum','update_maximum','maximum_carry','window_loop',1),('nan_recurrence','carry','update_nan','update_nan','nan_carry','window_loop',1)],'both source state carry dependencies are mandatory')
        cg,inactive=groups(ir);owner=nodes['native_window_values'];require(set(cg)=={owner.id} and set(inactive)==set(maths) and owner.semantic_role==ROLE and owner.work.domains==normal and owner.work.per_invocation==C(1) and owner.work.source_sites==0 and owner.work.incorporated_domains==(),'unrolled native group count domains/sites');check('true_control_and_values',True,('tir','compile_input','llvm'),'source finite loop and two carry relations kept; true typed numerical updates retained even though native code is unrolled')
        nw=check_native_work(by,ll,owner,lanes);require(nw['status']=='pass',str(nw));require(owner.work.actual_executions==C(threads*lanes) and owner.work.billed_amount==C(sum(w.numerator/w.denominator for w in owner.primitive_work)*threads*lanes,'fp64'),'native billing amount includes thread/lane exactly once and no serial replay');check('native_unique_cost',True,('llvm',),json.dumps(nw,sort_keys=True))
        expected=[(f['symbol'],f['parameters'],tuple(f['blocks']),m['symbol'],i['id'],i['result'],i['opcode'],expected_native_type(i),i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for f in ll['reachable'] for i in f['instructions']];actual=[(f.symbol,f.parameters,f.blocks,f.reachable_from,i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for f in ir.native_functions for i in f.instructions];require(actual==expected and ir.excluded_functions==ll['excluded_functions'],'exact native SSA/CFG/type inventory')
        hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};owners=[*ir.nodes,*ir.buffers,*ir.domains,*ir.dependencies,*ir.alignments,*ir.stages,*ir.symbols];require(all(hashes.get(s.artifact_id)==s.sha256 for o in owners for s in getattr(o,'sources',())),'multi-source hash association')
        expected_resources={key:v for key,v in r.items() if type(v)==int}
        require(len(ir.resources)==len(expected_resources) and {q.name for q in ir.resources}==set(expected_resources),'extra/duplicate/missing resource record')
        for q in ir.resources:
            require(q.fact.value==expected_resources[q.name] and q.fact.origin=='direct_record' and not q.model_consumed and q.basis==('direct_per_thread' if q.name=='registers_per_thread' else 'direct_per_cta') and q.scope==('per_thread' if q.name=='registers_per_thread' else 'per_CTA'),'direct resource record basis/amount changed')
        values=cross_values(by,t,m,ll,maps,native);check('actual_three_source_values',True,('tir','compile_input','llvm','tl_common_header'),json.dumps(values,sort_keys=True))
        # Execute actual candidate memory/control/alias paths at original CTA
        # corners, all threads and all source window/lane steps.
        sample_count=0
        for bx in (0,t['grid'][0]-1):
            factory=lambda i:quantize(((i*7+3)%29-14)/4,dt);exec_=Execution(ir,{'public_'+x:factory}).run(bx)
            for tx in range(threads):
                for lane in range(lanes):
                    env={'bx':bx,'by':0,'tx':tx,'lane':lane};xs=[factory(qvalue(q,env)) for root,q in maps['loads']];expected=quantize(max([-math.inf]+xs),dt);pos=qvalue(maps['output'][1],env);require(equal_value(exec_.mem.read(y,(pos,),env),expected),'candidate actual alias/copy/state/carry output mismatch');sample_count+=1
            require(not any(k[0]=='public_'+x for k in exec_.mem.cells),'candidate writes input backing')
        check('candidate_memory_paths',True,('tir','inputs','wrapper_window_kernel'),json.dumps({'outputs':sample_count,'source_steps':K,'all_threads':threads,'scope':'two original CTA corners, every actual thread and logical source lane; not original input restoration'}))
    except (ValueError,KeyError,StopIteration,TypeError,IndexError,AssertionError,AttributeError,ImportError,OverflowError,SyntaxError) as error:check('independent_gap',False,('tir','compile_input','llvm'),type(error).__name__+': '+str(error))
    return validate_audit(EvidenceAudit(AUDIT_VERSION,'partial' if diagnostics else 'pass','independent-fixed-window/1','raw multi-source syntax/SSA, separate topology/buffer/count expectation and actual candidate execution; no family or Builder expected output',tuple(lines),tuple(diagnostics),'full admitted spatial and finite source/C/LLVM/candidate values; not all inputs/device FTZ/final ISA/physical timing'))
