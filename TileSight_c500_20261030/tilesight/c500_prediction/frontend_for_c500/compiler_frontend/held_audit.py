"""Independent direct-public-map audit. No extractor/model/Builder imports."""
import ast,json,math
from .parsers.static import tir_model,maca_model,host_model,llvm_module,name
from .parsers.pointwise import private_arrays
from .direct_space import native_maps,substitute,DT as VALUE_DT
from .held_source import source_maps
from .held_c_space import held_c_maps as c_maps
from .direct_address import *
from .held_value_audit import reference,cross_values
from .register_audit import public_bindings,source_value_tuple,semantic_value,expected_native_type,DT,CT
from .cpu_memory_audit import Memory,value as ir_value,quantize,SIZE
from .value_work_audit import check_native_work
from .native_value_audit import equal_value,PROBES
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import *

def require(ok,msg):
    if not ok:raise ValueError(msg)
def iq(x):
    if x.op=='const' and type(x.value)==int:return const(x.value)
    if x.op=='symbol':return var(x.symbol)
    if x.op in ('add','sub'):return plus(iq(x.args[0]),scale(iq(x.args[1]),-1 if x.op=='sub' else 1))
    if x.op=='mul':
        a,b=map(iq,x.args)
        if b[0]=='const':return scale(a,b[1])
        if a[0]=='const':return scale(b,a[1])
    if x.op in ('floordiv','mod') and x.args[1].op=='const':return (divide if x.op=='floordiv' else modulo)(iq(x.args[0]),x.args[1].value)
    raise ValueError('candidate address outside source integer grammar')
def source_indices(node,t,maps):
    slices=node.slice.elts if isinstance(node.slice,ast.Tuple) else [node.slice]
    return tuple(from_ast(n,maps['domain'],maps['environment'],maps['bindings']) for n in slices)
def address(addr,root,expect,t,buffers,maps):
    b=buffers[root];require(addr is not None and addr.buffer==root and addr.space==b.space and addr.mask.op=='const' and addr.mask.dtype=='bool' and addr.mask.value is True,'candidate root/space/mask')
    require(len(addr.indices)==len(expect),'candidate index arity')
    for actual,q in zip(addr.indices,expect):prove_equal(iq(actual),q,maps['domain'])
    flattened=plus(*(scale(q,s.value) for q,s in zip(expect,b.strides)));prove_equal(iq(addr.byte_offset),scale(flattened,SIZE[b.storage_dtype]),maps['domain'])
def work(n,count,unit,domains,domainmap,sites=1):
    w=n.work;require(w is not None and w.source_sites==sites and w.unit==unit and w.per_invocation.op=='const' and w.per_invocation.value==count and w.domains==tuple(domains) and not w.incorporated_domains and w.actual_executions.op=='const' and w.actual_executions.value==math.prod(domainmap[k].extent.value for k in domains),'candidate work unit/count/participation')
def tree_of(expr,counts):
    if expr.op=='const':return ('const',expr.dtype,expr.value)
    if expr.op=='load':
        require(expr.buffer in counts,'candidate unproved value buffer');count=counts[expr.buffer];idx=expr.args
        require(len(idx)==1 and (idx[0].op=='const' and idx[0].value==0 if count==1 else idx[0].op=='symbol' and idx[0].symbol=='lane'),'candidate held/vector value index')
        return ('load',expr.dtype,'input_'+expr.buffer.removeprefix('direct_input_'),'lane')
    return (expr.op,expr.dtype,tuple(tree_of(x,counts) for x in expr.args))
def buffers_check(by,t,m,ir,maps,bindings):
    expected={};actual={b.id:b for b in ir.buffers};views=not all(x['name'] in t['buffers'] for x in by['inputs'].payload['tensors'])
    def add(k,shape,dt,space,identity,alias=None,offset=None):expected[k]=(tuple(shape),tuple(math.prod(shape[i+1:]) for i in range(len(shape))),dt,space,identity,alias,offset,'')
    for k,b in t['buffers'].items():
        if b['scope']=='global':
            add(k,b['shape'],DT[b['dtype']],'global','public_input' if k in bindings else 'public_output')
            require(b['strides'] is None or tuple(b['strides'])==expected[k][1],'source noncontiguous global view unsupported')
        else:
            arr=next(a for a in m['private_arrays'] if a['buffer']==k);add(k,(arr['elements'],),CT[arr['ctype']],'private','workspace');entry=expected[k];expected[k]=entry[:-1]+('thread-private logical array, not physical register allocation',)
    for k,meta in bindings.items():
        require(math.prod(meta['shape'])==math.prod(t['buffers'][k]['shape']) and DT[meta['dtype']]==DT[t['buffers'][k]['dtype']] and tuple(meta['stride'])==tuple(math.prod(meta['shape'][i+1:]) for i in range(len(meta['shape']))),'public input metadata shape/stride/dtype')
        if views:
            root='public_'+meta['name'];add(root,meta['shape'],DT[meta['dtype']],'global','public_input');shape,stride,dt,space,_,_,_,life=expected[k];expected[k]=(shape,stride,dt,space,'kernel_view',root,0,life)
        else:require(tuple(meta['shape'])==t['buffers'][k]['shape'],'named public/kernel shape identity')
    for arr in m['private_arrays']:
        if arr['buffer'] not in expected:add(arr['buffer'],(arr['elements'],),CT[arr['ctype']],'private','workspace')
    counts={}
    for j,(root,q) in enumerate(maps['loads']):
        ident='direct_input_'+str(j);count=maps['lanes'] if 'lane' in names(q) else 1;counts[ident]=count;add(ident,(count,),DT[t['buffers'][root]['dtype']],'private','workspace',maps['source_private_inputs'][j],0);entry=expected[ident];expected[ident]=entry[:-1]+('logical native view of source private staging',)
    add('direct_output',(maps['lanes'],),DT[t['buffers'][maps['output'][0]]['dtype']],'private','workspace',maps['source_private_output'],0);entry=expected['direct_output'];expected['direct_output']=entry[:-1]+('logical native view of source private staging',)
    require(set(actual)==set(expected),'extra/missing public/source-private/logical native buffer')
    for k,(shape,stride,dt,space,identity,alias,offset,life) in expected.items():
        b=actual[k];require(all(x.op=='const' for x in b.shape+b.strides),'buffer unknown shape/stride');require((tuple(x.value for x in b.shape),tuple(x.value for x in b.strides),b.storage_dtype,b.space,b.identity,b.alias_of,b.byte_offset.value if b.byte_offset else None,b.lifetime)==(shape,stride,dt,space,identity,alias,offset,life),'buffer shape/stride/type/root/alias/offset/identity/lifetime '+k);require(b.scope=='root' and b.layout.startswith('row_major logical view'),'buffer scope/layout '+k)
    return actual,counts

def audit(bundle,ir,alignment=()):
    validate_ir(ir);by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});lines=[];diagnostics=[];nodes={n.id:n for n in ir.nodes};allids=tuple(nodes)
    def check(id,ok,roles,message):
        refs=tuple(SourceRef(by[r].id,by[r].receipt.sha256,r,'independent '+id,'compile_00/jit_00') for r in roles);lines.append(AuditLine(id,refs,ir.stages[0].symbol,'selected core direct-public execution',message,allids,None,'independently parsed source/C/native or actual CPU bytes','mapped' if ok else 'conflict','' if ok else message))
        if not ok:diagnostics.append(Diagnostic('DIRECT_EVIDENCE_'+id,'error',message,allids,'cannot build accepted Program'))
    try:
        t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);m['private_arrays']=private_arrays(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];maps=source_maps(t,m);L=maps['lanes'];inputs=list(dict.fromkeys(root for root,q in maps['loads']));output=maps['output'][0];stage=ir.stages[0];domains={d.id:d for d in ir.domains}
        check('launch_identity',len(ir.stages)==1 and stage.symbol==m['symbol'] and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple(f.value for f in stage.grid)==t['grid']==tuple(r['grid_'+x] for x in 'xyz') and tuple(f.value for f in stage.block)==t['block']==tuple(r['block_'+x] for x in 'xyz') and tuple((b.formal,b.actual,b.position) for b in stage.bindings)==h['bindings'] and [v for _,v in h['launch_integers']]==[l['extent'] for l in t['loops'] if l.get('binding','') and l['binding'].startswith('blockIdx.')]+list(t['block']),('binary','host','actual_config','tir','compile_input'),'actual core launch, separate binary/host and ordered binding identities')
        require(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and '"target-cpu"="xcore1000"' in by['llvm'].payload and not m['shared'] and r['dynamic_shared_memory_bytes']==0,'compiler/target/shared support domain')
        require(h['public_order']==tuple((next(k for k,b in t['buffers'].items() if b['handle']==arg),i) for i,arg in enumerate(t['args'])) and all(formal==actual for formal,actual,pos in h['bindings']),'host/public ABI pointer identity')
        bindings=public_bindings(by,t,inputs);buffers,counts=buffers_check(by,t,m,ir,maps,bindings);check('buffer_roots',True,('tir','compile_input','host','inputs'),'all source/public/private/logical buffers, full shape/stride/dtype/alias/offset/identity/lifetime; logical native views not physical allocations')
        expected=[(f['symbol'],f['parameters'],tuple(f['blocks']),m['symbol'],i['id'],i['result'],i['opcode'],expected_native_type(i),i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for f in ll['reachable'] for i in f['instructions']];actual=[(f.symbol,f.parameters,f.blocks,f.reachable_from,i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for f in ir.native_functions for i in f.instructions]
        check('native_inventory',actual==expected and ir.excluded_functions==ll['excluded_functions'],('llvm',),'complete exact reachable native instructions, typed fields/SSA operands/CFG/expression/order once')
        hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('sources',all(hashes.get(s.artifact_id)==s.sha256 for owner in [*ir.nodes,*ir.buffers,*ir.domains] for s in owner.sources),('tir','compile_input','llvm'),'every canonical node/buffer/domain source hash matches admitted source')
        require(set(domains)=={'threads','lanes'} and all(d.scope=='root' and d.active is None for d in domains.values()) and (domains['threads'].kind,domains['threads'].iterator,domains['threads'].extent.value,domains['threads'].dimension)==('threads','tx',m['threads'],'threadIdx.x') and (domains['lanes'].kind,domains['lanes'].iterator,domains['lanes'].extent.value,domains['lanes'].dimension)==('vector','lane',L,'native_output_lanes'),'IR serial/parallel/vector domain differs')
        expected_nodes={*('load_view_'+str(j) for j in range(len(maps['loads']))),'scalar_value','scalar_lanes','store_output','thread_region'};require(set(nodes)==expected_nodes and stage.roots==('thread_region',) and nodes['thread_region'].kind=='parallel' and nodes['thread_region'].domain=='threads' and nodes['thread_region'].children==tuple(['load_view_'+str(j) for j in range(len(maps['loads']))]+['scalar_lanes','store_output']) and nodes['scalar_lanes'].kind=='vector' and nodes['scalar_lanes'].domain=='lanes' and nodes['scalar_lanes'].children==('scalar_value',) and all(n.scope=='root' and n.condition is None and n.sync is None and n.matrix is None and n.native_support is None for n in ir.nodes) and not ir.dependencies,'extra or reordered execution, hidden control/sync/dependency')
        require(all(n.exchange is None and not n.inputs and not n.outputs for n in ir.nodes),'unowned exchange or SSA ports')
        for n in ir.nodes:
            if n.id not in ('thread_region','scalar_lanes'):require(not n.children and n.domain is None,'unowned leaf execution domain/children')
            if n.id in ('thread_region','scalar_lanes'):require(n.expression is None and n.address is None and n.destination_address is None and n.types is None and n.work is None and not n.buffer_reads and not n.buffer_writes and not n.primitive_work,'unowned control-node value/work')
            elif n.id=='scalar_value':require(n.address is None,'unowned mathematical memory endpoint')
            else:require(n.expression is None and n.types is None and not n.primitive_work,'unowned transfer math/work')
        for j,((root,q),raw) in enumerate(zip(maps['loads'],maps['load_nodes'])):
            ident='direct_input_'+str(j);n=nodes['load_view_'+str(j)];count=counts[ident];require(n.kind=='read' and n.buffer_reads==(root,) and n.buffer_writes==(ident,),'IR read edge');work(n,count*SIZE[buffers[root].storage_dtype],'bytes',('threads',),domains,sites=len(maps['load_source_sites'][j]));address(n.address,root,tuple(substitute(x,'lane',0) for x in source_indices(raw,t,maps)),t,buffers,maps);address(n.destination_address,ident,(const(0),),t,buffers,maps)
        n=nodes['store_output'];require(n.kind=='write' and n.buffer_reads==('direct_output',) and n.buffer_writes==(output,),'IR output edge');work(n,L*SIZE[buffers[output].storage_dtype],'bytes',('threads',),domains);address(n.address,'direct_output',(const(0),),t,buffers,maps);address(n.destination_address,output,tuple(substitute(x,'lane',0) for x in source_indices(maps['output_node'],t,maps)),t,buffers,maps)
        check('held_source_phases',True,('tir','compile_input'),json.dumps(maps['source_phase_inventory'],sort_keys=True))
        ref,loadmeta=reference(t,maps);mathnode=nodes['scalar_value'];require(mathnode.kind=='math' and tree_of(mathnode.expression,counts)==ref and mathnode.buffer_reads==tuple(counts) and mathnode.buffer_writes==('direct_output',),'candidate typed expression/operands/casts/destination');work(mathnode,1,'scalar_evaluations',('threads','lanes'),domains);address(mathnode.destination_address,'direct_output',(var('lane'),),t,buffers,maps);require(mathnode.types.mathematical==mathnode.expression.dtype and mathnode.types.storage==buffers['direct_output'].storage_dtype,'candidate math/storage precision');require(all(not n.primitive_work for n in ir.nodes if n.id!='scalar_value'),'duplicate native work in other execution nodes')
        check('canonical_structure',True,('tir','compile_input','llvm'),'all actual address views, lane/held indices, typed math, exact byte/count units, domains and execution order')
        native=native_maps(t,m,ll,by['llvm'].payload,maps);c_receipt=c_maps({k:a.payload for k,a in by.items()},t,m,maps);check('complete_spatial',True,('tir','compile_input','llvm'),json.dumps({'LLVM':native,'MACA':c_receipt},sort_keys=True))
        nativework=check_native_work(by,ll,mathnode,L);check('unique_native_work',nativework['status']=='pass',('llvm','compile_input'),json.dumps(nativework,sort_keys=True));values=cross_values(by,t,m,ll,maps,native,c_receipt,probes=PROBES+(math.nan,math.inf,-math.inf));check('actual_three_source_values',values['status']=='pass',('tir','compile_input','llvm'),json.dumps(values,sort_keys=True))
        # Independently execute candidate IR copies/math/store against raw source
        # math at multiple original coordinates. Full spatial proof is above.
        factories={};kernel={}
        for k,meta in bindings.items():
            f=lambda i,k=k:quantize(((i*3+inputs.index(k)*5)%29-12)/8,DT[meta['dtype']]);root='public_'+meta['name'] if buffers[k].alias_of else k;factories[root]=f;kernel[k]=f
        mem=Memory(ir,factories);samples=0
        for bx in sorted({0,t['grid'][0]//2,t['grid'][0]-1}):
            for bycoord in sorted({0,t['grid'][1]//2,t['grid'][1]-1}):
                for tx in sorted({0,m['threads']//2,m['threads']-1}):
                    env={'bx':bx,'by':bycoord,'tx':tx,'ty':0,'tz':0}
                    for j in range(len(maps['loads'])):mem.move(nodes['load_view_'+str(j)],env)
                    for lane in range(L):
                        e={**env,'lane':lane};expr=mathnode.expression;dest=mathnode.destination_address;mem.write(dest.buffer,tuple(ir_value(x,e,mem) for x in dest.indices),ir_value(expr,e,mem),e)
                    mem.move(nodes['store_output'],env)
                    for lane in range(L):
                        e={**env,'lane':lane};loads={ident:kernel[root](value(q,e)) for ident,(root,q) in loadmeta.items()};wanted=semantic_value(ref,loads);flat=value(maps['output'][1],e);shape=t['buffers'][output]['shape'];idx=tuple(flat//math.prod(shape[i+1:])%n for i,n in enumerate(shape));require(equal_value(wanted,mem.read(output,idx,env)),'candidate actual byte path value mismatch');samples+=1
        require(all(location[0] not in factories for location in mem.cells),'candidate modified input backing')
        check('candidate_byte_paths',True,('tir','compile_input','inputs'),json.dumps({'status':'pass','outputs':samples,'scope':'multiple original spatial points after complete proof; source inputs readonly, IR aliases/copies/math/outputs actually used, not original inputs'},sort_keys=True))
    except (ValueError,KeyError,StopIteration,AssertionError,TypeError,IndexError,ImportError,SyntaxError,OverflowError,AttributeError) as error:check('independent_gap',False,('tir','compile_input','llvm'),type(error).__name__+': '+str(error))
    return validate_audit(EvidenceAudit(AUDIT_VERSION,'partial' if diagnostics else 'pass','independent-held-private/1','raw source/native/C/host/metadata; no family extractor/model or Builder expected facts',tuple(lines),tuple(diagnostics),'complete admitted spatial/address/work domain plus finite values; not all-input/final ISA or exact physical cost'))
