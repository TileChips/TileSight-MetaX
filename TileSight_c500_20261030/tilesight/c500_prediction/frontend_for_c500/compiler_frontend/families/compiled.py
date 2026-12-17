"""M1 real-evidence structural plugins, not historical-adapter wrappers.

All shape/count/launch parameters are read from the selected compilation.
Native SSA/CFG is retained in IR; canonical macros have explicit coverage.
"""
import ast
import math
import re
from dataclasses import replace
from ..parsers.static import tir_model,maca_model,llvm_module,host_model,name,literal,call,UnsupportedSyntax
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

DT={"uint8":"u8","int8":"i8","uint64":"u64","float64":"fp64","float16":"fp16","bfloat16":"bf16","float32":"fp32","int64":"i64","int32":"i32","bool":"bool"}
CT={"signed char":"i8","unsigned char":"u8","uchar":"u8","half_t":"fp16","bfloat16_t":"bf16","float":"fp32","int64_t":"i64","int":"i32","int32_t":"i32","uint8_t":"u8","int8_t":"i8","bool":"bool"}
SIZE={"u8":1,"i8":1,"u64":8,"fp64":8,"fp16":2,"bf16":2,"fp32":4,"i64":8,"i32":4,"bool":1}
U=Unknown("no target-input dynamic path or physical cost proof","explicit projection or later audit required")
def c(n,dtype="i64"):return Expr("const",dtype,value=n)
def s(n,dtype="i64"):return Expr("symbol",dtype,symbol=n)
def e(op,*args,dtype="i64"):return Expr(op,dtype,tuple(args))
def need(condition,message):
    if not condition:raise UnsupportedSyntax(message)
def index_parts(node):return node.slice.elts if isinstance(node.slice,ast.Tuple) else (node.slice,)
def basename(node):return name(node.value) if isinstance(node,ast.Subscript) else name(node)
def product(values):return math.prod(values)


def _wrapper_view_functions(operator_source,kernel_source,flat_source):
    """Find the one frozen public-forward, compiled call, and flatten helper."""
    op_tree=ast.parse(operator_source);kernel_tree=ast.parse(kernel_source);flat_tree=ast.parse(flat_source)
    forwards=[]
    for fn in ast.walk(op_tree):
        if not isinstance(fn,ast.FunctionDef) or [arg.arg for arg in fn.args.args]!=['self','input','other']:
            continue
        for node in ast.walk(fn):
            if isinstance(node,ast.Call) and name(node.func)=='kernel' and [name(arg) for arg in node.args]==['input','other']:
                forwards.append(fn);break
    native=[]
    for fn in ast.walk(kernel_tree):
        if not isinstance(fn,ast.FunctionDef) or [arg.arg for arg in fn.args.args]!=['self','a','b']:
            continue
        for node in ast.walk(fn):
            if isinstance(node,ast.Call) and name(node.func)=='self._compiled_fn' and all(isinstance(arg,ast.Call) and name(arg.func)=='_flat' for arg in node.args):
                native.append(fn);break
    flats=[]
    for fn in ast.walk(flat_tree):
        if not isinstance(fn,ast.FunctionDef) or fn.name!='_flat':
            continue
        for node in ast.walk(fn):
            if isinstance(node,ast.Return) and isinstance(node.value,ast.Call) and name(node.value.func)=='t.reshape' and node.value.args and literal(node.value.args[0])==-1:
                flats.append(fn);break
    return tuple(forwards),tuple(native),tuple(flats)


def models(bundle, public_view_proof=None):
    by={x.role:x for x in bundle.artifacts};by.update({x.id:x for x in bundle.artifacts});need(bundle.status=="ready","evidence bundle blocked")
    need(all(x in by for x in ("tir","compile_input","llvm","host","actual_config","inputs","compile_records","jit_records","extraction","binary")),"required multi-source input missing")
    t=tir_model(by["tir"].payload);m=maca_model(by["compile_input"].payload);h=host_model(by["host"].payload,m["symbol"],m["parameters"]);ll=llvm_module(by["llvm"].payload,m["symbol"])
    need("LLVM version 19.1.3" in by["extraction"].payload.get("tools",{}).get("dis",{}).get("version",""),"parser pinned to archived LLVM19.1.3")
    r=by["actual_config"].payload["resources"];grid=tuple(r['grid_'+x] for x in 'xyz');block=tuple(r['block_'+x] for x in 'xyz')
    need(grid==t['grid'] and block==t['block'] and product(block)==m['threads'],"TIR/MACA/actual launch conflict")
    pub={k:v for k,v in t['buffers'].items() if v['scope']=='global'}
    expected_public=tuple((next(k for k,v in pub.items() if v['handle']==handle),i) for i,handle in enumerate(t['args']))
    need(h['public_order']==expected_public,"host public handle order differs from TIR")
    need(all(formal==actual and actual in pub for formal,actual,_i in h['bindings']),"unresolved host/public/workspace binding")
    axes=[l for l in t['loops'] if l['binding'] and l['binding'].startswith('blockIdx.')]
    launch_values=[l['extent'] for l in axes]+list(block)
    if m['shared']:launch_values.append(r['dynamic_shared_memory_bytes'])
    else:need(r['dynamic_shared_memory_bytes']==0,'host omitted dynamic-shared argument but actual resource is nonzero')
    need([n for _i,n in h['launch_integers']]==launch_values,"host launch disagrees with actual recorded launch")
    tensors=by['inputs'].payload['tensors'];t['public_views']={}
    if public_view_proof is not None:
        # A family may prove public tensor views from frozen wrapper text.
        # The callback is static and must return exact input/output roots;
        # archived Python is never imported or executed.
        t['public_views']=public_view_proof(by,t,m,h,ll,r)
    if any(tensor['name'] not in pub for tensor in tensors):
        if public_view_proof is None:
            need(all(key in by for key in ('wrapper_operator','wrapper_kernel','wrapper_flat')),'public/kernel name or shape mismatch requires frozen wrapper proof')
            forwards,native,flats=_wrapper_view_functions(by['wrapper_operator'].payload,by['wrapper_kernel'].payload,by['wrapper_flat'].payload)
            need(len(forwards)==len(native)==len(flats)==1,'frozen binary order/flatten proof absent or ambiguous')
            need(by['invocation'].payload.get('constructor',{}).get('alpha')==1,'M1 pure additive alpha domain')
            order=[x.arg for x in forwards[0].args.args[1:]];kernel_order=[x.arg for x in native[0].args.args[1:]]
            for public_name,kernel_name in zip(order,kernel_order):
                tensor=next(x for x in tensors if x['name']==public_name);need(kernel_name in pub and product(tensor['shape'])==product(pub[kernel_name]['shape']) and DT[tensor['dtype']]==DT[pub[kernel_name]['dtype']],'flattened public/kernel extent/dtype conflict')
                need(tuple(tensor['stride'])==tuple(product(tensor['shape'][i+1:]) for i in range(len(tensor['shape']))),'M1 public view needs recorded contiguous strides')
                t['public_views'][kernel_name]=tensor
        else:
            # A family proof may bind a public input to a differently named
            # kernel argument or prove an explicit wrapper materialization.
            # It must still provide the exact public view; no implicit alias
            # is inferred from equal element counts.
            for tensor in tensors:
                view=t['public_views'].get(tensor['name'])
                need(view is not None and tuple(view.get('shape',()))==tuple(tensor['shape']) and
                     DT[tensor['dtype']]==DT[view.get('dtype',tensor['dtype'])] and
                     tuple(view.get('strides',()))==tuple(tensor['stride']),
                     'family wrapper public/core binding is incomplete for '+tensor['name'])
    else:
        for tensor in tensors:
            if tuple(tensor['shape'])==pub[tensor['name']]['shape'] and DT[tensor['dtype']]==DT[pub[tensor['name']]['dtype']]:
                continue
            view=t.get('public_views',{}).get(tensor['name'])
            need(view is not None and tuple(view.get('shape',()))==tuple(tensor['shape']) and
                 DT[tensor['dtype']]==DT[view.get('dtype',tensor['dtype'])] and
                 tuple(view.get('strides',()))==tuple(tensor['stride']),
                 'public shape/dtype binding conflict')
    # No arbitrary external helper is silently treated as intrinsic semantics.
    from ..parsers.value_work import RULES as REGISTERED_NATIVE_VALUE_RULES
    supported={'llvm.convert.from.fp16.f32','llvm.maxnum.f32','llvm.memcpy.p3.p4.i64','llvm.mxc.barrier','llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32','llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi','llvm.mxc.block.id.x','llvm.mxc.block.id.y','llvm.mxc.block.id.z','llvm.mxc.thread.id.x','llvm.mxc.dispatch.ptr','llvm.mxc.implicitarg.ptr','llvm.mxc.gethwreg','llvm.mxc.sethwreg','llvm.mxc.mma.f32.16x16x16f16','llvm.mxc.mma.f32.16x16x2bf16'} | set(REGISTERED_NATIVE_VALUE_RULES)
    for fn in ll['reachable']:
        need(all(callee in supported or callee in {x['symbol'] for x in ll['reachable']} for x in fn['instructions'] for callee in x['callees']),"unregistered reachable target intrinsic")
    return by,t,m,h,ll,r


class Assembly:
    def __init__(self,bundle,data):
        self.bundle=bundle;self.by,self.t,self.m,self.h,self.ll,self.r=data
        self.scopes=[Scope('root',None,'kernel')];self.symbols=[];self.buffers=[];self.domains=[];self.nodes=[];self.deps=[];self.links=[];self.coverage=[];self.resources=[]
        self.sym('bx','i64','root','block');self.sym('by','i64','root','block');self.sym('tx','i64','root','thread')
        self.domain('threads','root','threads','tx',self.m['threads'],'threadIdx.x','actual participating threads')
        inputs={x['name'] for x in self.by['inputs'].payload['tensors']}|set(self.t.get('public_views',{}))
        for ident,buf in self.t['buffers'].items():
            dt=DT[buf['dtype']];scope='global' if buf['scope']=='global' else 'shared' if buf['scope'].startswith('shared') else 'private'
            self.buffer(ident,buf['shape'],dt,scope,'public_input' if ident in inputs else 'public_output' if scope=='global' else 'workspace',self.src('tir',buf['line']))
        for view_name,tensor in self.t.get('public_views',{}).items():
            kernel_name=tensor.get('core_buffer',view_name)
            public_id='public_'+tensor['name'];roles=tensor.get('source_roles')
            if roles:
                proof=tuple(self.src(role,tensor.get('proof_locator','frozen public/core view proof'))[0] for role in roles)
                public_sources=self.src('inputs',tensor.get('input_locator','/tensors/'+tensor['name']))+proof
                view_sources=proof
            else:
                public_sources=self.src('inputs','/tensors/'+tensor['name'])+self.src('wrapper_operator','binary _eager_forward')+self.src('wrapper_kernel','_compiled_fn(_flat(a),_flat(b))')+self.src('wrapper_flat','_flat -> reshape(-1)')
                view_sources=self.src('wrapper_flat','contiguous flatten alias')
            current=self.buf(kernel_name);self.buffers[self.buffers.index(current)]=replace(current,alias_of=public_id,byte_offset=c(0),identity='kernel_view',sources=current.sources+view_sources)
            if tensor.get('view_kind')=='wrapper_materialized':
                # The wrapper allocates/copies this public input before the
                # measured kernel. Keep the real kernel argument identity and
                # source binding, but do not invent an alias or charge that
                # out-of-kernel transform as a kernel copy.
                current=self.buf(kernel_name)
                self.buffers[self.buffers.index(current)]=replace(current,alias_of=None,byte_offset=c(0),
                    identity='wrapper_materialized_kernel_input',sources=current.sources+public_sources+view_sources)
            else:
                self.buffer(public_id,tuple(tensor['shape']),DT[tensor['dtype']],'global',tensor.get('public_identity','public_input'),public_sources)
                current=self.buf(kernel_name)
                self.buffers[self.buffers.index(current)]=replace(current,alias_of=public_id,byte_offset=c(0),identity='kernel_view',sources=current.sources+view_sources)
        for key,val in self.r.items():
            if isinstance(val,int):self.resources.append(Resource(key,'per_thread' if key=='registers_per_thread' else 'per_CTA','direct_per_thread' if key=='registers_per_thread' else 'direct_per_cta',Fact('direct_record',val,'count' if 'bytes' not in key else 'bytes',self.src('actual_config','/resources/'+key)),False))
        for arr in self.m['private_arrays']:
            for i,buf in enumerate(self.buffers):
                if buf.id==arr['buffer']:
                    self.resources.append(Resource('TIR_logical_shape_'+buf.id,'per_CTA','logical_cta_aggregate',Fact('static_parse',str(tuple(self.t['buffers'][buf.id]['shape'])),'shape',self.src('tir',self.t['buffers'][buf.id]['line'])),False))
                    dt=CT[arr['ctype']]
                    self.buffers[i]=replace(buf,shape=(c(arr['elements']),),strides=(c(1),),storage_dtype=dt,sources=buf.sources+self.src('compile_input',arr['line']),lifetime='thread-private logical array, not physical register allocation')
        self.offsets={x['buffer']:x for x in self.m['shared']}
        # TIR alloc(data=handle) names the lowered shared pointer even when the
        # logical buffer has a generated suffix. Preserve that identity.
        for i,buf in enumerate(self.buffers):
            record=self.t['buffers'].get(buf.id)
            physical=buf.id
            if record:
                physical=next((name(k.value) for k in record['node'].value.keywords if k.arg=='data'),buf.id)
            if physical in self.offsets:
                item=self.offsets[physical];self.buffers[i]=replace(buf,byte_offset=c(item['byte_offset']),sources=buf.sources+self.src('compile_input',item['line']))
    def src(self,role,loc):
        a=self.by[role];return (SourceRef(a.id,a.receipt.sha256,role,str(loc),'compile_00/jit_00','static_parse'),)
    def source_all(self):return self.src('tir','PrimFunc')+self.src('compile_input','kernel '+self.m['symbol'])+self.src('llvm','define @'+self.m['symbol'])
    def scope(self,id,parent,kind):self.scopes.append(Scope(id,parent,kind));return id
    def sym(self,id,dt,scope,role):
        if not any(x.id==id for x in self.symbols):self.symbols.append(Symbol(id,dt,scope,role))
        return s(id,dt)
    def domain(self,id,scope,kind,iterator,n,dimension,participation):
        if not any(x.id==id for x in self.domains):self.domains.append(Domain(id,scope,kind,iterator,c(n),None,dimension,participation,self.source_all() if hasattr(self,'offsets') else self.src('compile_input','launch_bounds')))
        return id
    def buffer(self,id,shape,dt,space,identity='workspace',sources=()):
        strides=tuple(product(shape[i+1:]) for i in range(len(shape)));b=Buffer(id,'root',space,dt,tuple(c(x) for x in shape),tuple(c(x) for x in strides),'row_major logical view; native LLVM GEP graph retained',identity=identity,sources=sources or self.source_all());self.buffers.append(b);return b
    def buf(self,id):return next(x for x in self.buffers if x.id==id)
    def addr(self,id,indices=None,mask=None):
        b=self.buf(id);indices=indices or tuple(c(0) for _ in b.shape);need(len(indices)==len(b.shape),'address rank '+id)
        offset=c(0)
        for idx,stride in zip(indices,b.strides):offset=e('add',offset,e('mul',idx,stride))
        return Address(id,tuple(indices),e('mul',offset,c(SIZE[b.storage_dtype])),mask or c(True,'bool'),b.space)
    def load(self,id,indices=None):return Expr('load',self.buf(id).storage_dtype,tuple(indices or [c(0) for _ in self.buf(id).shape]),buffer=id)
    def work(self,count=1,unit='scalar_evaluations',domains=(),inc=(),unknown=False):
        actual=Unknown('data dependent iteration/activity count','cannot infer original dynamic path from archived metadata') if unknown else c(product(next(d.extent.value for d in self.domains if d.id==did) for did in domains))
        return Work(1,c(count),unit,tuple(domains),tuple(inc),actual,U,'unbound',U)
    def node(self,id,kind,scope='root',**kw):
        n=Node(id,kind,scope,kw.pop('sources',self.source_all()),**kw);self.nodes.append(n);return id
    def math(self,id,expr,reads,writes,count=1,domains=(),scope='root',role='',unknown=False,dest_indices=None):
        dt=expr.dtype;storage=self.buf(writes[0]).storage_dtype if writes else dt
        return self.node(id,'math',scope,expression=expr,buffer_reads=tuple(reads),buffer_writes=tuple(writes),destination_address=self.addr(writes[0],dest_indices) if len(writes)==1 else None,types=MathTypes(dt,storage,'see typed native SSA',dt,dt if dt in {'fp16','fp32'} and expr.op in {'add','mul'} else 'fp32','source and LLVM rounding retained'),work=self.work(count,domains=domains,unknown=unknown),semantic_role=role)
    def move(self,id,src,dst,count,domains=(),scope='root',source_indices=None,dest_indices=None,role=''):
        return self.node(id,'read' if self.buf(dst).space!='global' else 'write',scope,address=self.addr(src,source_indices),destination_address=self.addr(dst,dest_indices),buffer_reads=(src,),buffer_writes=(dst,),work=self.work(count,'bytes',domains),semantic_role=role)
    def sync(self,id,line,domains=(),scope='root'):
        return self.node(id,'sync',scope,sources=self.src('llvm',line),work=self.work(1,'barrier_rounds',domains),sync=SyncSpec('barrier','cta',('threads',),'release/acquire shared fences'),semantic_role='native_barrier')
    def finish(self,roots,family):
        for buf in self.buffers:
            if buf.id in self.offsets:
                offset=self.offsets[buf.id]['byte_offset'];same=[x for x in self.buffers if x.id!=buf.id and x.id in self.offsets and self.offsets[x.id]['byte_offset']==offset]
                if same and buf.id=='workspace':self.buffers[self.buffers.index(buf)]=replace(buf,alias_of=same[0].id)
        if 'shared_layout_contract' in self.m:
            import json
            self.links.append(Alignment('mixed_shared_layout_contract','multi_source_normalization',self.source_all(),(),json.dumps(self.m['shared_layout_contract'],sort_keys=True)))
        functions=[]
        for f in self.ll['reachable']:
            instructions=tuple(NativeInstruction(x['id'],x['result'],x['opcode'],x['representation_type'],x['operands'],x['successors'],x['callees'],x['block'],x['text'],self.src('llvm',x['line'])[0]) for x in f['instructions'])
            functions.append(NativeFunction(f['symbol'],f['parameters'],tuple(f['blocks']),instructions,self.m['symbol']))
        r=self.r;fact=lambda field:Fact('direct_record',r[field],'count',self.src('actual_config','/resources/'+field))
        bindings=tuple(Binding(formal,actual,pos,self.buf(actual).identity,self.src('host','packed position '+str(pos))) for formal,actual,pos in self.h['bindings'])
        stage=Stage('core',0,self.m['symbol'],'core','compile_00/jit_00',self.by['binary'].receipt.sha256,self.by['host'].receipt.sha256,tuple(fact('grid_'+x) for x in 'xyz'),tuple(fact('block_'+x) for x in 'xyz'),bindings,tuple(roots),self.source_all())
        self.links.append(Alignment('canonical_native_projection','multi_source_normalization',self.source_all(),tuple(n.id for n in self.nodes),family+' canonical structured domains; native SSA/CFG and logical address expressions both retained. No additive work per source layer.'))
        ir=ExecutionIR("ts-c500.execution-ir/1.2",self.bundle.identity.case_id,'compiled-structural-frontend/2',('m1.'+family+'/2',),'compiler_extraction',tuple(self.scopes),tuple(self.symbols),tuple(self.buffers),tuple(self.domains),tuple(self.nodes),tuple(self.deps),(stage,),tuple(self.resources),tuple(self.links),tuple(self.coverage),(),tuple(functions),self.ll['excluded_functions'])
        validate_ir(ir);return ir


def extract_elementwise(a):
    t=a.t;public=[k for k,b in t['buffers'].items() if b['scope']=='global'];need(len(public)==3,'two-input elementwise support')
    stores=[x for x in t['stores'] if isinstance(x.value,ast.BinOp) and isinstance(x.value.op,ast.Add)]
    need(len(stores)==1,'one add expression');store=stores[0];left,right=basename(store.value.left),basename(store.value.right);out=basename(store.targets[0]);need(left in t['buffers'] and right in t['buffers'],'elementwise operands')
    copies=[x for x in t['calls'] if call(x,'copy')];need(len(copies)==3,'elementwise two loads and one store')
    links=[]
    for copy in copies:
        source=copy.args[0].args[0];dest=copy.args[1].args[0];links.append((basename(source),basename(dest),copy))
    srca=next(x for x,y,_ in links if y==left);srcb=next(x for x,y,_ in links if y==right);dst=next(y for x,y,_ in links if x==out)
    arrays={x['buffer']:x['elements'] for x in a.m['private_arrays']};per_thread=arrays[out];need(arrays[left]==arrays[right]==per_thread,'private vector shape conflict')
    elems=product(t['buffers'][srca]['shape']);need(elems==a.r['grid_x']*a.m['threads']*per_thread,'elementwise launch coverage')
    native=[x for f in a.ll['reachable'] for x in f['instructions'] if x['opcode']=='fadd'];need(native and all('half' in x['representation_type'] for x in native),'elementwise optimized math is not native FP16 add')
    lanes=sum(int(re.search(r'<(\d+) x half>',x['representation_type'])[1]) if '<' in x['representation_type'] else 1 for x in native);need(lanes==per_thread,'LLVM native lane count conflict')
    a.sym('lane','i64','root','lane');a.domain('lanes','root','vector','lane',per_thread,'unrolled_scalar_lanes','compiler vector lane decomposition')
    base=e('add',e('mul',s('bx'),c(a.m['threads']*per_thread)),e('mul',s('tx'),c(per_thread)))
    ids=[a.move('load_a',srca,left,per_thread*SIZE[a.buf(left).storage_dtype],('threads',),source_indices=(base,)),a.move('load_b',srcb,right,per_thread*SIZE[a.buf(right).storage_dtype],('threads',),source_indices=(base,))]
    mathid=a.math('scalar_add',e('add',a.load(left,(s('lane'),)),a.load(right,(s('lane'),)),dtype=a.buf(out).storage_dtype),(left,right),(out,),domains=('threads','lanes'),dest_indices=(s('lane'),))
    ids.append(a.node('vector_lanes','vector',children=(mathid,),domain='lanes'))
    ids.append(a.move('store_y',out,dst,per_thread*SIZE[a.buf(out).storage_dtype],('threads',),dest_indices=(base,)))
    root=a.node('thread_region','parallel',children=tuple(ids),domain='threads')
    return a.finish((root,),'elementwise_vector')


def extract_scan(a):
    t=a.t
    updates=[x for x in t['stores'] if isinstance(x.value,ast.BinOp) and basename(x.targets[0])==basename(x.value.left)]
    need(len(updates)==1 and isinstance(updates[0].value.op,ast.Add),'prefix additive recurrence support')
    update=updates[0];acc=basename(update.targets[0]);private=basename(update.value.right)
    containing=[x for x in t['loops'] if x['kind']=='range' and x['line']<update.lineno<=x['end_line']];containing.sort(key=lambda x:x['line']);need(len(containing)==2,'tile/prefix serial domains')
    tiles,width=[x['extent'] for x in containing]
    globals=[k for k,b in t['buffers'].items() if b['scope']=='global'];x,y=globals
    need(t['buffers'][x]['shape'][1]==tiles*width and width==a.m['threads'],'scan tile shape')
    castin=next(s for s in t['stores'] if basename(s.targets[0])==private and call(s.value,'Cast'));shared=basename(castin.value.args[1]);outprivate=next(basename(s.targets[0]) for s in t['stores'] if basename(s.value)==acc and basename(s.targets[0])!=acc)
    castout=next(s for s in t['stores'] if call(s.value,'Cast') and basename(s.value.args[1])==outprivate);sharedout=basename(castout.targets[0]);need(DT[literal(castin.value.args[0])]=='fp32' and DT[literal(castout.value.args[0])]=='fp16','scan cast semantics')
    code=a.by['compile_input'].payload;need(re.search(r'if \(\(\(int\)threadIdx.x\) == 0\)',code),'scan output thread0 restriction')
    native=[x for f in a.ll['reachable'] for x in f['instructions']];adds=[x for x in native if x['opcode']=='fadd'];need(len(adds)==width,'LLVM prefix expansion count')
    need(all(adds[i-1]['result'] in adds[i]['operands'] for i in range(1,len(adds))),'LLVM prefix dependency broken')
    bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];need(len(bars)==len(a.m['barrier_lines'])==2,'scan barriers mismatch')
    need(any(i['opcode']=='phi' and adds[-1]['result'] in i['operands'] for i in native),'cross-tile LLVM carry missing')
    tile_scope=a.scope('tile_scope','root','loop');prefix_scope=a.scope('prefix_scope',tile_scope,'loop');a.sym('tile','i64',tile_scope,'loop');a.sym('j','i64',prefix_scope,'loop');a.sym('v','i64',tile_scope,'lane')
    a.domain('tiles',tile_scope,'serial','tile',tiles,'serial_tile','ordered tile carry');a.domain('prefix',prefix_scope,'serial','j',width,'serial_prefix','dependent prefix steps');a.domain('phase_lanes',tile_scope,'vector','v',width,'unrolled_conversion','full logical tile per participating thread')
    tileaddr=(s('bx'),e('add',e('mul',s('tile'),c(width)),s('tx')));localaddr=(c(0),s('tx'))
    body=[a.move('global_to_shared',x,shared,SIZE[a.buf(x).storage_dtype],('threads','tiles'),tile_scope,source_indices=tileaddr,dest_indices=localaddr),a.sync('shared_ready',bars[0]['line'],('tiles',),tile_scope)]
    bulk=a.move('shared_to_private',shared,private,width*a.m['threads']*2,('tiles',),tile_scope,role='full tile repeated by every thread; native vectorized shared reads')
    ni=next(i for i,n in enumerate(a.nodes) if n.id==bulk);a.nodes[ni]=replace(a.nodes[ni],work=replace(a.nodes[ni].work,incorporated_domains=('threads','phase_lanes')))
    body.append(bulk)
    cast=a.math('promote_tile',e('cast',a.load(shared,(c(0),s('v'))),dtype='fp32'),(shared,),(private,),domains=('tiles','threads','phase_lanes'),scope=tile_scope,role='cast_with_packing_and_CSR')
    body.append(a.node('promote_vector','vector',tile_scope,children=(cast,),domain='phase_lanes'))
    a.sym('carry_value','fp32',tile_scope,'phi')
    phi=a.node('tile_phi','phi',tile_scope,outputs=('carry_value',),expression=Expr('phi','fp32',(c(0.0,'fp32'),a.load(acc))),semantic_role='cross_tile_value_phi')
    body.insert(0,phi)
    mathid=a.math('prefix_update',e('add',a.load(acc),a.load(private,(s('j'),)),dtype='fp32'),(acc,private),(acc,outprivate),domains=('tiles','prefix','threads'),scope=prefix_scope,role='ordered_prefix_and_value_copy')
    body.append(a.node('prefix_loop','for',prefix_scope,children=(mathid,),domain='prefix'))
    roundid=a.math('round_output',e('cast',a.load(outprivate,(s('v'),)),dtype='fp16'),(outprivate,),(sharedout,),domains=('tiles','phase_lanes'),scope=tile_scope,role='thread0_only_conversion_with_packing_CSR')
    outvec=a.node('round_vector','vector',tile_scope,children=(roundid,),domain='phase_lanes');guard=e('eq',s('tx'),c(0),dtype='bool');body.append(a.node('thread0_output','if',tile_scope,children=(outvec,),condition=guard,semantic_role='one active thread'))
    body.append(a.sync('output_ready',bars[1]['line'],('tiles',),tile_scope));body.append(a.move('shared_to_global',sharedout,y,2,('threads','tiles'),tile_scope,source_indices=localaddr,dest_indices=tileaddr))
    loop=a.node('tile_loop','for',tile_scope,children=tuple(body),domain='tiles');initial=a.math('init_carry',c(0.0,'fp32'),(),(acc,),count=a.m['threads'],role='constant_initialization')
    a.deps.extend((Dependency('prefix_recurrence','carry',mathid,mathid,'carry_value','prefix_loop',1,a.source_all()),Dependency('tile_recurrence','carry',mathid,phi,'carry_value','tile_loop',1,a.source_all())))
    return a.finish((a.node('thread_region','parallel',children=(initial,loop),domain='threads'),),'scan_prefix')


def extract_matrix(a):
    calls=[x for x in a.t['calls'] if call(x,'gemm')];need(len(calls)==1,'one matrix macro');gemm=calls[0];m,n,k=map(literal,gemm.args[5:8]);trans_a=literal(gemm.args[3].args[0]);trans_b=literal(gemm.args[4].args[0]);need(not trans_a and trans_b,'M1 dense transposed-B matrix domain')
    region=lambda x:basename(x.args[0]);aa,bb,acc=[region(x) for x in gemm.args[:3]]
    pub=[k for k,b in a.t['buffers'].items() if b['scope']=='global'];x,y,z=pub;M,K=a.t['buffers'][x]['shape'];N,Kb=a.t['buffers'][y]['shape'];need(K==Kb and M%m==N%n==K%k==0,'matrix integral tile support')
    loops=[x for x in a.t['loops'] if x['kind']=='T.serial'];need(len(loops)==1 and loops[0]['extent']*k==K,'K domain mismatch');trips=loops[0]['extent']
    need(a.t['grid']==(N//n,M//m,1),'matrix grid/tile mismatch')
    storage_dtype=DT[a.t['buffers'][x]['dtype']]
    need(storage_dtype in {'fp16','bf16'} and all(a.t['buffers'][q]['dtype']==a.t['buffers'][x]['dtype'] for q in (y,z)),'dense matrix public storage dtype agreement')
    mma_symbol='llvm.mxc.mma.f32.16x16x16f16' if storage_dtype=='fp16' else 'llvm.mxc.mma.f32.16x16x2bf16'
    native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];mma=[i for i in native if mma_symbol in i['callees']]
    source_mma_loops=[x['extent'] for x in a.m['loops'] if x['variable'] in {'ki','j_1'}];need(len(source_mma_loops)==2,'source matrix intrinsic domain');source_per=product(source_mma_loops);need(len(mma)%source_per==0,'MMA unroll mapping');unroll=len(mma)//source_per
    need(unroll>=1 and len(bars)==len(a.m['barrier_lines'])*unroll and trips%unroll==0,'matrix barrier/unroll relation')
    need(any(i['opcode']=='add' and re.search(r'i64 %[^,]+, '+str(unroll)+r'$',i['text']) for i in native),'LLVM induction step does not prove normalization')
    scope=a.scope('k_scope','root','loop');a.sym('kk','i64',scope,'loop');a.domain('k_tiles',scope,'serial','kk',trips,'serial_k','actual K reduction')
    for bname in (aa,bb):a.buffers[a.buffers.index(a.buf(bname))]=replace(a.buf(bname),layout=Unknown('TIR layout metadata omitted; exact lowered LLVM GEP retained','byte-flow projection does not reconstruct the missing layout object'))
    zero=a.math('zero_acc',c(0.0,'fp32'),(),(acc,),m*n,role='matrix accumulator initialization')
    body=[a.sync('reuse_barrier',bars[0]['line'],('k_tiles',),scope),a.move('load_matrix_a',x,aa,m*k*SIZE[storage_dtype],('k_tiles',),scope,source_indices=(e('mul',s('by'),c(m)),e('mul',s('kk'),c(k)))),a.move('load_matrix_b',y,bb,n*k*SIZE[storage_dtype],('k_tiles',),scope,source_indices=(e('mul',s('bx'),c(n)),e('mul',s('kk'),c(k)))),a.sync('matrix_ready',bars[1]['line'],('k_tiles',),scope)]
    matrix=a.node('matrix_contract','macro',scope,expression=Expr('gemm','fp32'),buffer_reads=(aa,bb,acc),buffer_writes=(acc,),matrix=MatrixOperation(m,n,k,trans_a,trans_b,storage_dtype,'fp32','TIR dense contraction + typed actual MACA/LLVM MMA and GEPs'),work=a.work(2*m*n*k,'semantic_flops',('k_tiles',)),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',storage_dtype,'compiled contract accumulation'),semantic_role='matrix_internal_shared_loads_and_MMA')
    body.append(matrix);loop=a.node('k_loop','for',scope,children=tuple(body),domain='k_tiles')
    a.deps.append(Dependency('matrix_accumulate','carry',matrix,matrix,None,loop,1,a.source_all()))
    out=a.buffer('output_cast',(m,n),storage_dtype,'private');cast=a.math('round_matrix',e('cast',a.load(acc),dtype=storage_dtype),(acc,),(out.id,),m*n,role='cast_with_packing_CSR' if storage_dtype=='fp16' else 'bf16_round_to_nearest_even_pack')
    store=a.move('store_matrix',out.id,z,m*n*SIZE[storage_dtype],dest_indices=(e('mul',s('by'),c(m)),e('mul',s('bx'),c(n))))
    a.links.append(Alignment('LLVM_K_unroll','unrolled',a.src('llvm','induction step '+str(unroll)),(loop,matrix),'source trips=%d, native unroll=%d; %d native barrier sites * %d iterations = %d source barriers * %d Ktiles'%(trips,unroll,len(bars),trips//unroll,len(a.m['barrier_lines']),trips)))
    return a.finish((zero,loop,cast,store),'matrix_dense')


def extract_arg(a,finalize=True):
    reductions=[x for x in a.t['calls'] if call(x,'reduce')];breaks=[x for x in a.t['calls'] if call(x,'loop_break')];need(len(reductions)==1 and len(breaks)==2 and literal(reductions[0].args[2])=='max','arg first-hit max domain')
    serial=[x for x in a.t['loops'] if x['kind']=='range'];outer=[x for x in serial if all(x['line']<b.lineno<=x['end_line'] for b in breaks)];need(len(outer)==1 and outer[0]['extent']==1,'M1 arg single-tile source domain')
    x=next(k for k,b in a.t['buffers'].items() if b['scope']=='global' and b['dtype']=='float16');out=next(k for k,b in a.t['buffers'].items() if b['scope']=='global' and b['dtype']=='int64');rows,width=a.t['buffers'][x]['shape']
    searches=[x for x in serial if any(x['line']<b.lineno<=x['end_line'] for b in breaks) and x not in outer];need(len(searches)==2 and all(x['extent']==width for x in searches),'arg bounded searches')
    cast=next(s for s in a.t['stores'] if call(s.value,'Cast') and literal(s.value.args[0])=='float32');shared=basename(cast.value.args[1]);fp=basename(cast.targets[0]);frag=basename(reductions[0].args[0].args[0]);extreme=basename(reductions[0].args[1].args[0]);native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']]
    direct_copy=any(call(n,'copy') and basename(n.args[0].args[0])==fp and basename(n.args[1].args[0])==frag for n in a.t['calls'])
    sanitize=[st for st in a.t['stores'] if basename(st.targets[0])==fp and call(st.value,'if_then_else') and call(st.value.args[0],'isnan')]
    need(direct_copy and len(sanitize)==1 and call(sanitize[0].value.args[1],'float32') and literal(sanitize[0].value.args[1].args[0])=='-inf','arg max domain requires direct unnegated fragment copy and negative-infinity NaN identity; transformed-min reduction is unsupported')
    source_bars=len(a.m['barrier_lines']);need(len(bars)>source_bars,'helper lowering barriers not recovered')
    local_loop=next(x for x in a.m['loops'] if x['variable']=='rv');local=local_loop['extent'];need(local*a.m['threads']==width,'arg private reduction layout mismatch')
    # Workspace equal-offset source alias, derived from the actual compile input.
    if not any(b.id=='workspace' for b in a.buffers):a.buffer('workspace',(a.m['threads'],),'fp32','shared')
    a.buffers[a.buffers.index(a.buf('workspace'))]=replace(a.buf('workspace'),alias_of=shared,byte_offset=c(a.offsets['workspace']['byte_offset']))
    seq=[a.move('load_arg',x,shared,width*2,source_indices=(s('bx'),c(0))),a.sync('input_ready',bars[0]['line'])]
    half_arr=next(x for x in a.m['private_arrays'] if x['ctype']=='half_t' and 'local_cast' in x['buffer'])
    fp_arr=next(x for x in a.m['private_arrays'] if x['ctype']=='float' and x['buffer'].endswith('local_cast'))
    lane_count=half_arr['elements'];need(fp_arr['elements']==lane_count,'arg cast private lane mismatch')
    groups=width//(a.m['threads']*lane_count);need(groups*lane_count*a.m['threads']==width,'arg cast domain coverage')
    hb=a.buffer(half_arr['buffer'],(lane_count,),'fp16','private',sources=a.src('compile_input',half_arr['line']))
    fb=a.buffer(fp_arr['buffer'],(lane_count,),'fp32','private',sources=a.src('compile_input',fp_arr['line']))
    a.sym('cg','i64','root','lane');a.sym('cv','i64','root','lane');a.domain('cast_groups','root','vector','cg',groups,'unrolled_cast_groups','native unrolled group count');a.domain('cast_lanes','root','vector','cv',lane_count,'packed_conversion_lanes','native vector scalar lanes')
    offset=e('add',e('mul',s('cg'),c(a.m['threads']*lane_count)),e('mul',s('tx'),c(lane_count)))
    read=a.move('read_arg_shared',shared,hb.id,lane_count*2,('threads','cast_groups'),source_indices=(c(0),offset))
    cast_node=a.math('cast_arg',e('cast',a.load(hb.id,(s('cv'),)),dtype='fp32'),(hb.id,),(fb.id,),domains=('threads','cast_groups','cast_lanes'),role='native_scalar_conversion')
    cast_vector=a.node('cast_lane_vector','vector',children=(cast_node,),domain='cast_lanes')
    write=a.move('write_arg_fp32',fb.id,fp,lane_count*4,('threads','cast_groups'),dest_indices=(c(0),offset))
    seq.append(a.node('cast_group_vector','vector',children=(read,cast_vector,write),domain='cast_groups'));seq.append(a.sync('cast_ready',bars[1]['line']))
    def search(label,source_loop,nan):
        scope=a.scope(label+'_scope','root','while');j=a.sym(label+'_j','i64',scope,'loop');domain=a.domain(label+'_bound',scope,'serial',label+'_j',source_loop['extent'],label+'_search','data-dependent first-hit iterations unknown')
        register=a.buffer(label+'_value',(1,),'fp32','private');flag=a.buffer(label+'_flag',(1,),'bool','private');index=a.buffer(label+'_index',(1,),'i64','private')
        value=a.load(register.id);condition=e('isnan',value,dtype='bool') if nan else e('eq',value,a.load(extreme),dtype='bool')
        load=a.move(label+'_load',fp,register.id,4,('threads',domain),scope,source_indices=(c(0),j))
        compare=a.math(label+'_compare',condition,(register.id,) if nan else (register.id,extreme),(flag.id,),domains=('threads',domain),scope=scope,unknown=True)
        assign=a.math(label+'_assign',e('cast',j,dtype='i64'),(),(index.id,),domains=('threads',domain),scope=scope,unknown=True,role='conditional first-hit assignment')
        br=a.node(label+'_break','break',scope,sources=a.src('tir',next(b.lineno for b in breaks if source_loop['line']<b.lineno<=source_loop['end_line'])),semantic_role='first-hit break')
        cond=a.node(label+'_if','if',scope,children=(assign,br),condition=a.load(flag.id),semantic_role='data-dependent search hit')
        loop=a.node(label+'_loop','while',scope,children=(load,compare,cond),domain=domain,condition=e('lt',j,c(width),dtype='bool'),semantic_role='actual trip count unknown; finite bound from compiler')
        initial=a.math(label+'_init',c(width if nan else 0,'i64'),(),(index.id,),a.m['threads'],role='first-hit sentinel initialization')
        return a.node(label+'_search','sequence',children=(initial,loop)),index.id
    first,nan_idx=search('nan_search',searches[0],True);seq.append(first);seq.append(a.sync('search_nan_done',bars[2]['line']))
    a.sym('sg','i64','root','lane');a.domain('sanitize_groups','root','vector','sg',local,'unrolled_sanitize_groups','native per-thread shared element groups')
    element=e('add',e('mul',s('sg'),c(a.m['threads'])),s('tx'))
    value=a.load(fp,(c(0),element));clean=e('select',e('isnan',value,dtype='bool'),Expr('negative_infinity','fp32'),value,dtype='fp32')
    clean_id=a.math('sanitize_nan',clean,(fp,),(fp,),domains=('threads','sanitize_groups'),role='ordered NaN-to-negative-infinity selection')
    seq.append(a.node('sanitize_vector','vector',children=(clean_id,),domain='sanitize_groups'));seq.append(a.sync('reduction_ready',bars[3]['line']))
    a.sym('lg','i64','root','lane');a.domain('fragment_load_groups','root','vector','lg',groups,'unrolled_fragment_load_groups','native float4 fragment loads')
    offset=e('add',e('mul',s('lg'),c(a.m['threads']*lane_count)),e('mul',s('tx'),c(lane_count)))
    load_id=a.move('load_fragment',fp,frag,lane_count*4,('threads','fragment_load_groups'),source_indices=(c(0),offset),dest_indices=(e('mul',s('lg'),c(lane_count)),))
    seq.append(a.node('fragment_load_vector','vector',children=(load_id,),domain='fragment_load_groups'))
    seq.append(a.math('init_extreme',Expr('negative_infinity','fp32'),(),(extreme,),a.m['threads'],role='reduction identity'))
    scope=a.scope('reduce_scope','root','loop');rv=a.sym('rv','i64',scope,'loop');a.domain('local_reduce',scope,'serial','rv',local,'serial_local_reduce','per-thread reordered native private reduction')
    idx=e('add',e('mul',e('bit_and',rv,c(7)),c(4)),e('shift_right',rv,c(3)))
    pair=a.math('private_max',e('max',a.load(extreme),a.load(frag,(idx,)),dtype='fp32'),(extreme,frag),(extreme,),domains=('threads','local_reduce'),scope=scope)
    seq.append(a.node('local_reduce_loop','for',scope,children=(pair,),domain='local_reduce'));seq.append(a.sync('private_reduce_done',bars[4]['line']))
    # Preserve helper order from reachable LLVM, not a guessed source barrier count.
    helper=[i for i in native if bars[4]['line']<i['line']<bars[-1]['line'] and (i['callees'] and any(c in {'llvm.mxc.barrier','llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32','llvm.maxnum.f32'} for c in i['callees']))]
    for ordinal,ins in enumerate(helper):
        if 'llvm.mxc.barrier' in ins['callees']:seq.append(a.sync('helper_barrier_'+str(ordinal),ins['line']))
        elif 'llvm.maxnum.f32' in ins['callees']:
            operands=[]
            for operand in ins['operands']:
                operands.append(a.sym('native_'+operand,'fp32','root','native_ssa'))
            if len(operands)==1 and '0xFFF0000000000000' in ins['text']:operands.append(Expr('negative_infinity','fp32'))
            need(len(operands)==2,'native helper max operand typing')
            seq.append(a.math('helper_max_'+str(ordinal),e('max',*operands,dtype='fp32'),(extreme,),(extreme,),a.m['threads'],role='collective pair from exact native SSA operands'))
        else:
            seq.append(a.node('exchange_'+str(ordinal),'sync',sources=a.src('llvm',ins['line']),work=a.work(1,'exchange_rounds'),sync=SyncSpec('shuffle','warp',('threads',),'target lane exchange'),buffer_reads=(extreme,),buffer_writes=(extreme,),semantic_role='native_exchange_with_mask; cost nominal-participant projection'))
    seq.append(a.sync('extreme_ready',bars[-1]['line']));second,hit_idx=search('match_search',searches[1],False);seq.append(second)
    pick=e('select',e('lt',a.load(nan_idx),c(width),dtype='bool'),a.load(nan_idx),a.load(hit_idx),dtype='i64')
    result=a.buffer('chosen_index',(1,),'i64','private');seq.append(a.math('choose_first_nan_or_hit',pick,(nan_idx,hit_idx),(result.id,),a.m['threads'],role='first occurrence and NaN precedence'))
    store=a.move('store_index',result.id,out,8,dest_indices=(s('bx'),));seq.append(a.node('output_leader','if',children=(store,),condition=e('eq',s('tx'),c(0),dtype='bool'),semantic_role='one active thread'))
    roots=(a.node('thread_region','parallel',children=tuple(seq),domain='threads'),)
    return a.finish(roots,'arg_search_reduce') if finalize else roots


def extract_compiled(bundle,with_receipt=False):
    data=models(bundle)
    from ..production_rules import catalog
    receipt=catalog(bundle,data[1],data[2],data[4])
    a=Assembly(bundle,data)
    from .refinements import scan,arg,matrix,matrix_batched_nn
    ir={'elementwise_vector':extract_elementwise,'scan_prefix':scan,'arg_search_reduce':arg,'matrix_dense':matrix,'matrix_batched_nn':matrix_batched_nn}[receipt.selected_plugin](a)
    return (ir,receipt) if with_receipt else ir
