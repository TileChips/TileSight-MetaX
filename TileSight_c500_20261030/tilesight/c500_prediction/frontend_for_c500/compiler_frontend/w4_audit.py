"""Independent W4 source/IR checks and cooperative CPU decode+MMA witness.

No family extractor, Assembly or Builder dependency. Actual C copy coordinates
qualify the matrix macro; synthetic data exercises packed values/scale/zero,
shared/private paths, true half arithmetic, FP32 carry and output conversion.
"""
from dataclasses import replace
import math,json
from collections import Counter
from .w4_contract import model,RULE,VERSION
from .depthwise_audit import scrub,source_refs
from .parsers.copy_sites import vector_copy_sites
from .parsers.native_support import codec_slice
from .cpu_memory_audit import Execution,quantize,value
from ..execution_ir import schema as I
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit
C=lambda n,dt='i64':I.Expr('const',dt,value=n)
S=lambda n:I.Expr('symbol','i64',symbol=n)
def E(op,*args,dt='i64'):return I.Expr(op,dt,tuple(args))
def L(b,dt,index=None):return I.Expr('load',dt,(C(0) if index is None else index,),buffer=b)


def expected_nodes(data,p,bs,domains):
    by,t,m,h,ll,r=data;K=p['k_tiles'];expected={};u=I.Unknown('no target-input dynamic path or physical cost proof','explicit projection or later audit required')
    def work(n,unit,ds):return I.Work(1,C(n),unit,ds,(),C(math.prod(domains[d].extent.value for d in ds)),u,'unbound',u)
    def flat(bid,offset):
        b=bs[bid];shape=tuple(v.value for v in b.shape)
        if len(shape)==1:idx=(offset,)
        elif len(shape)==2:idx=(E('floordiv',offset,C(shape[1])),E('mod',offset,C(shape[1])))
        else:raise ValueError('W4 physical rank outside closed domain')
        size={'u8':1,'fp16':2,'fp32':4,'i32':4}[b.storage_dtype]
        return I.Address(bid,idx,E('mul',offset,C(size)),C(True,'bool'),b.space)
    def dest(bid,index):
        b=bs[bid];size={'u8':1,'fp16':2,'fp32':4,'i32':4}[b.storage_dtype];off=E('add',C(0),E('mul',index,b.strides[0]));return I.Address(bid,(index,),E('mul',off,C(size)),C(True,'bool'),b.space)
    def control(key,kind,kids,domain=None,condition=None):expected[key]=I.Node(key,kind,'root',(),children=kids,domain=domain,condition=condition)
    def move(key,src,dst,so,do,n,ds):expected[key]=I.Node(key,'write' if dst=='output' else 'read','root',(),address=flat(src,so),destination_address=flat(dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=work(n,'bytes',ds))
    def mathnode(key,expr,reads,writes,ds,index=None):
        types=I.MathTypes(expr.dtype,bs[writes[0]].storage_dtype,'half' if key in {'subtract_zero','scale_weight'} else 'see typed native SSA',expr.dtype,expr.dtype if expr.op in {'add','mul'} and expr.dtype in {'fp16','fp32'} else 'fp32','source and LLVM rounding retained')
        expected[key]=I.Node(key,'math','root',(),expression=expr,buffer_reads=reads,buffer_writes=writes,destination_address=dest(writes[0],C(0) if index is None else index),types=types,work=work(1,'scalar_evaluations',ds))
    def sync(key):expected[key]=I.Node(key,'sync','root',(),work=work(1,'barrier_rounds',('kk_domain',)),sync=I.SyncSpec('barrier','cta',('threads',),'release/acquire shared fences'))
    normal=('threads',);kd=normal+('kk_domain',);decode=kd+('chunk_domain',);nibbles=decode+('v_domain',);ads=kd+('ki_domain',)
    rows=vector_copy_sites(by['compile_input'].payload)
    xa=next(v for v in rows if v['right'] and v['right']['buffer']=='activation');xd=next(v for v in rows if v['left'] and v['left']['buffer']=='activation_shared');pw=next(v for v in rows if v['left'] and v['right'] and v['right']['buffer']=='packed_weight');packed=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='packed_local');dw=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='weight_shared');fa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='A_local');fb=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='B_local');out=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='output')
    mathnode('initialize_output',C(0.,'fp32'),(),('output_local',),normal+('output_lane_domain',),S('output_lane'));control('initialize_output_lanes','vector',('initialize_output',),'output_lane_domain')
    move('load_activation','activation','activation_shared_1',xa['right']['offset'],xd['left']['offset'],16,kd+('i_domain',));control('activation_copy_groups','vector',('load_activation',),'i_domain')
    move('load_packed_weight','packed_weight','packed_weight_shared',pw['right']['offset'],pw['left']['offset'],16,kd)
    meta=E('add',E('mul',E('add',E('mul',S('bx'),C(32)),S('tx')),C(K)),S('kk'));md=('kk_domain','metadata_lane_domain')
    move('load_weight_scale','weight_scale','weight_scale_shared',meta,S('tx'),4,md);move('load_weight_zero','weight_zero','weight_zero_shared',meta,S('tx'),1,md);control('metadata_leaders','if',('load_weight_scale','load_weight_zero'),condition=E('lt',S('tx'),C(32),dt='bool'));sync('metadata_ready')
    scale=E('add',E('mul',S('chunk'),C(8)),E('floordiv',S('tx'),C(16)))
    move('read_scale','weight_scale_shared','scale_word',scale,C(0),4,decode);move('read_zero','weight_zero_shared','zero_word',scale,C(0),1,decode)
    mathnode('round_scale_half',E('cast',L('scale_word','fp32'),dt='fp16'),('scale_word',),('scale_local',),decode);mathnode('convert_zero_half',E('cast',L('zero_word','u8'),dt='fp16'),('zero_word',),('zero_local',),decode)
    move('read_packed_word','packed_weight_shared','packed_local',packed['right']['offset'],C(0),4,decode)
    expr=E('bit_and',E('shift_right',L('packed_local','u8',E('floordiv',S('v'),C(2))),E('cast',E('mul',E('mod',S('v'),C(2)),C(4)),dt='u8'),dt='u8'),C(15,'u8'),dt='u8')
    mathnode('extract_unsigned_nibble',expr,('packed_local',),('nibble_word',),nibbles)
    byid={i['id']:i for f in ll['reachable'] for i in f['instructions']};primitives=[]
    for key,op in [('shift_ids','shift_right'),('and_ids','bit_and')]:
        refs=tuple(I.SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(byid[v]['line']),'compile_00/jit_00','static_parse') for v in p['decode'][key])
        primitives.append(I.PrimitiveWork('w4_'+op,op,'i32','fp32','cuda',7,8,'scalar_instruction_equivalent',refs,'28 actual native sites per entered K, normalized across 4 chunks×8 retained source nibbles; no address/control work included','literal K and full fixed decode traversal',C(28*K),0.))
    expected['extract_unsigned_nibble']=replace(expected['extract_unsigned_nibble'],primitive_work=tuple(primitives),types=I.MathTypes('u8','u8','i32 word field; source byte view retained','i32','fp32','unsigned four-bit extraction; compiler constants eliminated'))
    mathnode('nibble_to_half',E('cast',L('nibble_word','u8'),dt='fp16'),('nibble_word',),('nibble_half',),nibbles)
    mathnode('subtract_zero',E('sub',L('nibble_half','fp16'),L('zero_local','fp16'),dt='fp16'),('nibble_half','zero_local'),('centered_half',),nibbles)
    mathnode('scale_weight',E('mul',L('centered_half','fp16'),L('scale_local','fp16'),dt='fp16'),('centered_half','scale_local'),('dequantized_local',),nibbles,S('v'))
    control('decode_nibbles','for',('extract_unsigned_nibble','nibble_to_half','subtract_zero','scale_weight'),'v_domain');move('write_decoded_weights','dequantized_local','weight_shared_1',C(0),dw['left']['offset'],16,decode)
    control('decode_chunks','for',('read_scale','read_zero','round_scale_half','convert_zero_half','read_packed_word','decode_nibbles','write_decoded_weights'),'chunk_domain');sync('decoded_operands_ready')
    move('read_A_fragment','activation_shared_1','A_local',fa['right']['offset'],C(0),8,ads);move('read_B_fragment','weight_shared_1','B_local',fb['right']['offset'],C(0),8,ads)
    expected['matrix_contract']=I.Node('matrix_contract','macro','root',(),expression=I.Expr('gemm','fp32'),buffer_reads=('A_local','B_local','output_local'),buffer_writes=('output_local',),matrix=I.MatrixOperation(16,32,16,False,True,'fp16','fp32','activation NN rows and dequantized transposed N×K weight; exact actual fragment K16 composition'),types=I.MathTypes('fp32','fp32','<4 x float>','tensor_fma','fp16','FP32 accumulation'),work=work(2*16*32*16,'semantic_flops',('kk_domain','ki_domain')))
    control('matrix_K16_loop','for',('read_A_fragment','read_B_fragment','matrix_contract'),'ki_domain');body=('activation_copy_groups','load_packed_weight','metadata_leaders','metadata_ready','decode_chunks','decoded_operands_ready','matrix_K16_loop')
    if K>1:sync('reuse_operands');body=('reuse_operands',)+body
    control('K128_loop','for',body,'kk_domain');mathnode('round_output',E('cast',L('output_local','fp32',S('output_lane')),dt='fp16'),('output_local',),('output_local_cast',),normal+('output_lane_domain',),S('output_lane'));control('round_output_lanes','vector',('round_output',),'output_lane_domain')
    move('store_output','output_local_cast','output',C(0),out['left']['offset'],8,normal)
    native=[i for f in ll['reachable'] for i in f['instructions']];slice_=codec_slice(native)
    ns=I.NativeSupport('fp16_round_pack_csr',tuple(i['id'] for i in slice_),len(slice_),'per native scalar thread invocation in this output conversion phase','c500.native_codec.fp32_proxy/1',('read/save rounding state','set required RN mode','pack result representation','restore rounding state'))
    expected['rounding_support']=I.Node('rounding_support','macro','root',(),buffer_writes=('rounding_state_token',),work=work(len(slice_),'scalar_evaluations',normal),native_support=ns,types=I.MathTypes('i32','i32','native CSR/packed integers','native codec instructions','fp32','explicit positive capacity proxy; not final ISA'))
    control('thread_region','parallel',('initialize_output_lanes','K128_loop','round_output_lanes','store_output','rounding_support'),'threads')
    return expected


def physical_maps(data,p):
    by,t,m,h,ll,r=data;rows=vector_copy_sites(by['compile_input'].payload);xa=next(v for v in rows if v['right'] and v['right']['buffer']=='activation');xd=next(v for v in rows if v['left'] and v['left']['buffer']=='activation_shared');dw=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='weight_shared');fa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='A_local');fb=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='B_local');out=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='output')
    A={};B={};owners={};inverseA={};inverseB={};Kdim=p['k'];N=p['n']
    for tx in range(128):
        for g in range(2):
            env={'bx':0,'by':0,'tx':tx,'i':g,'kk':0};source=int(value(xa['right']['offset'],env,None));dest=int(value(xd['left']['offset'],env,None))
            for lane in range(8):
                rc=divmod(source+lane,Kdim)
                if dest+lane in inverseA or rc in A:raise ValueError('W4 A staging overlaps')
                inverseA[dest+lane]=rc;A[rc]=dest+lane
        for chunk in range(4):
            env={'tx':tx,'chunk':chunk};physical=int(value(dw['left']['offset'],env,None))
            for lane in range(8):
                logical=chunk*1024+tx*8+lane;rc=divmod(logical,128)
                if physical+lane in inverseB or rc in B:raise ValueError('W4 decoded shared weight overlaps')
                B[rc]=physical+lane;inverseB[physical+lane]=rc
                if chunk*8+tx//16!=rc[0] or (chunk*512+tx*4+lane//2)!=(rc[0]*64+rc[1]//2):raise ValueError('W4 packed/scale/zero row association differs')
        env={'bx':0,'by':0,'tx':tx};base=int(value(out['left']['offset'],env,None))
        for lane in range(4):
            rc=divmod(base+lane,N)
            if rc in owners:raise ValueError('W4 output owner overlap')
            owners[rc]=(tx,lane)
    if set(A)!={(rr,kk) for rr in range(16) for kk in range(128)} or set(B)!={(rr,kk) for rr in range(32) for kk in range(128)} or set(owners)!={(rr,cc) for rr in range(16) for cc in range(32)}:raise ValueError('W4 operand/output tile geometry incomplete')
    for ki in range(8):
        ac=Counter();bc=Counter()
        for tx in range(128):
            env={'tx':tx,'ki':ki};ap=int(value(fa['right']['offset'],env,None));bp=int(value(fb['right']['offset'],env,None))
            for lane in range(4):ac[inverseA[ap+lane]]+=1;bc[inverseB[bp+lane]]+=1
        if set(ac)!={(rr,ki*16+kk) for rr in range(16) for kk in range(16)} or set(ac.values())!={2}:raise ValueError('W4 A fragment K16 subset/repeated issue differs')
        if set(bc)!={(rr,ki*16+kk) for rr in range(32) for kk in range(16)} or set(bc.values())!={1}:raise ValueError('W4 B fragment K16 subset/repeated issue differs')
    return A,B,owners


def cpu_witness(ir,data,p):
    A,B,owners=physical_maps(data,p);Kdim=p['k'];N=p['n'];dtype='fp16'
    xf=lambda i:((i*3+5)%17-8)/8
    pf=lambda i:(i*37+11)&255
    sf=lambda i:((i%5)+1)/32
    zf=lambda i:(i*3+2)%16
    class MatrixExecution(Execution):
        def execute(self,key,env):
            if self.nodes[key].matrix:yield(key,dict(env));return
            yield from super().execute(key,env)
    records=[]
    for bx,bycoord in ((0,0),(p['grid'][0]-1,p['grid'][1]-1)):
        ex=MatrixExecution(ir,{'activation':xf,'packed_weight':pf,'weight_scale':sf,'weight_zero':zf})
        def thread(tx):
            for root in ir.stages[0].roots:yield from ex.execute(root,{'tx':tx,'bx':bx,'by':bycoord})
        generators=[thread(tx) for tx in range(128)];barriers=0;matrices=0
        while True:
            waiting=[];finished=0
            for gen in generators:
                try:waiting.append(next(gen))
                except StopIteration:finished+=1
            if finished==128:break
            if finished or len({key for key,env in waiting})!=1:raise ValueError('W4 divergent collective phase')
            node=ex.nodes[waiting[0][0]]
            if node.sync:barriers+=1;continue
            if not node.matrix:raise ValueError('unowned cooperative CPU event')
            if len({(env['kk'],env['ki']) for key,env in waiting})!=1:raise ValueError('matrix K stage divergence')
            kk,ki=waiting[0][1]['kk'],waiting[0][1]['ki'];matrices+=1
            for (rr,cc),(tx,slot) in owners.items():
                env={'tx':tx};acc=ex.mem.read('output_local',(slot,),env)
                for k in range(ki*16,ki*16+16):
                    ap=A[rr,k];bp=B[cc,k]
                    av=ex.mem.read('activation_shared_1',divmod(ap,128),env);bv=ex.mem.read('weight_shared_1',divmod(bp,128),env)
                    acc=quantize(acc+av*bv,'fp32')
                ex.mem.write('output_local',(slot,),acc,env)
        if barriers!=(2 if p['k_tiles']==1 else 3*p['k_tiles']) or matrices!=8*p['k_tiles']:raise ValueError('W4 barrier/MMA repeat count differs')
        for (rr,cc),(tx,slot) in owners.items():
            row=bycoord*16+rr;col=bx*32+cc;acc=0.
            for k in range(Kdim):
                byte=pf(col*(Kdim//2)+k//2);nibble=(byte>>(4*(k%2)))&15;index=col*p['k_tiles']+k//128
                scale=quantize(sf(index),'fp16');zero=quantize(zf(index),'fp16');decoded=quantize(quantize(float(nibble)-zero,'fp16')*scale,'fp16')
                acc=quantize(acc+quantize(xf(row*Kdim+k),'fp16')*decoded,'fp32')
            actual=ex.mem.read('output',(row,col),{'tx':tx})
            if actual!=quantize(acc,'fp16'):raise ValueError('W4 packed/shared/decode/matrix/carry/output mismatch '+str((row,col)))
        if any(key[0] in {'activation','packed_weight','weight_scale','weight_zero'} for key in ex.mem.cells):raise ValueError('W4 public input modified')
        records.append({'CTA':[bx,bycoord],'threads':128,'outputs':512,'barriers':barriers,'K16_operations':matrices})
    return {'status':'pass','records':records,'scope':'all threads, all original K tiles/chunks/nibbles and 512 outputs at two CTA corners; distinct synthetic packed/scale/zero data, half sub/mul then FP32 matrix reference; qualified mathematical MMA, not final ISA numeric emulation'}


def audit(bundle,ir,alignment):
    lines=[];diagnostics=[]
    def check(key,ok,why):
        refs=tuple(I.SourceRef(a.id,a.receipt.sha256,a.role,'independent complete selected fact','compile_00/jit_00') for a in bundle.artifacts if a.role in {'tir','compile_input','llvm','host','inputs','actual_config'})
        lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else 'W4 core','original configuration',why,tuple(n.id for n in ir.nodes),None,'independent typed graph/copy proof and cooperative CPU witness','mapped' if ok else 'conflict','' if ok else why))
        if not ok:diagnostics.append(I.Diagnostic('W4_'+key.upper(),'error',why,(),'blocks static completion'))
    try:
        validate_ir(ir);data,p=model(bundle);by,t,m,h,ll,r=data;bs={b.id:b for b in ir.buffers};ds={d.id:d for d in ir.domains};K=p['k_tiles']
        check('identity',ir.case_id==bundle.identity.case_id and ir.frontend_version==VERSION and ir.schema=='ts-c500.execution-ir/1.3' and ir.fixture_kind=='compiler_extraction' and ir.rule_versions==(RULE,) and tuple(alignment)==ir.alignments and not ir.diagnostics,'original case and rule identity; no fixture masquerading as extraction')
        offsets={v['buffer']:v['byte_offset'] for v in m['shared']};arrays={v['buffer']:v for v in m['private_arrays']};specs={}
        dtype={'float16':'fp16','float32':'fp32','uint8':'u8'}
        for ident,b in t['buffers'].items():
            space='global' if b['scope']=='global' else 'shared' if b['scope'].startswith('shared') else 'private';shape=b['shape'];dt=dtype[b['dtype']];life='';identity='public_input' if ident in {'activation','packed_weight','weight_scale','weight_zero'} else 'public_output' if ident=='output' else 'workspace'
            if ident in arrays:shape=(arrays[ident]['elements'],);life='thread-private logical array, not physical register allocation'
            pointer=next((n.value.id for n in b['node'].value.keywords if n.arg=='data'),ident);offset=C(offsets[pointer]) if pointer in offsets else None
            specs[ident]=(shape,dt,space,identity,offset,life)
        for ident,shape,dt in [('A_local',(4,),'fp16'),('B_local',(4,),'fp16'),('output_local_cast',(4,),'fp16'),('scale_word',(1,),'fp32'),('zero_word',(1,),'u8'),('nibble_word',(1,),'u8'),('nibble_half',(1,),'fp16'),('centered_half',(1,),'fp16'),('rounding_state_token',(1,),'i32')]:specs[ident]=(shape,dt,'private','workspace',None,'')
        ok=set(bs)==set(specs)
        for ident,(shape,dt,space,identity,offset,life) in specs.items():
            want=I.Buffer(ident,'root',space,dt,tuple(C(v) for v in shape),tuple(C(math.prod(shape[i+1:])) for i in range(len(shape))),'row_major logical view; native LLVM GEP graph retained',byte_offset=offset,lifetime=life,identity=identity)
            ok &= ident in bs and scrub(bs[ident])==scrub(want)
        check('all_typed_storage',ok,'all uint8 packed/zero, FP32 scale, FP16 decode/operands and FP32 accumulator roots/shapes/strides/lifetimes and shared offsets; no coerced dense input')
        dims={'threads':('threads','tx',128),'kk_domain':('serial','kk',K),'chunk_domain':('serial','chunk',4),'v_domain':('serial','v',8),'i_domain':('vector','i',2),'output_lane_domain':('vector','output_lane',4),'metadata_lane_domain':('parallel_group','tx',32),'ki_domain':('serial','ki',8)}
        check('domains',set(ds)==set(dims) and all((ds[k].kind,ds[k].iterator,ds[k].extent)==(kind,it,C(n)) and ds[k].scope=='root' and ds[k].active is None for k,(kind,it,n) in dims.items()) and ir.scopes==(I.Scope('root',None,'kernel'),),'metadata subset, decode serial chunks/nibbles, source K128 and native K16 count independently from 128 threads')
        wanted=expected_nodes(data,p,bs,ds);actual={n.id:replace(n,sources=(),semantic_role='') for n in ir.nodes};check('all_execution_fields',actual==wanted,'every math/control/memory/precision/count/native primitive/codec/matrix field and edge accounted; no extra Compute or deleted metadata semantics')
        st=ir.stages[0];check('actual_launch_ABI',len(ir.stages)==1 and st.symbol==m['symbol'] and st.role=='core' and st.device_sha256==by['binary'].receipt.sha256 and st.host_sha256==by['host'].receipt.sha256 and tuple(v.value for v in st.grid)==p['grid'] and tuple(v.value for v in st.block)==(128,1,1) and st.roots==('thread_region',) and [(v.formal,v.actual,v.position) for v in st.bindings]==list(h['bindings']) and all(v.identity==bs[v.actual].identity for v in st.bindings),'actual core/binary/host identity, typed public pointer positions and recorded launch')
        check('dependencies',[(d.id,d.kind,d.source,d.target,d.value,d.loop,d.distance) for d in ir.dependencies]==[('matrix_K16_carry','carry','matrix_contract','matrix_contract',None,'matrix_K16_loop',1),('matrix_K128_carry','carry','matrix_contract','matrix_contract',None,'K128_loop',1)] and not ir.coverage,'inner and outer FP32 accumulation carry with disjoint scalar/decode/matrix ownership')
        parsed=[(f['symbol'],f['parameters'],tuple(f['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in f['instructions']]) for f in ll['reachable']]
        retained=[(f.symbol,f.parameters,f.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in f.instructions]) for f in ir.native_functions]
        check('full_native_graph',parsed==retained and ir.excluded_functions==ll['excluded_functions'],'full typed reachable LLVM SSA/CFG retained, including true half result types and two-pass phi where present')
        arts={a.id:a for a in bundle.artifacts};check('sources',all(s.artifact_id in arts and arts[s.artifact_id].receipt.sha256==s.sha256 for s in source_refs(ir)) and all(n.sources for n in ir.nodes) and all(b.sources for b in ir.buffers),'every execution and storage fact carries selected whole-artifact identity')
        dim_names={'threads':'threadIdx.x','kk_domain':'source_K128','chunk_domain':'native_decode_chunks','v_domain':'source_decode_nibbles','i_domain':'activation_uint4_groups','output_lane_domain':'native_output_half_lanes','metadata_lane_domain':'threadIdx.x','ki_domain':'native_K16'}
        symbols={('bx','i64','root','block'),('by','i64','root','block'),('tx','i64','root','thread'),('kk','i64','root','loop'),('chunk','i64','root','loop'),('v','i64','root','loop'),('i','i64','root','lane'),('output_lane','i64','root','lane'),('ki','i64','root','loop')}
        check('count_dimensions_symbols',all(ds[k].dimension==v for k,v in dim_names.items()) and {(v.id,v.dtype,v.scope,v.role) for v in ir.symbols}==symbols,'all participation dimensions and scope/type identities match actual decomposition')
        resources={v.name:v for v in ir.resources};wanted_resources={}
        for key,val in r.items():
            if type(val) is int:wanted_resources[key]=('per_thread' if key=='registers_per_thread' else 'per_CTA','direct_per_thread' if key=='registers_per_thread' else 'direct_per_cta','direct_record',val,'bytes' if 'bytes' in key else 'count')
        for rec in m['private_arrays']:
            if rec['buffer'] in t['buffers']:wanted_resources['TIR_logical_shape_'+rec['buffer']]=('per_CTA','logical_cta_aggregate','static_parse',str(t['buffers'][rec['buffer']]['shape']),'shape')
        check('resource_basis',set(resources)==set(wanted_resources) and all((resources[k].scope,resources[k].basis,resources[k].fact.origin,resources[k].fact.value,resources[k].fact.unit)==v and not resources[k].model_consumed for k,v in wanted_resources.items()),'direct physical-resource records stay separate from source logical per-CTA fragment shapes')
        links={v.id:v for v in ir.alignments};decode_json=json.loads(json.dumps(p['decode']))
        memory={'metadata_participants':32,'decoder_threads':128,'chunks_per_K':4,'nibbles_per_chunk':8,'group_size':128,'activation_global_bytes_per_K':4096,'packed_global_bytes_per_K':2048,'scale_global_bytes_per_K':128,'zero_global_bytes_per_K':32,'decoded_weight_shared_bytes_per_K':8192,'scale_shared_issued_bytes_per_K':2048,'zero_shared_issued_bytes_per_K':512,'A_fragment_issued_bytes_per_K':8192,'B_fragment_issued_bytes_per_K':8192,'barrier_rounds':2 if K==1 else 3*K}
        check('cross_layer_coverage',set(links)=={'W4_native_decode','W4_mathematical_storage_execution','W4_native_memory_sync','canonical_native_projection'} and links['W4_native_decode'].relation=='expanded' and json.loads(links['W4_native_decode'].proof)==decode_json and set(links['W4_native_decode'].nodes)=={'extract_unsigned_nibble','nibble_to_half','subtract_zero','scale_weight','decode_chunks'} and links['W4_native_memory_sync'].relation=='lowered' and json.loads(links['W4_native_memory_sync'].proof)==memory and set(links['W4_native_memory_sync'].nodes)=={n.id for n in ir.nodes},'complete quantization/decode ownership, metadata/fragment repetition, true barrier counts and native constant elimination map onto one execution graph')
        if not diagnostics:result=cpu_witness(ir,data,p);check('cooperative_CPU',result['status']=='pass',json.dumps(result,sort_keys=True))
    except Exception as error:check('reparse_or_proof',False,type(error).__name__+': '+str(error))
    return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed' if diagnostics else 'pass','independent-w4a16/1','does not call extractor/Assembly/Builder; separate expected typed fields, actual C layout and independent quantization/MMA CPU reference',tuple(lines),tuple(diagnostics),'closed original shapes/group-size and native compiler grammar; full synthetic decode/metadata/shared/matrix/carry/output path, no device ISA or original-input/timing proof'))
