"""Independent matrix physical-copy and bounded contraction reference audit."""
import math
from ..execution_ir.schema import Expr
from .parsers.maca_expressions import copy_accesses
from .cpu_memory_audit import Memory,value,quantize

def check_matrix(ir,t,m,source):
    buffers={b.id:b for b in ir.buffers};nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains}
    matrix=next(n for n in ir.nodes if n.matrix);mat=matrix.matrix
    globals_=[k for k,b in t['buffers'].items() if b['scope']=='global'];ga,gb,gc=globals_;K=t['buffers'][ga]['shape'][1]
    copies=copy_accesses(source);ca=next(r for r in copies if r['right'] and r['right']['buffer']==ga);cb=next(r for r in copies if r['right'] and r['right']['buffer']==gb)
    sa=next(r for r in copies if r['left'] and r['left']['buffer']=='a_shared');sb=next(r for r in copies if r['left'] and r['left']['buffer']=='b_shared')
    fa=next(r for r in copies if r['left'] and r['left']['buffer']=='A_local');fb=next(r for r in copies if r['left'] and r['left']['buffer']=='B_local');out=next(r for r in copies if r['left'] and r['left']['buffer']==gc)
    loadA,loadB,readA,readB,store=[nodes[id] for id in ('load_matrix_a','load_matrix_b','shared_fragment_a','shared_fragment_b','store_matrix')]
    pairs=[(loadA,ca['right'],sa['left']),(loadB,cb['right'],sb['left']),(readA,fa['right'],fa['left']),(readB,fb['right'],fb['left']),(store,out['right'],out['left'])]
    lower_to_tir={kw.value.id:ident for ident,b in t['buffers'].items() for kw in b['node'].value.keywords if kw.arg=='data'}
    def endpoint_contract(node,original,destination,env):
        for actual,record in ((node.address,original),(node.destination_address,destination)):
            want=lower_to_tir.get(record['buffer'],record['buffer'])
            if actual.buffer!=want or actual.space!=buffers[want].space:raise ValueError('matrix copy endpoint changed '+node.id)
            size=2 if buffers[want].storage_dtype in {'fp16','bf16'} else 4
            # Exact canonical expression equality proves every bx/by/kk value,
            # rather than inferring an arbitrary nonlinear expression from corners.
            offset=record['offset'];literal_size=Expr('const','i64',value=size)
            indices_expected=(offset,) if len(buffers[want].shape)==1 else (Expr('floordiv','i64',(offset,buffers[want].shape[1])),Expr('mod','i64',(offset,buffers[want].shape[1])))
            if actual.byte_offset!=Expr('mul','i64',(offset,literal_size)) or actual.indices!=indices_expected or actual.mask!=Expr('const','bool',value=True):raise ValueError('matrix full-domain symbolic copy mismatch '+node.id)
            expected=value(offset,env,None)
            indices=tuple(value(x,env,None) for x in actual.indices)
            if value(actual.byte_offset,env,None)!=size*expected or sum(i*s.value for i,s in zip(indices,buffers[want].strides))!=expected or not value(actual.mask,env,None):raise ValueError('matrix physical index/mask changed '+node.id)
        if node.work.per_invocation.value!=original['bytes']:raise ValueError('matrix vector copy byte count changed')
    threads=m['threads'];groups={x['variable']:x['extent'] for x in m['loops']};ki_count=groups['ki']
    for tx in range(threads):
        for kk in (0,domains['k_tiles'].extent.value-1):
            for bx,by in ((0,0),(ir.stages[0].grid[0].value-1,ir.stages[0].grid[1].value-1)):
                common={'tx':tx,'kk':kk,'bx':bx,'by':by,'ki':0,'i_1':0,'j':0,'i_2':0}
                for group in range(groups['i_1']):endpoint_contract(loadA,ca['right'],sa['left'],{**common,'i_1':group})
                endpoint_contract(loadB,cb['right'],sb['left'],common)
                for ki in range(ki_count):
                    endpoint_contract(readA,fa['right'],fa['left'],{**common,'ki':ki})
                    for group in range(groups['j']):endpoint_contract(readB,fb['right'],fb['left'],{**common,'ki':ki,'j':group})
                for group in range(groups['i_2']):endpoint_contract(store,out['right'],out['left'],{**common,'i_2':group})
    # Issued traffic is counted per source K tile, not collapsed to logical B.
    issuedA=readA.work.per_invocation.value*threads*ki_count;issuedB=readB.work.per_invocation.value*threads*ki_count*groups['j']
    if issuedA!=mat.m*(mat.k*ki_count)*2 or issuedB!=mat.n*(mat.k*ki_count)*2*4:raise ValueError('native A/B issued repetition or sub-K domain mismatch')
    factoryA=lambda index:((index//K*3+index%K*5)%11-5)/4
    factoryB=lambda index:((index//K*7+index%K*3)%13-6)/4
    mem=Memory(ir,{ga:factoryA,gb:factoryB});common={'bx':0,'by':0,'tx':0,'kk':0,'ki':0,'i_1':0,'j':0,'i_2':0,'output_lane':0,'zero_lane':0}
    # Output layout is independently derived from actual CXX stores and c_local
    # float4 input addressing, not a guessed lane layout object.
    output_map={}
    for tx in range(threads):
        for group in range(groups['i_2']):
            start=value(out['left']['offset'],{**common,'tx':tx,'i_2':group},None)
            for lane in range(4):
                row,col=divmod(start+lane,t['buffers'][gc]['shape'][1]);key=(row,col)
                if key in output_map:raise ValueError('matrix source output layout overlaps')
                output_map[key]=(tx,group*4+lane)
    if len(output_map)!=mat.m*mat.n:raise ValueError('matrix source output coverage incomplete')
    zero=nodes['zero_acc']
    for row_col,(tx,slot) in output_map.items():
        env={**common,'tx':tx,'zero_lane':slot}
        if zero.expression.op!='const' or zero.expression.value!=0:raise ValueError('matrix initialization changed')
        dst=zero.destination_address;mem.write(dst.buffer,tuple(value(x,env,mem) for x in dst.indices),value(zero.expression,env,mem),env)
    for kk in range(2):
        inverseA={};inverseB={}
        for tx in range(threads):
            for group in range(groups['i_1']):
                env={**common,'tx':tx,'kk':kk,'i_1':group};mem.move(loadA,env)
                gbase=value(ca['right']['offset'],env,None);sbase=value(sa['left']['offset'],env,None)
                for lane in range(ca['right']['bytes']//2):inverseA[sbase+lane]=gbase+lane
            env={**common,'tx':tx,'kk':kk};mem.move(loadB,env)
            gbase=value(cb['right']['offset'],env,None);sbase=value(sb['left']['offset'],env,None)
            for lane in range(cb['right']['bytes']//2):inverseB[sbase+lane]=gbase+lane
        if len(inverseA)!=mat.m*mat.k*ki_count or len(inverseB)!=mat.n*mat.k*ki_count:raise ValueError('cooperative shared copy is not bijective')
        for ki in range(ki_count):
            a_values={};b_values={};repeatsB={}
            for tx in range(threads):
                env={**common,'tx':tx,'kk':kk,'ki':ki};mem.move(readA,env)
                physical=value(fa['right']['offset'],env,None)
                for lane in range(fa['right']['bytes']//2):
                    gindex=inverseA[physical+lane];row,col=divmod(gindex,K);observed=mem.read(readA.destination_address.buffer,(lane,),env)
                    if observed!=quantize(factoryA(gindex),buffers[ga].storage_dtype):raise ValueError('A fragment value/copy mismatch')
                    a_values[row,col]=observed
                for group in range(groups['j']):
                    env={**env,'j':group};mem.move(readB,env);physical=value(fb['right']['offset'],env,None);target=value(fb['left']['offset'],env,None)
                    for lane in range(fb['right']['bytes']//2):
                        gindex=inverseB[physical+lane];row,col=divmod(gindex,K);observed=mem.read(readB.destination_address.buffer,(target+lane,),env)
                        if observed!=quantize(factoryB(gindex),buffers[gb].storage_dtype):raise ValueError('B fragment value/copy mismatch')
                        b_values[row,col]=observed;repeatsB[gindex]=repeatsB.get(gindex,0)+1
            columns={col for row,col in a_values}
            if columns!={kk*mat.k*ki_count+ki*mat.k+j for j in range(mat.k)} or {col for row,col in b_values}!=columns:raise ValueError('actual fragments do not compose the declared MMA K subset')
            if any(n!=4 for n in repeatsB.values()):raise ValueError('B repeated issued reads collapsed or duplicated')
            for (row,col),(tx,slot) in output_map.items():
                env={**common,'tx':tx};v=mem.read(matrix.buffer_reads[2],(slot,),env)
                for k in sorted(columns):v=quantize(v+a_values[row,k]*b_values[col,k],'fp32')
                mem.write(matrix.buffer_writes[0],(slot,),v,env)
    rounding=nodes['round_matrix']
    for tx in range(threads):
        for group in range(groups['i_2']):
            env={**common,'tx':tx,'i_2':group}
            for lane in range(4):
                local={**env,'output_lane':lane};dest=rounding.destination_address
                mem.write(dest.buffer,tuple(value(a,local,mem) for a in dest.indices),value(rounding.expression,local,mem),local)
            mem.move(store,env)
    for (row,col),owner in output_map.items():
        reference=sum(factoryA(row*K+k)*factoryB(col*K+k) for k in range(mat.k*ki_count*2))
        if mem.read(gc,(row,col),common)!=quantize(reference,buffers[gc].storage_dtype):raise ValueError('physical-copy/MMA/carry/output reference mismatch '+str((row,col)))
    return {'status':'pass','static_CTA_threads':threads,'bounded_K_tiles':2,'output_elements_checked':len(output_map),'shared_issued_bytes_per_K':{'A':issuedA,'B':issuedB},'B_repetition':4,'scope':'actual global/shared/private copies, source store layout and FP32 dense contraction macro; exact binary-rational values; no final ISA, device FMA corner or original-input proof'}
