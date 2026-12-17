"""Independent vector-address bijections and staged physical-region proof.

Does not call the plan generator. Symbolic CTA/K coefficients and every local
thread/vector offset are checked directly against archived MACA and typed IR.
"""
import ast
import hashlib
import itertools
import json
import math
import re
from .gemm_cache_audit import _eval,OPS
from ..execution_ir.schema import encode
RULE='c500.gemm.tile-cache/2'


def raw_addresses(source,tensor,vector):
    token=(tensor+'[')if vector=='scalar'else('*(%s*)(%s + '%(vector,tensor))
    result=[];start=0;left,right=('[',']')if vector=='scalar'else('(',')')
    while True:
        loc=source.find(token,start)
        if loc<0:break
        begin=loc+len(token);depth=0
        for end in range(begin,len(source)):
            ch=source[end]
            if ch==left:depth+=1
            elif ch==right:
                if depth==0:break
                depth-=1
        else:raise ValueError('unclosed source address')
        expr=source[begin:end]
        for name,alias in [('blockIdx.x','bx'),('blockIdx.y','by'),('blockIdx.z','bz'),('threadIdx.x','tx')]:expr=expr.replace('(int)'+name,alias)
        result.append(ast.parse(expr.strip(),mode='eval').body);start=end+1
    return result


def affine(node,axes):
    if isinstance(node,ast.Name)and node.id in axes:return {a:int(a==node.id)for a in axes},ast.Constant(0)
    if not {n.id for n in ast.walk(node)if isinstance(n,ast.Name)}.intersection(axes):return {a:0 for a in axes},node
    if isinstance(node,ast.BinOp)and isinstance(node.op,(ast.Add,ast.Sub)):
        a,x=affine(node.left,axes);b,y=affine(node.right,axes);sign=1 if isinstance(node.op,ast.Add)else-1
        return {k:a[k]+sign*b[k]for k in axes},ast.BinOp(x,node.op,y)
    if isinstance(node,ast.BinOp)and isinstance(node.op,ast.Mult):
        for f,r in ((node.left,node.right),(node.right,node.left)):
            if isinstance(f,ast.Constant)and type(f.value)is int:
                a,x=affine(r,axes);return {k:v*f.value for k,v in a.items()},ast.BinOp(f,ast.Mult(),x)
    raise ValueError('unproved nonlinear CTA/K mapping')


def ir_ast(e):
    if e['op']=='const'and type(e['value'])is int:return ast.Constant(e['value'])
    if e['op']=='symbol':return ast.Name(e['symbol'],ast.Load())
    types={'add':ast.Add,'sub':ast.Sub,'mul':ast.Mult,'shift_right':ast.RShift,'bit_and':ast.BitAnd,'floordiv':ast.FloorDiv,'mod':ast.Mod}
    if e['op']not in types or len(e['args'])!=2:raise ValueError('unsupported IR address')
    return ast.BinOp(ir_ast(e['args'][0]),types[e['op']](),ir_ast(e['args'][1]))


def audit_cache_sources(source,ir,plan):
    pin=hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if plan['schema']!=RULE or plan['source_ir_sha256']!=pin or not plan['original_only']or plan['numeric_cost_changes']:raise ValueError('plan identity/domain')
    bs={b.id:b for b in ir.buffers};nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains}
    shapes={n:[v.value for v in b.shape]for n,b in bs.items()};strides={n:[v.value for v in b.strides]for n,b in bs.items()}
    grid=[v.value for v in ir.stages[0].grid];block=[v.value for v in ir.stages[0].block]
    if plan['grid']!=grid or plan['block']!=block:raise ValueError('launch mismatch')
    bounds={k:int(n)for k,n in re.findall(r'for \(int (\w+) = 0; \1 < (\d+); \+\+\1\)',source)}
    if f'__launch_bounds__({block[0]}, 1)'not in source:raise ValueError('thread bound missing')
    full=source.count('if (((bool)1 & (bool)1))');ifs=len(re.findall(r'\bif\s*\(',source))
    # Descriptor: site,tensor,key,tile,source occurrence,local domain,vector,
    # coefficients(bx/by/bz/K),constant origin,repetitions.
    desc=[];family=plan['family']
    if family=='dense':
        if ir.stages[0].symbol!='_gemm_main_kernel'or ifs!=2 or full!=2:raise ValueError('dense predicates')
        m,k=shapes['a'];n,kb=shapes['b'];bm,bk=shapes['a_shared_1'];bn,bk2=shapes['b_shared_1'];kt=k//bk;counter=domains[nodes['k_loop'].domain].iterator
        if shapes['c']!=[m,n]or kb!=k or bk2!=bk or grid!=[n//bn,m//bm,1]or m%bm or n%bn or k%bk:raise ValueError('dense domain')
        desc=[('load_matrix_a','a',['by','k_loop'],[bm,bk],0,'i_1','uint4',{'bx':0,'by':bm*k,'bz':0,counter:bk},0,kt),('load_matrix_b','b',['bx','k_loop'],[bn,bk],0,None,'uint4',{'bx':bn*k,'by':0,'bz':0,counter:bk},0,kt),('store_matrix','c',['by','bx'],[bm,bn],0,'i_2','uint2',{'bx':bn,'by':bm*n,'bz':0,counter:0},0,1)]
    elif family=='bmm':
        if ir.stages[0].symbol!='_bmm_main_kernel'or ifs:raise ValueError('BMM predicates')
        z,m,k=shapes['a'];zb,kb,n=shapes['b'];bm,bk=shapes['a_smem_1'];bk2,bn=shapes['b_smem_1'];kt=k//bk;counter=domains[nodes['k_loop'].domain].iterator
        if shapes['c']!=[z,m,n]or zb!=z or kb!=k or bk2!=bk or grid!=[n//bn,m//bm,z]or m%bm or n%bn or k%bk:raise ValueError('BMM domain')
        for phase,occ in [('initial',0),('next',1)]:
            for t,axis,tile,local in [('a','by',[1,bm,bk],'i_1'if phase=='initial'else'i_3'),('b','bx',[1,bk,bn],'i_2'if phase=='initial'else'i_4')]:
                kstep=bk if t=='a'else bk*n
                coeff={'bx':bn if t=='b'else 0,'by':bm*k if t=='a'else 0,'bz':m*k if t=='a'else k*n,counter:kstep if phase=='next'else 0}
                desc.append(('load_matrix_'+t+'_'+phase,t,['bz',axis]+(['k_loop']if phase=='next'else[]),tile,occ,local,'uint4',coeff,kstep if phase=='next'else 0,kt-1 if phase=='next'else 1))
        desc.append(('store_matrix','c',['bz','by','bx'],[1,bm,bn],0,'i_5','uint2',{'bx':bn,'by':bm*n,'bz':m*n,counter:0},0,1))
        if domains[nodes['k_loop'].domain].extent.value!=kt-1:raise ValueError('BMM preload/main/final K domain')
    elif family=='w4':
        if ifs!=2 or full!=1 or source.count('if (((int)threadIdx.x) < 32)')!=1:raise ValueError('W4 leader/full masks')
        m,k=shapes['activation'];n,pk=shapes['packed_weight'];bm,bk=shapes['activation_shared_1'];bn,kd=shapes['weight_shared_1'];kt=k//bk;counter=domains[nodes['K128_loop'].domain].iterator
        if(m%bm or n%bn or k%bk or pk*2!=k or(bm,bn,bk,kd)!=(16,32,128,128)or grid!=[n//bn,m//bm,1]or shapes['weight_scale']!=[n,kt]or shapes['weight_zero']!=[n,kt]or shapes['output']!=[m,n]):raise ValueError('W4 physical domain')
        desc=[('load_activation','activation',['by','K128_loop'],[bm,bk],0,'i','uint4',{'bx':0,'by':bm*k,'bz':0,counter:bk},0,kt),('load_packed_weight','packed_weight',['bx','K128_loop'],[bn,bk//2],0,None,'uint4',{'bx':bn*pk,'by':0,'bz':0,counter:bk//2},0,kt)]
        for t in ('weight_scale','weight_zero'):desc.append(('load_'+t,t,['bx','K128_loop'],[bn,1],0,None,'scalar',{'bx':bn*kt,'by':0,'bz':0,counter:1},0,kt))
        desc.append(('store_output','output',['by','bx'],[bm,bn],0,None,'uint2',{'bx':bn,'by':bm*n,'bz':0,counter:0},0,1))
    else:raise ValueError('unknown cache family')
    if plan['k_tiles']!=kt or set(plan['accesses'])!={d[0]for d in desc}:raise ValueError('missing global sites or K')
    proof=[];axes=('bx','by','bz',counter)
    limits={'bx':grid[0],'by':grid[1],'bz':grid[2],counter:kt-1 if family=='bmm'else kt}
    for ident,t,key,tile,occ,local,vector,coeff,origin,reps in desc:
        s=plan['accesses'][ident];node=nodes[ident];addr=node.destination_address if ident.startswith('store_')else node.address
        phase='output'if ident.startswith('store_')else'initial'if ident.endswith('_initial')else'next'if ident.endswith('_next')else'loop'
        if s['phase']!=phase:raise ValueError('cache phase provenance changed')
        expected_dtype={'activation':'fp16','packed_weight':'u8','weight_scale':'fp32','weight_zero':'u8','output':'fp16'}.get(t)
        if expected_dtype and bs[t].storage_dtype!=expected_dtype:raise ValueError('storage dtype mismatch')
        width={'fp16':2,'bf16':2,'u8':1,'fp32':4}.get(bs[t].storage_dtype)
        if width is None or bs[t].alias_of is not None or bs[t].space!='global'or strides[t]!=[math.prod(shapes[t][i+1:])for i in range(len(shapes[t]))]:raise ValueError('storage identity/stride')
        if '__restrict__ '+t not in source:raise ValueError('distinct source storage contract')
        if s['tensor']!=t or s['work_axes']!=key or s['tile_shape']!=tile or s['valid_shape']!=tile or s['tensor_shape']!=shapes[t]or s['element_bytes']!=width or s['repetitions']!=reps or s['access_id']!=ident:raise ValueError('cache map changed')
        if s['transaction_bytes']!=math.prod(tile)*width or s['allocation_bytes']!=s['transaction_bytes']:raise ValueError('transaction/allocation tuning')
        if s['address']!=encode(addr)or addr.mask.op!='const'or addr.mask.value is not True:raise ValueError('IR address/full mask changed')
        expressions=raw_addresses(source,t,vector)
        if len(expressions)!=(2 if family=='bmm'and t in('a','b')else 1):raise ValueError('source global site coverage')
        expr=expressions[occ];actual,residual=affine(expr,axes);ircoeff,irresidual=affine(ir_ast(encode(addr.byte_offset)),axes)
        for axis in axes:
            if limits[axis]>1 and(actual[axis]!=coeff[axis]or ircoeff[axis]!=actual[axis]*width):raise ValueError('symbolic source/IR CTA/K projection disagreement')
        # Source grammar below has literal, independent local vector loops.
        nt=32 if t in('weight_scale','weight_zero')else block[0]
        nl=bounds[local]if local else 1
        enum=[{'iterator':domains[d].iterator,'extent':domains[d].extent.value}for d in node.work.domains if domains[d].kind!='serial']
        if s['enumeration_domains']!=enum or math.prod(e['extent']for e in enum)!=nt*nl:raise ValueError('participating lane/vector domains')
        veclen=1 if vector=='scalar'else(16 if vector=='uint4'else 8)//width
        offsets=[]
        for tx in range(nt):
            for v in range(nl):
                env={a:0 for a in axes};env['tx']=tx
                if local:env[local]=v
                raw=_eval(residual,env);raw_ir=_eval(irresidual,env)
                if raw_ir!=width*raw:raise ValueError('local IR/MACA byte offsets disagree')
                offsets.extend(raw-origin+j for j in range(veclen))
        expected={sum(v*st for v,st in zip(coord,strides[t]))for coord in itertools.product(*(range(v)for v in tile))}
        if len(offsets)!=len(set(offsets))or set(offsets)!=expected:raise ValueError('source local address bijection failed')
        if node.work.actual_executions.value*node.work.per_invocation.value!=len(offsets)*width*reps:raise ValueError('issued requests not conserved')
        proof.append({'site':ident,'tensor':t,'work_axes':key,'source_coefficients':actual,'physical_stage_K_origin':origin,
            'local_elements':len(offsets),'element_bytes':width,'repetitions':reps,'source_expression':ast.unparse(expr),'full_tile_bijection':True})
    return {'status':'pass','schema':RULE,'family':family,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'source_ir_sha256':pin,'sites':proof,
        'BMM_phase_disjointness':'initial keys of rank2 denote K0; next rank3 keys denote i+1 in1..Ktiles-1; no overlap, no tensor splitting'if family=='bmm'else None,
        'physical_cacheline_or_actual_hit_certification':False}


def audit_cache_program(original, candidate, plan):
    from tilesight import program_to_snapshot
    old = json.loads(json.dumps(program_to_snapshot(original)))
    new = json.loads(json.dumps(program_to_snapshot(candidate)))
    old_sites = {s.path: s.op for s in original.op_sites()}
    new_sites = {s.path: s.op for s in candidate.op_sites()}
    if set(old_sites) != set(new_sites):
        raise ValueError('operation paths changed')
    from dataclasses import replace
    from tilesight.modeling.program.contract import Load, Store, Sequence, Loop
    seen = set()
    for path, op in new_sites.items():
        if isinstance(op, (Load, Store)) and 'global' in (op.source, op.destination):
            s = plan['accesses'][op.op_id]; a = op.access
            if a is None or a.tensor != s['tensor'] or list(a.index_map.work_axes) != s['work_axes'] or list(a.tile_shape) != s['tile_shape'] or list(a.effective_shape) != s['valid_shape'] or list(a.tensor_shape) != s['tensor_shape'] or a.element_bytes != s['element_bytes'] or a.executed_bytes != s['transaction_bytes'] or a.effective_allocation_bytes != s['allocation_bytes'] or a.access_id != s['access_id']:
                raise ValueError('Program TileAccess differs from audited plan')
            seen.add(op.op_id)
        elif getattr(op, 'access', None) != getattr(old_sites[path], 'access', None):
            raise ValueError('non-global access changed')
    if seen != set(plan['accesses']):
        raise ValueError('cache sites incomplete')
    def strip(node):
        if isinstance(node, (Load, Store)) and node.op_id in seen:
            original_bytes = next(op.bytes for op in old_sites.values() if op.op_id == node.op_id)
            return replace(node, access=None, bytes=original_bytes)
        if isinstance(node, Sequence):
            return replace(node, children=tuple(strip(c) for c in node.children))
        if isinstance(node, Loop):
            return replace(node, body=strip(node.body), prologue=strip(node.prologue), epilogue=strip(node.epilogue))
        return node
    launch = candidate.launches[0]; meta = dict(launch.metadata)
    if meta.pop('cache_channel', None) != RULE:
        raise ValueError('missing explicit cache opt-in')
    stripped = replace(candidate, launches=(replace(launch, body=strip(launch.body), metadata=meta),))
    if json.loads(json.dumps(program_to_snapshot(stripped))) != old:
        raise ValueError('non-cache Program semantics changed')
    return {'status': 'pass', 'sites': sorted(seen), 'whole_program_unchanged_after_removing_access_and_opt_in': True,
            'source_audit_required_separately': True, 'numeric_cost_changes': False}
