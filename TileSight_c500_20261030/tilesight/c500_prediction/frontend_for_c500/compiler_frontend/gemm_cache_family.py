"""Source-derived dense, staged BMM and W4 cache plans, v2.

Only existing full-tile domains are admitted. No measured runtime, hit rate or
old prediction is accepted. Grouped data-dependent routing is not guessed.
"""
import hashlib
import json
import math
from ..execution_ir.schema import encode
from .gemm_cache import constant

RULE='c500.gemm.tile-cache/2'
WIDTH={'fp16':2,'bf16':2,'fp32':4,'u8':1}


def digest(ir):
    return hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def make_cache_plan(ir):
    if len(ir.stages)!=1:raise ValueError('single core stage required')
    bs={b.id:b for b in ir.buffers};ns={n.id:n for n in ir.nodes};ds={d.id:d for d in ir.domains}
    symbol=ir.stages[0].symbol;grid=[v.value for v in ir.stages[0].grid];block=[v.value for v in ir.stages[0].block]
    def shape(name):
        b=bs[name];s=[constant(v)for v in b.shape]
        if b.alias_of is not None or [constant(v)for v in b.strides]!=[math.prod(s[i+1:])for i in range(len(s))]:
            raise ValueError('dense, distinct storage required')
        return s
    defs=[]
    if symbol=='_gemm_main_kernel':
        family='dense';a=shape('a');b=shape('b');c=shape('c');bm,bk=shape('a_shared_1');bn,bk2=shape('b_shared_1')
        m,k=a;n,k2=b;kt=constant(ds[ns['k_loop'].domain].extent)
        if c!=[m,n]or k!=k2 or bk!=bk2 or k!=kt*bk or m%bm or n%bn or grid!=[n//bn,m//bm,1]or block!=[256,1,1]:raise ValueError('dense geometry')
        if len({bs[x].storage_dtype for x in ('a','b','c')})!=1 or bs['a'].storage_dtype not in ('fp16','bf16'):raise ValueError('dense dtype')
        defs=[('load_matrix_a','a',['by','k_loop'],[bm,bk],kt,'loop'),('load_matrix_b','b',['bx','k_loop'],[bn,bk],kt,'loop'),('store_matrix','c',['by','bx'],[bm,bn],1,'output')]
    elif symbol=='_bmm_main_kernel':
        family='bmm';z,m,k=shape('a');zb,kb,n=shape('b');zc,mc,nc=shape('c');bm,bk=shape('a_smem_1');bk2,bn=shape('b_smem_1')
        body=constant(ds[ns['k_loop'].domain].extent);kt=body+1
        if (z,m,n,k,bk)!=(zb,mc,nc,kb,bk2)or zc!=z or k!=kt*bk or m%bm or n%bn or grid!=[n//bn,m//bm,z]or block!=[256,1,1]:raise ValueError('BMM geometry')
        if len({bs[x].storage_dtype for x in ('a','b','c')})!=1 or bs['a'].storage_dtype not in ('fp16','bf16'):raise ValueError('BMM dtype')
        for phase,reps in [('initial',1),('next',body)]:
            for t,tile,axis in [('a',[1,bm,bk],'by'),('b',[1,bk,bn],'bx')]:
                defs.append(('load_matrix_'+t+'_'+phase,t,['bz',axis]+(['k_loop']if phase=='next'else[]),tile,reps,phase))
        defs.append(('store_matrix','c',['bz','by','bx'],[1,bm,bn],1,'output'))
    elif symbol=='main_kernel'and 'packed_weight'in bs:
        family='w4';m,k=shape('activation');n,packed_k=shape('packed_weight');mo,no=shape('output');bm,bk=shape('activation_shared_1');bn,decoded_k=shape('weight_shared_1');pk=shape('packed_weight_shared');kt=constant(ds[ns['K128_loop'].domain].extent)
        if (m,n,k)!=(mo,no,packed_k*2)or(bm,bn,bk,decoded_k)!=(16,32,128,128)or pk!=[bn,bk//2]or k!=kt*bk or grid!=[n//bn,m//bm,1]or block!=[128,1,1]or m%bm or n%bn:raise ValueError('W4 geometry')
        if shape('weight_scale')!=[n,kt]or shape('weight_zero')!=[n,kt]:raise ValueError('W4 metadata shape')
        expected={'activation':'fp16','packed_weight':'u8','weight_scale':'fp32','weight_zero':'u8','output':'fp16'}
        if any(bs[t].storage_dtype!=dt for t,dt in expected.items()):raise ValueError('W4 byte types')
        defs=[('load_activation','activation',['by','K128_loop'],[bm,bk],kt,'loop'),('load_packed_weight','packed_weight',['bx','K128_loop'],[bn,bk//2],kt,'loop'),('load_weight_scale','weight_scale',['bx','K128_loop'],[bn,1],kt,'loop'),('load_weight_zero','weight_zero',['bx','K128_loop'],[bn,1],kt,'loop'),('store_output','output',['by','bx'],[bm,bn],1,'output')]
    else:raise ValueError('unsupported cache domain: data-dependent Grouped routing needs concrete/proved group identity')
    entries={}
    for ident,tensor,axes,tile,reps,phase in defs:
        node=ns[ident];addr=node.destination_address if phase=='output'else node.address;b=bs[tensor];width=WIDTH[b.storage_dtype]
        if addr.buffer!=tensor or addr.space!='global'or addr.mask.op!='const'or addr.mask.value is not True or node.condition is not None:raise ValueError('full source access required')
        w=node.work
        if w.unit!='bytes'or w.incorporated_domains or constant(w.actual_executions)!=math.prod(constant(ds[d].extent)for d in w.domains):raise ValueError('source issued domains')
        issued=constant(w.actual_executions)*constant(w.per_invocation)
        if issued!=math.prod(tile)*width*reps:raise ValueError('per-tile issued byte mismatch')
        local=[{'iterator':ds[d].iterator,'extent':constant(ds[d].extent)}for d in w.domains if ds[d].kind not in ('serial',)]
        entries[ident]={'tensor':tensor,'work_axes':axes,'tile_shape':tile,'valid_shape':tile,'tensor_shape':shape(tensor),'element_bytes':float(width),'transaction_bytes':float(math.prod(tile)*width),'allocation_bytes':float(math.prod(tile)*width),'access_id':ident,'phase':phase,'repetitions':reps,'enumeration_domains':local,'address':encode(addr),'sources':encode(node.sources)}
    return {'schema':RULE,'case':ir.case_id,'family':family,'source_ir_sha256':digest(ir),'grid':grid,'block':block,'k_tiles':kt,'accesses':entries,'original_only':True,'numeric_cost_changes':False,'identity_encoding':'BMM initial rank2 is K0; next rank3 loop i is physicalK i+1; disjoint exact regions, same tensor','scope':'tile-atomic logical bytes; unchanged declared scheduling/cache model assumptions'}
