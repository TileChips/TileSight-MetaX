"""Grouped original-input binding plan. No runtime or timing inputs.

Compiled conditions remain in the original IR. Hash-pinned archived input
configuration resolves gate/padding and expert coordinates in a separate plan.
"""
import hashlib,json,math
from ..execution_ir.schema import encode
from .grouped_contract import model
RULE='c500.grouped.bound-input/1'


def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def make_plan(bundle,ir,case_definition,case_sha256):
    data,facts=model(bundle);by,t,m,h,ll,r=data
    params=case_definition['semantic_parameters'];sizes=params['batch_sizes_values'];offsets=params['batch_offsets_values'];padded=params['batch_padded_offsets_values']
    if sizes!=[256]*16 or offsets!=list(range(0,4096,256))or padded!=offsets or params.get('transpose_a')or params.get('transpose_b'):raise ValueError('only proved original uniform full128-row domain admitted')
    if len(ir.stages)!=1 or ir.stages[0].symbol!='_grouped_gemm_main_kernel'or [x.value for x in ir.stages[0].grid]!=[1536,1,1]or[x.value for x in ir.stages[0].block]!=[128,1,1]:raise ValueError('Grouped original launch required')
    bs={b.id:b for b in ir.buffers};nodes={n.id:n for n in ir.nodes}
    for view,public in [('A','public_a'),('B','public_b')]:
        if bs[view].alias_of!=public or bs[view].byte_offset.value!=0 or bs[view].shape!=bs[public].shape:raise ValueError('public/kernel storage alias not proved')
    dt=bs['A'].storage_dtype
    if dt not in ('fp16','bf16')or bs['B'].storage_dtype!=dt or bs['C'].storage_dtype!=dt:raise ValueError('Grouped precision')
    prefix=[0]
    for size in sizes:prefix.append(prefix[-1]+math.ceil(size/128))
    routes=[];order=[]
    for bx in range(1536):
        mtile=bx//32;n=bx%32;active=mtile<prefix[-1]
        if active:
            lo,hi=0,15
            for _ in range(4):
                mid=(lo+hi)//2
                if prefix[mid+1]<=mtile:lo=mid+1
                else:hi=mid
            expert=lo;local=(mtile-prefix[expert]);start=offsets[expert]+local*128
            if not(0<=expert<16 and 0<=local<2 and 0<=start<=3968 and min(128,sizes[expert]-local*128)==128):raise ValueError('source row predicates not full')
            coord=[expert,local,n]
        else:coord=[(bx-1024)//32,2,n];expert=None;start=None
        order.append(coord);routes.append({'bx':bx,'active':active,'logical_coordinate':coord,'expert':expert,'m_start':start})
    if len({tuple(c)for c in order})!=1536 or sum(v['active']for v in routes)!=1024:raise ValueError('not a launch permutation')
    # The search macro's two entry-block instructions precede the active
    # branch; move their existing demands, do not charge new proxy work.
    fn=ir.native_functions[0];ins={i.source.locator:i for i in fn.instructions};split=[]
    for w in nodes['search_native_work'].primitive_work:
        if w.denominator!=1 or w.numerator!=len(w.source_instructions):raise ValueError('unsupported weighted search owner')
        common=[s for s in w.source_instructions if ins[s.locator].block==fn.blocks[0]]
        conditional=[s for s in w.source_instructions if s not in common]
        split.append({'op_class':w.op_class,'original_count_per_CTA':w.numerator*128,
            'common_count_per_CTA':len(common)*128,'conditional_count_per_CTA':len(conditional)*128,
            'common_sources':encode(tuple(common)),'conditional_sources':encode(tuple(conditional))})
    if {v['op_class']:v['common_count_per_CTA']for v in split if v['common_count_per_CTA']}!={'native_icmp':128,'native_lshr':128}:raise ValueError('gate predicate ownership changed')
    false_ops=['invalid_offset_zero','invalid_size_zero','prefetch_B0_zero','prefetch_B0_zero_store','prefetch_B_next_zero','prefetch_B_next_zero_store','load_A_0_zero','load_A_0_zero_store','load_A_1_zero','load_A_1_zero_store']
    access={}
    for ident,tensor,key,tile,width,issued,allocation,physical in [
        ('read_prefix_size','batch_sizes',['prefix_loop'],[1],4,512,4,'word g;128 duplicate lane requests'),
        ('load_group_offset','batch_offsets',['expert'],[1],4,512,4,'word expert;128 duplicate lane requests'),
        ('load_group_size','batch_sizes',['expert'],[1],4,512,4,'same word as prefix_loop g=expert'),
        ('prefetch_B0','public_b',['expert','n'],[1,32,128],2,8192,8192,'B[expert,0:32,n*128:n*128+128]'),
        ('prefetch_B_next','public_b',['expert','n','pipeline_main_loop'],[1,32,128],2,8192,8192,'B[expert,(k+1)*32:(k+2)*32,n*128:n*128+128]'),
        ('load_A_0','public_a',['expert','m','pipeline_main_loop'],[128,32],2,8192,8192,'A[expert*256+m*128: +128,k*32: +32]'),
        ('load_A_1','public_a',['expert','m'],[128,32],2,8192,8192,'A[expert*256+m*128: +128,4064:4096]'),
        ('store_output','C',['expert','m','n'],[128,128],2,32768,32768,'C[expert*256+m*128: +128,n*128: +128]')]:
        node=nodes[ident];address=node.destination_address if ident=='store_output'else node.address
        access[ident]={'tensor':tensor,'work_axes':key,'tile_shape':tile,'valid_shape':tile,'tensor_shape':[v.value for v in bs[tensor].shape],
            'element_bytes':float(width),'transaction_bytes':float(issued),'allocation_bytes':float(allocation),'access_id':ident,
            'source_address':encode(address),'physical_region':physical,
            'issued_byte_scope':'source lane-issued conservative traffic; not a physical coalescing/transaction measurement'if issued!=math.prod(tile)*width else'unique vector tile issued bytes'}
    return {'schema':RULE,'case':ir.case_id,'source_ir_sha256':digest(encode(ir)),'compiled_source_sha256':by['compile_input'].receipt.sha256,
        'case_definition_sha256':case_sha256,'input_parameters':params,'physical_grid':[1536,1,1],'threads':128,'dtype':dt,
        'logical_axes':[['expert',16],['m',3],['n',32]],'logical_order':order,'routes':routes,'active_CTAs':1024,'inactive_CTAs':512,
        'false_ops':false_ops,'native_gate_split':split,'accesses':access,'matrix_FLOPs':137438953472,
        'limits':['original input configuration only','inactive logical expert/m2 coordinates are labels; no guarded accesses consume them','source issued lane traffic retained for metadata; no coalescer certification','numeric capacities, residency and B2slot pipeline remain unchanged']}
