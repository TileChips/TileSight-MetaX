"""Independent critical-fact audits for canonical prefix/search/matrix structure.

Uses source syntax/SSA and CPU memory semantics, never extract/models/build.
"""
import ast
import math
import re
from collections import Counter
from .parsers.static import call,literal,name
from .cpu_memory_audit import check_scan,check_arg,value
from .matrix_memory_audit import check_matrix
import hashlib,json,struct
from dataclasses import fields,is_dataclass
# Bounded CPU checks are pure in exact IR + independent source arguments.
# Cache only successful results; any changed IR or source gets a new key.
_BOUNDED_CACHE={}
_BOUNDED_CACHE_CONTEXT=None
_BOUNDED_CACHE_STATS={'hits':0,'misses':0}
def configure_bounded_cache(code_pin):
    """One in-memory immutable code epoch; no disk/cache success imports."""
    global _BOUNDED_CACHE_CONTEXT
    if not isinstance(code_pin,str) or not re.fullmatch(r'[0-9a-f]{64}',code_pin):raise ValueError('exact source dependency SHA256 required')
    if _BOUNDED_CACHE_CONTEXT!=code_pin:
        _BOUNDED_CACHE.clear();_BOUNDED_CACHE_STATS.update(hits=0,misses=0);_BOUNDED_CACHE_CONTEXT=code_pin
    return bounded_cache_stats()
def bounded_cache_stats():return {'code_dependency_pin':_BOUNDED_CACHE_CONTEXT,'entries':len(_BOUNDED_CACHE),**_BOUNDED_CACHE_STATS,'scope':'same process only: exact IR/input arguments/function identity and fixed dependency-code epoch; structural evidence/Program/export gates are never cached'}
def _canonical_input(value):
    # Include complete inputs and exact types/floatbits/AST attributes. Object
    # addresses in repr are not evidence identities. Unsupported opaque values
    # bypass reuse, rather than guessing semantic equality from repr.
    if value is None or type(value) in (str,bool,int):return [type(value).__name__,value]
    if type(value) is float:return ['float64_bits',struct.pack('>d',value).hex()]
    if isinstance(value,ast.AST):return ['python_AST',ast.dump(value,include_attributes=True)]
    if type(value) in (tuple,list):return [type(value).__name__,[_canonical_input(v) for v in value]]
    if type(value) is dict:return ['ordered_dict',[[_canonical_input(k),_canonical_input(v)] for k,v in value.items()]]
    if is_dataclass(value) and not isinstance(value,type):return [type(value).__module__,type(value).__qualname__,[[f.name,_canonical_input(getattr(value,f.name))] for f in fields(value)]]
    raise TypeError('opaque bounded-value input cannot reuse an acceptance')
def bounded(function,ir,*args):
    from copy import deepcopy
    if _BOUNDED_CACHE_CONTEXT is None:
        _BOUNDED_CACHE_STATS['misses']+=1
        return function(ir,*args)
    try:source_args=json.dumps(_canonical_input(args),ensure_ascii=False,separators=(',',':'))
    except TypeError:
        _BOUNDED_CACHE_STATS['misses']+=1
        return function(ir,*args)
    key=(_BOUNDED_CACHE_CONTEXT,function.__module__,function.__qualname__,function,hashlib.sha256((ir.to_json()+source_args).encode()).hexdigest())
    if key in _BOUNDED_CACHE:
        _BOUNDED_CACHE_STATS['hits']+=1;return deepcopy(_BOUNDED_CACHE[key])
    _BOUNDED_CACHE_STATS['misses']+=1;result=function(ir,*args)
    if isinstance(result,dict) and result.get('status')=='pass':
        if len(_BOUNDED_CACHE)>=32:_BOUNDED_CACHE.pop(next(iter(_BOUNDED_CACHE)))
        _BOUNDED_CACHE[key]=deepcopy(result)
    return result




def check_codec(native,ir):
    # Independent forward slice, separate from frontend codec_slice helper.
    known={i['result'] for i in native if i['opcode']=='fptrunc'};ids=[]
    for ins in native:
        control=any(c in {'llvm.mxc.gethwreg','llvm.mxc.sethwreg'} for c in ins['callees'])
        packed=ins['opcode'] in {'bitcast','zext','trunc','shl','lshr','or','and','insertelement','extractelement'} and any(x in known for x in ins['operands'])
        if control or packed:
            ids.append(ins['id'])
            if ins['result']:known.add(ins['result'])
    nodes=[n for n in ir.nodes if n.native_support and n.native_support.kind=='fp16_round_pack_csr']
    if not ids:
        if nodes:raise ValueError('unsupported extra conversion support work')
        return {'native_support_sites':0}
    if len(nodes)!=1 or nodes[0].native_support.instruction_ids!=tuple(ids) or nodes[0].native_support.nominal_work!=len(ids) or nodes[0].work.per_invocation.value!=len(ids):raise ValueError('codec/native support coverage or count differs')
    # Save/set/restore relationship is retained, not silently discarded as
    # representation. The target must restore each saved value once.
    saved=[i['result'] for i in native if 'llvm.mxc.gethwreg' in i['callees']]
    restored=[i for i in native if 'llvm.mxc.sethwreg' in i['callees'] and any(s in i['operands'] for s in saved)]
    sets=[i for i in native if 'llvm.mxc.sethwreg' in i['callees']]
    if len(restored)!=len(saved) or len(sets)!=2*len(saved):raise ValueError('native rounding state save/set/restore mismatch')
    return {'native_support_sites':len(ids),'saved':len(saved),'sets':len(sets),'restores':len(restored)}


def check_bf16_codec(native,ir,expected_lanes):
    """Independent closed proof of the observed BF16 scalar RN/NaN/pack slice.

    The expected lane count comes from the archived MACA FP32 accumulator
    array. It is intentionally unrelated to CTA thread count or a fixed vector
    width. Each source scalar must follow its own NaN select, RNE adjustment,
    high-word extraction, and exactly one 16-bit slot in one packed output.
    """
    producers={i.get('result'):i for i in native if i.get('result')}
    users={}
    for i in native:
        for operand in i.get('operands',()):users.setdefault(operand,[]).append(i)
    roots=[i for i in native if i.get('opcode')=='fcmp' and 'uno float' in i.get('text','')]
    if not isinstance(expected_lanes,int) or expected_lanes<=0 or expected_lanes%4 or len(roots)!=expected_lanes:
        raise ValueError('BF16 output conversion root count differs from archived FP32 accumulator lanes')
    selected={};root_values=[];store_slots={}
    allowed={'select','bitcast','lshr','and','add','zext','shl','or'}
    def depends(value,target,seen=None):
        if value==target:return True
        seen=set() if seen is None else seen
        if value in seen:return False
        seen.add(value);node=producers.get(value)
        return bool(node and any(depends(x,target,seen) for x in node.get('operands',())))
    for root in roots:
        if len(root.get('operands',()))!=1:raise ValueError('BF16 NaN test must consume one accumulator scalar')
        scalar=root['operands'][0];extract=producers.get(scalar)
        if not extract or extract.get('opcode')!='extractelement' or '<4 x float>' not in extract.get('representation_type',''):
            raise ValueError('BF16 conversion scalar is not extracted from an FP32 vector accumulator')
        vector=producers.get(extract.get('operands',())[0]) if extract.get('operands') else None
        if not vector or 'llvm.mxc.mma.f32.16x16x2bf16' not in vector.get('callees',()):
            raise ValueError('BF16 output lane is not extracted from the final target FP32 MMA accumulator result')
        if scalar in root_values:raise ValueError('BF16 conversion repeats one accumulator lane')
        root_values.append(scalar);selected[extract['id']]=extract;selected[root['id']]=root
        select=[u for u in users.get(root.get('result'),()) if u.get('opcode')=='select' and u.get('result')]
        if len(select)!=1 or not re.search(r'float 0x7FFFE00000000000, float %'+re.escape(scalar)+r'(?:\D|$)',select[0].get('text','')):
            raise ValueError('BF16 NaN canonicalization must select the archived canonical NaN or original FP32 value')
        select_node=select[0];selected[select_node['id']]=select_node
        bitcasts=[u for u in users.get(select_node['result'],()) if u.get('opcode')=='bitcast' and 'float' in u.get('text','') and 'i32' in u.get('text','')]
        if len(bitcasts)!=1:raise ValueError('BF16 conversion must bitcast selected FP32 to i32 once')
        bitcast=bitcasts[0];selected[bitcast['id']]=bitcast
        shifts=[u for u in users.get(bitcast['result'],()) if u.get('opcode')=='lshr' and re.search(r',\s*16(?:\D|$)',u.get('text',''))]
        biases=[u for u in users.get(bitcast['result'],()) if u.get('opcode')=='add' and re.search(r',\s*32767(?:\D|$)',u.get('text',''))]
        if len(shifts)!=1 or len(biases)!=1:raise ValueError('BF16 RNE must derive retained parity and add the 32767 rounding bias')
        shift=shifts[0];bias=biases[0];selected[shift['id']]=shift;selected[bias['id']]=bias
        parity=[u for u in users.get(shift.get('result'),()) if u.get('opcode')=='and' and re.search(r',\s*1(?:\D|$)',u.get('text',''))]
        if len(parity)!=1:raise ValueError('BF16 RNE ties-to-even parity bit is missing or ambiguous')
        selected[parity[0]['id']]=parity[0]
        rounded=[u for u in users.get(bias.get('result'),()) if u.get('opcode')=='add' and parity[0].get('result') in u.get('operands',())]
        if len(rounded)!=1:raise ValueError('BF16 RNE parity correction is not added to the bias result')
        selected[rounded[0]['id']]=rounded[0]
        high=[u for u in users.get(rounded[0].get('result'),()) if
              ((u.get('opcode')=='lshr' and re.search(r',\s*16(?:\D|$)',u.get('text',''))) or
               (u.get('opcode')=='and' and re.search(r',\s*-65536(?:\D|$)',u.get('text',''))))]
        if len(high)!=1:raise ValueError('BF16 high-word extraction is missing or ambiguous')
        selected[high[0]['id']]=high[0]
        base=0 if high[0]['opcode']=='lshr' else 16
        # Complete the allowed RNE/pack component exactly as the frontend does;
        # this ID set is then compared with the separately produced IR macro.
        seen=set();todo=[root.get('result')];component=[]
        while todo:
            value=todo.pop()
            if value in seen:continue
            seen.add(value)
            for user in users.get(value,()):
                if user.get('opcode') not in allowed:continue
                selected[user['id']]=user;component.append(user)
                if user.get('result'):todo.append(user['result'])
        ops={x.get('opcode') for x in component};texts=' '.join(x.get('text','') for x in component)
        if not {'select','bitcast','lshr','and','add','zext','or'}<=ops or '32767' not in texts or '0x7FFFE00000000000' not in texts:
            raise ValueError('BF16 conversion slice omits NaN, RNE, high-word, or pack operations')
        # Follow only pack operations from the rounded high word to its final
        # store and record its 16-bit position. A lane may appear once only.
        queue=[(high[0].get('result'),base)];visited=set();hits=[]
        while queue:
            value,offset=queue.pop(0);state=(value,offset)
            if state in visited:continue
            visited.add(state)
            for user in users.get(value,()):
                op=user.get('opcode')
                if op=='store':
                    if 'store i64' in user.get('text',''):hits.append((user['id'],offset))
                    continue
                if op not in {'zext','shl','or'} or not user.get('result'):continue
                delta=0
                if op=='shl':
                    match=re.search(r',\s*(\d+)(?:\D|$)',user.get('text',''))
                    if not match:raise ValueError('BF16 pack shift amount is unknown')
                    delta=int(match.group(1))
                queue.append((user['result'],offset+delta))
        if len(hits)!=1 or hits[0][1] not in {0,16,32,48}:
            raise ValueError('BF16 scalar must reach exactly one packed store slot')
        store_slots.setdefault(hits[0][0],[]).append(hits[0][1])
    if len(store_slots)!=expected_lanes//4 or any(sorted(v)!=[0,16,32,48] for v in store_slots.values()):
        raise ValueError('BF16 packed output must contain every 16-bit lane exactly once per 64-bit store')
    native_mma=[i for i in native if 'llvm.mxc.mma.f32.16x16x2bf16' in i.get('callees',())]
    if not native_mma:
        raise ValueError('BF16 output roots are not sourced from the target FP32 accumulator MMA result')
    order={i['id']:n for n,i in enumerate(native)}
    ids=tuple(i['id'] for i in sorted(selected.values(),key=lambda x:order[x['id']]))
    nodes=[n for n in ir.nodes if n.native_support and n.native_support.kind=='bf16_rn_round_pack']
    if len(nodes)!=1 or nodes[0].native_support.instruction_ids!=ids or nodes[0].native_support.nominal_work!=len(ids) or nodes[0].work.per_invocation.value!=len(ids):
        raise ValueError('BF16 native codec support node does not map the independently reconstructed SSA slice')
    return {'scalar_roots':len(roots),'packed_stores':len(store_slots),'support_sites':len(ids),'slot_positions':{k:sorted(v) for k,v in store_slots.items()}}


def inventory(ir,expected):
    return {n.id for n in ir.nodes if n.kind in {'read','write','math','sync','macro'}}==set(expected)


def require_work(nodes,spec):
    for key,entry in spec.items():
        amount,unit,domains=entry[:3];incorporated=entry[3] if len(entry)>3 else ()
        n=nodes.get(key)
        if not n or not n.work or n.work.unit!=unit or n.work.per_invocation.value!=amount or set(n.work.domains)!=set(domains) or set(n.work.incorporated_domains)!=set(incorporated):return False
    return True


def audit_scan(t,m,ll,ir,check):
    nodes={n.id:n for n in ir.nodes};doms={d.id:d for d in ir.domains};bufs={b.id:b for b in ir.buffers};allids=tuple(nodes)
    updates=[st for st in t['stores'] if isinstance(st.value,ast.BinOp) and isinstance(st.value.op,ast.Add) and isinstance(st.value.left,ast.Subscript) and name(st.targets[0].value)==name(st.value.left.value)]
    update=updates[0];acc=name(update.targets[0].value);private=name(update.value.right.value)
    loops=sorted([l for l in t['loops'] if l['kind']=='range' and l['line']<update.lineno<=l['end_line']],key=lambda x:x['line']);tiles,width=[l['extent'] for l in loops]
    prefix=nodes.get('prefix_update');copy=nodes.get('prefix_copy');tile=nodes.get('tile_loop');inner=nodes.get('prefix_loop')
    native=[i for f in ll['reachable'] for i in f['instructions']];adds=[i for i in native if i['opcode']=='fadd']
    source_out=next(name(st.targets[0].value) for st in t['stores'] if isinstance(st.value,ast.Subscript) and name(st.value.value)==acc and name(st.targets[0].value)!=acc)
    check('prefix_value_store',bool(prefix and copy and prefix.expression.op=='add' and prefix.expression.dtype=='fp32' and tuple(x.buffer for x in prefix.expression.args)==(acc,private) and prefix.buffer_writes==(acc,) and copy.address.buffer==acc and copy.destination_address.buffer==source_out and copy.destination_address.indices[0].op=='symbol' and copy.destination_address.indices[0].symbol==doms[inner.domain].iterator),('tir','compile_input','llvm'),('every ordered prefix value and destination',allids,'independent source accumulator update and out[j]=acc, explicit typed copy'))
    check('prefix_serial_native',bool(tile and inner and doms[tile.domain].extent.value==tiles and doms[inner.domain].extent.value==width==len(adds) and inner.children==(prefix.id,copy.id) and all(adds[j-1]['result'] in adds[j]['operands'] for j in range(1,len(adds)))),('tir','llvm'),('serial depth and LLVM expansion',allids,'source tiles/prefix extents and dependent optimized FADD chain'))
    carried={(d.source,d.target,d.loop,d.distance) for d in ir.dependencies if d.kind=='carry'}
    check('prefix_and_tile_carry',bool(prefix and (prefix.id,prefix.id,inner.id,1) in carried and (prefix.id,'tile_phi',tile.id,1) in carried and any(i['opcode']=='phi' and adds[-1]['result'] in i['operands'] for i in native)),('tir','llvm'),('two distinct recurrences',allids,'prefix recurrence plus cross-tile phi, not just dependency count'))
    check('scan_participation',bool(prefix and set(prefix.work.domains)=={tile.domain,inner.domain,'threads'} and doms['threads'].extent.value==m['threads']==width and copy.work.per_invocation.value==4 and set(copy.work.domains)==set(prefix.work.domains)),('compile_input','llvm'),('repeated full prefix per thread',allids,'all source threads, scalar count once, explicit copy bytes'))
    expected_exec=('global_to_shared','shared_ready','shared_to_private','promote_tile','prefix_update','prefix_copy','round_output','round_to_shared','rounding_support','output_ready','shared_to_global','init_carry')
    check('scan_canonical_inventory',inventory(ir,expected_exec),('tir','compile_input','llvm'),('bounded supported canonical source phases',allids,'no extra unproven executable leaf; source ordered copy/cast/prefix/output and native support exactly once'))
    check('scan_phase_order',nodes['tile_loop'].children==('tile_phi','global_to_shared','shared_ready','shared_to_private','promote_vector','prefix_loop','thread0_output','output_ready','shared_to_global'),('compile_input',),('barrier and phase order',allids,'source tile copy, barrier, prefix, leader output, barrier, global store'))
    expected_domains={'threads':m['threads'],'tiles':tiles,'prefix':width,'phase_lanes':width}
    check('scan_source_counts',set(doms)==set(expected_domains) and all(doms[k].extent.value==v for k,v in expected_domains.items()) and require_work(nodes,{
      'global_to_shared':(2,'bytes',('threads','tiles')),'shared_to_global':(2,'bytes',('threads','tiles')),
      'shared_to_private':(2*width,'bytes',('threads','tiles')),'round_to_shared':(2*width,'bytes',('tiles',)),
      'promote_tile':(1,'scalar_evaluations',('threads','tiles','phase_lanes')),'round_output':(1,'scalar_evaluations',('tiles','phase_lanes')),
      'prefix_update':(1,'scalar_evaluations',('threads','tiles','prefix')),'prefix_copy':(4,'bytes',('threads','tiles','prefix')),
      'shared_ready':(1,'barrier_rounds',('tiles',)),'output_ready':(1,'barrier_rounds',('tiles',))}),('tir','compile_input','llvm'),('all source phase units and domains',allids,'source byte widths, scalar lanes, serial bounds and two collective rounds independently separated'))
    leader=nodes.get('thread0_output')
    check('scan_output_leader',bool(leader and leader.condition.op=='eq' and leader.condition.args[0].op=='symbol' and leader.condition.args[0].symbol=='tx' and leader.condition.args[1].value==0),('compile_input',),('real single output participant',allids,'actual source threadIdx.x==0 guard, not an unproved participating thread count'))
    promote=nodes.get('promote_tile');rounding=nodes.get('round_output');read=nodes.get('shared_to_private');write=nodes.get('round_to_shared')
    check('scan_conversion_boundaries',bool(promote and rounding and read and write and promote.expression.op=='cast' and promote.expression.args[0].dtype=='fp16' and promote.expression.dtype=='fp32' and bufs[promote.destination_address.buffer].space=='private' and rounding.expression.op=='cast' and rounding.expression.args[0].dtype=='fp32' and rounding.expression.dtype=='fp16' and bufs[rounding.destination_address.buffer].space=='private' and write.address.buffer==rounding.destination_address.buffer and write.destination_address.space=='shared' and read.work.per_invocation.value==width*2 and write.work.per_invocation.value==width*2 and set(read.work.domains)=={'tiles','threads'} and set(write.work.domains)=={'tiles'}),('tir','compile_input','llvm'),('cast and priced memory boundaries',allids,'full tile repeated reads, private casts, explicit leader shared write; no Compute-internal shared traffic assumption'))
    try:
        codec=check_codec(native,ir);codec_node=next(n for n in ir.nodes if n.native_support);codec_ok=set(codec_node.work.domains)=={'tiles'} and nodes['thread0_output'].children[-1]==codec_node.id
    except (ValueError,StopIteration,KeyError) as error:codec={'error':str(error)};codec_ok=False
    check('scan_codec',codec_ok,('llvm','compile_input'),('native rounding support',allids,str(codec)))
    x,y=[k for k,b in t['buffers'].items() if b['scope']=='global']
    try:receipt=bounded(check_scan,ir,x,y,t['buffers'][x]['shape'][1],width);ok=True
    except (ValueError,KeyError,IndexError,TypeError) as error:receipt={'error':str(error)};ok=False
    check('bounded_scan_memory_semantics',ok,('tir','compile_input','llvm'),('real copy/shared/prefix/carry/output CPU path',allids,str(receipt)))


def audit_arg(t,m,ll,ir,by,check):
    nodes={n.id:n for n in ir.nodes};allids=tuple(nodes);domains={d.id:d for d in ir.domains};native=[i for f in ll['reachable'] for i in f['instructions']]
    global_x=next(k for k,b in t['buffers'].items() if b['scope']=='global' and b['dtype']=='float16');global_y=next(k for k,b in t['buffers'].items() if b['scope']=='global' and b['dtype']=='int64');width=t['buffers'][global_x]['shape'][1]
    source_reduce=next(n for n in t['calls'] if call(n,'reduce'));frag=name(source_reduce.args[0].args[0].value)
    source_cast=next(st for st in t['stores'] if call(st.value,'Cast') and literal(st.value.args[0])=='float32');fp=name(source_cast.targets[0].value)
    copy_unchanged=any(call(n,'copy') and name(n.args[0].args[0].value)==fp and name(n.args[1].args[0].value)==frag for n in t['calls'])
    clean=[st for st in t['stores'] if name(st.targets[0].value)==fp and call(st.value,'if_then_else') and call(st.value.args[0],'isnan')]
    max_identity=copy_unchanged and len(clean)==1 and call(clean[0].value.args[1],'float32') and literal(clean[0].value.args[1].args[0])=='-inf'
    check('arg_source_value_domain',max_identity,('tir','compile_input','llvm'),('untransformed maximum source domain',allids,'direct x_f32 to reduction fragment and NaN -inf; negated-min requires explicit input/output transforms, never inferred from max intrinsic'))
    whiles=[n for n in ir.nodes if n.kind=='while'];breaks=[n for n in ir.nodes if n.kind=='break']
    check('arg_search_control',len(whiles)==len(breaks)==2 and all(domains[n.domain].extent.value==width and n.condition.op=='lt' for n in whiles) and {nodes[label+'_compare'].expression.op for label in ('nan_search','match_search')}=={'isnan','eq'},('tir','compile_input','llvm'),('two first-hit searches with unknown actual work',allids,'finite source bounds, true predicates and Break, no input-derived actual iteration count'))
    conditions_ok=all(n.condition.op=='lt' and len(n.condition.args)==2 and n.condition.args[0].op=='symbol' and n.condition.args[0].symbol==domains[n.domain].iterator and n.condition.args[1].op=='const' and n.condition.args[1].value==width for n in whiles)
    leader=nodes.get('output_leader')
    conditions_ok &= bool(leader and leader.condition.op=='eq' and leader.condition.args[0].op=='symbol' and leader.condition.args[0].symbol=='tx' and leader.condition.args[1].op=='const' and leader.condition.args[1].value==0)
    check('arg_exact_control_guards',conditions_ok,('tir','compile_input','llvm'),('source loop and leader predicates',allids,'both loops compare their actual induction to full source width; output exactly thread0, not inferred from bounded first-hit samples'))
    lane=nodes.get('lane_identity_support');lane_sites=tuple(i['id'] for i in native if any(c in {'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'} for c in i['callees']))
    check('arg_lane_identity_coverage',bool(lane and lane.native_support and lane.native_support.instruction_ids==lane_sites and lane.native_support.nominal_work==len(lane_sites)==lane.work.per_invocation.value and set(lane.work.domains)=={'threads'}),('llvm',),('native lane identity support',allids,'each retained mbcnt site once per actual participating thread, no masked zero or duplicate support'))
    buffer={b.id:b for b in ir.buffers};store=nodes.get('workspace_store');read=nodes.get('workspace_peer_load');workspace=buffer.get('workspace')
    code_offsets={d['buffer']:d['byte_offset'] for d in m['shared']}
    check('arg_workspace',bool(workspace and workspace.alias_of=='shared_buf' and workspace.byte_offset.value==code_offsets['workspace']==code_offsets['shared_buf'] and store and read and store.destination_address.buffer=='workspace' and store.destination_address.indices[0].op=='symbol' and store.destination_address.indices[0].symbol=='tx' and read.address.buffer=='workspace' and read.address.indices[0].op=='bit_xor' and read.address.indices[0].args[1].value==m['threads']//2 and set(store.work.domains)==set(read.work.domains)=={'threads'} and store.work.per_invocation.value==read.work.per_invocation.value==4),('compile_input','llvm'),('true shared alias store/load and XOR peer',allids,'every thread writes local maximum, shared barrier, tx XOR64 load, no dropped workspace'))
    calls=[i for i in native if any(c in {'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'} for c in i['callees'])];exchanges=[n for n in ir.nodes if n.exchange]
    expected_controls=[32,16]+[int(re.search(r'i32 (-?\d+), i32 15, i32 (?:15|5|10), i1 false',i['text'])[1]) for i in calls if 'llvm.mxc.update.shfl.i32' in i['callees']]
    ids_order=[n for n in exchanges if n.id.startswith('exchange_')];ids_order.sort(key=lambda n:int(n.id.split('_')[-1]))
    controls_ok=len(calls)==len(exchanges)==7 and [n.exchange.control for n in ids_order]==expected_controls
    controls_ok &= all(n.exchange.group_width==64 and n.sync.kind=='shuffle' and n.work.unit=='exchange_rounds' and n.work.per_invocation.value==1 for n in exchanges)
    controls_ok &= nodes['exchange_4'].exchange.old_buffer==nodes['exchange_3'].buffer_writes[0] and nodes['exchange_4'].exchange.source_buffer!=nodes['exchange_3'].buffer_writes[0]
    header_ok=all(k in by for k in ('tl_common_header','tl_reduce_header')) and all(x in by['tl_common_header'].payload for x in ('0x104','0x114','0x128','0x0b1','0x04e')) and 'red_buf[(threadIdx.x - thread_offset) ^ offset]' in by['tl_reduce_header'].payload
    check('arg_target_exchange',controls_ok and header_ok,('compile_input','llvm'),('seven typed target exchanges / six XOR rounds',allids,'DPP controls and old/source routing independently compared with LLVM and hash-pinned archived helper'))
    expected_domains={'threads':m['threads'],'input_groups':next(l['extent'] for l in m['loops'] if l['variable']=='i'),'cast_groups':next(l['extent'] for l in m['loops'] if l['variable']=='i_1'),'cast_lanes':next(a['elements'] for a in m['private_arrays'] if a['buffer']=='shared_buf_local_cast_1'),'sanitize_groups':next(l['extent'] for l in m['loops'] if l['variable']=='i_2'),'fragment_load_groups':next(l['extent'] for l in m['loops'] if l['variable']=='i_3'),'local_reduce':next(l['extent'] for l in m['loops'] if l['variable']=='rv'),'nan_search_bound':width,'match_search_bound':width}
    check('arg_domain_extents',set(domains)==set(expected_domains) and all(domains[k].extent.value==n for k,n in expected_domains.items()),('tir','compile_input'),('all source serial/vector/thread domains',allids,'actual source group/array/loop extents, no count guessing'))
    expected_exec=['input_ready','read_arg_shared','cast_arg','write_arg_fp32','cast_ready','nan_search_load','nan_search_compare','nan_search_assign','nan_search_init','search_nan_done','sanitize_nan','reduction_ready','load_fragment','init_extreme','private_max','private_reduce_done','extreme_ready','match_search_load','match_search_compare','match_search_assign','match_search_init','choose_first_nan_or_hit','store_index','load_arg','read_sanitize','write_sanitize','helper_workspace_entry','workspace_store','helper_workspace_ready','workspace_peer_load','helper_crosswarp_max','helper_identity_max','lane_identity_support']
    expected_exec += ['exchange_'+str(i) for i in range(len(calls))]+['helper_lane_max_'+str(i) for i in (0,1,2,4,5,6)]
    check('arg_canonical_inventory',inventory(ir,expected_exec),('tir','compile_input','llvm'),('expanded helper and search owner inventory',allids,'source phases plus each retained target exchange/max/lane-id covered once, no second helper macro'))
    spec={'load_arg':(16,'bytes',('threads','input_groups')),'read_arg_shared':(8,'bytes',('threads','cast_groups')),
          'cast_arg':(1,'scalar_evaluations',('threads','cast_groups','cast_lanes')),'write_arg_fp32':(16,'bytes',('threads','cast_groups')),
          'read_sanitize':(4,'bytes',('threads','sanitize_groups')),'write_sanitize':(4,'bytes',('threads','sanitize_groups')),
          'sanitize_nan':(1,'scalar_evaluations',('threads','sanitize_groups')),'load_fragment':(16,'bytes',('threads','fragment_load_groups')),
          'private_max':(1,'scalar_evaluations',('threads','local_reduce')),'store_index':(8,'bytes',())}
    for label in ('nan_search','match_search'):
        for suffix,amount,unit in [('load',4,'bytes'),('compare',1,'scalar_evaluations'),('assign',1,'scalar_evaluations')]:spec[label+'_'+suffix]=(amount,unit,('threads',label+'_bound'))
    check('arg_source_units',require_work(nodes,spec) and all(set(n.work.domains)==set() for n in ir.nodes if n.sync and n.sync.kind=='barrier'),('tir','compile_input','llvm'),('expanded source memory and math units',allids,'native vector lengths, source serial/vector domains and single collective counts, no dedup of issued reads'))
    from ..execution_ir.schema import Unknown
    check('arg_dynamic_counts_unknown',all(isinstance(n.work.actual_executions,Unknown) for n in ir.nodes if n.work and any(d.endswith('_bound') for d in n.work.domains)),('tir','llvm'),('true path unknown',allids,'load and compute counts inside early-break all remain unknown'))
    helper_max=[n for n in ir.nodes if n.kind=='math' and n.id.startswith('helper_')]
    target_max=[i for i in native if 'llvm.maxnum.f32' in i['callees']]
    local=nodes['local_reduce_loop'];local_count=domains[local.domain].extent.value
    check('arg_reduce_counts',len(helper_max)==len(target_max)-local_count==8 and all(set(n.work.domains)=={'threads'} and n.work.per_invocation.value==1 and n.expression.op=='max' for n in helper_max),('compile_input','llvm'),('native private and collective max work',allids,'32 per-thread private max, eight helper max sites; no macro plus expansion duplicate'))
    try:
        receipt=bounded(check_arg,ir,global_x,global_y,width);ok=True
    except (ValueError,KeyError,IndexError,TypeError) as error:receipt={'error':str(error)};ok=False
    check('bounded_arg_memory_semantics',ok,('tir','compile_input','llvm'),('real input/shared/workspace/shuffle/conditional/output CPU path',allids,str(receipt)))


def audit_matrix(t,m,ll,ir,source,check):
    nodes={n.id:n for n in ir.nodes};allids=tuple(nodes);native=[i for f in ll['reachable'] for i in f['instructions']]
    gemm=next(c for c in t['calls'] if call(c,'gemm'));M,N,K=map(literal,gemm.args[5:8]);macro=next((n for n in ir.nodes if n.matrix),None);domains={d.id:d for d in ir.domains}
    public=[b for b in t['buffers'].values() if b['scope']=='global']
    dtype_map={'float16':'fp16','bfloat16':'bf16'}
    storage_dtype=dtype_map.get(public[0]['dtype']) if public else None
    ki=next(l['extent'] for l in m['loops'] if l['variable']=='ki')
    mma_symbol={'fp16':'llvm.mxc.mma.f32.16x16x16f16','bf16':'llvm.mxc.mma.f32.16x16x2bf16'}.get(storage_dtype)
    mma=[i for i in native if mma_symbol and mma_symbol in i['callees']]
    any_mma=[i for i in native if any(c.startswith('llvm.mxc.mma.f32.') for c in i['callees'])]
    good=bool(macro and storage_dtype and len(public)==3 and all(dtype_map.get(b['dtype'])==storage_dtype for b in public)
        and (macro.matrix.m,macro.matrix.n,macro.matrix.k)==(M,N,K//ki)
        and macro.matrix.transpose_a==literal(gemm.args[3].args[0]) and macro.matrix.transpose_b==literal(gemm.args[4].args[0])
        and macro.matrix.compute_dtype==storage_dtype and macro.matrix.accumulation_dtype=='fp32'
        and set(macro.work.domains)=={'k_tiles','mma_k'} and macro.work.per_invocation.value==2*M*N*(K//ki)
        and len(mma)>0 and len(mma)==len(any_mma) and all(i['representation_type']=='<4 x float>' for i in mma))
    check('matrix_subk_contract',good,('tir','compile_input','llvm'),('matrix mathematical/physical domain',allids,'dense TIR tile partitioned by source ki reduction, target MMA matches public FP16/BF16 operands, FP32 accumulation'))
    buffers={b.id:b for b in ir.buffers}
    accumulator=macro.buffer_writes[0] if macro and macro.buffer_writes else None
    rounding=nodes.get('round_matrix')
    precision_ok=bool(macro and macro.types and macro.expression and macro.matrix and accumulator in buffers
        and macro.expression.op=='gemm' and macro.expression.dtype=='fp32'
        and macro.types.mathematical=='fp32' and macro.types.storage=='fp32'
        and buffers[accumulator].storage_dtype=='fp32'
        and macro.types.llvm_representation=='<4 x float>'
        and macro.types.execution_work=='tensor_fma'
        and macro.types.program_pricing==storage_dtype
        and macro.matrix.compute_dtype==storage_dtype and macro.matrix.accumulation_dtype=='fp32'
        and rounding and rounding.expression and rounding.expression.op=='cast'
        and rounding.expression.dtype==storage_dtype
        and rounding.destination_address
        and buffers[rounding.destination_address.buffer].storage_dtype==storage_dtype)
    check('matrix_precision_contract',precision_ok,('tir','compile_input','llvm'),('separate operand, accumulator, LLVM and Program pricing types',allids,'public operands select compute/pricing dtype; GEMM and accumulator remain FP32; LLVM result ABI and explicit output cast agree independently'))
    cgroups={l['variable']:l['extent'] for l in m['loops']};arrays={a['buffer']:a['elements'] for a in m['private_arrays']}
    expected_domains={'threads':m['threads'],'k_tiles':next(l['extent'] for l in t['loops'] if l['kind']=='T.serial'),'mma_k':cgroups['ki'],'i_1_domain':cgroups['i_1'],'j_domain':cgroups['j'],'i_2_domain':cgroups['i_2'],'output_lane_domain':arrays['c_local_cast'],'zero_lane_domain':arrays['c_local']}
    check('matrix_domain_extents',set(domains)==set(expected_domains) and all(domains[k].extent.value==v for k,v in expected_domains.items()),('tir','compile_input','llvm'),('full launch/source K and lane domains',allids,'full K loop, sub-K, copy groups and lane extents from actual source'))
    check('matrix_source_units',require_work(nodes,{
       'load_matrix_a':(16,'bytes',('k_tiles','threads','i_1_domain')),'load_matrix_b':(16,'bytes',('k_tiles','threads')),
       'shared_fragment_a':(8,'bytes',('k_tiles','mma_k','threads')),'shared_fragment_b':(8,'bytes',('k_tiles','mma_k','threads','j_domain')),
       'round_matrix':(1,'scalar_evaluations',('threads','i_2_domain','output_lane_domain')),'store_matrix':(8,'bytes',('threads','i_2_domain')),
       'reuse_barrier':(1,'barrier_rounds',('k_tiles',)),'matrix_ready':(1,'barrier_rounds',('k_tiles',))}),('tir','compile_input','llvm'),('issued physical copy / conversion work',allids,'cooperative uint4 and uint2 source copies; A8192/B16384 shared bytes per source K, matrix macro compute-only'))
    check('matrix_canonical_inventory',inventory(ir,('zero_acc','reuse_barrier','load_matrix_a','load_matrix_b','matrix_ready','shared_fragment_a','shared_fragment_b','matrix_contract','round_matrix','store_matrix','rounding_support')),('tir','compile_input','llvm'),('matrix macro and explicit memory/support owners',allids,'matrix owns only contraction, all actual issued copies and codec support explicit once'))
    check('matrix_phase_order',nodes['k_loop'].children==('reuse_barrier','matrix_a_groups','load_matrix_b','matrix_ready','mma_k_loop') and nodes['mma_k_loop'].children==('shared_fragment_a','matrix_b_fragment_groups','matrix_contract'),('compile_input','llvm'),('source shared lifetime and compute order',allids,'reuse barrier before writes, ready barrier before fragment reads, MMA after both physical operands'))
    carry={(d.loop,d.source,d.target) for d in ir.dependencies if d.kind=='carry' and d.distance==1}
    check('matrix_two_carries',bool(macro and ('mma_k_loop',macro.id,macro.id) in carry and ('k_loop',macro.id,macro.id) in carry),('tir','llvm'),('inner and outer K accumulation',allids,'both reduction dimensions must retain c_local'))
    try:receipt=bounded(check_matrix,ir,t,m,source);ok=True
    except (ValueError,KeyError,IndexError,TypeError) as error:receipt={'error':str(error)};ok=False
    check('matrix_physical_memory_semantics',ok,('tir','compile_input','llvm'),('full copy layout / issued traffic / bounded contraction',allids,str(receipt)))
    try:
        if storage_dtype=='bf16':
            accum=[x for x in m['private_arrays'] if x['buffer']=='c_local' and x['ctype']=='float']
            if len(accum)!=1:raise ValueError('BF16 source FP32 accumulator array is ambiguous')
            codec=check_bf16_codec(native,ir,accum[0]['elements'])
            codec_node=next(n for n in ir.nodes if n.native_support and n.native_support.kind=='bf16_rn_round_pack')
            codec_ok=set(codec_node.work.domains)=={'threads'} and 'bf16' in str(codec_node.types.storage).lower()
        else:
            codec=check_codec(native,ir);codec_node=next(n for n in ir.nodes if n.native_support and n.native_support.kind=='fp16_round_pack_csr')
            codec_ok=set(codec_node.work.domains)=={'threads'}
    except (ValueError,StopIteration,KeyError) as error:codec={'error':str(error)};codec_ok=False
    check('matrix_codec',codec_ok,('llvm','compile_input'),('output conversion support, per-thread native sites',allids,str(codec)))
