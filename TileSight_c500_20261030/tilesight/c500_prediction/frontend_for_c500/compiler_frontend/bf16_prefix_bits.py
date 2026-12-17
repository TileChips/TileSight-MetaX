"""Independent exact BF16 word extension/RNE/canonical-NaN/packing proof.

Standard LLVM integer/IEEE operations only; not a guess about MXC kindof masks.
No extractor, Builder, target latency or case identity input.
"""
import re,collections
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed,FLAGS
from .value_machine import size

def trace(fn,shared,incoming,outgoing,opcode):
    ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};ops=[i for i in ins if i['opcode']==opcode];operation_ids={i['result']:j for j,i in enumerate(ops)};W=len(ops)
    def body(i):return FLAGS.sub('',i['text'].split(' = ',1)[-1])
    def args(i):return split_args(body(i)[len(i['opcode'])+1:])
    def binary(i):
        a=args(i);dt,v=syntax_typed(a[0]);return dt,v,a[1].strip()
    def cast_source(i):return syntax_typed(body(i)[len(i['opcode'])+1:].rsplit(' to ',1)[0])
    def nan_bits(s):
        if not re.fullmatch(r'0x[0-9a-fA-F]{16}',s):raise ValueError('nonhex canonical NaN')
        u=int(s[2:],16);sign=u>>63;mant=(u&((1<<52)-1))>>29
        if ((u>>52)&2047)!=2047 or not(mant&(1<<22)):raise ValueError('not quiet NaN float encoding')
        b=(sign<<31)|0x7f800000|mant;h=((b+32767+((b>>16)&1))&0xffffffff)>>16
        if h&0x7f80!=0x7f80 or not h&0x7f:raise ValueError('RNE canonical NaN would cease to be NaN')
        return b
    # Exact round-to-nearest-even graph and canonical NaN, before packing.
    round_seeds={};round_sites=set();constants=[]
    for i in ins:
        if i['opcode']!='add':continue
        dt,a,b=binary(i)
        if dt!='i32' or b!='32767':continue
        raw=defs[a[1:]]
        if raw['opcode']!='bitcast' or cast_source(raw)[0]!='float':raise ValueError('BF16 raw word type')
        selected=defs[cast_source(raw)[1][1:]]
        if selected['opcode']!='select':raise ValueError('BF16 NaN select missing')
        ss=args(selected);_,cond=syntax_typed(ss[0]);_,canon=syntax_typed(ss[1]);_,source=syntax_typed(ss[2]);j=operation_ids[source[1:]];constants.append(nan_bits(canon));pred=defs[cond[1:]]
        if pred['opcode']!='fcmp' or not re.search(r'fcmp uno float %'+re.escape(source[1:])+r', 0\.000000e\+00(?:,|$)',body(pred)):raise ValueError('BF16 exact NaN predicate')
        next_add=[n for n in ins if n['opcode']=='add' and i['result'] in n['operands']]
        if len(next_add)!=1:raise ValueError('BF16 bias add use not unique')
        total=next_add[0];_,a2,b2=binary(total);other=b2 if a2=='%'+i['result'] else a2;lsb=defs[other[1:]]
        if lsb['opcode']!='and':raise ValueError('BF16 tie bit absent')
        _,sa,mask=binary(lsb);shift=defs[sa[1:]]
        if mask!='1' or shift['opcode']!='lshr' or binary(shift)!=('i32',a,'16'):raise ValueError('BF16 tie-to-even low bit differs')
        round_seeds[total['result']]=j;round_sites.update(v['result'] for v in [i,raw,selected,pred,total,lsb,shift])
    if len(round_seeds)!=W or set(round_seeds.values())!=set(range(W)):raise ValueError('BF16 rounding does not cover every prefix')
    # Bit provenance: input locations, rounded output high words, or exact zero.
    cache={};value_sites=set()
    def bits(token):
        key=token.removeprefix('%')
        if key in cache:return cache[key]
        if key in round_seeds:
            j=round_seeds[key];v=tuple(('discarded',j,k) for k in range(16))+tuple(('result',j,k) for k in range(16));cache[key]=v;return v
        n=defs[key];op=n['opcode'];value_sites.add(key)
        if op=='load':
            aa=args(n);typ=aa[0];_,ptr=syntax_typed(aa[1]);offset=0
            if ptr!='@'+shared:
                mm=re.fullmatch(r'getelementptr inbounds \(i8, ptr addrspace\(3\) @'+re.escape(shared)+r', i32 (\d+)\)',ptr)
                if not mm:raise ValueError('BF16 nonconstant shared input word '+ptr)
                offset=int(mm[1])
            v=tuple(('input',offset*8+k) for k in range(size(typ)*8))
        elif op in ('trunc','zext','bitcast'):
            src,dst=body(n)[len(op)+1:].rsplit(' to ',1);_,a=syntax_typed(src);q=bits(a);width=size(dst)*8
            if op=='bitcast' and len(q)!=width:raise ValueError('BF16 bitcast width')
            v=(q+(None,)*max(0,width-len(q)))[:width]
        elif op in ('lshr','shl','and','or'):
            typ,a,b=binary(n);q=bits(a);width=size(typ)*8
            if op=='lshr':shift=int(b);v=q[shift:]+(None,)*shift
            elif op=='shl':shift=int(b);v=((None,)*shift+q)[:width]
            elif op=='and':mask=int(b)&((1<<width)-1);v=tuple(x if mask>>k&1 else None for k,x in enumerate(q))
            else:
                r=bits(b)
                if len(q)!=len(r) or any(x is not None and y is not None for x,y in zip(q,r)):raise ValueError('BF16 overlapping output word pack')
                v=tuple(x if x is not None else y for x,y in zip(q,r))
        else:raise ValueError('BF16 unproved word producer '+n['text'])
        cache[key]=v;return v
    factor_sites=set()
    for j,op in enumerate(ops):
        factor=op['operands'][1];got=bits('%'+factor);expected=(None,)*16+tuple(('input',incoming*8+j*16+k) for k in range(16))
        if got!=expected:raise ValueError('BF16 input factor word differs '+str(j))
    factor_sites=set(value_sites);value_sites.clear();cache={}
    covered=set();store_sites=[]
    for n in ins:
        if n['opcode']!='store':continue
        aa=args(n);typ,data=syntax_typed(aa[0]);_,ptr=syntax_typed(aa[1]);mm=re.fullmatch(r'getelementptr inbounds \(i8, ptr addrspace\(3\) @'+re.escape(shared)+r', i32 (\d+)\)',ptr)
        if not mm:continue
        offset=int(mm[1]);expected=tuple(('result',(offset-outgoing)//2+k//16,k%16) for k in range(size(typ)*8))
        if bits(data)!=expected:raise ValueError('BF16 packed result slot differs '+str(offset))
        ss=set(range((offset-outgoing)//2,(offset-outgoing+size(typ))//2))
        if ss&covered:raise ValueError('BF16 duplicate output slots')
        covered|=ss;store_sites.append(n['id'])
    if covered!=set(range(W)):raise ValueError('BF16 output coverage incomplete')
    output_sites=value_sites|round_sites
    return {'status':'pass','prefix_width':W,'factor_sites':sorted(factor_sites),'round_and_pack_sites':sorted(output_sites),'factor_nominal_nonbitcast_ops':dict(collections.Counter(defs[k]['opcode'] for k in factor_sites if defs[k]['opcode'] not in ['bitcast','load'])),'output_nominal_nonbitcast_ops':dict(collections.Counter(defs[k]['opcode'] for k in output_sites if defs[k]['opcode']!='bitcast')),'canonical_nan_bits':sorted(set(constants)),'output_shared_store_sites':store_sites,'input_output_sites_disjoint':not bool(factor_sites&output_sites),'scope':'detached raw-native source research, not a frontend extraction/candidate prediction or all-input/final ISA proof'}
