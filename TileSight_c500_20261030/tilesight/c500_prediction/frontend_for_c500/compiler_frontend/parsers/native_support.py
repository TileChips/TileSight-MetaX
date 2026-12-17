"""SSA slicing utilities for conversion support; no execution or cost fitting."""
import re

def codec_slice(instructions):
    casts=[i for i in instructions if i['opcode']=='fptrunc']
    if not casts:return ()
    tainted={i['result'] for i in casts};support=[]
    for i in instructions:
        csr=any(c in {'llvm.mxc.gethwreg','llvm.mxc.sethwreg'} for c in i['callees'])
        packing=i['opcode'] in {'bitcast','zext','trunc','shl','lshr','or','and','insertelement','extractelement'} and bool(set(i['operands'])&tainted)
        if csr or packing:
            support.append(i)
            if i['result']:tainted.add(i['result'])
    return tuple(support)

def bf16_round_pack_slice(instructions, expected_lanes):
    """Closed observed FP32->BF16 RN pack slice from the archived LLVM CFG.

    The source contract is the compiler's __float22bfloat162_rn lowering:
    unordered/NaN select, bitcast, round-to-nearest-even integer adjustment,
    high-word extraction and packing. This function only finds that bounded
    instruction slice; callers still compare C source sites, SSA and output
    stores independently.
    """
    by_result={i['result']:i for i in instructions if i.get('result')}
    users={}
    for i in instructions:
        for operand in i.get('operands',()):users.setdefault(operand,[]).append(i)
    roots=[i for i in instructions if i.get('opcode')=='fcmp' and 'uno float' in i.get('text','')]
    # ``expected_lanes`` is derived from the archived MACA FP32 accumulator
    # array, not from CTA threads or a guessed vector width. LLVM commonly
    # scalarizes a float4 accumulator into several extractelement roots.
    if not isinstance(expected_lanes,int) or expected_lanes<=0 or len(roots)!=expected_lanes:return ()
    allowed={'select','bitcast','lshr','and','add','zext','shl','or'}
    selected={}
    root_values=[]
    for root in roots:
        if len(root.get('operands',()))!=1:return ()
        producer=by_result.get(root['operands'][0])
        if not producer or producer.get('opcode')!='extractelement' or '<4 x float>' not in producer.get('representation_type',''):return ()
        if producer['result'] in root_values:return ()
        root_values.append(producer['result'])
        if 'fcmp' not in root.get('text','') or 'uno float' not in root.get('text',''):return ()
        selected[producer['id']]=producer
        selected[root['id']]=root
        seen=set();todo=[root.get('result')];component=[]
        while todo:
            current=todo.pop()
            if current in seen:continue
            seen.add(current)
            for user in users.get(current,()):
                if user.get('opcode') not in allowed:continue
                selected[user['id']]=user;component.append(user);todo.append(user.get('result'))
        ops={x.get('opcode') for x in component}
        texts=' '.join(x.get('text','') for x in component)
        select_users=[x for x in component if x.get('opcode')=='select' and root['result'] in x.get('operands',())]
        bitcasts=[x for x in component if x.get('opcode')=='bitcast' and any(x['result'] in y.get('operands',()) for y in component if y.get('opcode') in {'lshr','add'})]
        parity=[x for x in component if x.get('opcode')=='and' and re.search(r',\s*1(?:\D|$)',x.get('text',''))]
        bias=[x for x in component if x.get('opcode')=='add' and re.search(r',\s*32767(?:\D|$)',x.get('text',''))]
        rounded=[x for x in component if x.get('opcode')=='add' and any(v['result'] in x.get('operands',()) for v in bias) and any(v['result'] in x.get('operands',()) for v in parity)]
        if (not {'select','bitcast','lshr','and','add'}<=ops or len(select_users)!=1
            or '32767' not in texts or not parity or not bias or not rounded or '16' not in texts
            or '0x7FFFE00000000000' not in texts):return ()
    # The selected slice may include pack combines shared by two halfwords;
    # preserve each SSA instruction once and keep original program order.
    order={i['id']:n for n,i in enumerate(instructions)}
    return tuple(sorted(selected.values(),key=lambda i:order[i['id']]))


def bf16_bias_round_pack_slice(instructions, expected_lanes):
    """Closed bias-add FP32->BF16 RN pack slice from the archived LLVM CFG.

    The source contract is the compiler's __float22bfloat162_rn lowering:
    unordered/NaN select, bitcast, round-to-nearest-even integer adjustment,
    high-word extraction and packing. This function only finds that bounded
    instruction slice; callers still compare C source sites, SSA and output
    stores independently.
    """
    by_result={i['result']:i for i in instructions if i.get('result')}
    users={}
    for i in instructions:
        for operand in i.get('operands',()):users.setdefault(operand,[]).append(i)
    roots=[i for i in instructions if i.get('opcode')=='fcmp' and 'uno float' in i.get('text','')]
    # ``expected_lanes`` is derived from the archived MACA FP32 accumulator
    # array, not from CTA threads or a guessed vector width. LLVM commonly
    # scalarizes a float4 accumulator into several extractelement roots.
    if not isinstance(expected_lanes,int) or expected_lanes<=0 or len(roots)!=expected_lanes:return ()
    allowed={'select','bitcast','lshr','and','add','zext','shl','or'}
    selected={}
    root_values=[]
    for root in roots:
        if len(root.get('operands',()))!=1:return ()
        producer=by_result.get(root['operands'][0])
        if not producer or producer.get('opcode')!='fadd' or producer.get('representation_type')!='float':return ()
        if len(producer.get('operands',()))!=2 or not any(by_result.get(v,{}).get('opcode')=='extractelement' for v in producer['operands']):return ()
        if producer['result'] in root_values:return ()
        root_values.append(producer['result'])
        if 'fcmp' not in root.get('text','') or 'uno float' not in root.get('text',''):return ()
        # FP32 bias addition is owned by the source math node, never the codec.
        selected[root['id']]=root
        seen=set();todo=[root.get('result')];component=[]
        while todo:
            current=todo.pop()
            if current in seen:continue
            seen.add(current)
            for user in users.get(current,()):
                if user.get('opcode') not in allowed:continue
                selected[user['id']]=user;component.append(user);todo.append(user.get('result'))
        ops={x.get('opcode') for x in component}
        texts=' '.join(x.get('text','') for x in component)
        select_users=[x for x in component if x.get('opcode')=='select' and root['result'] in x.get('operands',())]
        bitcasts=[x for x in component if x.get('opcode')=='bitcast' and any(x['result'] in y.get('operands',()) for y in component if y.get('opcode') in {'lshr','add'})]
        parity=[x for x in component if x.get('opcode')=='and' and re.search(r',\s*1(?:\D|$)',x.get('text',''))]
        bias=[x for x in component if x.get('opcode')=='add' and re.search(r',\s*32767(?:\D|$)',x.get('text',''))]
        rounded=[x for x in component if x.get('opcode')=='add' and any(v['result'] in x.get('operands',()) for v in bias) and any(v['result'] in x.get('operands',()) for v in parity)]
        if (not {'select','bitcast','lshr','and','add'}<=ops or len(select_users)!=1
            or '32767' not in texts or not parity or not bias or not rounded or '16' not in texts
            or '0x7FFFE00000000000' not in texts):return ()
    # The selected slice may include pack combines shared by two halfwords;
    # preserve each SSA instruction once and keep original program order.
    order={i['id']:n for n,i in enumerate(instructions)}
    return tuple(sorted(selected.values(),key=lambda i:order[i['id']]))
