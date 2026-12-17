"""Exhaustive raw16 ordered-select check in a declared LLVM subset.

Static archived LLVM is interpreted as data. This is not device execution and
makes no FTZ/final-ISA assertion. All 65,536 payloads, including NaNs and -0,
are checked in every packed lane against an independent raw-bit reference.
"""
import re,hashlib
import numpy as np
from .parsers.static import split_args


def is_relu(e):
    if e.op!='select' or len(e.args)!=3:return False
    pred,x,z=e.args
    return pred.op=='gt' and pred.args==(x,z) and x.op=='load' and z.op=='const' and z.value==0 and x.dtype==z.dtype==e.dtype and e.dtype in {'fp16','bf16'}


def llvm_packed(instructions,bits,dtype):
    env={};written=[];mask64=(1<<64)-1
    def operand(token):
        token=token.strip()
        if token.startswith('%'):return env[token[1:]]
        if token=='0xH0000':return 0.
        if token in {'0.000000e+00','zeroinitializer','false'}:return 0
        if token=='true':return True
        return int(token)&mask64
    for ins in instructions:
        op=ins['opcode'];text=ins['text'].split(' = ',1)[-1].split(', !',1)[0];result=ins['result']
        if op=='call':
            symbol=ins['callees'][0]
            if symbol in {'llvm.mxc.block.id.x','llvm.mxc.thread.id.x'}:r=0
            elif symbol=='llvm.mxc.cvt.f32tobf16' and re.search(r'\(float 0\.000000e\+00\)',text):r=0
            else:raise ValueError('raw16 target call not in reviewed subset: '+symbol)
        elif op=='getelementptr':r=None
        elif op=='load':
            if not text.startswith('load i64,'):raise ValueError('raw16 load width outside reviewed subset')
            r=bits
        elif op in {'trunc','zext','sext','bitcast'}:
            m=re.search(r'(i\d+|half|float) (%[\w.$-]+) to (i\d+|half|float)',text)
            if not m:raise ValueError('raw16 cast grammar gap '+text)
            src,val,dst=m.groups();r=operand(val)
            if op=='bitcast':
                if (src,dst)==('i16','half'):r=np.asarray(r,dtype=np.uint16).view(np.float16).astype(np.float32)
                elif (src,dst)==('i32','float'):r=np.asarray(r,dtype=np.uint32).view(np.float32)
                else:raise ValueError('raw16 representation cast outside reviewed subset')
            else:r=np.asarray(r,dtype=np.uint64)&np.uint64((1<<int(dst[1:]))-1)
        elif op in {'shl','lshr','and','or','add'}:
            m=re.search(r'i(\d+) (.*)',text);parts=split_args(m[2]);a,b=map(operand,parts);a=np.asarray(a,dtype=np.uint64);b=np.asarray(b,dtype=np.uint64)
            r={'shl':np.left_shift,'lshr':np.right_shift,'and':np.bitwise_and,'or':np.bitwise_or,'add':np.add}[op](a,b)&np.uint64((1<<int(m[1]))-1)
        elif op=='fcmp':
            m=re.search(r'\b(ogt|olt) (half|float) (.*)',text)
            if not m:raise ValueError('raw16 comparator outside ordered subset')
            a,b=map(operand,split_args(m[3]));r=(np.greater if m[1]=='ogt' else np.less)(a,b)
        elif op=='select':
            parts=split_args(text[7:]);tokens=[re.sub(r'^(?:i\d+|half|float) ','',x) for x in parts];p,a,b=map(operand,tokens);r=np.where(p,a,b)
        elif op=='store':
            m=re.match(r'store i64 (%[\w.$-]+),',text)
            if not m:raise ValueError('raw16 store width outside reviewed subset')
            written.append(operand(m[1]));continue
        elif op=='ret':continue
        else:raise ValueError('raw16 opcode outside reviewed subset '+op)
        if result:env[result]=r
    if len(written)!=1:raise ValueError('raw16 output store cardinality')
    return np.asarray(written[0],dtype=np.uint64)


def check_sensitive_raw16(by,t,ll,node):
    e=node.expression
    if not is_relu(e):
        return {'status':'not_required','scope':'this exhaustive check targets the ordered x>+0?x:+0 primitive; other value paths have separate symbolic/bounded checks; no raw16 claim'}
    if len(ll['reachable'])!=1:raise ValueError('ordered raw16 helper closure not covered')
    codes=np.arange(65536,dtype=np.uint16);dtype=e.dtype
    # Raw reference avoids host NaN payload canonicalization and preserves +0.
    exponent_mask=0x7c00 if dtype=='fp16' else 0x7f80;fraction_mask=0x03ff if dtype=='fp16' else 0x007f
    nan=((codes&exponent_mask)==exponent_mask)&((codes&fraction_mask)!=0)
    positive=((codes&0x8000)==0)&((codes&0x7fff)!=0)&~nan
    expected=np.where(positive,codes,0).astype(np.uint16);dig=hashlib.sha256()
    # Each of four lanes independently spans all codes; other lanes differ.
    for lane in range(4):
        lanes=[np.roll(codes,117*j+29*lane) for j in range(4)];lanes[lane]=codes
        packed=np.zeros(65536,dtype=np.uint64);want=np.zeros(65536,dtype=np.uint64)
        for j,raw in enumerate(lanes):
            packed|=raw.astype(np.uint64)<<np.uint64(16*j)
            vals=raw.view(np.float16).astype(np.float32) if dtype=='fp16' else (raw.astype(np.uint32)<<16).view(np.float32)
            # Actual candidate Expr ordering, already structurally checked, evaluated independently in floating comparison.
            irbits=np.where(vals>0,raw,0).astype(np.uint16)
            ref=expected[np.asarray(raw,dtype=np.uint16)]
            if not np.array_equal(irbits,ref):raise ValueError('candidate raw16 semantics differs')
            want|=ref.astype(np.uint64)<<np.uint64(16*j)
        observed=llvm_packed(ll['reachable'][0]['instructions'],packed,dtype)
        if not np.array_equal(observed,want):raise ValueError('target LLVM ordered compare/select/packing differs over full raw16 space')
        dig.update(observed.tobytes())
    return {'status':'pass','dtype':dtype,'input_encodings':65536,'packed_lanes':4,'independent_lane_sweeps':4,'actual_compiled_llvm_subset':True,'output_sha256':dig.hexdigest(),'scope':'ordered raw16 selection/packing including NaN payload inputs, signed zero, subnormals and infinities; IEEE LLVM subset, no device FTZ/final ISA certification'}
