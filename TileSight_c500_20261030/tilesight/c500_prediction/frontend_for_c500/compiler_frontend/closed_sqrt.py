"""Whole public SDK sqrtf helper correspondence, not kindof bit semantics.

The public MACA3.5.3.20 header maps sqrtf to mc_math_func_sqrtf. Its complete
pure 21-value DAG (plus ret) is pinned below. Every type, constant, predicate,
and operand edge is required. Only alpha SSA names, call attributes/debug,
optional tail marker and contract flag may differ. No independent meaning of
kindof608 is registered. Nodes may only escape through the final result.

This is ideal public-helper value correspondence for bounded CPU witnesses;
native IR and billing retain the full expansion. It is not a device ULP/FTZ
or numerical interpreter for arbitrary target-classification instructions.
"""
import re
PATTERN='''%cmp = fcmp contract olt float %x, 0x39F0000000000000
%mul = fmul contract float %x, 0x41F0000000000000
%cond = select contract i1 %cmp, float %mul, float %x
%r = tail call contract float @llvm.sqrt.f32(float %cond)
%bits = bitcast float %r to i32
%sub = add nsw i32 %bits, -1
%lo = bitcast i32 %sub to float
%add = add nsw i32 %bits, 1
%hi = bitcast i32 %add to float
%neglo = fneg contract float %lo
%fl = tail call contract float @llvm.fma.f32(float %neglo, float %r, float %cond)
%neghi = fneg contract float %hi
%fh = tail call contract float @llvm.fma.f32(float %neghi, float %r, float %cond)
%cmplo = fcmp contract ole float %fl, 0.000000e+00
%picklo = select contract i1 %cmplo, float %lo, float %r
%cmphi = fcmp contract ogt float %fh, 0.000000e+00
%pickhi = select contract i1 %cmphi, float %hi, float %picklo
%scaled = fmul contract float %pickhi, 0x3EF0000000000000
%rescale = select contract i1 %cmp, float %scaled, float %pickhi
%class = tail call i1 @llvm.mxc.kindof.f32.i32(float %cond, i32 608)
%result = select contract i1 %class, float %cond, float %rescale'''
SSA=re.compile(r'%[\w.$-]+')
def normalized(text):
    text=re.sub(r',\s*![\w.]+\s*!\d+','',text)
    text=re.sub(r'\s+#\d+\s*$','',text)
    text=re.sub(r'\b(?:tail|contract)\s+','',text)
    return ' '.join(text.split())
ROWS={a[1:]:normalized(b) for a,b in (line.split(' = ',1) for line in PATTERN.splitlines())}
def match_helpers(fn):
    by={i['result']:i for i in fn['instructions'] if i['result']};results=[]
    def attempt(output):
        mapping={};used=set()
        def compare(p,a):
            a=a.removeprefix('%')
            if p in mapping:
                if mapping[p]!=a:raise ValueError('shared SSA edge differs')
                return
            mapping[p]=a
            if p=='x':return
            if a not in by:raise ValueError('missing helper operand')
            body=normalized(by[a]['text'].split(' = ',1)[-1]);want=ROWS[p]
            if SSA.sub('%SSA',body)!=SSA.sub('%SSA',want):raise ValueError('typed helper instruction/constant/predicate differs')
            pa=SSA.findall(want);aa=SSA.findall(body)
            if len(pa)!=len(aa):raise ValueError('helper operand arity')
            used.add(a)
            for v,w in zip(pa,aa):compare(v[1:],w)
        compare('result',output)
        if len(used)!=21 or len(set(mapping.values()))!=22:raise ValueError('helper DAG merged/missing semantic nodes')
        # An external use of an internal result is outside the public macro.
        for ins in fn['instructions']:
            if ins['result'] in used:continue
            refs={x[1:] for x in SSA.findall(ins['text'].split(' = ',1)[-1])}
            if (refs&used)-{output}:raise ValueError('internal helper value escapes closed macro')
        return {'rule':'maca3.5.3.20.public_sqrtf.closed/1','input':'%'+mapping['x'],'output':output,'covered_ssa':tuple(sorted(used)),'scope':'complete public sqrtf pure DAG; ideal value correspondence only, kindof608 has no standalone registered semantics'}
    for ins in fn['instructions']:
        if ins['opcode']!='select':continue
        try:result=attempt(ins['result'])
        except ValueError:continue
        results.append(result)
    covered={v for m in results for v in m['covered_ssa']}
    if any('llvm.mxc.kindof.f32.i32' in i['callees'] and i['result'] not in covered for i in fn['instructions']):raise ValueError('kindof outside complete qualified public sqrtf DAG')
    return results
