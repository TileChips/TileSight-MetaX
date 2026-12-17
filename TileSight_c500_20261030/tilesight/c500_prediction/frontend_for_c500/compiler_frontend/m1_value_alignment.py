"""Additional independent C value/closed-macro edges for bounded M1 rules.

Complements the existing independent scan/arg/matrix SSA and memory audits;
not a general C++/parallel numerical interpreter or support-domain expansion.
"""
import ast,re,json,copy
from .parsers.static import name,call,literal,split_args
from .maca_value_audit import CParser

def expression(text):
    p=CParser('__launch_bounds__(1, 1) k() { audit_target = '+text+'; }','k')
    return p.tree[1][0][2]
def as_c(node,unit_variables=()):
    class Index(ast.NodeTransformer):
        def visit_Name(self,n):return ast.copy_location(ast.Constant(value=0),n) if n.id in unit_variables else n
        def visit_Subscript(self,n):
            n=self.generic_visit(n)
            if isinstance(n.slice,ast.Tuple):
                elts=n.slice.elts
                if len(elts)>1 and all(isinstance(x,ast.Constant) and x.value==0 for x in elts[:-1]):n.slice=elts[-1]
                elif len(elts)==1:n.slice=elts[0]
            return n
    return ast.unparse(Index().visit(copy.deepcopy(node)))
def check_sources(by,t,m,ll,kind):
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',by['compile_input'].payload,flags=re.S);flat=re.sub(r'\s+','',text);native=[i for f in ll['reachable'] for i in f['instructions']]
    if kind=='scan':
        updates=[s for s in t['stores'] if isinstance(s.value,ast.BinOp) and isinstance(s.value.op,ast.Add) and isinstance(s.value.left,ast.Subscript) and name(s.targets[0].value)==name(s.value.left.value)]
        if len(updates)!=1:raise ValueError('scan TIR recurrence outside closed add domain')
        unit_variables={x['variable'] for x in t['loops'] if x['extent']==1 and not x.get('binding')}
        update=updates[0];acc=name(update.targets[0].value);expected=expression(as_c(update.value,unit_variables));rows=re.findall(r'^\s*'+re.escape(acc)+r'\[0\]\s*=\s*(.*);\s*$',text,re.M)
        if len(rows)!=2 or expression(rows[1])!=expected:raise ValueError('TIR/MACA recurrence value/operand conflict')
        init=expression(rows[0])
        if init[0]!='constant' or init[2]!=0:raise ValueError('MACA recurrence initial value differs')
        copies=[s for s in t['stores'] if isinstance(s.value,ast.Subscript) and name(s.value.value)==acc and name(s.targets[0].value)!=acc]
        if len(copies)!=1:raise ValueError('scan prefix destination ambiguous')
        target=as_c(copies[0].targets[0],unit_variables);rhs=as_c(copies[0].value,unit_variables)
        if re.sub(r'\s+','',target+'='+rhs+';') not in flat:raise ValueError('MACA prefix output/operand differs')
        return {'rule':'m1.scan.value-edges/1','recurrence':rows[1],'proved_unit_loops_eliminated':sorted(unit_variables),'prefix_output':target,'native_fadd_ids':[i['id'] for i in native if i['opcode']=='fadd'],'basis':'exact C recurrence/initialization/prefix destination vs TIR; independent ordered native FADD/phi and byte-memory checks in audit_scan'}
    if kind=='arg':
        reduce=next(x for x in t['calls'] if call(x,'reduce'));strings=[x.value for x in ast.walk(reduce) if isinstance(x,ast.Constant) and isinstance(x.value,str)]
        if 'max' not in strings or 'tl::AllReduce<tl::MaxOp,'+str(m['threads'])+',1,0>::run(' not in flat:raise ValueError('TIR/MACA maximum helper mismatch')
        if not any('llvm.maxnum.f32' in i['callees'] for i in native):raise ValueError('native maximum helper absent')
        return {'rule':'m1.argmax.closed-value-macro/1','source_reduce':ast.unparse(reduce),'C_helper':'AllReduce<MaxOp,'+str(m['threads'])+',1,0>','native_maxnum_ids':[i['id'] for i in native if 'llvm.maxnum.f32' in i['callees']],'basis':'fixed M1 max/NaN/search macro; actual helper/header and native exchange graph + independent cooperative byte-memory audit_arg; not generic min or arbitrary source control'}
    if kind=='matrix':
        public=[b for b in t['buffers'].values() if b['scope']=='global']
        dtypes={b['dtype'] for b in public}
        if len(public)!=3 or len(dtypes)!=1 or next(iter(dtypes)) not in {'float16','bfloat16'}:raise ValueError('matrix public storage type is outside the closed FP16/BF16 domain')
        dtype=next(iter(dtypes));is_bf16=dtype=='bfloat16'
        builtin='__builtin_mxc_mma_16x16x16bf16(' if is_bf16 else '__builtin_mxc_mma_16x16x16f16('
        start=text.find(builtin)
        if start<0:raise ValueError('actual C matrix primitive absent for '+dtype)
        pos=start+len(builtin);depth=1;end=pos
        while depth and end<len(text):
            if text[end]=='(':depth+=1
            elif text[end]==')':depth-=1
            end+=1
        args=[re.sub(r'\s+','',x) for x in split_args(text[pos:end-1])]
        if is_bf16:
            expected=['*(((bfloat16x4_vec*)B_local)+j_1)','*(((bfloat16x4_vec*)A_local)+0)','*(((float32x4*)c_local)+j_1)']
            arrays={x['buffer']:x for x in m['private_arrays']}
            if (not all(x in flat for x in ('constbfloat16_t*__restrict__a','constbfloat16_t*__restrict__b','bfloat16_t*__restrict__c'))
                or arrays.get('A_local',{}).get('ctype')!='bfloat16_t' or arrays.get('B_local',{}).get('ctype')!='bfloat16_t'
                or arrays.get('c_local',{}).get('ctype')!='float' or arrays.get('c_local_cast',{}).get('ctype')!='bfloat16_t'):
                raise ValueError('actual BF16 fragment/storage/FP32 accumulator ABI differs from the closed source contract')
            helper='__float22bfloat162_rn'
            compact=re.sub(r'\s+','',text)
            calls=re.findall(r'__float22bfloat162_rn\(\(\(float2\*\)\(&v_\)\)\[(\d+)\]\)',compact)
            if calls!=['0','1'] or not all(x in compact for x in (
                'reinterpret_cast<__maca_bfloat162*>(&__1))[0]=__float22bfloat162_rn',
                'reinterpret_cast<__maca_bfloat162*>(&__1))[1]=__float22bfloat162_rn',
                '*(uint2*)(c_local_cast+0)=__1;','*(uint2*)(c+','=*(uint2*)(c_local_cast+0);')):
                raise ValueError('actual BF16 FP32->RN helper and paired output pack ABI differs')
            if text.count(helper)!=arrays.get('c_local_cast',{}).get('elements',0)//2:
                raise ValueError('BF16 source helper site count disagrees with packed output lanes')
            symbol='llvm.mxc.mma.f32.16x16x2bf16'
        else:
            expected=['*(((float16x4*)B_local)+j_1)','*(((float16x4*)A_local)+0)','*(((float32x4*)c_local)+j_1)']
            symbol='llvm.mxc.mma.f32.16x16x16f16'
        if args!=expected:raise ValueError('actual C MMA fragment/accumulator operands outside closed M1 ABI')
        mma=[i for i in native if symbol in i['callees']]
        other=[i for i in native if any(c.startswith('llvm.mxc.mma.f32.') for c in i['callees'])]
        if not mma or len(mma)!=len(other) or any(i['representation_type']!='<4 x float>' for i in mma):
            raise ValueError('target LLVM MMA identity/result ABI differs from the public storage type')
        return {'rule':'m1.mma.closed-value-macro/2','storage_dtype':dtype,'C_operands':args,'llvm_mma_symbol':symbol,
                'llvm_mma_call_ids':[i['id'] for i in mma],
                'basis':'archived C operand and fragment ABI, TIR public dtype, exact target MMA symbol/result carrier, FP32 accumulator and storage-specific output conversion are checked independently; no generic ISA proof'}
    raise ValueError('no closed M1 source math rule')
