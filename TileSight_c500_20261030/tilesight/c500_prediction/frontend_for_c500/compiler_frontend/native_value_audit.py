"""Cross-layer value gate, independent of extractor, builder and candidate IR.

The three sources share distinct synthetic inputs, byte roots and actual output
bindings. This is a bounded contract check plus closed lowering rules, not a
formal all-input/device-bit theorem. No target timing or old Program is read.
"""
import math,hashlib,json
from .maca_value_audit import CParser,CValues
from .llvm_value_audit import LLVMValues
from .value_machine import CT,Ptr,size,cast,pack

VERSION='ts-c500.cross-layer-values/2'
DT={'float16':'half','bfloat16':'bf16','float32':'float','int8':'i8','uint8':'i8','int32':'i32','int64':'i64','bool':'i8'}
PROBES=(-2.,-1.,-.75,-.25,-0.,0.,.125,.25,.5,.875,1.,1.25,2.,3.,4.,6.)

def equal_value(a,b):
    # Ideal helper correspondence: no empirical epsilon fitted to outputs.
    # Signed zero and NaN payloads are audited separately for sensitive ReLU.
    return a==b or isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b)

def cross_layer_values(by,t,m,ll,source_tree,edges,lanes):
    from .register_audit import semantic_value
    from .spatial_value_audit import verify_spatial
    spatial=verify_spatial(by,t,m,ll,edges,lanes)
    if len(ll['reachable'])!=1:raise ValueError('cross-layer values require one inlined loop-free core')
    global_buffers={k:b for k,b in t['buffers'].items() if b['scope']=='global'}
    inputs=[a for a,b,_ in edges if a in global_buffers];outputs=[b for a,b,_ in edges if b in global_buffers]
    if len(outputs)!=1 or set(inputs)&set(outputs) or set(m['parameters'])!=set(inputs+outputs):raise ValueError('cross-layer public roots/ABI unsupported')
    # Actual const/restrict declarations are checked for ALL arguments. A
    # writable source alias needs its own future rule, never guessed here.
    import re
    signature=re.search(r'__launch_bounds__\([^)]*\)\s*'+re.escape(m['symbol'])+r'\(([^)]*)\)',by['compile_input'].payload)
    if not signature:raise ValueError('actual MACA definition ABI unavailable')
    for formal in inputs+outputs:
        declarations=[d for d in signature[1].split(',') if re.search(r'\b'+re.escape(formal)+r'\s*$',d)]
        if len(declarations)!=1 or '__restrict__' not in declarations[0] or ('const ' in declarations[0])!=(formal in inputs):raise ValueError('unproved read-only/distinct output root '+formal)
    tree=CParser(by['compile_input'].payload,m['symbol']).tree
    samples=0;macros={};helpers_c=set();helpers_ll=set();visited=set();digests=[]
    # Includes distinct operands/lanes, both outcomes of boolean input paths,
    # negative, zero, fractions and integer boundaries. These are newly
    # constructed audit probes, not regenerated historical inputs.pt.
    for probe in range(len(PROBES)):
        values={}
        for k,formal in enumerate(inputs):
            dt=DT[global_buffers[formal]['dtype']]
            values[formal]=[cast((probe+lane+k)%2 if dt.startswith('i') else PROBES[(probe+3*lane+5*k)%len(PROBES)],dt).data for lane in range(lanes)]
        output=outputs[0];values[output]=[None]*lanes
        public=[(formal,DT[global_buffers[formal]['dtype']],values[formal]) for formal in m['parameters']]
        c=CValues(tree,m['parameters'],public).run();native=LLVMValues(ll['reachable'][0],public).run()
        helpers_c.update(c.helpers);helpers_ll.update(native.helpers);visited.update(native.visited)
        for macro in native.macros:macros[macro['output']]=macro
        for machine in (c,native):
            if any(root in inputs for root,offset,width in machine.mem.writes):raise ValueError('write to source read-only public input root')
            coverage={i for root,offset,width in machine.mem.writes if root==output for i in range(offset,offset+width)}
            if coverage!=set(range(lanes*size(DT[global_buffers[output]['dtype']]))):raise ValueError('compiled output byte coverage incomplete')
        for formal in inputs:
            if tuple(c.mem.roots[formal])!=c.initial[formal] or tuple(native.mem.roots[formal])!=native.initial[formal]:raise ValueError('cross-layer source overwrites read-only input '+formal)
        dt=DT[global_buffers[output]['dtype']]
        for lane in range(lanes):
            loads={local:values[formal][lane] for formal,local,_ in edges if formal in inputs}
            expected=semantic_value(source_tree,loads);cv=c.mem.load(Ptr(output,lane*size(dt),dt));nv=native.mem.load(Ptr(output,lane*size(dt),dt))
            if not equal_value(expected,cv.data):raise ValueError('TIR/MACA value conflict: probe='+str(probe)+' lane='+str(lane)+' inputs='+str(loads)+' TIR='+repr(expected)+' MACA='+repr(cv.data))
            if not equal_value(cv.data,nv.data):raise ValueError('MACA/LLVM value conflict: probe='+str(probe)+' lane='+str(lane)+' inputs='+str(loads)+' MACA='+repr(cv.data)+' LLVM='+repr(nv.data))
            digests.append(pack(cv).hex()+pack(nv).hex());samples+=1
    return {'schema':VERSION,'status':'pass','static_spatial':spatial,'numeric_spatial_witness':{'threadIdx.x':0,'blockIdx.x':0,'basis':'origin represents all recorded threads/CTAs only after independent static closure; all lane positions still enumerated'},'samples':samples,'probe_values':PROBES,'all_real_lanes':lanes,'actual_output_root':outputs[0],'preserved_input_roots':inputs,'C_helpers':sorted(helpers_c),'LLVM_helpers':sorted(helpers_ll),'LLVM_visited_instructions':sorted(visited),'closed_lowerings':list(macros.values()),'result_digest':hashlib.sha256(json.dumps(digests).encode()).hexdigest(),'evidence':{r:by[r].receipt.sha256 for r in ('tir','compile_input','llvm','host','inputs')},'comparison':'exact numerical equality under ideal helper contracts; NaN payload/signed zero not certified except separate raw16 rule','scope':'closed C register syntax, typed byte views, loop-free LLVM SSA/selected CFG paths; finite independent synthetic probes, not all-input equivalence/actual ISA accuracy/FTZ/target input restoration; unrecognized important syntax or intrinsic blocks this gate'}
