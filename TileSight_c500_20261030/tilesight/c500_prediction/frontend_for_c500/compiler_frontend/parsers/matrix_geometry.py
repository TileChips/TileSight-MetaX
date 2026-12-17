"""Closed TIR-only batched NN source geometry. No whole-case admission.

Every executable statement is checked. C/native layout, dataflow, launches,
actual helper ABI and pricing remain mandatory downstream facts.
"""
import ast,math
from dataclasses import dataclass
from .static import name,literal,UnsupportedSyntax

@dataclass(frozen=True)
class MatrixGeometry:
    schema: str
    scope: str
    input_a: str
    input_b: str
    output: str
    shared_a: str
    shared_b: str
    accumulator: str
    storage_dtype: str
    accumulation_dtype: str
    batches: int
    m: int
    n: int
    k: int
    tile_m: int
    tile_n: int
    tile_k: int
    source_k_iterations: int
    k_iterator: str
    launch_axes: tuple[tuple[str,str,int],...]
    swizzle_kind: str
    swizzle_factor: int
    source_lines: tuple[tuple[str,int],...]
    missing_downstream: tuple[str,...]

def need(ok,text):
    if not ok:raise UnsupportedSyntax('matrix source geometry: '+text)
def eq(a,b):return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)

def describe_batched_nn(t)->MatrixGeometry:
    fn=t['function'];bufs=t['buffers'];pub={k:b for k,b in bufs.items() if b['scope']=='global'};private={k:b for k,b in bufs.items() if b['scope']!='global'}
    need(len(pub)==3 and len(private)==3,'three public and three core tile buffers required')
    gemms=[n for n in t['calls'] if name(n.func)=='T.gemm'];need(len(gemms)==1,'one matrix contraction')
    g=gemms[0];need(len(g.args)==19 and not g.keywords,'closed GEMM intrinsic signature')
    need(all(isinstance(g.args[i],ast.Call) and name(g.args[i].func)=='T.bool' and len(g.args[i].args)==1 and not g.args[i].keywords and literal(g.args[i].args[0]) is False for i in (3,4,9)),'NN transpose and carried accumulation flags')
    tm,tn,tk=[literal(g.args[i]) for i in (5,6,7)];need(all(type(x)==int and x>0 for x in (tm,tn,tk)),'positive tile dimensions')
    def region_buf(arg):
        need(isinstance(arg,ast.Call) and name(arg.func)=='T.region' and bool(arg.args) and isinstance(arg.args[0],ast.Subscript),'matrix region');return name(arg.args[0].value)
    sa,sb,acc=map(region_buf,g.args[:3]);need({sa,sb,acc}==set(private),'matrix operand/accumulator tile association')
    need(private[sa]['scope']==private[sb]['scope']=='shared.dyn' and private[acc]['scope']=='local.fragment' and private[acc]['dtype']=='float32','shared operands and FP32 accumulator')
    dt=private[sa]['dtype'];need(dt in {'float16','bfloat16'} and private[sb]['dtype']==dt,'supported true storage types')
    need(private[sa]['shape']==(tm,tk) and private[sb]['shape']==(tk,tn) and private[acc]['shape']==(tm,tn),'NN tile shape/orientation')
    handle_a=next((name(kw.value) for kw in private[sa]['node'].value.keywords if kw.arg=='data'),None);handle_b=next((name(kw.value) for kw in private[sb]['node'].value.keywords if kw.arg=='data'),None);need(handle_a and handle_b and handle_a!=handle_b,'separate source shared layout handles')
    copies=[n for n in t['calls'] if name(n.func)=='T.copy'];need(len(copies)==2 and all(len(n.args)==2 and not n.keywords for n in copies),'closed two-operand copy signature')
    inputs=[k for k in pub if any(region_buf(n.args[0])==k and region_buf(n.args[1])==sa for n in copies)];other=[k for k in pub if any(region_buf(n.args[0])==k and region_buf(n.args[1])==sb for n in copies)]
    need(len(inputs)==len(other)==1 and inputs[0]!=other[0],'source public-to-shared copies');a,b=inputs[0],other[0];out=next(k for k in pub if k not in {a,b});need(all(pub[k]['dtype']==dt and len(pub[k]['shape'])==3 for k in (a,b,out)),'matching rank3 storage')
    batches,m,k=pub[a]['shape'];bb,kb,n=pub[b]['shape'];need(all(type(v)==int and v>0 for v in (batches,m,k,bb,kb,n)),'positive integral source dimensions');need(pub[out]['shape']==(batches,m,n) and bb==batches and kb==k,'actual batched NN operand dimensions')
    need(m%tm==n%tn==k%tk==0,'boundary/padding requires another source contract')
    for x in (a,b,out):
        shape=pub[x]['shape'];need(pub[x]['strides']==tuple(math.prod(shape[i+1:]) for i in range(len(shape))),'public strides')
    source_loops=[l for l in t['loops'] if l['kind']=='T.serial'];need(len(source_loops)==1 and source_loops[0]['extent']==k//tk,'source K domain');loop=source_loops[0]['node'];it=source_loops[0]['variable']
    axes={l['binding']:l for l in t['loops'] if l['binding']};need(set(axes)=={'blockIdx.x','blockIdx.y','blockIdx.z','threadIdx.x','threadIdx.y','threadIdx.z'},'full actual launch-axis binding')
    need(t['grid']==(n//tn,m//tm,batches) and t['block'][1:]==(1,1),'integral source launch')
    bx,by,bz=[axes['blockIdx.'+x]['variable'] for x in 'xyz'];need(len({l['variable'] for l in axes.values()})==6,'coordinate shadowing')
    # Full launch nest: no hidden statement before/after the root block.
    matches=[n for n in fn.body if isinstance(n,ast.Assign) and n.targets and isinstance(n.targets[0],ast.Name) and n.targets[0].id in pub];need(len(matches)==3 and len(fn.body)==4 and all(fn.body[i] is matches[i] for i in range(3)),'unowned outer executable statement')
    current=fn.body[-1];seen=[]
    while isinstance(current,ast.For):
        need(not current.orelse and len(current.body)==1 and isinstance(current.iter,ast.Call) and name(current.iter.func)=='T.thread_binding' and len(current.iter.args)==1 and len(current.iter.keywords)==1 and current.iter.keywords[0].arg=='thread','launch region syntax')
        axis=literal(current.iter.keywords[0].value);need(axis in axes and axes[axis]['node'] is current,'launch association');seen.append(axis);current=current.body[0]
    need(set(seen)==set(axes) and len(seen)==6 and isinstance(current,ast.With) and len(current.items)==1 and name(current.items[0].context_expr.func)=='T.sblock' and literal(current.items[0].context_expr.args[0])=='tilelang_root','complete root region')
    body=current.body;starts=[n for n in body if isinstance(n,ast.AnnAssign)];need(len(starts)==2 and all(name(n.annotation)=='T.int32' and isinstance(n.target,ast.Name) for n in starts),'source matrix starts')
    ms,ns=[n.target.id for n in starts];ann=[n for n in loop.body if isinstance(n,ast.AnnAssign)];need(len(ann)==1 and name(ann[0].annotation)=='T.int32','source K start');ks=ann[0].target.id
    attrs=[n for n in body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and name(n.value.func)=='T.attr'];need(len(attrs)==1,'explicit source threadblock swizzle directive');attr=attrs[0].value;need(len(attr.args)==3 and literal(attr.args[0]) is None and literal(attr.args[1])=='threadblock_swizzle_pattern' and name(attr.args[2].func)=='T.tvm_tuple' and len(attr.args[2].args)==2,'swizzle directive shape');swizzle=literal(attr.args[2].args[0]);factor=literal(attr.args[2].args[1]);need(swizzle=='rasterization2DRow' and type(factor)==int and factor>0,'unregistered source swizzle')
    outloops=[l for l in t['loops'] if l['kind']=='T.parallel'];need(len(outloops)==2,'two output parallel domains');pi,pj=[l['variable'] for l in outloops]
    binders=[*pub,*private,handle_a,handle_b,*[l['variable'] for l in axes.values()],ms,ns,ks,it,pi,pj];need(len(set(binders))==len(binders) and 'T' not in binders,'source value/buffer/axis/loop name shadowing')
    expected=f'''T.reads()
T.writes()
{handle_a} = T.handle("{dt}", "shared.dyn")
{handle_b} = T.handle("{dt}", "shared.dyn")
T.sblock_attr({{"layout_map": {{{handle_a}: metadata["tl.Layout"][0], {handle_b}: metadata["tl.Layout"][1]}}}})
{sa} = T.sblock_alloc_buffer(({tm}, {tk}), "{dt}", data={handle_a}, scope="shared.dyn")
{sb} = T.sblock_alloc_buffer(({tk}, {tn}), "{dt}", data={handle_b}, scope="shared.dyn")
{acc} = T.sblock_alloc_buffer(({tm}, {tn}), scope="local.fragment")
T.attr(None, "threadblock_swizzle_pattern", T.tvm_tuple("{swizzle}", {factor}))
{ms}: T.int32 = {by} * {tm}
{ns}: T.int32 = {bx} * {tn}
T.fill(T.region({acc}[0, 0], 2, {tm}, {tn}), 0)
for {it} in T.serial({k//tk}, annotations={{"num_stages": 1}}):
    {ks}: T.int32 = {it} * {tk}
    T.copy(T.region({a}[{bz}, {ms}, {ks}], 1, 1, {tm}, {tk}), T.region({sa}[0, 0], 2, {tm}, {tk}))
    T.copy(T.region({b}[{bz}, {ks}, {ns}], 1, 1, {tk}, {tn}), T.region({sb}[0, 0], 2, {tk}, {tn}))
    T.gemm(T.region({sa}[0, 0], 1, {tm}, {tk}), T.region({sb}[0, 0], 1, {tk}, {tn}), T.region({acc}[0, 0], 3, {tm}, {tn}), T.bool(False), T.bool(False), {tm}, {tn}, {tk}, 1, T.bool(False), {tk}, {tn}, 0, 0, 1, 0, 0, 0, 0)
for {pi} in T.parallel({tm}):
    for {pj} in T.parallel({tn}):
        if {ms} + {pi} < {m} and {ns} + {pj} < {n}:
            {out}[{bz}, {ms} + {pi}, {ns} + {pj}] = T.Cast("{dt}", {acc}[{pi}, {pj}])
'''
    need(eq(ast.Module(body=body,type_ignores=[]),ast.parse(expected)),'full source math, binding, index, flags, carry, copy or control grammar differs')
    # Validate match_buffer syntax independently, including offsets/layout args.
    for x in pub:
        b0=pub[x];shape=b0['shape'];strides=b0['strides'];want=ast.parse(f'{x} = T.match_buffer({b0["handle"]}, {shape!r}, "{dt}", strides={strides!r})').body[0];need(eq(b0['node'],want),'public buffer declaration differs')
    need(len(set(t['args']))==3 and tuple(pub[x]['handle'] for x in pub)==t['args'],'ordered public handles')
    return MatrixGeometry('ts-c500.matrix-source-geometry/1','TIR-only structure, not whole-case execution evidence',a,b,out,sa,sb,acc,dt,'float32',batches,m,n,k,tm,tn,tk,k//tk,it,tuple((x,axes[x]['variable'],axes[x]['extent']) for x in axes),swizzle,factor,(('gemm',g.lineno),('K_loop',loop.lineno),('root',current.lineno)),('actual host/public/core binding','C/native dtype and atomic MMA ABI','lowered swizzle/permutation and complete global/shared/private address proof','native K/unroll/carry and exclusive compute/memory/codec counts','independent multi-source values and Program/replay gates'))
