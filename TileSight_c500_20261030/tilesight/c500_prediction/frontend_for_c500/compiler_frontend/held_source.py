"""Static lexical SSA capture of four explicit held-broadcast source phases."""
import ast,copy,math
from .parsers.static import name,call,literal
from .direct_address import *
from .direct_space import DT,substitute
from .families.compiled import CT,DT as IRTYPE

def source_maps(t,m):
    public={k:b for k,b in t['buffers'].items() if b['scope']=='global'};private={k:b for k,b in t['buffers'].items() if b['scope']!='global'};arrays={x['buffer']:x for x in m['private_arrays']}
    if len(public)!=3 or len(private)!=3 or set(private)-set(arrays) or any(b['scope']!='local.fragment' for b in private.values()):raise Gap('held source requires3 public/3 explicit private fragments with actual C arrays')
    candidates=[st for st in t['stores'] if name(st.targets[0].value) in public]
    if len(candidates)!=1 or not isinstance(candidates[0].value,ast.Subscript):raise Gap('one held output private/global copy')
    output_source=name(candidates[0].value.value);L=arrays[output_source]['elements'];T=m['threads'];domain={'bx':(0,t['grid'][0]-1),'by':(0,t['grid'][1]-1),'tx':(0,T-1),'ty':(0,0),'tz':(0,0),'lane':(0,L-1)};canonical={k:k for k in domain};phases=[];buffers_seen=[]
    if not 1<=L<=32 or t['block']!=(T,1,1) or t['grid'][1:]!=(1,1):raise Gap('held original launch/lane domain')
    class Expand(ast.NodeTransformer):
        def __init__(self,lex):self.lex=lex
        def visit_Name(self,n):return copy.deepcopy(self.lex[n.id]) if n.id in self.lex else copy.deepcopy(n)
    def expand(n,lex):return Expand(lex).visit(copy.deepcopy(n))
    def block(body,lex,loops=()):
        lex=dict(lex);declared=set()
        for st in body:
            if isinstance(st,ast.For):
                if not isinstance(st.target,ast.Name) or not isinstance(st.iter,ast.Call) or any(st.target.id==l[0] for l in loops):raise Gap('held loop binding')
                fn=name(st.iter.func);extent=literal(st.iter.args[0]);axis=None
                if fn=='T.thread_binding':
                    binding=next(literal(k.value) for k in st.iter.keywords if k.arg=='thread');axis={'blockIdx.x':'bx','threadIdx.x':'tx','threadIdx.y':'ty','threadIdx.z':'tz'}.get(binding)
                    if axis is None:raise Gap('held launch axis')
                elif fn=='T.parallel':
                    pp=[l for l in loops if l[1]=='T.parallel'];axis='tx' if not pp and extent==T else 'lane' if len(pp)==1 and extent==L else None
                    if axis is None:raise Gap('held source parallel decomposition')
                else:raise Gap('held serial/unknown work loop')
                block(st.body,{**lex,st.target.id:ast.Name(id=axis,ctx=ast.Load())},loops+((st.target.id,fn,extent),))
                if st.orelse:raise Gap('held loop else')
            elif isinstance(st,ast.With):
                if any(v.optional_vars is not None or not isinstance(v.context_expr,ast.Call) or name(v.context_expr.func)!='T.sblock' for v in st.items):raise Gap('held unknown block context')
                block(st.body,lex,loops)
            elif isinstance(st,ast.Expr):
                if not isinstance(st.value,ast.Call) or name(st.value.func) not in ('T.reads','T.writes'):raise Gap('held unowned executable expression')
            elif isinstance(st,ast.AnnAssign):
                if not isinstance(st.target,ast.Name) or name(st.annotation)!='T.int32' or st.target.id in declared or st.target.id in t['buffers'] or any(st.target.id==l[0] for l in loops):raise Gap('held typed-let scope/precision')
                value=expand(st.value,lex);from_ast(value,domain,canonical);lex[st.target.id]=value;declared.add(st.target.id)
            elif isinstance(st,ast.Assign):
                if len(st.targets)!=1:raise Gap('held multi-target assignment')
                if isinstance(st.targets[0],ast.Name):
                    if not isinstance(st.value,ast.Call) or name(st.value.func) not in ('T.match_buffer','T.sblock_alloc_buffer') or st.targets[0].id not in t['buffers'] or st.targets[0].id in buffers_seen:raise Gap('held untyped/rebound scalar or allocation')
                    buffers_seen.append(st.targets[0].id)
                elif isinstance(st.targets[0],ast.Subscript):
                    phases.append({'target':expand(st.targets[0],lex),'value':expand(st.value,lex),'line':st.lineno,'parallel':tuple(l[2] for l in loops if l[1]=='T.parallel'),'original':st})
                else:raise Gap('held unowned assignment')
            else:raise Gap('held control/statement outside closed source grammar '+type(st).__name__)
    block(t['function'].body,{})
    if len(phases)!=4 or set(buffers_seen)!=set(t['buffers']):raise Gap('held all-source phase/allocation inventory')
    def access(n):
        if not isinstance(n,ast.Subscript) or name(n.value) not in t['buffers']:raise Gap('held expected typed buffer access')
        slices=n.slice.elts if isinstance(n.slice,ast.Tuple) else [n.slice]
        if len(slices)!=1:raise Gap('held flat source view')
        q=from_ast(slices[0],domain,canonical);return name(n.value),q
    reads={};mathphase=None;output=None
    for pos,phase in enumerate(phases):
        dst,dq=access(phase['target']);src=name(phase['value'].value) if isinstance(phase['value'],ast.Subscript) else None
        if dst in private and src in public:
            if mathphase is not None or dst in reads:raise Gap('held late/duplicate input read')
            src,sq=access(phase['value']);count=arrays[dst]['elements'];want=var('tx') if count==1 else plus(scale(var('tx'),L),var('lane'))
            if count not in (1,L) or phase['parallel']!=((T,) if count==1 else (T,L)) or private[dst]['shape']!=(T*count,) or IRTYPE[private[dst]['dtype']]!=CT[arrays[dst]['ctype']] or private[dst]['dtype']!=public[src]['dtype']:raise Gap('held source/C aggregate-private dtype/shape/domain')
            prove_equal(dq,want,domain);lo,hi=interval(sq,domain)
            if lo<0 or hi>=math.prod(public[src]['shape']):raise Gap('held input source bounds')
            if count==1 and 'lane' in names(sq):raise Gap('held scalar input changes across lanes')
            reads[dst]={'root':src,'Q':sq,'private_index':want,'phase':phase,'count':count}
        elif dst in private and mathphase is None:
            if len(reads)!=2 or dst!=output_source or phase['parallel']!=(T,L):raise Gap('held one value phase after both inputs')
            prove_equal(dq,plus(scale(var('tx'),L),var('lane')),domain);mathphase=phase
        elif dst in public:
            if mathphase is None or pos!=3 or src!=output_source or phase['parallel']!=(T,L):raise Gap('held final private/global source edge')
            _,sourceq=access(phase['value']);prove_equal(sourceq,plus(scale(var('tx'),L),var('lane')),domain);output=(dst,dq,phase)
        else:raise Gap('held unsupported source edge')
    if mathphase is None or output is None:raise Gap('held missing mathematical/output phase')
    class Fold(ast.NodeTransformer):
        def visit_Subscript(self,n):
            src,idx=access(n)
            if src not in reads:raise Gap('held math uninitialized/private/public read not covered by a source phase')
            prove_equal(idx,reads[src]['private_index'],domain);return copy.deepcopy(reads[src]['phase']['value'])
    expanded=Fold().visit(copy.deepcopy(mathphase['value']));loads=[];nodes=[];aliases=[];locations=[]
    for n in ast.walk(expanded):
        if isinstance(n,ast.Subscript):
            a=access(n)
            if a not in loads:
                source=next((k for k,r in reads.items() if (r['root'],r['Q'])==a),None)
                if source is None:raise Gap('held folded source association')
                loads.append(a);nodes.append(n);aliases.append(source);locations.append(((n.lineno,n.col_offset),))
    if len(loads)!=2 or len({root for root,q in loads})!=2 or set(m['parameters'])!={*(root for root,q in loads),output[0]}:raise Gap('held full public ABI input/output inventory')
    prove_equal(output[1],plus(scale(var('bx'),T*L),scale(var('tx'),L),var('lane')),domain)
    if math.prod(public[output[0]]['shape'])!=t['grid'][0]*T*L:raise Gap('held output completeness')
    if private[output_source]['shape']!=(T*L,) or arrays[output_source]['elements']!=L or private[output_source]['dtype']!=public[output[0]]['dtype'] or CT[arrays[output_source]['ctype']]!=IRTYPE[private[output_source]['dtype']]:raise Gap('held output source/C precision/domain')
    return {'store':mathphase['original'],'expanded_value':expanded,'loads':loads,'load_nodes':nodes,'load_source_sites':tuple(locations),'output':output[:2],'output_node':output[2]['target'],'lanes':L,'domain':domain,'environment':canonical,'bindings':{},'source_private_inputs':aliases,'source_private_output':output_source,'source_phase_inventory':[{'line':p['line'],'parallel':p['parallel'],'target':ast.unparse(p['target']),'value':ast.unparse(p['value'])} for p in phases]}
