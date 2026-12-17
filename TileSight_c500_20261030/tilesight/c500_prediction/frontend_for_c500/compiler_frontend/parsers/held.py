"""Static input grammar for four-phase held/private broadcast maps."""
import ast,math
from .static import tir_model,maca_model,host_model,llvm_module,name,UnsupportedSyntax
from .pointwise import public_views,private_arrays,NATIVE_VALUE_HELPERS,COORDINATES,NO_VALUE
from ..held_source import source_maps
from ..direct_space import Gap,from_ast,plus,scale
from ..families.compiled import need

def model(bundle):
    need(bundle.status=='ready','direct evidence not ready');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts})
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'direct unsupported compiler domain')
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);m['private_arrays']=private_arrays(by['compile_input'].payload);r=by['actual_config'].payload['resources'];h=host_model(by['host'].payload,m['symbol'],m['parameters'])
    need(t['grid']==tuple(r['grid_'+x] for x in 'xyz') and t['block']==tuple(r['block_'+x] for x in 'xyz') and m['threads']==math.prod(t['block']) and not m['shared'] and r['dynamic_shared_memory_bytes']==0,'direct actual launch/shared conflict')
    need([v for _,v in h['launch_integers']]==[l['extent'] for l in t['loops'] if l.get('binding','') and l['binding'].startswith('blockIdx.')]+list(t['block']),'direct host launch conflict')
    pub={k:b for k,b in t['buffers'].items() if b['scope']=='global'};expected=tuple((next(k for k,b in pub.items() if b['handle']==a),i) for i,a in enumerate(t['args']))
    need(h['public_order']==expected and all(formal==actual and actual in pub for formal,actual,pos in h['bindings']),'direct host/device/public identity differs')
    try:maps=source_maps(t,m)
    except Gap as e:raise UnsupportedSyntax('direct public domain: '+str(e)) from e
    inputs=list(dict.fromkeys(root for root,q in maps['loads']));order=[next(k for k,b in pub.items() if b['handle']==arg) for arg in t['args'] if any(pub[x]['handle']==arg for x in inputs)]
    views,proof=public_views(by,t,h,order);t['public_views']=views;maps['input_order']=order;maps['binding_proof']=proof
    ll=llvm_module(by['llvm'].payload,m['symbol']);need(len(ll['reachable'])==1 and '"target-cpu"="xcore1000"' in by['llvm'].payload,'direct defined helper/target domain')
    need(all(c in NATIVE_VALUE_HELPERS|COORDINATES|NO_VALUE for f in ll['reachable'] for i in f['instructions'] for c in i['callees']),'direct unregistered native helper')
    return (by,t,m,h,ll,r),maps

def indices(node,t,maps):
    ix=node.slice.elts if isinstance(node.slice,ast.Tuple) else [node.slice]
    return tuple(from_ast(n,maps['domain'],maps['environment'],maps['bindings']) for n in ix)

def normalize_value(maps,t):
    """A static AST view of public loads; no execution and no work count."""
    import copy
    load_nodes=maps['load_nodes']
    from .static import name
    def key(n):
        bb=t['buffers'][name(n.value)];stride=bb['strides'] or tuple(math.prod(bb['shape'][i+1:]) for i in range(len(bb['shape'])))
        return name(n.value),plus(*(scale(q,s) for q,s in zip(indices(n,t,maps),stride)))
    class Normalize(ast.NodeTransformer):
        def visit_Subscript(self,n):
            ident='direct_input_'+str(maps['loads'].index(key(n)));return ast.Subscript(value=ast.Name(id=ident),slice=ast.Name(id='lane'),ctx=ast.Load())
    return Normalize().visit(copy.deepcopy(maps['expanded_value']))
