"""Static TIR view and DLTensor data-root identities; no size-only aliases.

This is a core ABI proof. Outer public-wrapper transformations and complete
host guards remain mandatory family evidence. Workspace allocations are
reported separately and never treated as a public-input alias.
"""
import ast
import re
from .static import name,literal,UnsupportedSyntax

def tir_views(text):
    tree=ast.parse(text);public={};views={};workspace={}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name) or not isinstance(node.value,ast.Call):continue
        ident=node.targets[0].id;call=node.value;kind=name(call.func)
        if kind=='T.match_buffer':
            public[ident]={'handle':name(call.args[0]),'shape':literal(call.args[1]),'dtype':literal(call.args[2]) if len(call.args)>2 else 'float32','strides':next((literal(k.value) for k in call.keywords if k.arg=='strides'),None),'line':node.lineno}
        elif kind=='T.Buffer':
            keys={k.arg:k.value for k in call.keywords}
            if set(keys)-{'data','strides'} or 'data' not in keys or not isinstance(keys['data'],ast.Attribute) or keys['data'].attr!='data':raise UnsupportedSyntax('typed ABI: view needs exact zero-offset named data root')
            views[ident]={'root':name(keys['data'].value),'shape':literal(call.args[0]),'dtype':literal(call.args[1]),'strides':literal(keys['strides']) if 'strides' in keys else None,'line':node.lineno}
        elif kind in {'T.alloc_buffer','T.sblock_alloc_buffer'}:
            scope=next((literal(k.value) for k in call.keywords if k.arg=='scope'),'global' if kind=='T.alloc_buffer' else 'local.fragment')
            if scope=='global':workspace[ident]={'shape':literal(call.args[0]),'dtype':literal(call.args[1]) if len(call.args)>1 else 'float32','line':node.lineno}
    for ident,v in views.items():
        seen={ident};root=v['root']
        while root in views:
            if root in seen:raise UnsupportedSyntax('typed ABI: view cycle')
            seen.add(root);root=views[root]['root']
        if root not in public and root not in workspace:raise UnsupportedSyntax('typed ABI: unbound TIR data root '+root)
        v['backing']=root
        base=public.get(root,workspace.get(root))
        if v['dtype']!=base['dtype']:raise UnsupportedSyntax('typed ABI: view changes dtype without codec')
    return public,views,workspace

def bind_core(tir_text,host_text,call):
    public,views,workspace=tir_views(tir_text)
    handles={v['handle']:k for k,v in public.items()}
    order=tuple((m[1]+'_handle',int(m[2])) for m in re.finditer(r'int32_t (\w+)_handle_type_index = \(\(\(TVMFFIAny\*\)args\)\[(\d+)\]\.type_index\)',host_text))
    if len(order)!=len(public) or {h for h,_ in order}!=set(handles) or {i for _,i in order}!=set(range(len(public))):raise UnsupportedSyntax('typed ABI: public packed handle position mismatch')
    roots={}
    for match in re.finditer(r'void\* (\w+) = \(\(\(DLTensor\*\)(\w+)\)\[0\]\.data\);',host_text):
        pointer,handle=match.groups()
        if pointer in roots or handle not in handles:raise UnsupportedSyntax('typed ABI: ambiguous/nonpublic DLTensor data root')
        roots[pointer]=handles[handle]
    result=[]
    for formal,actual,pos in call['bindings']:
        if actual in roots:
            backing=roots[actual]
            if actual in views:
                if views[actual]['backing']!=backing:raise UnsupportedSyntax('typed ABI: host/TIR view backing conflict '+actual)
                record=views[actual];kind='public_view'
            elif actual in public and actual==backing:record=public[actual];kind='public_root'
            else:record=public[backing];kind='lowered_pointer_to_public_root'
            # This names only the DLTensor data backing. It does not invent a
            # logical flattened view shape or certify native element offsets.
        elif actual in workspace:
            backing=actual;record=workspace[actual];kind='workspace'
            # Full allocation/shape/lifecycle is checked by the family. This
            # association deliberately does not invent a public source alias.
            if not re.search(r'void\* '+re.escape(actual)+r'\s*=\s*TVMBackendAllocWorkspace\(',host_text):raise UnsupportedSyntax('typed ABI: workspace allocation identity is unresolved '+actual)
        else:raise UnsupportedSyntax('typed ABI: unresolved core pointer '+actual)
        result.append({'formal':formal,'host_actual':actual,'position':pos,'backing':backing,'kind':kind,**record})
    return {'public_order':tuple((handles[h],i) for h,i in order),'bindings':tuple(result),'scope':'TIR/public handle/data root and zero-offset view association; not complete wrapper/host ABI or family certification'}
