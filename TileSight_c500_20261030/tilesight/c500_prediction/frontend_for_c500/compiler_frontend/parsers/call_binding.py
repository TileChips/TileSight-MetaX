"""Static inherited public call methods. Archived Python is never executed."""
import ast
from .static import name,UnsupportedSyntax


def inherited_method(classes,cls,method,stack=()):
    if cls in stack:raise UnsupportedSyntax('frozen class inheritance cycle')
    node=classes.get(cls)
    if node is None:return None
    local=[n for n in node.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==method]
    if len(local)>1:raise UnsupportedSyntax('duplicate public method '+cls+'.'+method)
    if local:return local[0]
    for base in node.bases:
        found=inherited_method(classes,name(base),method,stack+(cls,))
        if found is not None:return found
    return None


def actual_methods(by):
    if not all(k in by for k in ('wrapper_operator_leaf','wrapper_kernel_leaf')):raise UnsupportedSyntax('actual public/kernel leaf source not archived')
    op_tree=ast.parse(by['wrapper_operator_leaf'].payload);kernel_tree=ast.parse(by['wrapper_kernel_leaf'].payload)
    op_base=ast.parse(by['wrapper_operator'].payload);kernel_base=ast.parse(by['wrapper_kernel'].payload)
    def classes(trees):
        result={}
        for tree in trees:
            for n in tree.body:
                if isinstance(n,ast.ClassDef):
                    if n.name in result and ast.dump(result[n.name])!=ast.dump(n):raise UnsupportedSyntax('duplicate frozen class identity')
                    result[n.name]=n
        return result
    op=by['invocation'].payload['op'].split('.')[-1];resolved=by['resolved'].payload
    if len(resolved)!=1:raise UnsupportedSyntax('scalar public binding requires one actual resolved kernel class')
    kernel=resolved[0]['class'].split('.')[-1]
    if resolved[0]['source_sha256']!=by['wrapper_kernel_leaf'].receipt.sha256:raise UnsupportedSyntax('actual resolved kernel source identity differs')
    of=inherited_method(classes((op_base,op_tree)),op,'_eager_forward');kf=inherited_method(classes((kernel_base,kernel_tree)),kernel,'forward')
    if of is None or kf is None:raise UnsupportedSyntax('actual inherited public call graph not statically resolved')
    return of,kf


def class_tables(by):
    def table(keys):
        return {n.name:n for k in keys for n in ast.parse(by[k].payload).body if isinstance(n,ast.ClassDef)}
    return table(('wrapper_operator','wrapper_operator_leaf')),table(('wrapper_kernel','wrapper_kernel_leaf'))


def inherited_literal(classes,cls,field):
    n=classes.get(cls)
    if n is None:return None
    for item in n.body:
        if isinstance(item,ast.Assign) and any(isinstance(t,ast.Name) and t.id==field for t in item.targets):
            try:return ast.literal_eval(item.value)
            except (ValueError,TypeError):raise UnsupportedSyntax('nonliteral call contract '+field)
        if isinstance(item,ast.AnnAssign) and name(item.target)==field and item.value is not None:return ast.literal_eval(item.value)
    for parent in n.bases:
        found=inherited_literal(classes,name(parent),field)
        if found is not None:return found
    return None


def forwarding_trace(by):
    """Source call order only. Candidate IR is never consulted.

    Handles signature aliases, direct flatten, typed no-op super and Nary
    same-shape expand/flatten. Actual transformed/expanded inputs fail closed.
    """
    of,kf=actual_methods(by);ops,kernels=class_tables(by);op=by['invocation'].payload['op'].split('.')[-1];kernel=by['resolved'].payload[0]['class'].split('.')[-1]
    metadata=by['inputs'].payload['tensors'];names={x['name'] for x in metadata};renames={};other=inherited_literal(ops,op,'_other_name')
    if other and other!='other':
        signature=by['wrapper_operator'].payload
        if not all(x in signature for x in ('p.replace(name=other_name) if p.name == "other" else p','kwargs["other"] = kwargs.pop(other_name)','return base_forward(self, *args, **kwargs)')):raise UnsupportedSyntax('public signature rename implementation not proved')
        renames['other']=other
    def public(arg):return renames.get(name(arg),name(arg))
    invokes=[]
    for n in ast.walk(of):
        if not isinstance(n,ast.Call) or len(n.args)!=len(metadata) or {public(x) for x in n.args}!=names:continue
        if name(n.func)=='kernel':invokes.append(n)
        elif isinstance(n.func,ast.Call) and name(n.func.func)=='self._kernel' and n.func.args and isinstance(n.func.args[0],ast.Tuple) and tuple(name(x) for x in n.func.args[0].elts)==tuple(name(x) for x in n.args):invokes.append(n)
    if len(invokes)!=1:raise UnsupportedSyntax('actual public call order ambiguous')
    public_order=tuple(public(x) for x in invokes[0].args)
    # A literal no-op dtype guard forwards to the inherited flat entry.
    supers=[n for n in ast.walk(kf) if isinstance(n,ast.Return) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='super().forward']
    if supers:
        args=tuple(a.arg for a in kf.args.args if a.arg!='self')
        valid=len(args)==1 and len(kf.body)==2 and isinstance(kf.body[0],ast.If) and isinstance(kf.body[1],ast.Return) and ast.unparse(kf.body[0].test)==args[0]+'.dtype != self.dtype' and len(kf.body[0].body)==1 and ast.unparse(kf.body[0].body[0])==args[0]+' = '+args[0]+'.to(self.dtype)' and all(t['dtype'] in {'float16','bfloat16','float32'} for t in metadata)
        if not valid:raise UnsupportedSyntax('super forwarding changes public values outside supported dtype guard')
        # Constructor is called with input.dtype by the archived public call.
        if not any(isinstance(n,ast.Call) and name(n.func)=='self._kernel' and any(isinstance(a,ast.Attribute) and a.attr=='dtype' for a in n.args) for n in ast.walk(of)):raise UnsupportedSyntax('constructor dtype not bound to public input')
        owner=next((cls for cls,node in kernels.items() if any(isinstance(item,ast.FunctionDef) and ast.dump(item)==ast.dump(kf) for item in node.body)),None)
        parents=kernels[owner].bases if owner else ()
        kf=next((m for base in parents if (m:=inherited_method(kernels,name(base),'forward')) is not None),None)
        if kf is None:raise UnsupportedSyntax('super target not archived')
    params=tuple(a.arg for a in kf.args.args if a.arg!='self');parameter_to_public=dict(zip(params,public_order));calls=[n for n in ast.walk(kf) if isinstance(n,ast.Call) and name(n.func)=='self._compiled_fn']
    if len(calls)==1 and all(isinstance(a,ast.Call) and name(a.func)=='_flat' and len(a.args)==1 for a in calls[0].args):
        return tuple(parameter_to_public[name(a.args[0])] for a in calls[0].args),(),{'kind':'actual inherited positional flatten','operator_line':invokes[0].lineno,'kernel_line':calls[0].lineno,'public_signature_renames':renames}
    run=[n for n in ast.walk(kf) if isinstance(n,ast.Call) and name(n.func)=='self._run']
    if len(run)!=1 or run[0].args or any(k.arg is None or not isinstance(k.value,ast.Name) for k in run[0].keywords):raise UnsupportedSyntax('kernel forward is not a supported flat/_run call')
    keywords={k.arg:parameter_to_public[name(k.value)] for k in run[0].keywords};declared=inherited_literal(kernels,kernel,'INPUTS')
    if not declared or set(keywords)!={x[0] for x in declared} or any(k not in {'tile','mask'} for _,k in declared):raise UnsupportedSyntax('Nary optional/value inputs require explicit materialization mapping')
    method=inherited_method(kernels,kernel,'_run');text=ast.unparse(method) if method else ''
    required=['[(name, kind) for name, kind in self.INPUTS if tensors.get(name) is not None]','for name, kind in present:','tensor = tensors[name]','tensor.view(torch.uint8)','args.append(_expand_flat(tensor, out_shape))','self._compiled_fn(*args).reshape(out_shape)']
    if not all(x in text for x in required):raise UnsupportedSyntax('Nary argument order/byte-view pipeline not proved')
    shapes={tuple(m['shape']) for m in metadata}
    if len(shapes)!=1:raise UnsupportedSyntax('Nary broadcast materialization is outside same-shape view domain')
    flat=by['wrapper_flat'].payload
    if not all(x in flat for x in ('def _expand_flat(','.expand(','.contiguous().reshape(-1)')):raise UnsupportedSyntax('Nary same-shape expand-flat semantics absent')
    order=tuple(keywords[n] for n,k in declared);masks=tuple(index for index,(n,k) in enumerate(declared) if k=='mask')
    return order,masks,{'kind':'frozen Nary INPUTS order -> same-shape contiguous expand/flatten; mask bool->u8 byte-view','declared_inputs':declared,'operator_line':invokes[0].lineno,'kernel_line':run[0].lineno,'run_line':method.lineno}
