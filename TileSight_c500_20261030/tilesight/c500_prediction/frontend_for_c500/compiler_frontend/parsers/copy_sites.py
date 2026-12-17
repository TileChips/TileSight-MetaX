"""Static physical vector-copy sites, distinct from value/packing operations."""
import ast,re
from .static import UnsupportedSyntax
from ...execution_ir.schema import Expr
WIDTH={'uint1':4,'uint2':8,'uint4':16,'int':4,'uint':4,'int2':8,'int4':16,'float2':8,'float4':16,'ulonglong2':16,'int64_t':8}

def integer(text):
    text=re.sub(r'\((?:int|unsigned int|int32_t|int64_t|uint64_t)\)','',text).replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').replace('blockIdx.z','bz')
    tree=ast.parse(text.strip(),mode='eval').body
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) is int:return Expr('const','i64',value=n.value)
        if isinstance(n,ast.Name):return Expr('symbol','i64',symbol=n.id)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return Expr('sub','i64',(Expr('const','i64',value=0),visit(n.operand)))
        ops={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'floordiv',ast.FloorDiv:'floordiv',ast.Mod:'mod',ast.RShift:'shift_right',ast.LShift:'shift_left',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor'}
        if isinstance(n,ast.BinOp) and type(n.op) in ops:return Expr(ops[type(n.op)],'i64',(visit(n.left),visit(n.right)))
        raise UnsupportedSyntax('unregistered static copy address '+ast.unparse(n))
    return visit(tree)

def access(text):
    match=re.search(r'\*\(('+'|'.join(WIDTH)+r')\*\)\(',text)
    if not match:return None
    start=match.end();end=start;depth=1
    while end<len(text) and depth:
        if text[end]=='(':depth+=1
        elif text[end]==')':depth-=1
        end+=1
    if depth:raise UnsupportedSyntax('unbalanced physical copy')
    expression=text[start:end-1];expression=re.sub(r'\((?:half_t|bfloat16_t|float|signed char|unsigned char|uchar|uint8_t|int8_t|int)\s*\*\)','',expression)
    expression=expression.replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').replace('blockIdx.z','bz');expression=re.sub(r'\((?:int|int32_t|int64_t)\)','',expression)
    node=ast.parse(expression.strip(),mode='eval').body
    if isinstance(node,ast.Name):root=node.id;offset=Expr('const','i64',value=0)
    elif isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add) and isinstance(node.left,ast.Name):root=node.left.id;offset=integer(ast.unparse(node.right))
    else:raise UnsupportedSyntax('physical copy root is not a named buffer '+expression)
    return {'buffer':root,'offset':offset,'bytes':WIDTH[match[1]],'type':match[1]}

def public_copies(text,global_names):
    sites=[];pattern=re.compile(r'(?<![\w.])(?:'+'|'.join(re.escape(k) for k in global_names)+r')(?!\w)')
    for line_number,line in enumerate(text.splitlines(),1):
        if not pattern.search(line) or '=' not in line or '*(' not in line:continue
        left,right=line.split('=',1);a,b=access(left),access(right)
        if a is not None and a['buffer'] in global_names or b is not None and b['buffer'] in global_names:sites.append({'source':b,'destination':a,'line':line_number})
    return tuple(sites)

def vector_copy_sites(text):
    """All explicit vector/word endpoints in the same closed pointer grammar.

    Unlike public_copies this also inventories private/shared word transfers.
    It does not reinterpret scalar dtype or infer an absent temporary endpoint.
    """
    result=[]
    for line,body in enumerate(text.splitlines(),1):
        if '=' not in body:continue
        left,right=body.split('=',1)
        a,b=access(left),access(right)
        if a is not None or b is not None:result.append({'line':line,'left':a,'right':b,'text':body.strip()})
    return tuple(result)

def named_storage_copy_sites(text,roots):
    """Physical storage endpoints, excluding named vector-value carriers.

    A complete native/source value contract must separately cover the lines
    omitted here. This helper is a memory-site inventory, not full coverage.
    It never treats &v.x reinterpretation as another on-chip memory transfer.
    """
    pattern=re.compile(r'(?<![\w.])(?:'+'|'.join(re.escape(k)for k in roots)+r')(?!\w)')
    selected='\n'.join(line if pattern.search(line)else'' for line in text.splitlines())
    return vector_copy_sites(selected)
