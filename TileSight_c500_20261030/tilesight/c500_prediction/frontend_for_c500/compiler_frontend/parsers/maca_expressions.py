"""No-execution integer pointer-expression grammar for lowered vector copies."""
import ast
import re
from .static import UnsupportedSyntax
from ...execution_ir.schema import Expr

def c_expr(text):
    text=re.sub(r'\((?:int|int32_t|int64_t)\)','',text)
    text=text.replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').replace('blockIdx.z','bz')
    tree=ast.parse(text.strip(),mode='eval').body
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) is int:return Expr('const','i64',value=n.value)
        if isinstance(n,ast.Name):return Expr('symbol','i64',symbol=n.id)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return Expr('sub','i64',(Expr('const','i64',value=0),visit(n.operand)))
        kinds={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.FloorDiv:'floordiv',ast.Mod:'mod',ast.RShift:'shift_right',ast.LShift:'shift_left',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor'}
        if isinstance(n,ast.BinOp) and type(n.op) in kinds:return Expr(kinds[type(n.op)],'i64',(visit(n.left),visit(n.right)))
        raise UnsupportedSyntax('unsupported lowered integer pointer expression '+ast.dump(n))
    return visit(tree)

def vector_access(text):
    match=re.search(r'\*\((uint2|uint4|float4)\*\)\(',text)
    if not match:return None
    begin=match.end();depth=1;end=begin
    while end<len(text) and depth:
        if text[end]=='(':depth+=1
        elif text[end]==')':depth-=1
        end+=1
    if depth:raise UnsupportedSyntax('unbalanced lowered vector access')
    pointer=text[begin:end-1]
    # Only peel the spelling of a typed pointer cast. Mathematical/storage
    # dtype stays in Buffer/MathTypes; this parser returns integer indices.
    pointer=re.sub(r'\((?:half_t|bfloat16_t|float|int|uint2|uint4)\s*\*\)','',pointer)
    pointer=pointer.replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').replace('blockIdx.z','bz')
    pointer=re.sub(r'\((?:int|int32_t|int64_t)\)','',pointer)
    node=ast.parse(pointer.strip(),mode='eval').body
    if isinstance(node,ast.Name):root=node.id;offset='0'
    elif isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add) and isinstance(node.left,ast.Name):root=node.left.id;offset=ast.unparse(node.right)
    else:raise UnsupportedSyntax('pointer root not uniquely bound '+pointer)
    return {'buffer':root,'offset':c_expr(offset),'bytes':8 if match[1]=='uint2' else 16,'vector_type':match[1]}

def copy_accesses(text):
    rows=[]
    for line_number,line in enumerate(text.splitlines(),1):
        if '=' not in line:continue
        left,right=line.split('=',1)
        try:a=vector_access(left);b=vector_access(right)
        except SyntaxError as error:raise UnsupportedSyntax(str(error)) from error
        if a or b:rows.append({'line':line_number,'left':a,'right':b,'text':line.strip()})
    return tuple(rows)

def scalar_memory_access(text):
    """Parse one closed scalar array access used by BMM fragment staging.

    This is intentionally separate from ``vector_access``: it records the
    exact scalar element offset for ``B_local[i] = ((half_t*)b_smem)[j]`` and
    does not turn arbitrary C expressions into executable code.
    """
    s=text.strip().rstrip(';').strip()
    # Direct scalar local arrays, currently used for MMA B fragments.
    m=re.match(r'^([A-Za-z_]\w*)\s*\[',s)
    dtype=None
    if m:
        buffer=m.group(1);start=s.find('[',m.start());dtype='half_t'
    else:
        # Typed scalar loads from the actual shared pointer.
        m=re.match(r'^\(\(\s*(half_t|bfloat16_t|float|int|uint32_t)\s*\*\s*\)\s*([A-Za-z_]\w*)\s*\)\s*\[',s)
        if not m:return None
        dtype,buffer=m.group(1),m.group(2);start=s.find('[',m.start())
    depth=0;end=None
    for i in range(start,len(s)):
        if s[i]=='[':depth+=1
        elif s[i]==']':
            depth-=1
            if depth==0:end=i;break
    if end is None:raise UnsupportedSyntax('unclosed scalar memory index '+s[:120])
    suffix=s[end+1:].strip()
    if suffix and not suffix.startswith(')'):
        raise UnsupportedSyntax('scalar memory access has unowned trailing syntax '+suffix[:80])
    sizes={'half_t':2,'bfloat16_t':2,'float':4,'int':4,'uint32_t':4}
    return {'buffer':buffer,'offset':c_expr(s[start+1:end]),'bytes':sizes[dtype],'vector_type':'scalar'}

def scalar_copy_accesses(text):
    """Return explicit assignment endpoints for vector or closed scalar sites."""
    rows=[]
    for line_number,line in enumerate(text.splitlines(),1):
        if '=' not in line:continue
        left,right=line.split('=',1)
        try:
            a=vector_access(left) or scalar_memory_access(left)
            b=vector_access(right) or scalar_memory_access(right)
        except SyntaxError as error:raise UnsupportedSyntax(str(error)) from error
        if a or b:rows.append({'line':line_number,'left':a,'right':b,'text':line.strip()})
    return tuple(rows)
