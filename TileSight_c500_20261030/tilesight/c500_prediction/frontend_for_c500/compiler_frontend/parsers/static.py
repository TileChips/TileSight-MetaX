"""Bounded, no-execution grammar for archived TileLang 0.1.13 / MACA LLVM19.

This parses structure/SSA/CFG, not final ISA. Unsupported syntax is explicit.
"""
import ast
import re
from dataclasses import dataclass

BACKEND = "cpython-ast3.12+llvm19-maca-ssa-cfg/1"
TARGET = "mxc-metax-macahca"
class UnsupportedSyntax(ValueError): pass

def name(node):
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute): return name(node.value)+"."+node.attr
    return ""

def literal(node):
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node,(ast.Tuple,ast.List)): return tuple(literal(x) for x in node.elts)
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub): return -literal(node.operand)
    raise UnsupportedSyntax("nonliteral at line %s" % getattr(node,"lineno","?"))

def call(node, suffix): return isinstance(node,ast.Call) and name(node.func).split(".")[-1]==suffix

def tir_model(text):
    tree=ast.parse(text);funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef)]
    if len(funcs)!=1: raise UnsupportedSyntax("one PrimFunc required in M1 support domain")
    fn=funcs[0];buffers={};loops=[];stores=[];calls=[];grid={};block={}
    for n in ast.walk(fn):
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Call):
            kind=name(n.value.func).split(".")[-1];args=n.value.args
            if kind in {"match_buffer","sblock_alloc_buffer"}:
                pos=1 if kind=="match_buffer" else 0;dt=literal(args[pos+1]) if len(args)>pos+1 else "float32"
                buffers[n.targets[0].id]={"shape":literal(args[pos]),"dtype":dt,"scope":next((literal(k.value) for k in n.value.keywords if k.arg=="scope"),"global"),
                    "strides":next((literal(k.value) for k in n.value.keywords if k.arg=="strides"),None),"handle":name(args[0]) if kind=="match_buffer" else None,"line":n.lineno,"node":n}
        if isinstance(n,ast.For):
            if not isinstance(n.iter,ast.Call) or not n.iter.args: raise UnsupportedSyntax("loop iterator")
            kind=name(n.iter.func);extent=literal(n.iter.args[0]);binding=next((literal(k.value) for k in n.iter.keywords if k.arg=="thread"),None)
            loops.append({"variable":name(n.target),"kind":kind,"extent":extent,"binding":binding,"line":n.lineno,"end_line":n.end_lineno,"node":n})
            if binding and binding.startswith("blockIdx."):grid[binding[-1]]=extent
            if binding and binding.startswith("threadIdx."):block[binding[-1]]=extent
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Subscript):stores.append(n)
        if isinstance(n,ast.Call):calls.append(n)
    if not grid or not block:raise UnsupportedSyntax("no explicit kernel launch domains")
    return {"tree":tree,"function":fn,"buffers":buffers,"loops":loops,"stores":stores,"calls":calls,
            "grid":tuple(grid.get(x,1) for x in "xyz"),"block":tuple(block.get(x,1) for x in "xyz"),"args":tuple(x.arg for x in fn.args.args)}


def split_args(text):
    parts=[];start=0;depth=0
    for i,ch in enumerate(text):
        if ch in "(<[{":depth+=1
        elif ch in ")>]}":depth-=1
        elif ch=="," and depth==0:parts.append(text[start:i].strip());start=i+1
    parts.append(text[start:].strip());return parts


def llvm_module(text, target):
    if 'target triple = "'+TARGET+'"' not in text:raise UnsupportedSyntax("unsupported LLVM target triple")
    lines=text.splitlines();functions={};current=None;block=None
    types=set(re.findall(r"^(%[\w.]+) = type",text,re.M))
    for i,line in enumerate(lines,1):
        m=re.match(r"define .*?@([\w.$]+)\((.*)\).*\{",line)
        if m:
            if current is not None:raise UnsupportedSyntax("nested LLVM define")
            args=tuple(re.findall(r"%([\w.$-]+)",m[2]));current={"symbol":m[1],"parameters":args,"header":line,"line":i,"blocks":[],"instructions":[]};functions[m[1]]=current;block=None;continue
        if current is None:continue
        if line=="}":current["end_line"]=i;current=None;continue
        if not line.strip() or line.lstrip().startswith(';'):continue
        label=re.match(r"^([\w.$-]+):",line)
        if label:block=label[1];current["blocks"].append(block);continue
        if block is None:raise UnsupportedSyntax("instruction without basic block")
        source=line.strip();body=re.split(r",\s*!",source)[0]
        assign=re.match(r"%([\w.$-]+) = (.*)",body);result=assign[1] if assign else None;rhs=assign[2] if assign else body
        words=rhs.split();opcode=next((x for x in words if x not in {"tail","musttail","notail"}),"")
        if opcode in {"switch","indirectbr","invoke","callbr"}:raise UnsupportedSyntax("M1 grammar does not support "+opcode)
        callees=tuple(re.findall(r"@([\w.$]+)\(",rhs)) if opcode=="call" else ()
        if opcode=="call" and not callees:raise UnsupportedSyntax("indirect call closure unknown")
        operands=tuple(x for x in re.findall(r"%([\w.$-]+)",rhs) if "%"+x not in types)
        successors=tuple(re.findall(r"label %([\w.$-]+)",rhs))
        # Full instruction is retained as the typed LLVM expression syntax;
        # operand IDs/CFG edges are separately validated, never just counted.
        rep=re.search(r"(<[0-9]+ x [^>]+>|ptr(?: addrspace\([0-9]+\))?|i[0-9]+|half|float|double|void)",rhs)
        representation=rep[0] if rep else "unknown"
        if opcode in {"fcmp","icmp"}:representation="i1"
        elif opcode=="getelementptr":representation="ptr"
        elif opcode in {"bitcast","fptrunc","fpext","zext","sext","trunc","addrspacecast"} and " to " in rhs:representation=rhs.rsplit(" to ",1)[1].split(",")[0].strip()
        current["instructions"].append({"id":result or "site_"+str(i),"result":result,"opcode":opcode,"representation_type":representation,
            "operands":operands,"successors":successors,"callees":callees,"block":block,"line":i,"text":body})
    if current:raise UnsupportedSyntax("unclosed LLVM function")
    if target not in functions or "metaxgpu_kernel" not in functions[target]["header"]:raise UnsupportedSyntax("selected symbol is not an archived kernel")
    reached=[];todo=[target]
    while todo:
        symbol=todo.pop()
        if symbol in reached:continue
        reached.append(symbol)
        for instruction in functions[symbol]["instructions"]:
            todo.extend(c for c in instruction["callees"] if c in functions)
    for symbol in reached:
        fn=functions[symbol];ids=set(fn["parameters"])|{x["result"] for x in fn["instructions"] if x["result"]}|set(fn["blocks"])
        for ins in fn["instructions"]:
            missing=set(ins["operands"])-ids
            if missing:raise UnsupportedSyntax("unresolved LLVM SSA %s: %s"%(symbol,sorted(missing)))
            if not set(ins["successors"])<=set(fn["blocks"]):raise UnsupportedSyntax("LLVM CFG target missing")
    return {"target":target,"reachable":tuple(functions[s] for s in reached),"excluded_functions":tuple(s for s in functions if s not in reached),"backend":BACKEND}


def maca_model(text):
    definitions=list(re.finditer(r'extern "C" __global__ void __launch_bounds__\((\d+),\s*(\d+)\)\s+(\w+)\(([^\n]*)\) \{',text))
    if len(definitions)!=1:raise UnsupportedSyntax("M1 one-kernel MACA grammar")
    m=definitions[0];params=[]
    for arg in split_args(m[4]):
        p=re.search(r"([\w]+)\s*$",arg)
        if not p:raise UnsupportedSyntax("MACA formal parameter")
        params.append(p[1])
    loops=tuple({"variable":m[1],"extent":int(m[2]),"line":text[:m.start()].count("\n")+1} for m in re.finditer(r"for \(int (\w+) = 0; \1 < (\d+); \+\+\1\)",text))
    static_shared=tuple({"buffer":m[1],"arena":m[2],"byte_offset":int(m[3]),"line":text[:m.start()].count("\n")+1,"kind":"static_offset"} for m in re.finditer(r"void\* (\w+) = .*?\(char\*\)(\w+) \+ (\d+)\)\);",text))
    dynamic_decls=list(re.finditer(r"extern\s+__shared__\s+__align__\((\d+)\)\s+[\w:]+\s+(\w+)\s*\[\s*\]\s*;",text))
    if dynamic_decls and len(dynamic_decls)!=1:raise UnsupportedSyntax("ambiguous dynamic shared-memory declaration")
    dynamic_shared=tuple({"buffer":m[2],"byte_offset":0,"line":text[:m.start()].count("\n")+1,"kind":"dynamic_external","alignment":int(m[1])} for m in dynamic_decls)
    if dynamic_shared and static_shared:
        # Generated TileLang C++ commonly declares one dynamic arena and then
        # creates typed views at byte offsets. Accept only when every view is
        # explicitly derived from that one declared arena; unrelated or
        # ambiguous pointer bases remain unsupported.
        arenas={item["buffer"] for item in dynamic_shared}
        if len(arenas)!=1 or any(item.get("arena") not in arenas for item in static_shared):
            raise UnsupportedSyntax("mixed dynamic shared pointers do not share one declared byte arena")
    shared=static_shared+dynamic_shared
    # BF16 local vectors occur in real compiled kernels like half_t vectors.
    # Retain their storage type and declaration site as compiler evidence.
    arrays=tuple({"buffer":m[2],"ctype":m[1],"elements":int(m[3]),"line":text[:m.start()].count("\n")+1} for m in re.finditer(r"(half_t|bfloat16_t|float|int64_t|int) (\w+)\[(\d+)\];",text))
    if len({a['buffer'] for a in arrays})!=len(arrays):
        raise UnsupportedSyntax('distinct lexical private-array declarations reuse a buffer name; scoped lowering unsupported')
    return {"symbol":m[3],"threads":int(m[1]),"parameters":tuple(params),"loops":loops,"shared":shared,"private_arrays":arrays,
            "barrier_lines":tuple(i for i,line in enumerate(text.splitlines(),1) if "__syncthreads();" in line),
            "break_lines":tuple(i for i,line in enumerate(text.splitlines(),1) if line.strip()=="break;")}


def host_model(text, symbol, formals):
    public=tuple((m[1],int(m[2])) for m in re.finditer(r"int32_t (\w+)_handle_type_index = \(\(\(TVMFFIAny\*\)args\)\[(\d+)\].type_index\)",text))
    pointers=tuple((int(m[1]),m[2]) for m in re.finditer(r"stack_ffi_any\)\[(\d+)\].v_ptr\) = (\w+);",text))
    if len(pointers)!=len(formals) or [x[0] for x in pointers]!=list(range(len(formals))):raise UnsupportedSyntax("host formal position ambiguity")
    if symbol+'_packed' not in text or '"'+symbol+'"' not in text:raise UnsupportedSyntax("host target symbol mismatch")
    bindings=tuple((formal,pointers[i][1],i) for i,formal in enumerate(formals))
    counts=re.findall(r"TVMFFIFunctionCall\("+re.escape(symbol)+r"_packed, \(TVMFFIAny\*\) stack_ffi_any, (\d+),",text)
    if len(counts)!=1:raise UnsupportedSyntax("host target call not unique")
    count=int(counts[0]);slots={}
    for match in re.finditer(r"stack_ffi_any\)\[(\d+)\].v_int64\) = ([^;]+);",text):
        rhs=match[2].replace("int64_t","").replace("(","").replace(")","").strip()
        if re.fullmatch(r"-?\d+",rhs):slots[int(match[1])]=int(rhs)
    integers=tuple((i,slots[i]) for i in range(len(formals),count) if i in slots)
    if len(integers)!=count-len(formals):raise UnsupportedSyntax("host launch nonliteral or missing integer")
    return {"public_order":public,"bindings":bindings,"launch_integers":integers}
