"""Bounded static selection helpers for multi-kernel MACA/TIR archives.

These parsers never execute archived Python or C++. They select only a unique
launch region which agrees with the separately pinned actual launch record.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .static import UnsupportedSyntax, literal, name, split_args


@dataclass(frozen=True)
class TirLaunchRegion:
    function: str
    start_line: int
    end_line: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    block_axis_order: tuple[tuple[str, int], ...]
    node: ast.For
    function_node: ast.FunctionDef


@dataclass(frozen=True)
class CKernelDefinition:
    symbol: str
    threads: int
    line: int
    end_line: int
    parameters: tuple[str, ...]
    source: str


def _parent_table(root):
    return {child: parent for parent in ast.walk(root) for child in ast.iter_child_nodes(parent)}


def _thread_binding(node):
    if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
        return None
    if name(node.iter.func) != "T.thread_binding" or len(node.iter.args) != 1:
        return None
    axes = [kw for kw in node.iter.keywords if kw.arg == "thread"]
    if len(axes) != 1:
        return None
    axis = literal(axes[0].value)
    if axis not in {"blockIdx.x", "blockIdx.y", "blockIdx.z", "threadIdx.x", "threadIdx.y", "threadIdx.z"}:
        raise UnsupportedSyntax("unknown TIR thread-binding axis " + str(axis))
    extent = literal(node.iter.args[0])
    if type(extent) is not int or extent <= 0:
        raise UnsupportedSyntax("nonpositive/nonliteral TIR launch extent")
    return axis, extent


def tir_launch_regions(text: str) -> tuple[TirLaunchRegion, ...]:
    """Enumerate complete top-level launch nests in one or more PrimFuncs."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise UnsupportedSyntax("TIR static Python syntax: " + str(exc)) from exc
    result = []
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        parents = _parent_table(fn)
        bindings = {n: _thread_binding(n) for n in ast.walk(fn) if _thread_binding(n)}
        # A launch region is the outermost blockIdx loop. Nested block axes and
        # threadIdx loops belong to that region; later sibling regions remain
        # independent candidates.
        candidates = []
        for node, (axis, _extent) in bindings.items():
            if not axis.startswith("blockIdx."):
                continue
            p = parents.get(node); nested = False
            while p is not None and p is not fn:
                if p in bindings and bindings[p][0].startswith("blockIdx."):
                    nested = True; break
                p = parents.get(p)
            if not nested:
                candidates.append(node)
        for root in candidates:
            axes = {}
            for node in ast.walk(root):
                binding = bindings.get(node)
                if binding:
                    axis, extent = binding
                    if axis in axes:
                        raise UnsupportedSyntax("duplicate TIR launch axis in one region: " + axis)
                    axes[axis] = extent
            if not any(x.startswith("blockIdx.") for x in axes) or not any(x.startswith("threadIdx.") for x in axes):
                continue
            grid = tuple(axes.get("blockIdx." + x, 1) for x in "xyz")
            block = tuple(axes.get("threadIdx." + x, 1) for x in "xyz")
            block_order = tuple((axis, extent) for node, (axis, extent) in sorted(
                ((n, bindings[n]) for n in ast.walk(root) if n in bindings and bindings[n][0].startswith("blockIdx.")),
                key=lambda item: item[0].lineno))
            result.append(TirLaunchRegion(fn.name, root.lineno, root.end_lineno or root.lineno,
                                          grid, block, block_order, root, fn))
    return tuple(result)


def select_tir_region(text: str, grid, block) -> TirLaunchRegion:
    regions = tir_launch_regions(text)
    match = [x for x in regions if x.grid == tuple(grid) and x.block == tuple(block)]
    if len(match) != 1:
        raise UnsupportedSyntax("TIR launch-region association requires one exact actual grid/block match; found " + str(len(match)))
    return match[0]


def c_kernel_definitions(text: str) -> tuple[CKernelDefinition, ...]:
    """Parse definitions and exact function bodies without choosing by order."""
    header = re.compile(r'extern\s+"C"\s+__global__\s+void\s+__launch_bounds__\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*([A-Za-z_][\w:]*)\s*\(([^)]*)\)\s*\{')
    out = []
    for match in header.finditer(text):
        start = match.end() - 1; depth = 0; quote = None; escape = False; line_comment = False; block_comment = False; end = None
        i = start
        while i < len(text):
            ch = text[i]; nxt = text[i + 1] if i + 1 < len(text) else ""
            if line_comment:
                if ch == "\n": line_comment = False
            elif block_comment:
                if ch == "*" and nxt == "/": block_comment = False; i += 1
            elif quote:
                if escape: escape = False
                elif ch == "\\": escape = True
                elif ch == quote: quote = None
            elif ch == "/" and nxt == "/": line_comment = True; i += 1
            elif ch == "/" and nxt == "*": block_comment = True; i += 1
            elif ch in {"'", '"'}: quote = ch
            elif ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0: end = i + 1; break
                if depth < 0: raise UnsupportedSyntax("MACA brace underflow")
            i += 1
        if end is None: raise UnsupportedSyntax("unclosed MACA kernel definition " + match[3])
        params = []
        for arg in split_args(match[4]):
            found = re.search(r"([A-Za-z_]\w*)\s*$", arg)
            if not found: raise UnsupportedSyntax("unresolved MACA formal parameter: " + arg)
            params.append(found.group(1))
        out.append(CKernelDefinition(match[3], int(match[1]), text.count("\n", 0, match.start()) + 1,
                                     text.count("\n", 0, end) + 1, tuple(params), text[match.start():end]))
    if not out:
        raise UnsupportedSyntax("no bounded MACA __global__ kernel definitions")
    if len({x.symbol for x in out}) != len(out):
        raise UnsupportedSyntax("duplicate MACA kernel definition symbol")
    return tuple(out)


def select_c_kernel(text: str, symbol: str | None = None) -> CKernelDefinition:
    definitions = c_kernel_definitions(text)
    matches = [x for x in definitions if x.symbol == symbol] if symbol else list(definitions)
    if len(matches) != 1:
        raise UnsupportedSyntax("MACA core selection requires one recorded symbol or unique kernel; found " + str(len(matches)))
    return matches[0]


def host_call_bindings(text: str, symbol: str, formals: tuple[str, ...]):
    """Return ordered packed pointer bindings and launch integers for one call."""
    call_re = re.compile(r"TVMFFIFunctionCall\(\s*" + re.escape(symbol) + r"_packed\s*,\s*\(TVMFFIAny\*\)\s*stack_ffi_any\s*,\s*(\d+)\s*,")
    calls = list(call_re.finditer(text))
    if len(calls) != 1:
        raise UnsupportedSyntax("host must contain one exact packed call for selected core; found " + str(len(calls)))
    call = calls[0]; count = int(call[1])
    prior = list(re.finditer(r"TVMFFIFunctionCall\(", text[:call.start()]))
    start = prior[-1].end() if prior else 0
    # The previous call has nested parentheses. Start after its terminating
    # semicolon so earlier auxiliary pointer slots cannot leak into this call.
    if prior:
        semi = text.find(";", prior[-1].start())
        if semi < 0 or semi >= call.start(): raise UnsupportedSyntax("host previous call boundary unresolved")
        start = semi + 1
    region = text[start:call.start()]
    pointer_pattern = re.compile(r"stack_ffi_any\)\s*\[(\d+)\]\.v_ptr\)\s*=\s*([A-Za-z_]\w*)\s*;")
    integer_pattern = re.compile(r"stack_ffi_any\)\s*\[(\d+)\]\.v_int64\)\s*=\s*\(?\s*(?:\(int64_t\)\s*)?(-?\d+)\s*\)?\s*;")
    pointers = {}
    for m in pointer_pattern.finditer(region): pointers[int(m[1])] = m[2]
    ints = {}
    for m in integer_pattern.finditer(region): ints[int(m[1])] = int(m[2])
    if tuple(sorted(pointers)) != tuple(range(len(formals))):
        raise UnsupportedSyntax("host pointer slots do not match selected kernel ABI")
    if count < len(formals) or count > len(formals) + 7:
        raise UnsupportedSyntax("host packed argument count outside pointer+launch contract")
    launch_slots = tuple(range(len(formals), count))
    if any(i not in ints for i in launch_slots):
        raise UnsupportedSyntax("host selected launch has missing/nonliteral integer argument")
    return {
        "symbol": symbol,
        "call_line": text.count("\n", 0, call.start()) + 1,
        "argument_count": count,
        "bindings": tuple((formal, pointers[i], i) for i, formal in enumerate(formals)),
        "launch_integers": tuple(ints[i] for i in launch_slots),
        "call_region": text[start:call.end()],
    }
