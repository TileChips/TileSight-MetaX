"""TS C500 execution IR v1.0. Control is richer than the official Program.

A serializable contract, not an extractor or numerical interpreter. All counts
are per node invocation unless explicit domain IDs are listed. Evidence layers
are provenance links and never additive execution counts.
"""
from __future__ import annotations
from dataclasses import dataclass, fields, is_dataclass, MISSING
from typing import Union, get_type_hints, get_origin, get_args
import json
import types

VERSION = "ts-c500.execution-ir/1.3"
SUPPORTED_VERSIONS = ("ts-c500.execution-ir/1.0", "ts-c500.execution-ir/1.1", "ts-c500.execution-ir/1.2", VERSION)
_TYPES = {}
def record(cls):
    cls = dataclass(frozen=True)(cls)
    _TYPES[cls.__name__] = cls
    return cls

@record
class Unknown:
    reason: str
    impact: str

@record
class Diagnostic:
    code: str
    severity: str
    message: str
    references: tuple[str, ...] = ()
    impact: str = ""

@record
class SourceRef:
    artifact_id: str
    sha256: str
    layer: str
    locator: str
    compile_instance: str
    origin: str = "static_parse"

@record
class Scope:
    id: str
    parent: str | None
    kind: str

@record
class Symbol:
    id: str
    dtype: str
    scope: str
    role: str

@record
class Expr:
    op: str
    dtype: str
    args: tuple[Expr, ...] = ()
    value: int | float | bool | None = None
    symbol: str | None = None
    buffer: str | None = None

@record
class Fact:
    origin: str
    value: int | float | str | bool | Unknown
    unit: str
    sources: tuple[SourceRef, ...]
    derivation: str = ""

@record
class Buffer:
    id: str
    scope: str
    space: str
    storage_dtype: str
    shape: tuple[Expr, ...]
    strides: tuple[Expr, ...]
    layout: str | Unknown
    alias_of: str | None = None
    byte_offset: Expr | None = None
    lifetime: str = ""
    identity: str = "workspace"
    sources: tuple[SourceRef, ...] = ()

@record
class Domain:
    id: str
    scope: str
    kind: str
    iterator: str
    extent: Expr | Unknown
    active: Expr | None
    dimension: str
    participation: str
    sources: tuple[SourceRef, ...]

@record
class MathTypes:
    mathematical: str | Unknown
    storage: str | Unknown
    llvm_representation: str | Unknown
    execution_work: str | Unknown
    program_pricing: str | Unknown
    rounding: str | Unknown

@record
class Address:
    buffer: str
    indices: tuple[Expr, ...]
    byte_offset: Expr
    mask: Expr
    space: str

@record
class Work:
    source_sites: int
    per_invocation: Expr | Unknown
    unit: str
    domains: tuple[str, ...]
    incorporated_domains: tuple[str, ...]
    actual_executions: Expr | Unknown
    billed_amount: Expr | Unknown
    billing_unit: str
    conversion_rule: str | Unknown

@record
class SyncSpec:
    kind: str
    scope: str
    participants: tuple[str, ...]
    memory_order: str

@record
class MatrixOperation:
    m: int
    n: int
    k: int
    transpose_a: bool
    transpose_b: bool
    compute_dtype: str
    accumulation_dtype: str
    layout_basis: str

@record
class ExchangeOperation:
    kind: str
    source_buffer: str
    old_buffer: str
    group_width: int
    control: int
    row_mask: int
    bank_mask: int
    bound_ctrl: bool
    lane_index: Expr | None = None

@record
class NativeSupport:
    kind: str
    instruction_ids: tuple[str, ...]
    nominal_work: int
    count_basis: str
    pricing_rule: str
    side_effects: tuple[str, ...]

@record
class NativeInstruction:
    id: str
    result: str | None
    opcode: str
    representation_type: str
    operands: tuple[str, ...]
    successors: tuple[str, ...]
    callees: tuple[str, ...]
    block: str
    expression_syntax: str
    source: SourceRef

@record
class NativeFunction:
    symbol: str
    parameters: tuple[str, ...]
    blocks: tuple[str, ...]
    instructions: tuple[NativeInstruction, ...]
    reachable_from: str

@record
class PrimitiveWork:
    """LLVM value work normalized per canonical scalar, never cost fitted.

    A numerator/denominator records CSE/vector normalization exactly. True
    representation and pricing precision are distinct. Macro internal work is
    assigned to one owner; actual path count can remain unknown.
    """
    id: str
    op_class: str
    execution_dtype: str
    pricing_dtype: str
    engine: str
    numerator: int
    denominator: int
    unit: str
    source_instructions: tuple[SourceRef, ...]
    coverage: str
    path_policy: str
    actual_count: Expr | Unknown
    semantic_flops_per_op: float = 0.0

@record
class Node:
    id: str
    kind: str
    scope: str
    sources: tuple[SourceRef, ...]
    children: tuple[str, ...] = ()
    domain: str | None = None
    condition: Expr | None = None
    expression: Expr | None = None
    address: Address | None = None
    outputs: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    types: MathTypes | None = None
    work: Work | None = None
    sync: SyncSpec | None = None
    buffer_reads: tuple[str, ...] = ()
    buffer_writes: tuple[str, ...] = ()
    destination_address: Address | None = None
    matrix: MatrixOperation | None = None
    semantic_role: str = ""
    exchange: ExchangeOperation | None = None
    native_support: NativeSupport | None = None
    primitive_work: tuple[PrimitiveWork, ...] = ()

@record
class Dependency:
    id: str
    kind: str
    source: str
    target: str
    value: str | None
    loop: str | None
    distance: int
    sources: tuple[SourceRef, ...]

@record
class Binding:
    formal: str
    actual: str
    position: int
    identity: str
    sources: tuple[SourceRef, ...]

@record
class Stage:
    id: str
    ordinal: int
    symbol: str
    role: str
    compile_instance: str
    device_sha256: str
    host_sha256: str
    grid: tuple[Fact, ...]
    block: tuple[Fact, ...]
    bindings: tuple[Binding, ...]
    roots: tuple[str, ...]
    sources: tuple[SourceRef, ...]

@record
class Resource:
    name: str
    scope: str
    basis: str
    fact: Fact
    model_consumed: bool

@record
class Alignment:
    id: str
    relation: str
    sources: tuple[SourceRef, ...]
    nodes: tuple[str, ...]
    proof: str

@record
class Coverage:
    id: str
    macro: str
    expanded: tuple[str, ...]
    charging: str
    rule_id: str

@record
class ExecutionIR:
    schema: str
    case_id: str
    frontend_version: str
    rule_versions: tuple[str, ...]
    fixture_kind: str
    scopes: tuple[Scope, ...]
    symbols: tuple[Symbol, ...]
    buffers: tuple[Buffer, ...]
    domains: tuple[Domain, ...]
    nodes: tuple[Node, ...]
    dependencies: tuple[Dependency, ...]
    stages: tuple[Stage, ...]
    resources: tuple[Resource, ...] = ()
    alignments: tuple[Alignment, ...] = ()
    coverage: tuple[Coverage, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    native_functions: tuple[NativeFunction, ...] = ()
    excluded_functions: tuple[str, ...] = ()

    def to_json(self):
        return json.dumps(encode(self), sort_keys=True, indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text):
        obj = decode(json.loads(text))
        if not isinstance(obj, cls):
            raise ValueError("expected ExecutionIR")
        return obj


def encode(obj):
    if is_dataclass(obj):
        return {"$type": type(obj).__name__, **{f.name: encode(getattr(obj, f.name)) for f in fields(obj) if f.name != "primitive_work" or getattr(obj, f.name)}}
    if isinstance(obj, tuple):
        return [encode(x) for x in obj]
    return obj


def _matches(v, t):
    origin = get_origin(t)
    if origin in (Union, types.UnionType):
        return any(_matches(v, x) for x in get_args(t))
    if origin is tuple:
        a = get_args(t)
        return isinstance(v, tuple) and (all(_matches(x, a[0]) for x in v) if len(a) == 2 and a[1] is Ellipsis
                                        else len(v) == len(a) and all(_matches(x, y) for x, y in zip(v, a)))
    if t is float:
        return type(v) in (float, int)
    if t is int:
        return type(v) is int
    return isinstance(v, t)


def decode(obj):
    if isinstance(obj, list):
        return tuple(decode(x) for x in obj)
    if not isinstance(obj, dict):
        return obj
    name = obj.get("$type")
    if name not in _TYPES:
        raise ValueError("unknown contract type: %r" % name)
    cls = _TYPES[name]
    expected = {f.name for f in fields(cls)}
    if set(obj) - {"$type"} - expected:
        raise ValueError("%s fields mismatch" % name)
    values = {k: decode(v) for k, v in obj.items() if k != "$type"}
    for f in fields(cls):
        if f.name not in values:
            if f.default is not MISSING: values[f.name] = f.default
            elif f.default_factory is not MISSING: values[f.name] = f.default_factory()
            else: raise ValueError("%s missing required field %s" % (name,f.name))
    for k, t in get_type_hints(cls).items():
        if not _matches(values[k], t):
            raise ValueError("%s.%s has invalid type" % (name, k))
    return cls(**values)
