"""Validate existing launch association records, without extracting semantics.

This is not host AST or LLVM CFG parsing. A ready association means the selected
archived overlay links the pinned files; independent source-level audit is M1.
"""
from dataclasses import dataclass
from .reader import ArchiveError

@dataclass(frozen=True)
class LaunchSelection:
    schema: str
    core_symbol: str
    core_ordinal: int | None
    grid: tuple[int, ...]
    block: tuple[int, ...]
    host_bindings: tuple[tuple[str, str, int], ...]
    auxiliary_symbols: tuple[str, ...]
    status: str
    audit_scope: str


def select_launch(bundle):
    if bundle.status != "ready": raise ArchiveError("BUNDLE_BLOCKED", "cannot select from unresolved input bundle")
    byrole = {a.role: a for a in bundle.artifacts}
    if "actual_config" not in byrole: raise ArchiveError("LAUNCH_MISSING", "actual configuration required")
    config = byrole["actual_config"].payload
    symbol = config.get("core_symbol")
    res = config.get("resources", {})
    if not symbol:
        associated = byrole.get("extraction")
        symbols = associated.payload.get("associated_symbols", []) if associated else []
        if len(symbols) == 1 and "compile_input" in byrole and "host" in byrole and symbols[0] in byrole["compile_input"].payload and symbols[0] in byrole["host"].payload:
            symbol = symbols[0]  # Unique archived binary association, not filename/order/op-name inference.
        else:
            raise ArchiveError("CORE_MISSING", "no recorded core or unique archived device/host association; no last-kernel fallback")
    try:
        grid = tuple(res["grid_"+x] for x in "xyz"); block = tuple(res["block_"+x] for x in "xyz")
    except KeyError as e: raise ArchiveError("LAUNCH_MISSING", str(e))
    if any(type(x) is not int or x <= 0 for x in grid + block): raise ArchiveError("LAUNCH_INVALID", "grid/block positive integers required")
    roles = config.get("compiled_activity_roles", [])
    aux = tuple(r["symbol"] for r in roles if r.get("role", "").startswith("aux"))
    if "overlay" not in byrole:
        return LaunchSelection("ts-c500.launch-association/1.0", symbol,None,grid,block,(),aux,"partial",
                               "recorded core/launch only; host/public/workspace binding extraction not implemented")
    overlay = byrole["overlay"].payload
    for role, key in (("tir", "tir_sha256"),("compile_input","cpp_sha256"),("host","host_sha256")):
        if role not in byrole or overlay.get("inputs",{}).get(key) != byrole[role].receipt.sha256:
            raise ArchiveError("OVERLAY_SOURCE_CONFLICT", "overlay not bound to requested " + role)
    stages = overlay.get("stages", [])
    matches = [s for s in stages if s.get("ordinal") == overlay.get("selected_core_ordinal")]
    if len(matches) != 1: raise ArchiveError("CORE_AMBIGUOUS", "overlay ordinal not unique")
    core = matches[0]
    if core.get("symbol") != symbol or overlay.get("selected_core_symbol") != symbol or core.get("activity_role") != "core":
        raise ArchiveError("CORE_CONFLICT", "core symbol/role conflict")
    if tuple(core.get("grid",())) != grid or tuple(core.get("block",())) != block:
        raise ArchiveError("LAUNCH_CONFLICT", "overlay and actual recorded launch differ")
    if "llvm" in byrole and core.get("target_IR",{}).get("source",{}).get("sha256") != byrole["llvm"].receipt.sha256:
        raise ArchiveError("LLVM_ASSOCIATION", "overlay target module identity differs")
    bindings = core.get("host_pointer_bindings",[])
    if len({x["position"] for x in bindings}) != len(bindings): raise ArchiveError("HOST_BINDING_AMBIGUOUS", "duplicate pointer position")
    formals = core.get("CXX_parameters",[])
    if len(formals) != len(bindings) or any(x["position"] >= len(formals) or x["position"] < 0 or formals[x["position"]] != x["formal"] for x in bindings):
        raise ArchiveError("HOST_BINDING_CONFLICT", "kernel formal and host position disagree")
    # This checks identity in the archive association, not independent AST truth.
    return LaunchSelection("ts-c500.launch-association/1.0",symbol,core["ordinal"],grid,block,
        tuple((x["formal"],x["host_actual"],x["position"]) for x in bindings),
        tuple(s["symbol"] for s in stages if s.get("activity_role") == "auxiliary"),"ready",
        "pinned overlay source identities, core selection and binding positions checked; source semantics audit not run")
