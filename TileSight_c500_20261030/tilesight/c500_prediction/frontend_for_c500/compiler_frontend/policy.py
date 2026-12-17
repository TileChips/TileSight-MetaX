"""Closed file and nested JSON field allowlists. Unknown keys never propagate.

No result, samples, Program or prediction roles exist. Text files are data.
This reader is not a sandbox for arbitrary Python callbacks; it invokes none.
"""
from pathlib import PurePath

READ_POLICY_REVISION = "ts-c500.read-policy/1.3"
TEXT = {"tir": {"tir.py"}, "compile_input": {"compile_input.maca"},
        "generated": {"generated_kernel.maca"}, "llvm": {"kernel.ll"},
        "host": {"generated_host.cpp"}, "llvm_command": {"kernel.llvmcmd"}}
BINARY = {"binary": {"kernel.mcbin"}, "bitcode": {"kernel.llvmbc"}}
JSON_FILES = {"actual_config": {"actual_configuration.json"}, "inputs": {"inputs.json"},
    "invocation": {"invocation.json"}, "compile_records": {"compile_invocations.json"},
    "jit_records": {"jit_invocations.json"}, "resolved": {"resolved_kernels.json"},
    "overlay": {"launches.overlay.json"}, "extraction": {"extraction.json"},
    "source_hashes": {"source_hashes.json"}, "environment": {"environment.json"}}
# Keys are allowed at ANY level only where that level is explicitly selected
# below. Scalars/lists of scalars use True; objects require their own whitelist.
SCALAR = True
RESOURCE = {k: True for k in ("grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z", "threads", "registers_per_thread", "static_shared_memory_bytes", "dynamic_shared_memory_bytes", "source")}
CONFIG = {k: True for k in ("strategy", "threads", "num_per_thread", "block_m", "block_n", "block_k", "num_stages", "enable_rasterization", "enable_persistent", "groups", "tile_m", "tile_n", "tile_k", "block_size", "warp_size")}
TENSOR = {k: True for k in ("name", "shape", "dtype", "actual_shape", "actual_dtype", "stride", "requires_grad")}
SOURCE = {k: True for k in ("file", "sha256", "line", "column", "end_line", "method")}
STAGE = {**{k: True for k in ("ordinal", "TIR_line", "grid", "block", "matches_recorded_core_resources", "has_MMA", "TIR_read_buffers", "TIR_written_buffers", "mapping_status", "symbol", "CXX_line", "CXX_parameters", "host_call_line", "host_launch_integers", "host_TIR_axes_match", "activity_role")},
    "TIR_axes": {"binding": True, "extent": True, "line": True},
    "host_pointer_bindings": {"formal": True, "host_actual": True, "position": True},
    "target_IR": {"symbol": True, "source": SOURCE, "end_line": True, "contains_MMA": True}}
POLICIES = {
 "actual_config": {"kernels": {"class": True, "config": CONFIG}, "threads": True, "compiled_threads": True, "num_per_thread": True, "num_per_thread_source": True,
    "resources": RESOURCE, "core_symbol": True, "tile_configuration": CONFIG, "compiled_activity_roles": {"symbol": True, "compiled_threads": True, "source": True, "definition_line": True, "matrix_arithmetic": True, "role": True}},
 "inputs": {"seed": True, "inputs_sha256": True, "tensors": TENSOR,
    "distribution": {k: True for k in ("primary", "base", "exponent", "weight", "bias", "mask", "condition", "running_mean", "running_var", "saved_stats", "per_tensor_scale")}},
 "invocation": {"op": True, "constructor": {**CONFIG, **{k: True for k in ("stride", "padding", "dilation", "tune", "eps", "axis", "dim", "keepdim", "groups", "normalized_shape", "alpha")}},
    "forward_arguments": {k: True for k in ("input", "x", "weight", "bias", "y", "mask", "condition", "a", "b", "other")}, "reset_before_invocation": True},
 "compile_records": {"folder": True, "arguments": {k: True for k in ("target_format", "arch", "options", "path_target", "verbose")}, "source_sha256": True, "binary_sha256": True, "status": True},
 "jit_records": {"folder": True, "compile_flags": True, "target": True, "global_symbol": True, "pass_configs": {}},
 "resolved": {"class": True, "config": CONFIG, "source": True, "source_sha256": True},
 "overlay": {"schema": True, "run_id": True, "inputs": {"tir_sha256": True, "cpp_sha256": True, "host_sha256": True, "source_graph_sha256": True}, "recorded_core_resources": RESOURCE,
    "stages": STAGE, "selected_core_ordinal": True, "selected_core_symbol": True, "core_selection_basis": True},
 "extraction": {**{k: True for k in ("schema", "status", "input", "input_sha256", "associated_symbols", "output_directory", "commands", "claim_scope")},
    "outputs": {"kernel.ll": True, "kernel.llvmbc": True, "kernel.llvmcmd": True},
    "tools": {k: {"path": True, "sha256": True, "version": True} for k in ("objcopy", "dis")}},
 "environment": {k: True for k in ("python", "python_version", "tilelang_version", "tileops_commit", "torch_version", "tvm_commit", "tvm_ffi_version", "maca_version", "compiler_version", "worker_sha256")},
}

def project(value, policy):
    if policy is True:
        if value is None or type(value) in (str, int, float, bool): return value
        if isinstance(value, list):
            return [project(x, True) for x in value if x is None or type(x) in (str, int, float, bool, list)]
        return None  # Never pass an arbitrary object through a scalar field.
    if isinstance(value, list): return [project(x, policy) for x in value if isinstance(x, (dict, list))]
    if not isinstance(value, dict): return None
    return {k: project(v, policy[k]) for k, v in value.items() if k in policy}

def forbidden_payload(path):
    """Apply to the resolved object, including forbidden payload directories.

    prediction_current itself is a valid archive root; prediction/sample output
    payloads are not. No arbitrary rename exception exists in this policy.
    """
    p = PurePath(path); name = p.name.lower()
    if name in {"result.json", "prediction.json", "analysisresult.json", "program.snapshot.json",
                "program.py", "rebuild.py", "inputs.pt", "params.pkl"}: return True
    if p.suffix.lower() in {".pt", ".pkl", ".pickle", ".so"}: return True
    if "samples" in name or ("mcpti" in name and p.suffix.lower() in {".json", ".jsonl", ".csv"}): return True
    return any(part.lower() in {"samples", "measurement_evidence", "comparison"} for part in p.parts)


def allowed_control(role, path):
    p = PurePath(path)
    if forbidden_payload(p): return False
    if role == "manifest_control":
        return p.suffix == ".json" and any(token in p.name.lower() for token in ("manifest", "freeze", "scope"))
    if role == "location_control": return p.name in {"artifact_locations.json", "locations.json"}
    return False


def allowed(role, path):
    p = PurePath(path); name = p.name
    if forbidden_payload(p): return False
    if role == "frozen_header": return name in {"common.h","reduce.h","intrin.h","threadblock_swizzle.h"} and "evidence_headers" in p.parts and "tilelang" in p.parts and "maca" in p.parts
    if role in TEXT: return name in TEXT[role]
    if role in BINARY: return name in BINARY[role]
    if role in JSON_FILES: return name in JSON_FILES[role]
    if role == "frozen_source":
        return p.suffix == ".py" and (name in {"worker_snapshot.py", "supplement_roles_snapshot.py"} or
            ("evidence" in p.parts and "tileops" in p.parts) or
            ("evidence_overlays" in p.parts and "tileops" in p.parts))
    return False
