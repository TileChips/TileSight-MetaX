"""Independent evidence-to-IR audit for the archived rank-three NN BMM domain.

This module parses the admitted TIR/MACA/LLVM/host/config inputs afresh. It
does not call a frontend extractor or a Program builder. The bounded address
enumeration checks one real tile's complete copy/fragment/output ownership;
it is not a device execution or arbitrary-layout proof.
"""
import ast
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

from .parsers.static import tir_model, maca_model, llvm_module, host_model, call, literal, name, split_args
from .parsers.maca_expressions import scalar_copy_accesses
from ..execution_ir.schema import Diagnostic, SourceRef
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AuditLine, EvidenceAudit, AUDIT_VERSION, validate_audit

DT = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
SIZE = {"fp16": 2, "bf16": 2, "fp32": 4, "i32": 4}
CTYPE = {"half_t": "fp16", "bfloat16_t": "bf16", "bfloat16x4_vec": "bf16", "float": "fp32"}
SWIZZLE_SHA256 = "a6eb2beec1fcf353ecef286de31c06114a250894e6160fc1dfed8201e92a20dc"
SWIZZLE_PATH = "src/TileLang_MetaX_0_1_13_ee99db66/src/tl_templates/maca/threadblock_swizzle.h"


def _const(value, dtype="i64"):
    from ..execution_ir.schema import Expr
    return Expr("const", dtype, value=value)


def _expr_key(value):
    if value is None:
        return None
    return (value.op, value.dtype, value.value, value.symbol, value.buffer,
            tuple(_expr_key(x) for x in value.args))


def _syntax_ast(value):
    """Compile only the tiny arithmetic grammar emitted by maca_expressions."""
    operators = {
        "add": ast.Add, "sub": ast.Sub, "mul": ast.Mult,
        "shift_right": ast.RShift, "bit_and": ast.BitAnd,
        "bit_xor": ast.BitXor, "mod": ast.Mod, "floordiv": ast.FloorDiv,
    }
    if value.op == "const":
        return ast.Constant(value=value.value)
    if value.op == "symbol":
        if not re.fullmatch(r"[A-Za-z_]\w*", value.symbol or ""):
            raise ValueError("unsupported source symbol in address")
        return ast.Name(id=value.symbol, ctx=ast.Load())
    if value.op in operators and len(value.args) == 2:
        return ast.BinOp(left=_syntax_ast(value.args[0]), op=operators[value.op](),
                         right=_syntax_ast(value.args[1]))
    raise ValueError("unsupported source address operator " + value.op)


def _compile_expr(value):
    tree = ast.Expression(body=_syntax_ast(value))
    ast.fix_missing_locations(tree)
    return compile(tree, "<archived-maca-address>", "eval")


def _eval(code, env):
    return eval(code, {"__builtins__": {}}, env)


def _symbols(expr):
    if expr is None:
        return set()
    return ({expr.symbol} if expr.op == "symbol" else set()) | set().union(*(_symbols(x) for x in expr.args))


def _loop_ancestry(source, target_line):
    """Return C++ for-loop variables enclosing a one-based source line."""
    active = []
    depth = 0
    for number, line in enumerate(source.splitlines(), 1):
        if number == target_line:
            return tuple(variable for variable, _ in active)
        line = re.sub(r"//.*", "", line)
        match = re.search(r"\bfor\s*\(\s*(?:int|long|size_t|auto)\s+(\w+)\s*=", line)
        opens, closes = line.count("{"), line.count("}")
        depth += opens
        if match and opens:
            active.append((match.group(1), depth))
        depth -= closes
        while active and active[-1][1] > depth:
            active.pop()
    return ()


def _shared_pointer_names(tir):
    result = {}
    for ident, record in tir["buffers"].items():
        if not record["scope"].startswith("shared"):
            continue
        allocation = getattr(record["node"], "value", None)
        keywords = getattr(allocation, "keywords", ())
        data = [name(item.value) for item in keywords if item.arg == "data"]
        if len(data) != 1:
            raise ValueError("shared allocation does not have one explicit data handle: " + ident)
        result[data[0]] = ident
    return result


def _swizzle_pair(block_x, block_y, grid_x, grid_y, panel_width):
    block_index = block_x + block_y * grid_x
    grid_size = grid_x * grid_y
    panel_size = panel_width * grid_x
    panel_offset = block_index % panel_size
    panel_index = block_index // panel_size
    total_panel = (grid_size + panel_size - 1) // panel_size
    stride = panel_width if panel_index + 1 < total_panel else (grid_size - panel_index * panel_size) // grid_x
    col = grid_x - 1 - panel_offset // stride if panel_index & 1 else panel_offset // stride
    row = panel_offset % stride + panel_index * panel_width
    return col, row


def _site_line(node, artifact_id):
    lines = [s.locator for s in node.sources if s.artifact_id == artifact_id and s.locator.isdigit()]
    return int(lines[0]) if len(lines) == 1 else None


def audit(bundle, ir, alignment=()):
    """Return a fresh static/CPU audit for one original BMM compilation."""
    validate_ir(ir)
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    case = bundle.identity.case_id
    stage = ir.stages[0] if len(ir.stages) == 1 else None
    all_ids = tuple(n.id for n in ir.nodes)
    node_by_id = {n.id: n for n in ir.nodes}
    domain_by_id = {d.id: d for d in ir.domains}
    domain_by_iterator = {}
    for domain in ir.domains:
        if domain.iterator in domain_by_iterator:
            domain_by_iterator[domain.iterator] = None
        else:
            domain_by_iterator[domain.iterator] = domain.id
    lines = []
    diagnostics = []
    facts = {}

    def refs(roles, locator="selected archived compilation"):
        result = []
        for role in roles:
            artifact = by.get(role)
            if artifact is not None:
                result.append(SourceRef(artifact.id, artifact.receipt.sha256, role, locator,
                                        "compile_00/jit_00", "independent_static_parse"))
        return tuple(result)

    def check(check_id, ok, roles, fact_kind, method, mapped=all_ids, gap=""):
        mapped = tuple(mapped)
        if not mapped:
            mapped = all_ids
        status = "mapped" if ok else "conflict"
        reason = "" if ok else (gap or ("independent check failed: " + check_id))
        lines.append(AuditLine(check_id, refs(roles, check_id), stage.symbol if stage else "unresolved",
                               "one selected core compilation", fact_kind, mapped, None,
                               method, status, reason))
        facts[check_id] = bool(ok)
        if not ok:
            diagnostics.append(Diagnostic("EVIDENCE_MISMATCH_" + check_id.upper(), "error", reason, mapped,
                                          "BMM case cannot build an accepted Program"))

    try:
        required = ("tir", "compile_input", "generated", "llvm", "host", "actual_config", "inputs",
                    "binary", "extraction", "environment", "tl_intrin_header")
        if any(role not in by for role in required):
            raise ValueError("required BMM evidence missing: " + repr([r for r in required if r not in by]))
        t = tir_model(by["tir"].payload)
        m = maca_model(by["compile_input"].payload)
        ll = llvm_module(by["llvm"].payload, m["symbol"])
        h = host_model(by["host"].payload, m["symbol"], m["parameters"])
        config = by["actual_config"].payload["resources"]
        source = by["compile_input"].payload
        source_lines = source.splitlines()
        input_tensors = {x["name"]: x for x in by["inputs"].payload["tensors"]}

        global_buffers = {k: v for k, v in t["buffers"].items() if v["scope"] == "global"}
        args = t["args"]
        public_order = tuple(next(k for k, v in global_buffers.items() if v["handle"] == handle)
                             for handle in args)
        if len(public_order) != 3:
            raise ValueError("BMM requires exactly three ordered public handles")
        a_name, b_name, c_name = public_order
        a_shape = tuple(global_buffers[a_name]["shape"])
        b_shape = tuple(global_buffers[b_name]["shape"])
        c_shape = tuple(global_buffers[c_name]["shape"])
        dtype = global_buffers[a_name]["dtype"]
        gemms = [x for x in t["calls"] if call(x, "gemm")]
        if len(gemms) != 1:
            raise ValueError("TIR must have one explicit T.gemm contraction")
        gemm = gemms[0]
        tile_m, tile_n, tile_k = map(literal, gemm.args[5:8])
        transpose_a = literal(gemm.args[3].args[0])
        transpose_b = literal(gemm.args[4].args[0])
        if len(a_shape) != 3 or len(b_shape) != 3 or len(c_shape) != 3:
            raise ValueError("TIR public GEMM tensors are not rank-three")
        batches, m_dim, k_dim = a_shape
        b_batches, b_k, n_dim = b_shape
        c_batches, cm, cn = c_shape
        if not (batches == b_batches == c_batches and m_dim == cm and n_dim == cn and k_dim == b_k):
            raise ValueError("TIR rank-three NN dimensions conflict")
        if dtype not in DT or any(v["dtype"] != dtype for v in (global_buffers[b_name], global_buffers[c_name])):
            raise ValueError("unsupported or conflicting BMM storage dtype")
        if transpose_a or transpose_b or (tile_m, tile_n, tile_k) != (64, 128, 64):
            raise ValueError("TIR contraction is outside the archived rank-three NN tile contract")
        if m_dim % tile_m or n_dim % tile_n or k_dim % tile_k:
            raise ValueError("TIR dimensions are not integral multiples of source CTA tiles")
        k_tiles = k_dim // tile_k
        grid = (n_dim // tile_n, m_dim // tile_m, batches)
        block = (256, 1, 1)
        swizzle_decl = re.findall(r'"rasterization2DRow"\s*,\s*(\d+)\b', by["tir"].payload)
        swizzle_width = int(swizzle_decl[0]) if len(swizzle_decl) == 1 else None
        shared_names = _shared_pointer_names(t)
        native = [i for f in ll["reachable"] for i in f["instructions"]]
        bars = [i for i in native if "llvm.mxc.barrier" in i["callees"]]
        mma_symbol = ("llvm.mxc.mma.f32.16x16x16f16" if dtype == "float16"
                      else "llvm.mxc.mma.f32.16x16x2bf16")
        mma = [i for i in native if mma_symbol in i["callees"]]
        compile_inst = stage.compile_instance if stage else "compile_00/jit_00"

        launch_ok = bool(stage and stage.role == "core" and stage.symbol == m["symbol"] and
                         stage.device_sha256 == by["binary"].receipt.sha256 and
                         stage.host_sha256 == by["host"].receipt.sha256 and
                         tuple(x.value for x in stage.grid) == grid == tuple(config["grid_" + k] for k in "xyz") == t["grid"] and
                         tuple(x.value for x in stage.block) == block == tuple(config["block_" + k] for k in "xyz") == t["block"] and
                         math.prod(block) == m["threads"] == config["threads"] and
                         compile_inst == "compile_00/jit_00")
        check("core_identity_and_launch", launch_ok,
              ("tir", "compile_input", "llvm", "binary", "host", "actual_config"),
              "selected core symbol, binary/host identities, actual grid/block",
              "independent TIR, MACA entry, LLVM entry, host model and direct resource record equality",
              ("load_matrix_a_initial", "load_matrix_b_initial", "store_matrix"))

        expected_inputs = {a_name, b_name}
        binding_ok = bool(stage and tuple((x.formal, x.actual, x.position) for x in stage.bindings) == h["bindings"] and
                          tuple((name_, i) for i, name_ in enumerate(public_order)) == h["public_order"] and
                          set(input_tensors) == expected_inputs and
                          all(name_ in input_tensors and tuple(input_tensors[name_]["shape"]) == tuple(global_buffers[name_]["shape"])
                              and tuple(input_tensors[name_]["stride"]) == tuple(global_buffers[name_]["strides"])
                              and input_tensors[name_]["dtype"] == global_buffers[name_]["dtype"]
                              for name_ in expected_inputs) and
                          all(binding.formal == c_name and binding.actual == c_name and binding.identity == "public_output"
                              for binding in stage.bindings if binding.position == public_order.index(c_name)))
        check("public_host_tensor_binding", binding_ok,
              ("tir", "host", "inputs", "compile_input", "actual_config"),
              "ordered public/core buffer identity, shape, stride and storage dtype",
              "independent ordered host formal bindings and frozen tensor metadata versus TIR handles",
              ("load_matrix_a_initial", "load_matrix_b_initial", "store_matrix"))

        source_parity = (by["compile_input"].payload == by["generated"].payload and
                         by["compile_input"].receipt.sha256 == by["generated"].receipt.sha256)
        check("actual_compile_input_vs_generated", source_parity,
              ("compile_input", "generated", "source_hashes"),
              "actual compile-input is explicitly associated with generated device source",
              "bytewise comparison of independently archived source artifacts; only compile_input drives C parsing",
              ("load_matrix_a_initial", "load_matrix_b_initial", "matrix_contract_loop"))

        versions_ok = (ir.frontend_version == "compiled-structural-frontend/2" and
                       ir.rule_versions == ("m1.matrix_batched_nn/2",) and
                       ir.fixture_kind == "compiler_extraction" and ir.case_id == case)
        check("family_rule_and_source_identity", versions_ok,
              ("tir", "compile_input", "llvm", "environment", "extraction"),
              "registered rank-three NN family and original compiler-extraction provenance",
              "rule receipt and family identity checked against the selected compiled artifacts",
              all_ids)

        # Validate every logical/public and physical/private buffer independently.
        actual_buffers = {x.id: x for x in ir.buffers}
        buffer_errors = []
        for ident, record in global_buffers.items():
            current = actual_buffers.get(ident)
            expected_identity = "public_output" if ident == c_name else "public_input"
            if (current is None or current.space != "global" or current.identity != expected_identity or
                current.storage_dtype != DT[record["dtype"]] or
                tuple(x.value for x in current.shape) != tuple(record["shape"]) or
                tuple(x.value for x in current.strides) != tuple(record["strides"]) or current.alias_of is not None):
                buffer_errors.append("public:" + ident)
        shared_offsets = {x["buffer"]: x["byte_offset"] for x in m["shared"]}
        physical_to_logical = _shared_pointer_names(t)
        for physical, ident in physical_to_logical.items():
            record = t["buffers"][ident]
            current = actual_buffers.get(ident)
            offset = shared_offsets.get(physical)
            if (current is None or current.space != "shared" or current.storage_dtype != DT[record["dtype"]] or
                tuple(x.value for x in current.shape) != tuple(record["shape"][:2]) or offset is None or
                current.byte_offset is None or current.byte_offset.value != offset):
                buffer_errors.append("shared:" + ident)
        accumulator_ref = gemm.args[2].args[0]
        accumulator = name(accumulator_ref.value) if hasattr(accumulator_ref, "value") else name(accumulator_ref)
        acc = actual_buffers.get(accumulator)
        if (acc is None or acc.space != "private" or acc.storage_dtype != "fp32" or
            tuple(x.value for x in acc.shape) != (tile_m, tile_n) or acc.alias_of is not None):
            buffer_errors.append("logical_fp32_accumulator")
        private = {x["buffer"]: x for x in m["private_arrays"]}
        if "c_local" not in private or "native_c_local" not in actual_buffers:
            buffer_errors.append("physical_accumulator_fragment_split")
        else:
            cview = actual_buffers["native_c_local"]
            if (cview.identity != "physical_register_fragment" or cview.storage_dtype != "fp32" or
                tuple(x.value for x in cview.shape) != (private["c_local"]["elements"],)):
                buffer_errors.append("physical_accumulator_fragment")
        for ident, rec in private.items():
            mapped = "native_c_local" if ident == "c_local" else ident
            current = actual_buffers.get(mapped)
            dtype_expected = CTYPE.get(rec["ctype"])
            if current is None or dtype_expected is None or current.storage_dtype != dtype_expected or current.space != "private":
                buffer_errors.append("private:" + mapped)
            elif tuple(x.value for x in current.shape) != (rec["elements"],):
                buffer_errors.append("private_shape:" + mapped)
        token_id = "rounding_state_token" if dtype == "float16" else "bf16_rounding_state_token"
        if token_id not in actual_buffers or actual_buffers[token_id].storage_dtype != "i32":
            buffer_errors.append("closed_codec_support_token")
        expected_ids = (set(global_buffers) | set(physical_to_logical.values()) | {accumulator, "native_c_local", token_id} |
                        {"native_c_local" if k == "c_local" else k for k in private})
        if set(actual_buffers) != expected_ids:
            buffer_errors.append("unmapped_buffer_ids:" + repr(sorted(set(actual_buffers) ^ expected_ids)))
        check("buffers_aliases_and_precision", not buffer_errors,
              ("tir", "compile_input", "inputs", "host", "actual_config"),
              "public roots, shared offsets, logical FP32 accumulator, private fragment views and codec token",
              "direct TIR allocation/shape/dtype, MACA shared/private allocations and wrapper tensor metadata; physical register fragment is kept distinct",
              ("load_matrix_a_initial", "matrix_contract_loop", "store_matrix"), repr(buffer_errors))

        # All source-level memory operations must have one exact IR node with
        # the same compile_input line, endpoints, address expression and bytes.
        copies = [r for r in scalar_copy_accesses(source) if r["left"] and r["right"]]
        expected_copies = []
        for row in copies:
            src, dst = row["right"]["buffer"], row["left"]["buffer"]
            if src in {a_name, b_name} and dst in physical_to_logical:
                expected_copies.append(row)
                continue
            if src in physical_to_logical and dst in {"A_local", "B_local", "A_local_1", "B_local_1"}:
                expected_copies.append(row)
                continue
            if src == "c_local_cast" and dst == c_name:
                expected_copies.append(row)
        source_to_ir = {physical: logical for physical, logical in physical_to_logical.items()}
        source_to_ir.update({x: x for x in (a_name, b_name, c_name, "A_local", "B_local", "A_local_1", "B_local_1", "c_local_cast")})
        moves = [n for n in ir.nodes if n.kind in {"read", "write"}]
        copy_errors = []
        if len(expected_copies) != 9 or len(moves) != 9:
            copy_errors.append("copy_inventory:" + str((len(expected_copies), len(moves))))
        loop_extents = {x["variable"]: x["extent"] for x in m["loops"]}
        global_copy_ordinals = {}
        for input_name in (a_name, b_name):
            ordered_rows = sorted((r for r in expected_copies if r["right"]["buffer"] == input_name),
                                  key=lambda r: r["line"])
            global_copy_ordinals.update({row["line"]: ordinal for ordinal, row in enumerate(ordered_rows)})
        for row in expected_copies:
            line = row["line"]
            candidates = [n for n in moves if _site_line(n, by["compile_input"].id) == line]
            if len(candidates) != 1:
                copy_errors.append("line:" + str(line) + ":node_count=" + str(len(candidates)))
                continue
            node = candidates[0]
            src, dst = row["right"]["buffer"], row["left"]["buffer"]
            # The copy width is recorded by the source vector type, and all BMM
            # endpoints use 2-byte storage for these exact archived cases.
            byte_count = row["right"]["bytes"]
            if (node.address is None or node.destination_address is None or
                node.address.buffer != source_to_ir.get(src) or node.destination_address.buffer != source_to_ir.get(dst) or
                _expr_key(node.address.byte_offset) != _expr_key(_scale(row["right"]["offset"], 2)) or
                _expr_key(node.destination_address.byte_offset) != _expr_key(_scale(row["left"]["offset"], 2)) or
                node.work.unit != "bytes" or getattr(node.work.per_invocation, "value", None) != byte_count or
                node.address.mask.op != "const" or node.address.mask.value is not True or
                node.destination_address.mask.op != "const" or node.destination_address.mask.value is not True):
                copy_errors.append("endpoint_address_or_byte_count:" + str(line))

            # Source loop scopes determine vector/serial work domains. The
            # staging loop is explicit even for the two-tile fully unrolled
            # S1 lowering, where its source trip count is one.
            ancestors = _loop_ancestry(source, line)
            expected_domains = {"threads"}
            for variable in ancestors:
                domain_id = domain_by_iterator.get(variable)
                if domain_id:
                    expected_domains.add(domain_id)
            if (src in {a_name, b_name} and global_copy_ordinals.get(line) == 1) or (src in physical_to_logical and dst in {"A_local", "B_local"}):
                expected_domains.add("k_tiles_body")
            if set(node.work.domains) != expected_domains:
                copy_errors.append("scope_domains:" + str(line) + ":" + repr((sorted(expected_domains), sorted(node.work.domains))))
        check("all_copy_endpoints_addresses_and_domains", not copy_errors,
              ("tir", "compile_input", "llvm", "inputs"),
              "all global/shared/private/output copy sites, exact addresses, bytes and enclosing loop/thread domains",
              "one-to-one source-line matching; typed pointer offsets compared as expressions; C loop braces independently delimit repeated/vector domains",
              tuple(n.id for n in moves), repr(copy_errors))

        # Validate shared swizzled layouts and complete per-tile coverage from
        # the source pointer expressions. The compiler source is pinned by
        # SHA, and the source C++ call must use the same panel width as TIR.
        root = Path(__file__).resolve().parents[5]
        helper = root / SWIZZLE_PATH
        helper_sha = hashlib.sha256(helper.read_bytes()).hexdigest() if helper.is_file() else None
        helper_ref = SourceRef("toolchain:TileLang:threadblock_swizzle.h", helper_sha or "0" * 64,
                               "pinned_toolchain_source", SWIZZLE_PATH, compile_inst, "read_only_hash_check")
        code_swizzle = bool(swizzle_width == 10 and re.search(r"tl::rasterization2DRow\s*<\s*10\s*>\s*\(\s*\)", source))
        pair_set = {_swizzle_pair(x, y, grid[0], grid[1], swizzle_width)
                    for y in range(grid[1]) for x in range(grid[0])} if swizzle_width else set()
        expected_pairs = {(x, y) for y in range(grid[1]) for x in range(grid[0])}
        swizzle_ok = code_swizzle and helper_sha == SWIZZLE_SHA256 and pair_set == expected_pairs
        swizzle_line = AuditLine("swizzle_block_to_tile_bijection", refs(("tir", "compile_input"), "rasterization2DRow<10>") + (helper_ref,),
                                 stage.symbol if stage else "unresolved", "logical CTA block domain",
                                 "TIR/MACA block permutation and row-major CTA projection", tuple(all_ids),
                                 "TileLang source helper SHA256=" + (helper_sha or "missing") if swizzle_ok else None,
                                 "enumerate the archived partial-panel row swizzle for every block and require a bijection",
                                 "proved_optimization" if swizzle_ok else "conflict",
                                 "pinned helper/C/TIR swizzle mismatch" if not swizzle_ok else "")
        lines.append(swizzle_line)
        facts["swizzle_block_to_tile_bijection"] = swizzle_ok
        if not swizzle_ok:
            diagnostics.append(Diagnostic("EVIDENCE_MISMATCH_SWIZZLE", "error", "pinned helper/C/TIR swizzle mismatch",
                                          all_ids, "BMM case cannot build an accepted Program"))

        copy_rows = {}
        for row in expected_copies:
            src, dst = row["right"]["buffer"], row["left"]["buffer"]
            if src in {a_name, b_name} and dst in physical_to_logical:
                copy_rows.setdefault(("global", src), []).append(row)
            elif src in physical_to_logical:
                copy_rows.setdefault(("fragment", dst), []).append(row)
            elif src == "c_local_cast":
                copy_rows.setdefault(("output", c_name), []).append(row)
        address_codes = {row["line"]: (_compile_expr(row["right"]["offset"]), _compile_expr(row["left"]["offset"]))
                         for row in expected_copies}
        address_errors = []

        def enumerate_shared(source_name, physical, groups):
            rows_for_buffer = [r for r in expected_copies if r["right"]["buffer"] == source_name and r["left"]["buffer"] == physical]
            if len(rows_for_buffer) != 2:
                address_errors.append("shared site count:" + source_name)
                return
            for row in rows_for_buffer:
                group_var = next((v for v in _loop_ancestry(source, row["line"]) if v.startswith("i_")), None)
                if group_var not in loop_extents:
                    address_errors.append("shared vector loop missing:" + source_name)
                    continue
                code = address_codes[row["line"]][1]
                seen = []
                for group in range(loop_extents[group_var]):
                    for tx in range(m["threads"]):
                        off = _eval(code, {"tx": tx, group_var: group})
                        seen.extend(range(off, off + row["left"]["bytes"] // 2))
                counts = Counter(seen)
                if set(counts) != set(range(groups)) or any(v != 1 for v in counts.values()):
                    address_errors.append("shared destination is not a bijective tile cover:" + source_name + ":" + str(row["line"]))

        # Use actual TIR alloc(data=...) names, not names guessed from case IDs.
        shared_a_id = name(gemm.args[0].args[0].value)
        shared_b_id = name(gemm.args[1].args[0].value)
        physical_a = next(p for p, logical in physical_to_logical.items() if logical == shared_a_id)
        physical_b = next(p for p, logical in physical_to_logical.items() if logical == shared_b_id)
        enumerate_shared(a_name, physical_a, tile_m * tile_k)
        enumerate_shared(b_name, physical_b, tile_k * tile_n)

        # Global input indices are independently checked against row-major
        # batched NN coordinates for all thread lanes/groups and boundary CTA
        # coordinates. K-loop endpoints cover both ends of every affine run.
        for source_name, physical in ((a_name, physical_a), (b_name, physical_b)):
            source_rows = sorted((r for r in expected_copies if r["right"]["buffer"] == source_name and r["left"]["buffer"] == physical),
                                 key=lambda r: r["line"])
            if len(source_rows) != 2:
                address_errors.append("global source site count:" + source_name)
                continue
            for ordinal, row in enumerate(source_rows):
                code = address_codes[row["line"]][0]
                ancestors = _loop_ancestry(source, row["line"])
                group_var = next((v for v in ancestors if v.startswith("i_")), None)
                if group_var is None:
                    address_errors.append("global vector loop missing:" + source_name)
                    continue
                outer_vars = [v for v in ancestors if v in loop_extents and v != group_var and v in _symbols(row["right"]["offset"])]
                outer = outer_vars[0] if outer_vars else None
                stage_samples = (range(loop_extents[outer]) if outer else (0,))
                if outer and loop_extents[outer] > 2:
                    stage_samples = (0, loop_extents[outer] - 1)
                extents = loop_extents
                for bz in sorted({0, grid[2] - 1}):
                    for block_y in sorted({0, grid[1] - 1}):
                        for bx in sorted({0, grid[0] - 1}):
                            for group in range(extents[group_var]):
                                for tx in range(m["threads"]):
                                    for stage_value in stage_samples:
                                        env = {"bz": bz, "by": block_y, "bx": bx, "tx": tx, group_var: group}
                                        if outer:
                                            env[outer] = stage_value
                                        actual = _eval(code, env)
                                        k_base = ((stage_value + 1) if ordinal == 1 and outer else
                                                  (1 if ordinal == 1 else 0)) * tile_k
                                        if source_name == a_name:
                                            expected = (bz * m_dim * k_dim +
                                                        (block_y * tile_m + group * 32 + tx // 8) * k_dim +
                                                        k_base + (tx % 8) * 8)
                                        else:
                                            expected = (bz * k_dim * n_dim +
                                                        (k_base + group * 16 + tx // 16) * n_dim +
                                                        bx * tile_n + (tx % 16) * 8)
                                        width = row["right"]["bytes"] // 2
                                        if actual != expected or actual < 0 or actual + width > math.prod(global_buffers[source_name]["shape"]):
                                            address_errors.append("global address equation:" + source_name + ":" + str(row["line"]))
                                            break
                                    if address_errors and address_errors[-1].startswith("global address equation"):
                                        break
                                if address_errors and address_errors[-1].startswith("global address equation"):
                                    break
                            if address_errors and address_errors[-1].startswith("global address equation"):
                                break
                        if address_errors and address_errors[-1].startswith("global address equation"):
                            break

        # Fragment addresses must enumerate complete shared tiles. A fragment
        # B read is intentionally repeated four times per shared element by
        # the source C ownership map; that traffic is retained, not collapsed.
        logical_to_physical = {logical: physical for physical, logical in physical_to_logical.items()}
        for shared_id, dest, tile_elements, expected_multiplicity in (
                (shared_a_id, "A_local", tile_m * tile_k, 1),
                (shared_b_id, "B_local", tile_k * tile_n, 4),
                (shared_a_id, "A_local_1", tile_m * tile_k, 1),
                (shared_b_id, "B_local_1", tile_k * tile_n, 4)):
            row = next((r for r in expected_copies if r["right"]["buffer"] == logical_to_physical.get(shared_id)
                        and r["left"]["buffer"] == dest), None)
            if row is None:
                address_errors.append("fragment source missing:" + dest)
                continue
            expr_symbols = _symbols(row["right"]["offset"])
            vars_ = [x["variable"] for x in m["loops"] if x["variable"] in expr_symbols]
            axes = {"tx": range(m["threads"])}
            axes.update({v: range(loop_extents[v]) for v in vars_})
            ordered = ["tx"] + vars_
            counts = Counter()
            code = address_codes[row["line"]][0]
            for values in itertools.product(*(axes[v] for v in ordered)):
                env = dict(zip(ordered, values))
                off = _eval(code, env)
                for element in range(row["right"]["bytes"] // 2):
                    counts[off + element] += 1
            if set(counts) != set(range(tile_elements)) or any(v != expected_multiplicity for v in counts.values()):
                address_errors.append("fragment coverage/repetition mismatch:" + dest)

        # Output uint2 stores tile eight contiguous FP16/BF16 elements per
        # thread group. Enumerate every local CTA owner and verify each global
        # block origin follows the row-major TIR output shape.
        output_rows = [r for r in expected_copies if r["right"]["buffer"] == "c_local_cast" and r["left"]["buffer"] == c_name]
        if len(output_rows) != 1:
            address_errors.append("output store site count")
        else:
            row = output_rows[0]
            code = address_codes[row["line"]][1]
            owned = []
            for tx in range(m["threads"]):
                for group in range(8):
                    start = _eval(code, {"bz": 0, "by": 0, "bx": 0, "tx": tx, "i_5": group})
                    local = ((tx >> 6) * 16 + (tx & 15)) * n_dim + group * 16 + ((tx & 63) >> 4) * 4
                    if start != local:
                        address_errors.append("CTA-local output ownership equation")
                        break
                    owned.extend(range(start, start + row["left"]["bytes"] // 2))
                if address_errors and address_errors[-1] == "CTA-local output ownership equation":
                    break
            expected_owned = {row_index * n_dim + col_index
                              for row_index in range(tile_m) for col_index in range(tile_n)}
            if len(owned) != tile_m * tile_n or set(owned) != expected_owned:
                address_errors.append("CTA output does not cover every tile element exactly once")
            for bz in sorted({0, grid[2] - 1}):
                for block_y in sorted({0, grid[1] - 1}):
                    for bx in sorted({0, grid[0] - 1}):
                        actual = _eval(code, {"bz": bz, "by": block_y, "bx": bx, "tx": 0, "i_5": 0})
                        expected = bz * m_dim * n_dim + block_y * tile_m * n_dim + bx * tile_n
                        if actual != expected:
                            address_errors.append("CTA global output origin equation")

        check("bounded_full_tile_address_ownership", not address_errors,
              ("tir", "compile_input", "actual_config", "inputs"),
              "shared swizzled staging bijections, rank-three global input equations, fragment load multiplicity and output ownership",
              "bounded CPU enumeration over every thread/vector lane in a real tile plus boundary CTA/K coordinates; no archived inputs.pt loaded",
              tuple(n.id for n in moves), repr(address_errors))

        # Re-check C matrix macros and the optimized target MMA inventory.
        builtin = "__builtin_mxc_mma_16x16x16f16" if dtype == "float16" else "__builtin_mxc_mma_16x16x16bf16"
        builtin_lines = [i for i, text in enumerate(source_lines, 1) if builtin in text]
        c_calls_ok = len(builtin_lines) == 2 and all(
            ("B_local" in source_lines[line - 1] and "A_local" in "\n".join(source_lines[line - 1:line + 3]) and
             "c_local" in "\n".join(source_lines[line - 1:line + 4])) for line in builtin_lines)
        mma_args = []
        for instruction in mma:
            match = re.search(r"@" + re.escape(mma_symbol) + r"\((.*)\)", instruction["text"])
            mma_args.append(split_args(match.group(1)) if match else ())
        native_definitions = {instruction["result"]: instruction for instruction in native
                              if instruction.get("result")}
        mma_by_result = {instruction["result"]: instruction for instruction in mma
                         if instruction.get("result")}

        def mma_lane(arguments):
            match = re.search(r"%B_local(?:_1)?\.sroa\.(\d+)", arguments[0]) if arguments else None
            return match.group(1) if match else None

        def accumulator_source_is_valid(ordinal, arguments):
            if len(arguments) != 3 or not arguments[2].startswith("<4 x float> "):
                return False
            token = arguments[2].split()[-1]
            lane = mma_lane(arguments)
            if lane is None:
                return False
            if token == "zeroinitializer":
                return k_tiles == 2 and ordinal < 8
            if not token.startswith("%"):
                return False
            producer_id = token[1:]
            producer = mma_by_result.get(producer_id)
            if producer is not None:
                producer_args = mma_args[next(index for index, item in enumerate(mma)
                                              if item["result"] == producer_id)]
                return mma_lane(producer_args) == lane
            producer = native_definitions.get(producer_id)
            phi_ordinals = set(range(8)) | (set(range(32, 40)) if k_tiles > 2 else set())
            if (producer is None or producer["opcode"] != "phi" or
                producer["representation_type"] != "<4 x float>" or ordinal not in phi_ordinals):
                return False
            phi_accumulator = re.search(r"c_local\.sroa\.\d+", producer["text"])
            incoming = [value for value in producer["operands"] if value in mma_by_result]
            if (phi_accumulator is None or
                "zeroinitializer" not in producer["text"] or len(incoming) != 1):
                return False
            incoming_args = mma_args[next(index for index, item in enumerate(mma)
                                          if item["result"] == incoming[0])]
            return mma_lane(incoming_args) == lane

        phi_input_count = sum(
            args[2].split()[-1].startswith("%") and
            args[2].split()[-1][1:] in native_definitions and
            native_definitions[args[2].split()[-1][1:]]["opcode"] == "phi"
            for args in mma_args if len(args) == 3)
        mma_dataflow_ok = (len(mma) == 64 and phi_input_count == (0 if k_tiles == 2 else 8) and all(
            len(args) == 3 and args[0].startswith("<4 x half> %B_local") and
            args[1].startswith("<4 x half> %A_local") and args[2].startswith("<4 x float> ") and
            accumulator_source_is_valid(ordinal, args)
            for ordinal, args in enumerate(mma_args)))
        mma_ok = (len(mma) == 64 and len(bars) == 3 and mma_dataflow_ok and
                  all(i["representation_type"] == "<4 x float>" and
                      i["opcode"] in {"call", "tail call"} for i in mma))
        matrix_nodes = [n for n in ir.nodes if n.matrix is not None]
        matrix_errors = []
        if len(matrix_nodes) != 2:
            matrix_errors.append("matrix node count")
        for node, domain_ids, expected_reads in zip(
                matrix_nodes,
                (("k_tiles_body", "mma_k_domain"), ("final_mma_k_domain",)),
                (("A_local", "B_local", accumulator), ("A_local_1", "B_local_1", accumulator))):
            mat = node.matrix
            if (mat.m, mat.n, mat.k, mat.transpose_a, mat.transpose_b, mat.compute_dtype, mat.accumulation_dtype) != (
                    tile_m, tile_n, 16, False, False, DT[dtype], "fp32"):
                matrix_errors.append(node.id + ":matrix contract")
            if (node.expression is None or node.expression.op != "gemm" or
                node.expression.dtype != "fp32" or node.types is None or
                node.types.mathematical != "fp32" or node.types.storage != "fp32" or
                node.types.llvm_representation != "<4 x float>" or
                node.types.execution_work != "tensor_fma" or node.types.program_pricing != DT[dtype] or
                node.buffer_reads != expected_reads or
                node.buffer_writes != (accumulator,) or node.work is None or node.work.unit != "semantic_flops" or
                node.work.per_invocation.value != 2 * tile_m * tile_n * 16 or
                set(node.work.domains) != set(domain_ids)):
                matrix_errors.append(node.id + ":work/operands/domains")
        expected_loop_extent = k_tiles - 1
        if (domain_by_id.get("k_tiles_body") is None or domain_by_id["k_tiles_body"].extent.value != expected_loop_extent or
            domain_by_id["mma_k_domain"].extent.value != tile_k // 16 or
            domain_by_id["final_mma_k_domain"].extent.value != tile_k // 16):
            matrix_errors.append("TIR K-tile/native inner-K loop counts")
        matrix_carry = [d for d in ir.dependencies if d.id in {"batched_k_accumulator_carry", "batched_final_k_accumulator_carry"}]
        if (len(matrix_carry) != 2 or matrix_carry[0].source != "matrix_contract_loop" or
            matrix_carry[0].target != "matrix_contract_loop" or matrix_carry[0].distance != 1 or
            matrix_carry[1].source != "matrix_contract_loop" or matrix_carry[1].target != "matrix_contract_final"):
            matrix_errors.append("FP32 accumulator carry across K/native final stage")
        check("TIR_C_LLVM_matrix_math_and_carry", not matrix_errors and c_calls_ok and mma_ok,
              ("tir", "compile_input", "llvm", "tl_intrin_header"),
              "NN operand order, FP16/BF16 storage, FP32 accumulator, K16 matrix projection, target MMA SSA calls and K carry",
              "TIR gemm regions/transpose/shape; actual C builtin site and fragment order; LLVM call signatures/results/operand names; source K-domain product versus two typed matrix IR nodes",
              ("zero_acc", "matrix_contract_loop", "matrix_contract_final"), repr(matrix_errors) if matrix_errors else
              ("C builtin sites or LLVM MMA instruction inventory mismatch" if not (c_calls_ok and mma_ok) else ""))

        # Barrier scopes and collective counts: participants are metadata, not
        # a multiplier. 2*(K_tiles-1)+1 = 3 for S1 and 31 for S2.
        syncs = [n for n in ir.nodes if n.sync and n.sync.kind == "barrier"]
        sync_by_id = {n.id: n for n in syncs}
        llvm_barrier_lines = [str(i["line"]) for i in bars]
        sync_errors = []
        if len(m["barrier_lines"]) != 3 or len(bars) != 3 or len(syncs) != 3:
            sync_errors.append("static barrier site count")
        expected_syncs = (("matrix_ready_loop", k_tiles - 1), ("reuse_barrier", k_tiles - 1), ("matrix_ready_final", 1))
        for ident, rounds in expected_syncs:
            node = sync_by_id.get(ident)
            if (node is None or node.sync.scope != "cta" or node.sync.participants != ("threads",) or
                node.work.unit != "barrier_rounds" or node.work.per_invocation.value != 1 or
                node.work.actual_executions.value != rounds or "threads" in node.work.domains or
                any(domain_by_id[d].kind in {"threads", "vector"} for d in node.work.domains)):
                sync_errors.append(ident + ":round/participant accounting")
        if [ _site_line(sync_by_id.get(i), by["llvm"].id) if sync_by_id.get(i) else None
             for i in ("matrix_ready_loop", "reuse_barrier", "matrix_ready_final") ] != [int(x) for x in llvm_barrier_lines]:
            sync_errors.append("IR barrier nodes do not map to ordered reachable LLVM barrier calls")
        barrier_rounds = 2 * (k_tiles - 1) + 1
        if sum(n.work.actual_executions.value for n in syncs if hasattr(n.work.actual_executions, "value")) != barrier_rounds:
            sync_errors.append("barrier total differs from 2*Ktiles-1")
        check("barrier_scope_and_round_counts", not sync_errors,
              ("tir", "compile_input", "llvm", "actual_config"),
              "three static CTA barrier sites, repeated K-loop scopes and actual collective rounds",
              "C brace-scope inventory + complete reachable LLVM call sequence + independent IR domains; thread participants are never multiplied into rounds",
              tuple(n.id for n in syncs), repr(sync_errors))

        # Output conversion is one closed macro. Its native instruction set is
        # exclusive from separately priced GEMM work and from every other IR
        # primitive work record.
        if dtype == "bfloat16":
            support_ids = _independent_bf16_codec_ids(native, private["c_local"]["elements"])
            expected_kind = "bf16_rn_round_pack"
            source_codec = "__float22bfloat162_rn"
        else:
            support_ids = _independent_fp16_codec_ids(native)
            expected_kind = "fp16_round_pack_csr"
            source_codec = "__float22half2_rn"
        support_nodes = [n for n in ir.nodes if n.native_support is not None]
        support_errors = []
        if len(support_nodes) != 1:
            support_errors.append("codec macro count")
        elif (support_nodes[0].native_support.kind != expected_kind or
              support_nodes[0].native_support.instruction_ids != support_ids or
              support_nodes[0].native_support.nominal_work != len(support_ids) or
              not support_ids or support_nodes[0].work.domains != ("threads",)):
            support_errors.append("native codec slice/typed support mapping")
        expected_codec_calls = private["c_local_cast"]["elements"] // 2
        if source.count(source_codec) != expected_codec_calls:
            support_errors.append("source output codec call count")
        if not any(n.id == "round_matrix" and n.expression and n.expression.op == "cast" and
                   n.expression.dtype == DT[dtype] and n.buffer_reads == (accumulator,) and
                   n.buffer_writes == ("c_local_cast",) for n in ir.nodes):
            support_errors.append("typed FP32 accumulator output conversion node")
        if not any(n.id == "store_matrix" and n.address and n.address.buffer == "c_local_cast" and
                   n.destination_address and n.destination_address.buffer == c_name for n in ir.nodes):
            support_errors.append("converted result public output store")
        codec_owned = set(support_ids)
        other_owned = {s.id for node in ir.nodes for work in node.primitive_work for s in work.source_instructions}
        if codec_owned & other_owned:
            support_errors.append("codec instruction counted both as native macro and primitive work")
        mma_owned = {i["id"] for i in mma}
        if mma_owned & other_owned or mma_owned & codec_owned:
            support_errors.append("MMA/codec instruction macro ownership overlaps")
        check("output_codec_native_coverage_and_exclusivity", not support_errors,
              ("compile_input", "llvm", "tir", "inputs"),
              "FP32-to-public-storage output codec, 32-lane BF16 rounding/NaN pack or FP16 CSR helper and exclusive macro ownership",
              "source helper call, independently recomputed LLVM SSA support slice, typed IR cast/store and macro-versus-primitive ownership sets",
              ("round_matrix", "rounding_support", "store_matrix"), repr(support_errors))

        # Exact complete native graph preserves the optimized operations that
        # no high-level matrix macro is allowed to erase.
        native_expected = [(f["symbol"], i["id"], i["text"], str(i["line"]))
                           for f in ll["reachable"] for i in f["instructions"]]
        native_ir = [(f.symbol, i.id, i.expression_syntax, i.source.locator)
                     for f in ir.native_functions for i in f.instructions]
        artifact_hashes = {artifact.id: artifact.receipt.sha256 for artifact in bundle.artifacts}
        native_ok = (native_ir == native_expected and ir.excluded_functions == ll["excluded_functions"] and
                     all(source.sha256 == artifact_hashes[source.artifact_id]
                         for node in ir.nodes for source in node.sources
                         if source.artifact_id in artifact_hashes))
        check("complete_reachable_llvm_and_hash_provenance", native_ok,
              ("llvm", "compile_input", "binary", "host"),
              "full reachable SSA/CFG order, excluded helpers and source hashes preserved once",
              "exact LLVM parser instruction inventory comparison and every IR node source hash resolved to its admitted artifact",
              all_ids)

    except (KeyError, ValueError, TypeError, StopIteration, IndexError, AttributeError, ZeroDivisionError) as error:
        lines.append(AuditLine("bmm_independent_audit_inputs", refs(("tir", "compile_input", "llvm", "host", "actual_config")),
                               stage.symbol if stage else "unresolved", "one selected core compilation",
                               "independent BMM evidence/IR cross-check", all_ids, None,
                               "static source parsers and bounded CPU checks; extractor/builder are not called",
                               "unsupported", type(error).__name__ + ": " + str(error)))
        diagnostics.append(Diagnostic("UNRESOLVED_BMM_AUDIT_INPUT", "error", type(error).__name__ + ": " + str(error),
                                      all_ids, "BMM case cannot build an accepted Program"))

    result = EvidenceAudit(AUDIT_VERSION, "pass" if not diagnostics else "partial",
                           "independent-bmm-static-cpu/1", "no extractor or Program builder imports/calls",
                           tuple(lines), tuple(diagnostics),
                           "TIR/MACA/LLVM/host/config cross-layer joins; complete bounded per-tile address ownership; native MMA/barrier/codec mapping. No device execution, original inputs.pt, final ISA or physical resource proof.")
    return validate_audit(result)


def _scale(value, factor):
    from ..execution_ir.schema import Expr
    return Expr("mul", "i64", (value, _const(factor)))


def _independent_fp16_codec_ids(instructions):
    casts = [i for i in instructions if i["opcode"] == "fptrunc"]
    tainted = {i["result"] for i in casts if i["result"]}
    selected = []
    for ins in instructions:
        csr = any(x in {"llvm.mxc.gethwreg", "llvm.mxc.sethwreg"} for x in ins["callees"])
        packing = ins["opcode"] in {"bitcast", "zext", "trunc", "shl", "lshr", "or", "and", "insertelement", "extractelement"} and bool(set(ins["operands"]) & tainted)
        if csr or packing:
            selected.append(ins)
            if ins["result"]:
                tainted.add(ins["result"])
    return tuple(i["id"] for i in selected)


def _independent_bf16_codec_ids(instructions, expected_lanes):
    producers = {i["result"]: i for i in instructions if i.get("result")}
    users = {}
    for ins in instructions:
        for operand in ins["operands"]:
            users.setdefault(operand, []).append(ins)
    roots = [i for i in instructions if i["opcode"] == "fcmp" and "uno float" in i["text"]]
    if not isinstance(expected_lanes, int) or expected_lanes <= 0 or len(roots) != expected_lanes:
        return ()
    allowed = {"select", "bitcast", "lshr", "and", "add", "zext", "shl", "or"}
    selected = {}
    for root in roots:
        if len(root["operands"]) != 1:
            return ()
        producer = producers.get(root["operands"][0])
        if not producer or producer["opcode"] != "extractelement" or "<4 x float>" not in producer["representation_type"]:
            return ()
        selected[producer["id"]] = producer
        selected[root["id"]] = root
        seen, todo, component = set(), [root.get("result")], []
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            for user in users.get(current, ()):
                if user["opcode"] not in allowed:
                    continue
                selected[user["id"]] = user
                component.append(user)
                if user.get("result"):
                    todo.append(user["result"])
        opcodes = {x["opcode"] for x in component}
        text = " ".join(x["text"] for x in component)
        if not {"select", "bitcast", "lshr", "and", "add"} <= opcodes or "32767" not in text or "16" not in text:
            return ()
    order = {i["id"]: index for index, i in enumerate(instructions)}
    return tuple(i["id"] for i in sorted(selected.values(), key=lambda ins: order[ins["id"]]))
