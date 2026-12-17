"""Read-only, explicitly pinned archive reader. Never imports archived code.

Supported manifest shapes are deliberately bounded: flat path->SHA, path->record,
record lists, files, freeze_scope.files, source_scope.files; arbitrary JSON is not
searched for hashes. Only requested whitelisted payloads are opened.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import re
from .evidence import *
from .policy import allowed, allowed_control, TEXT, BINARY, POLICIES, project
from ..execution_ir.schema import Diagnostic

READER_REVISION = "ts-c500.archive-reader/1.1"

SHA = re.compile(r"^[0-9a-f]{64}$")
class ArchiveError(ValueError):
    def __init__(self, code, message): self.code = code; super().__init__(message)

@dataclass(frozen=True)
class ManifestEntry:
    path: str
    sha256: str
    locator: str


def normalize_manifest(data):
    out = []
    def add(path, sha, loc):
        if not isinstance(path, str) or not SHA.fullmatch(str(sha)): raise ArchiveError("MANIFEST_FORMAT", loc + ": invalid path/hash")
        out.append(ManifestEntry(path, sha, loc))
    def walk(obj, loc, prefix=""):
        if isinstance(obj, list):
            for i, v in enumerate(obj): walk(v, loc + "/" + str(i), prefix)
        elif isinstance(obj, dict):
            if ("path" in obj or "local_path" in obj) and ("sha256" in obj or "sha" in obj):
                add(obj.get("local_path", obj.get("path")), obj.get("sha256", obj.get("sha")), loc); return
            for k, v in obj.items():
                if k in {"files", "freeze_scope", "source_scope"}: walk(v, loc + "/" + k, prefix)
                elif isinstance(v, str) and SHA.fullmatch(v): add(prefix + k, v, loc + "/" + k)
                elif isinstance(v, dict) and ("sha256" in v or "sha" in v):
                    add(v.get("path", prefix + k), v.get("sha256", v.get("sha")), loc + "/" + k)
                elif isinstance(v, dict) and k not in {"metadata", "summary", "provenance"}:
                    walk(v, loc + "/" + k, prefix + k.rstrip("/") + "/")
        else: raise ArchiveError("MANIFEST_FORMAT", loc + ": unsupported container")
    walk(data, "")
    if not out: raise ArchiveError("MANIFEST_FORMAT", "no recognized file records")
    return tuple(out)


def index_identities(data):
    """Pure allowlist projection: no old scientific result reaches a consumer."""
    rows = data.get("cases", []) if isinstance(data, dict) else data
    if isinstance(rows, dict): rows = [dict(v, case=k) for k, v in rows.items()]
    if not isinstance(rows, list): raise ArchiveError("INDEX_FORMAT", "cases must be list/object")
    result = []
    for row in rows:
        if not isinstance(row, dict): raise ArchiveError("INDEX_FORMAT", "case must be object")
        case = row.get("case", row.get("case_id"))
        selected = row.get("selected_evidence")
        if not isinstance(case, str) or not isinstance(selected, str): raise ArchiveError("INDEX_IDENTITY", "explicit case and selected_evidence required")
        result.append(EvidenceIdentity(case, selected, row.get("archive"), row.get("admission", "unknown")))
    if len({x.case_id for x in result}) != len(result): raise ArchiveError("INDEX_AMBIGUOUS", "duplicate case IDs")
    return tuple(result)


def strict_json(raw):
    def object_pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out: raise ArchiveError("JSON_DUPLICATE_KEY", key)
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=object_pairs)


class ArchiveReader:
    def __init__(self, ref):
        if not isinstance(ref, EvidenceRef) or ref.schema != EVIDENCE_VERSION:
            raise ArchiveError("EVIDENCE_VERSION", "unsupported evidence input contract")
        self.ref = ref; self.reads = []; self.diagnostics = []
        self.roots = tuple(Path(x).resolve() for x in ref.allowed_roots)
        if not self.roots: raise ArchiveError("PATH_POLICY", "explicit allowed roots required")
        self.archive = self.safe(Path(ref.archive_root))
        self.mappings = {}; self.entries = []
    def safe(self, p):
        p = p.resolve()
        if not any(p == r or r in p.parents for r in self.roots): raise ArchiveError("PATH_ESCAPE", str(p))
        return p
    def read_pin(self, path, pin, *, role):
        if not SHA.fullmatch(str(pin)): raise ArchiveError("UNTRUSTED_HASH", str(path))
        p = self.safe(Path(path))
        # Recheck AFTER mapping/relocation/symlink resolution, BEFORE payload
        # bytes or their hash are read. Controls have their own physical policy.
        permitted = allowed_control(role, p) if role in {"manifest_control", "location_control"} else allowed(role, p)
        if not permitted: raise ArchiveError("RESOLVED_READ_NOT_ALLOWED", role + ": " + str(p))
        if not p.is_file(): raise ArchiveError("MISSING", str(p))
        raw = p.read_bytes(); self.reads.append(str(p))
        if hashlib.sha256(raw).hexdigest() != pin: raise ArchiveError("HASH_DRIFT", str(p))
        return raw
    def load_controls(self):
        for m in self.ref.manifests:
            if not any(token in Path(m.path).name.lower() for token in ("manifest", "freeze", "scope")) or Path(m.path).suffix != ".json":
                raise ArchiveError("CONTROL_NOT_ALLOWED", m.path)
            d = strict_json(self.read_pin(m.path, m.sha256, role="manifest_control")); root = self.safe(Path(m.files_root))
            self.entries.extend((e, root, m.path + "#" + e.locator) for e in normalize_manifest(d))
        for m in self.ref.locations:
            if Path(m.path).name not in {"artifact_locations.json", "locations.json"}:
                raise ArchiveError("CONTROL_NOT_ALLOWED", m.path)
            d = strict_json(self.read_pin(m.path, m.sha256, role="location_control")); root = self.safe(Path(m.local_root))
            if isinstance(d, dict): d = d.get("mapping", d)
            if isinstance(d, dict):
                d = [dict(v, original=k) if isinstance(v, dict) else {"original": k, "local": v} for k, v in d.items()]
            if not isinstance(d, list): raise ArchiveError("MAPPING_FORMAT", m.path)
            for i, v in enumerate(d):
                if not isinstance(v, dict) or not all(isinstance(v.get(k), str) for k in ("original", "local")): raise ArchiveError("MAPPING_FORMAT", m.path)
                p = Path(v["local"]); local = self.safe(p if p.is_absolute() else root / p)
                self.mappings.setdefault(v["original"], []).append((local, v.get("sha256"), m.path + "#/mapping/" + str(i)))
    def candidates(self, logical, base):
        if logical in self.mappings: return {x[0] for x in self.mappings[logical]}
        p = Path(logical)
        if p.is_absolute():
            matches = [(old, new) for old, new in self.ref.relocations if logical == old or logical.startswith(old.rstrip("/") + "/")]
            if matches:
                return {self.safe(Path(new) / Path(logical).relative_to(old)) for old, new in matches}
            return {self.safe(p)}
        return {self.safe(base / p)}
    def artifact(self, req):
        if not allowed(req.role, req.path): raise ArchiveError("READ_NOT_ALLOWED", req.role + ": " + req.path)
        candidates = self.candidates(req.path, self.archive)
        # Distinct associations are ambiguous even when contents happen to match.
        if len(candidates) != 1: raise ArchiveError("PATH_AMBIGUOUS", req.path + " -> " + repr(sorted(map(str, candidates))))
        p = next(iter(candidates)); hashes = []; anchors = []
        if req.pinned_sha256 is not None:
            hashes.append(req.pinned_sha256); anchors.append("explicit caller pin")
        for e, root, anchor in self.entries:
            try: linked = e.path == req.path or p in self.candidates(e.path, root)
            except ArchiveError: linked = e.path == req.path
            if linked: hashes.append(e.sha256); anchors.append(anchor)
        for local, sha, anchor in self.mappings.get(req.path, []):
            if sha: hashes.append(sha); anchors.append(anchor)
        if not hashes: raise ArchiveError("UNTRUSTED_HASH", req.path + ": no pinned manifest record")
        if len(set(hashes)) != 1: raise ArchiveError("HASH_CONFLICT", req.path + ": " + repr(sorted(set(hashes))))
        raw = self.read_pin(str(p), hashes[0], role=req.role)
        if req.role in TEXT or req.role in {"frozen_source","frozen_header"}: payload = raw.decode("utf-8"); mode = "static_text"
        elif req.role in BINARY: payload = {"size": len(raw), "sha256": hashes[0]}; mode = "hash_only"
        else:
            d = strict_json(raw)
            if req.role == "source_hashes":
                if not isinstance(d, dict): raise ArchiveError("JSON_FORMAT", "source hashes require object")
                payload = {k: v for k, v in d.items() if isinstance(v, str) and SHA.fullmatch(v)}
            else: payload = project(d, POLICIES[req.role])
            mode = "allowlisted_json"
        return EvidenceArtifact(req.id, req.role, ReadReceipt(req.path, str(p), hashes[0], tuple(anchors), mode), payload,
                                "configuration" if req.role in {"actual_config", "resolved"} else "direct_record")
    def run(self):
        artifacts = []
        try: self.load_controls()
        except (ArchiveError, ValueError, OSError) as e:
            self.diagnostics.append(Diagnostic(getattr(e, "code", "CONTROL_FORMAT"), "error", str(e), impact="bundle untrusted"))
            return self.bundle(artifacts)
        if len({x.id for x in self.ref.artifacts}) != len(self.ref.artifacts):
            self.diagnostics.append(Diagnostic("DUPLICATE_ARTIFACT", "error", "duplicate request IDs", impact="association ambiguous")); return self.bundle(artifacts)
        for req in self.ref.artifacts:
            try: artifacts.append(self.artifact(req))
            except (ArchiveError, ValueError, OSError) as e:
                self.diagnostics.append(Diagnostic(getattr(e, "code", "READ_ERROR"), "error" if req.required else "warning", str(e), (req.id,), "required fact unavailable" if req.required else "optional gap"))
        # Identity pairing is checked if the records are in this bounded bundle.
        byrole = {x.role: x for x in artifacts}
        roles = [x.role for x in artifacts if x.role not in {"frozen_source","frozen_header"}]
        if len(roles) != len(set(roles)):
            self.diagnostics.append(Diagnostic("ROLE_AMBIGUOUS", "error", "M0 supports one explicitly selected compile/JIT instance per bundle; duplicate roles require explicit partition", impact="no last-file selection"))
        selected = [(role, key) for role, key in (("compile_input", "source_sha256"), ("binary", "binary_sha256")) if role in byrole]
        requested_pair = {"compile_input", "binary"} <= {r.role for r in self.ref.artifacts}
        if requested_pair and len(selected) != 2:
            self.diagnostics.append(Diagnostic("COMPILE_ASSOCIATION", "error", "requested source/binary pair is incomplete; even optional missing bytes cannot prove a joint instance", impact="compilation identity unresolved"))
        if "compile_records" in byrole:
            records = byrole["compile_records"].payload
            if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
                self.diagnostics.append(Diagnostic("COMPILE_ASSOCIATION", "error", "compile_records must be a list of records", impact="compilation identity unresolved"))
            elif selected:
                # One JOINT match: independent unique source/binary matches do
                # not establish that those bytes were compiled together.
                matches = [i for i, r in enumerate(records) if all(r.get(key) == byrole[role].receipt.sha256 for role, key in selected)]
                refs = tuple(byrole[role].id for role, _key in selected)
                if len(matches) != 1:
                    detail = "no common compile record" if not matches else "ambiguous common compile records " + repr(matches)
                    self.diagnostics.append(Diagnostic("COMPILE_ASSOCIATION", "error", detail + "; requested source/binary must share one selected instance", refs, "compilation identity unresolved"))
                else:
                    index = matches[0]
                    self.diagnostics.append(Diagnostic("COMPILE_INSTANCE_LINK", "info", "joint compile record /%d; folder=%r" % (index, records[index].get("folder")), refs + (byrole["compile_records"].id + "#/%d" % index,), "hash association only; not semantic certification"))
        elif len(selected) == 2:
            self.diagnostics.append(Diagnostic("COMPILE_ASSOCIATION", "error", "source and binary selected without a compile record proving the pair", tuple(byrole[r].id for r, _key in selected), "compilation identity unresolved"))
        if "compile_input" in byrole and "generated" in byrole and byrole["compile_input"].receipt.sha256 != byrole["generated"].receipt.sha256:
            self.diagnostics.append(Diagnostic("GENERATED_DIFFERS", "info", "actual compile_input differs from generated source; neither overwritten", impact="requires explicit source alignment during extraction"))
        # Compare source_hashes against archived source payloads; never substitute checkout.
        if "source_hashes" in byrole:
            for a in artifacts:
                if a.role == "frozen_source":
                    claimed = [sha for rel, sha in byrole["source_hashes"].payload.items() if a.receipt.logical_path.endswith(rel)]
                    if claimed and any(sha != a.receipt.sha256 for sha in claimed):
                        self.diagnostics.append(Diagnostic("SOURCE_HASH_CONFLICT", "error", a.id + ": archived bytes conflict with recorded source identity", (a.id,), "source not certified; no checkout substitution"))
        if "extraction" in byrole:
            ex = byrole["extraction"].payload
            if "binary" in byrole and ex.get("input_sha256") != byrole["binary"].receipt.sha256:
                self.diagnostics.append(Diagnostic("EXTRACTION_INPUT_CONFLICT", "error", "embedded extraction input differs from requested binary", impact="device identity unresolved"))
            for role, name in (("llvm", "kernel.ll"), ("bitcode", "kernel.llvmbc"), ("llvm_command", "kernel.llvmcmd")):
                if role in byrole and ex.get("outputs", {}).get(name) != byrole[role].receipt.sha256:
                    self.diagnostics.append(Diagnostic("EXTRACTION_OUTPUT_CONFLICT", "error", name + " hash differs from extraction record", impact="embedded chain unresolved"))
        if "environment" in byrole:
            claimed = byrole["environment"].payload.get("worker_sha256")
            for a in artifacts:
                if a.role == "frozen_source" and Path(a.receipt.logical_path).name == "worker_snapshot.py" and claimed and claimed != a.receipt.sha256:
                    self.diagnostics.append(Diagnostic("SOURCE_HASH_CONFLICT", "error", a.id + ": archived worker differs from environment.worker_sha256", (a.id,), "original worker identity unresolved; no replacement"))
        return self.bundle(artifacts)
    def bundle(self, artifacts):
        return EvidenceBundle(EVIDENCE_VERSION, self.ref.identity, tuple(artifacts), tuple(self.diagnostics),
                              "blocked" if any(x.severity == "error" for x in self.diagnostics) else "ready", tuple(self.reads))


def read_evidence(evidence_ref: EvidenceRef) -> EvidenceBundle:
    """No mutation, code execution, pickle, shared-library loading or timing read."""
    return ArchiveReader(evidence_ref).run()
