"""Read boundary v1.0. SHA pins are caller-trusted, never self-certified."""
from dataclasses import dataclass
from ..execution_ir.schema import Diagnostic

EVIDENCE_VERSION = "ts-c500.evidence/1.0"
@dataclass(frozen=True)
class ManifestRef:
    path: str
    sha256: str
    files_root: str

@dataclass(frozen=True)
class LocationRef:
    path: str
    sha256: str
    local_root: str

@dataclass(frozen=True)
class ArtifactRequest:
    id: str
    role: str
    path: str
    required: bool = True
    pinned_sha256: str | None = None

@dataclass(frozen=True)
class EvidenceIdentity:
    case_id: str
    selected_evidence: str
    archive: str | None
    admission: str

@dataclass(frozen=True)
class EvidenceRef:
    identity: EvidenceIdentity
    archive_root: str
    allowed_roots: tuple[str, ...]
    manifests: tuple[ManifestRef, ...]
    locations: tuple[LocationRef, ...]
    artifacts: tuple[ArtifactRequest, ...]
    relocations: tuple[tuple[str, str], ...] = ()
    schema: str = EVIDENCE_VERSION

@dataclass(frozen=True)
class ReadReceipt:
    logical_path: str
    physical_path: str
    sha256: str
    anchors: tuple[str, ...]
    mode: str

@dataclass(frozen=True)
class EvidenceArtifact:
    id: str
    role: str
    receipt: ReadReceipt
    payload: object
    origin: str

@dataclass(frozen=True)
class EvidenceBundle:
    schema: str
    identity: EvidenceIdentity
    artifacts: tuple[EvidenceArtifact, ...]
    diagnostics: tuple[Diagnostic, ...]
    status: str
    reads: tuple[str, ...]

    def artifact(self, artifact_id):
        found = [x for x in self.artifacts if x.id == artifact_id]
        if len(found) != 1: raise KeyError(artifact_id)
        return found[0]

    def execution_evidence(self):
        """Semantic input only; container pins/read receipts are separate provenance.

        Changing ignored timing fields changes full-file SHA receipts, never this
        projection. Registry matching accepts derived structural features only.
        """
        return {x.id: {"role": x.role, "payload": x.payload, "origin": x.origin} for x in self.artifacts}
