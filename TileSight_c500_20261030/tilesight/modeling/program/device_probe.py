"""Device-wide service estimates from independently measured probe arms.

Terms identify the operations they cover. Their samples are per-batch arm
medians in ns. A term can cover many CTAs and is charged once for the grid.
"""

from dataclasses import dataclass
from math import isfinite, prod
from statistics import median
from typing import Tuple


@dataclass(frozen=True)
class ProbeTerm:
    name: str
    method: str
    op_ids: Tuple[str, ...]
    levels: Tuple[int, int]
    batch_ns: Tuple[Tuple[float, float], ...]
    sample_sha256: Tuple[str, ...]
    loop_ids: Tuple[str, ...] = ()

    def __post_init__(self):
        for key in ("op_ids", "levels", "sample_sha256", "loop_ids"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        object.__setattr__(self, "batch_ns", tuple(tuple(row) for row in self.batch_ns))
        if self.method not in ("bracket", "difference", "enabled") or not self.name:
            raise ValueError("unknown probe pricing method or missing term name")
        if not self.op_ids or any(not isinstance(x, str) or not x for x in self.op_ids):
            raise ValueError("probe term must identify the covered operations")
        if len(self.levels) != 2 or any(type(x) is not int for x in self.levels) or self.levels[0] >= self.levels[1]:
            raise ValueError("expected two ordered probe arm levels")
        if self.method == "bracket":
            if not self.loop_ids:
                raise ValueError("a bracket must bind the target loop extent")
        elif self.levels != (0, 1) or self.loop_ids:
            raise ValueError("paired enabled/control probe requires levels 0 and 1")
        if not self.batch_ns or len(self.batch_ns) != len(self.sample_sha256):
            raise ValueError("each batch must identify its source")
        for pair, digest in zip(self.batch_ns, self.sample_sha256):
            if len(pair) != 2 or not all(type(n) in (int, float) and isfinite(n) and n > 0 for n in pair):
                raise ValueError("probe arm medians must be positive, finite ns")
            if self.method != "enabled" and pair[1] <= pair[0]:
                raise ValueError("expected a positive measured increment in each batch")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("invalid raw probe batch SHA256")

    def duration_ns(self, launch):
        if self.method == "difference":
            return median(on - off for off, on in self.batch_ns)
        if self.method == "enabled":
            return median(on for _, on in self.batch_ns)
        group = launch.effective_work_units().groups[0][1]
        loops = {loop.loop_id: loop for loop in launch.loops()}
        if any(name not in loops for name in self.loop_ids):
            raise ValueError("bracket references a missing loop")
        counts = {launch.bound_trip_count(loops[name], group) for name in self.loop_ids}
        lo, hi = self.levels
        if len(counts) != 1 or not lo < next(iter(counts)) < hi:
            raise ValueError("compiled loop counts must agree and lie inside the measured bracket")
        weight = (counts.pop() - lo) / (hi - lo)
        return median(a + weight * (b - a) for a, b in self.batch_ns)


@dataclass(frozen=True)
class DeviceProbeRegion:
    scope: str
    grid_ctas: int
    threads: int
    terms: Tuple[ProbeTerm, ...]

    def __post_init__(self):
        object.__setattr__(self, "terms", tuple(self.terms))
        if self.scope not in ("full_body", "exposed_region") or not self.terms:
            raise ValueError("invalid device probe scope")
        if any(type(x) is not int or x <= 0 for x in (self.grid_ctas, self.threads)):
            raise ValueError("invalid device probe launch geometry")
        if not all(isinstance(term, ProbeTerm) for term in self.terms):
            raise ValueError("device probe requires typed probe terms")
        if len({t.name for t in self.terms}) != len(self.terms):
            raise ValueError("duplicate probe term names")
        ids = [op for term in self.terms for op in term.op_ids]
        if len(ids) != len(set(ids)):
            raise ValueError("an operation may be covered by only one probe term")

    @property
    def covered(self):
        return frozenset(op for term in self.terms for op in term.op_ids)

    def validate_launch(self, launch):
        units = launch.effective_work_units()
        if (prod(launch.physical_grid), launch.threads) != (self.grid_ctas, self.threads):
            raise ValueError("device probe geometry differs from launch")
        if (launch.cluster_size != 1 or launch.scheduler != "static_dispatch"
                or len(units.groups) != 1 or units.total_count != self.grid_ctas):
            raise ValueError("device probes require a single homogeneous static grid")
        ops = [site.op.op_id for site in launch.op_sites()]
        covered = self.covered
        if not covered <= set(ops) or (covered == set(ops)) != (self.scope == "full_body"):
            raise ValueError("probe coverage differs from declared scope")
        if self.scope == "exposed_region":
            positions = [i for i, op in enumerate(ops) if op in covered]
            if positions[-1] - positions[0] + 1 != len(positions):
                raise ValueError("exposed probe region must cover a contiguous operation range")
        for term in self.terms:
            term.duration_ns(launch)

    def canonical(self):
        terms = [dict(name=t.name, method=t.method, op_ids=list(t.op_ids), levels=list(t.levels),
                      batch_ns=[list(pair) for pair in t.batch_ns], sample_sha256=list(t.sample_sha256),
                      loop_ids=list(t.loop_ids)) for t in self.terms]
        return dict(scope=self.scope, grid_ctas=self.grid_ctas, threads=self.threads, terms=terms)

    @classmethod
    def from_snapshot(cls, data):
        return cls(**{**data, "terms": tuple(ProbeTerm(**t) for t in data["terms"])})

