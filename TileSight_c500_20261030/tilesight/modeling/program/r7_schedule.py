"""Finite, resource-constrained CTA interleaving for a homogeneous static launch.

R7 assigns CTA i to AP i % sm_count and admits a new CTA when a resident
finishes. A phase occupies each service resource for its oracle service time;
only its own CTA waits for the full completion latency. Prices are for one
undivided AP, so calendars impose contention exactly once.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import isfinite
from typing import Iterator, Optional, Tuple

from .contract import CTAInterleavePlan, Launch, Loop, Op, Sequence, Sync, WorkGroup, is_op, touches_global
from .generic_oracle import BoundOracle
from .spatial import MAX_RECORDED_UNITS, SpatialError, SpatialResult


def serial_operations(region, launch: Launch, group: WorkGroup) -> Iterator[Op]:
    """Expand just the executions in this work group, including loop boundaries."""
    if isinstance(region, Sequence) and region.execution_model == "serial":
        for child in region.children:
            yield from serial_operations(child, launch, group)
    elif isinstance(region, Loop) and not region.is_periodic:
        if region.prologue is not None:
            yield from serial_operations(region.prologue, launch, group)
        for _ in range(launch.bound_trip_count(region, group)):
            yield from serial_operations(region.body, launch, group)
        if region.epilogue is not None:
            yield from serial_operations(region.epilogue, launch, group)
    elif is_op(region) and region.actor == "compute" and (
        not isinstance(region, Sync) or region.sync_kind == "barrier"
    ):
        yield region
    else:
        raise SpatialError("R7 requires serial intra-CTA phases with CTA-local dependencies")


@dataclass(frozen=True)
class _Phase:
    completion: float
    services: Tuple[Tuple[str, float], ...]
    access: Optional[int]


@dataclass
class _ResidentCTA:
    slot: int
    admitted: float
    ready: float
    phase: int = 0


def _choose_next(active, priority):
    """Choose the next issuer during preparation only."""
    return min(priority(cta) for cta in active)


def _schedule_ap(count, cap, phases, fixed_order=None):
    resident_count = min(count, cap)
    active = {cta: _ResidentCTA(cta, 0.0, 0.0) for cta in range(resident_count)}
    next_cta = resident_count
    resource_ready = {}
    issued = []
    last_issue = 0.0
    lifetimes = []
    accesses = []

    def priority(cta):
        state = active[cta]
        resources = phases[state.phase].services
        start = max((resource_ready.get(key, 0.0) for key, _ in resources), default=0.0)
        # R7 tie break: later phase first, then older CTA.
        return max(state.ready, start), -state.phase, cta

    while active:
        if fixed_order is None:
            start, _, cta = _choose_next(active, priority)
        else:
            cta = fixed_order[len(issued)]
            if cta not in active:
                raise SpatialError("prepared issuer is not resident at phase %d" % len(issued))
            # The frozen issue order also orders phases using disjoint resources.
            start = max(last_issue, priority(cta)[0])
        last_issue = start
        issued.append(cta)
        state = active[cta]
        phase = phases[state.phase]
        if phase.access is not None:
            accesses.append((start, cta, phase.access))
        for key, duration in phase.services:
            resource_ready[key] = start + duration
        state.ready = start + phase.completion
        state.phase += 1
        if state.phase == len(phases):
            lifetimes.append((cta, state.slot, state.admitted, state.ready))
            del active[cta]
            if next_cta < count:
                active[next_cta] = _ResidentCTA(state.slot, state.ready, state.ready)
                next_cta += 1
    return lifetimes, accesses, tuple(issued)


def schedule(operations, bound: BoundOracle, total: int, sm_count: int, cap: int,
             group_id: str, trace_cache: bool, fixed_stripes=None):
    """Evaluate AP stripes and return their issue order, cache events and body time."""
    phases = []
    access_count = 0
    serial_time = 0.0
    for op in operations:
        cost = bound.cost(op.op_id)
        services = tuple((key, seconds) for key, seconds in cost.service_s if seconds > 0)
        latency = cost.completion_latency_s
        if not isfinite(latency) or latency < 0 or any(t > latency + 1e-15 for _, t in services):
            raise SpatialError("R7 phase %s has inconsistent service/completion times" % op.op_id)
        access = None
        if trace_cache and touches_global(op) and op.access is not None:
            access = access_count
            access_count += 1
        phases.append(_Phase(latency, services, access))
        serial_time += latency
    if not phases:
        raise SpatialError("R7 requires at least one executed phase per CTA")

    slots = sm_count * cap
    slot_completion = [0.0] * min(total, slots)
    record_timeline = total <= MAX_RECORDED_UNITS
    timeline, events = [], []
    # At most two different stripe lengths. Simulate each once.
    quotient, extra = divmod(total, sm_count)
    stripe_counts = [quotient + (ap < extra) for ap in range(min(sm_count, total))]
    lengths = sorted(set(stripe_counts))
    if fixed_stripes is not None and set(fixed_stripes) != set(lengths):
        raise SpatialError("prepared stripe lengths disagree with the launch grid")
    stripes = {n: _schedule_ap(n, cap, phases, None if fixed_stripes is None else fixed_stripes[n])
               for n in lengths}
    finish, critical_unit = -1.0, None
    for ap, count in enumerate(stripe_counts):
        lifetimes, accesses, _ = stripes[count]
        for local_cta, local_slot, start, end in lifetimes:
            unit = ap + local_cta * sm_count
            slot = ap + local_slot * sm_count
            slot_completion[slot] = max(slot_completion[slot], end)
            if end > finish:
                finish, critical_unit = end, unit
            if record_timeline:
                timeline.append((unit, slot, group_id, start, end))
        events.extend((start, ap, local_cta, access) for start, local_cta, access in accesses)

    # At equal times consume APs, then their CTAs and per-CTA ordinals in order.
    order = tuple((ap + local_cta * sm_count, access, ap)
                  for _, ap, local_cta, access in sorted(events))
    spatial = SpatialResult(
        kernel_body_s=finish, slot_completion_s=tuple(slot_completion),
        critical_unit=critical_unit, critical_group=group_id,
        waves=(total + slots - 1) // slots, tail_work_units=total % slots,
        scope="r7_interleaved", scheduler="static_dispatch",
        unit_timeline=tuple(sorted(timeline)), timeline_complete=record_timeline,
    )
    return spatial, order, serial_time, tuple((n, stripes[n][2]) for n in lengths)


def _order_digest(order):
    return hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()


def _remaining_operations(launch, group, cache):
    operations = tuple(serial_operations(launch.body, launch, group))
    probe = launch.device_probe
    if probe is None:
        return operations, ()
    if probe.scope != "exposed_region":
        raise SpatialError("a full-grid probe has no CTA remainder to schedule")
    covered = probe.covered
    excluded = tuple(op for op in operations if op.op_id in covered)
    if cache.path == "explicit_trace" and any(touches_global(op) and op.access is not None for op in excluded):
        raise SpatialError("exposed device region with traced global accesses needs a joint cache order")
    return tuple(op for op in operations if op.op_id not in covered), excluded


def prepare_plan(launch, group_id, group, total, sm_count, cap, cache, bound, reprice):
    """Choose the phase and cache orders before analyze, using only bound TS costs."""
    operations, _ = _remaining_operations(launch, group, cache)
    trace_cache = cache.path == "explicit_trace"
    previous_order = None
    seen = set()
    while True:
        _, order, _, stripes = schedule(operations, bound, total, sm_count, cap, group_id, trace_cache)
        if not order or order == previous_order:
            return CTAInterleavePlan(sm_count, cap, tuple(op.op_id for op in operations),
                                     stripes, tuple(cta for cta, _, _ in order))
        digest = _order_digest(order)
        if digest in seen or len(seen) >= 8:
            raise SpatialError("R7 cache access order did not converge for %s" % launch.name)
        seen.add(digest)
        cache, bound = reprice(order)
        previous_order = order


def evaluate_prepared(launch, group_id, group, total, sm_count, cap, cache, bound):
    """Price the issuers specified by the frozen Program against actual TS services."""
    plan = launch.cta_schedule
    operations, excluded = _remaining_operations(launch, group, cache)
    if (plan.sm_count, plan.resident_limit, plan.phase_ids) != (
        sm_count, cap, tuple(op.op_id for op in operations)
    ):
        raise SpatialError("prepared phase sequence or residency differs from the launch")
    spatial, order, serial_time, _ = schedule(operations, bound, total, sm_count, cap, group_id,
                                              cache.path == "explicit_trace", dict(plan.stripe_orders))
    if order != plan.access_order(total):
        raise SpatialError("prepared cache sequence differs from the priced phase timeline")
    provenance = (
        ("r7_plan_source", "frozen_program"),
        ("r7_residency_upper", cap),
        ("r7_pricing_residency", 1),
        ("r7_cache_order_sha256", _order_digest(order)),
        ("r7_cache_events", len(order)),
        ("r7_isolated_cta_s", serial_time),
    )
    # The native serial diagnostic still includes all operations of the real kernel.
    whole_cta = serial_time + sum(bound.cost(op.op_id).completion_latency_s for op in excluded)
    return spatial, provenance, whole_cta
