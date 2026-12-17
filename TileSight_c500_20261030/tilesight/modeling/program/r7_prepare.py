"""Compile a finite CTA issue order and its global-memory traversal into a Program."""

from dataclasses import replace
import hashlib
import json

from .cache_binding import build_cache_view
from .contract import Persistent, Program
from .generic_oracle import BindingContext, GenericOracle, WaveView
from .lowering import lower_launch
from .options import Context, Options
from .r7_schedule import prepare_plan
from .spatial import SpatialError


def prepare_r7_program(program: Program, arch, *, options: Options, context: Context) -> Program:
    """Return a Program with per-AP issuer sequences and a launch-wide cache order.

    Preparation binds the ordinary TS operation costs. It iterates only the
    ordering of cache accesses and issuers, and stores identifiers in the Program.
    Call analyze on the returned Program using the same effective configuration.
    """
    if options.resident_sharing != "r7_interleaved":
        raise SpatialError("prepare_r7_program requires resident_sharing='r7_interleaved'")
    if options.tail_policy != "full_wave_costs" or options.cache not in ("trace", "none"):
        raise SpatialError("R7 requires full_wave_costs and trace or none cache")
    oracle = GenericOracle(arch, options, context)
    view = oracle.view
    sm_count = view.sm_count
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

    def prepare(launch):
        if launch.cluster_size != 1 or isinstance(launch.scheduler, Persistent):
            raise SpatialError("R7 requires static, single-CTA work units")
        cap = context.residency(launch.name)
        if cap is None:
            cap = launch.residency
        if type(cap) is not int or cap <= 0:
            raise SpatialError("R7 requires an explicit CTA/AP residency upper limit")
        units = launch.effective_work_units()
        counts = units.group_counts()
        active = [(key, group) for key, group in units.groups if counts[key]]
        if len(active) != 1:
            raise SpatialError("R7 requires one homogeneous active work group")
        group_id, group = active[0]
        lowered = lower_launch(launch, group_id, group, options)
        wave = WaveView(wave_kind="full", sm_count=sm_count, active_sms=min(sm_count, units.total_count),
                        residency=1, work_units=units.total_count)

        def price(order):
            cache = build_cache_view(launch, arch, options, context, sm_count, 1, sm_count,
                                     access_order=order)
            if cache.unsupported:
                raise SpatialError("; ".join(cache.unsupported))
            binding = BindingContext(
                launch=launch.name, group_id=group_id, trip_counts=lowered.trip_counts,
                effective_fractions=group.effective_fractions, wave=wave,
                cache_scenario=cache.scenario, arch_id="%s#%s" % (view.arch_id, view.arch_digest[:16]),
                options_digest=digest(options.canonical()), context_digest=digest(context.canonical()),
            )
            return cache, oracle.bind(lowered.sites, binding, cache.scoped(group_id))

        cache, bound = price(None)
        plan = prepare_plan(launch, group_id, group, units.total_count, sm_count, cap, cache, bound, price)
        return replace(launch, cta_schedule=plan)

    return replace(program, launches=tuple(prepare(launch) for launch in program.launches))

