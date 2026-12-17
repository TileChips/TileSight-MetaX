"""Estimate C500 residency from compiled resources for opt-in Program analysis."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Mapping

from ..program.options import Context

if TYPE_CHECKING:
    from ...arch.c500 import C500
    from ..program.contract import Program


def compute_occupancy_c500(
    arch: C500,
    *,
    threads_per_cta: int,
    registers_per_thread: int,
    static_shared_memory_bytes: int,
    dynamic_shared_memory_bytes: int,
) -> int:
    """Return a resource-based CTA-per-AP upper bound for a compiled launch.

    Shared memory sizes are bytes per CTA. Registers are counts of 32-bit
    registers per thread, charged for full 64-lane warps. This estimate omits
    hardware allocation granularity beyond warp rounding and runtime dispatch.
    A launch that cannot fit the configured limits returns zero.
    """
    warp_size = arch.warp_size
    if warp_size != 64:
        raise ValueError("C500 occupancy requires a warp size of 64")
    if type(threads_per_cta) is not int or threads_per_cta <= 0:
        raise ValueError("threads_per_cta must be a positive integer")
    for name, value in (
        ("registers_per_thread", registers_per_thread),
        ("static_shared_memory_bytes", static_shared_memory_bytes),
        ("dynamic_shared_memory_bytes", dynamic_shared_memory_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if threads_per_cta > arch.max_threads_per_block:
        return 0

    warps_per_cta = (threads_per_cta + warp_size - 1) // warp_size
    shared_bytes_per_cta = static_shared_memory_bytes + dynamic_shared_memory_bytes
    register_bytes_per_cta = registers_per_thread * 4 * warp_size * warps_per_cta
    limits = [
        arch.max_blocks_per_sm,
        arch.max_threads_per_sm // threads_per_cta,
        arch.max_warps_per_sm // warps_per_cta,
    ]
    if shared_bytes_per_cta:
        limits.append(arch.configurable_smem_capacity // shared_bytes_per_cta)
    if register_bytes_per_cta:
        limits.append(arch.register_capacity_per_sm // register_bytes_per_cta)
    return min(limits)


def context_with_c500_occupancy(
    program: Program,
    arch: C500,
    resources_by_launch: Mapping[str, Mapping[str, int]],
    *,
    context: Context | None = None,
) -> Context:
    """Use resource ceilings as explicit TS inputs for the supplied auto launches.

    Key records by Program launch name and use the compiled resource fields
    from ``actual_configuration.json["resources"]``. Existing explicit
    launch residency and Context overrides take precedence. Pass the returned
    Context to ``analyze`` so scheduling and bandwidth sharing both see the
    chosen residency.
    """
    context = Context() if context is None else context
    overrides = dict(context.residency_overrides)
    for name, resources in resources_by_launch.items():
        launch = program.launch(name)
        if name in overrides or launch.residency != "auto":
            continue
        if resources.get("threads", launch.threads) != launch.threads:
            raise ValueError(f"{name}: compiled resources and Program disagree on CTA threads")
        residency = compute_occupancy_c500(
            arch,
            threads_per_cta=launch.threads,
            registers_per_thread=resources["registers_per_thread"],
            static_shared_memory_bytes=resources["static_shared_memory_bytes"],
            dynamic_shared_memory_bytes=resources["dynamic_shared_memory_bytes"],
        )
        if residency == 0:
            raise ValueError(f"{name}: compiled resources exceed the C500 per-CTA limits")
        overrides[name] = residency
    return replace(context, residency_overrides=overrides)
