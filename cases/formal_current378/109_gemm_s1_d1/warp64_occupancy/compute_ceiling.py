"""Compute this case's C500 warp64 CTA/AP resource ceiling offline."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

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

if __name__ == "__main__":
    inputs = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    ceiling = compute_occupancy_c500(SimpleNamespace(**inputs["architecture"]), **inputs["resources"])
    print(json.dumps(dict(case=inputs["case"], launch=inputs["launch"], residency_ceiling=ceiling)))
