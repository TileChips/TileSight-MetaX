"""MetaX C500 architecture profile for TileSight GEMM and FlashAttention.

The profile deliberately separates source-backed fields from assumptions:

* Device/runtime fields were confirmed on the target C500 with ``mx-smi``,
  ``macainfo`` and PyTorch device properties on 2026-08-08.
* The FP16 matrix instruction shape was confirmed from the generated source
  of TileLang-MetaX's official GEMM example.
* ``set_to_spec()`` uses source-backed product/reference ceilings.
* ``set_to_microbench()`` replaces the independently measured FP16 Matrix,
  FP16/FP32 Vector, SFU, HBM-read, L2-read and Shared-memory ceilings.  It
  never consumes a target Kernel's duration or profiler duty counters.
"""

import json
from pathlib import Path

from .arch_base import Arch


class C500(Arch):
    """C500 profile at the target board's 1125 MHz XCORE DPM level."""

    def __init__(self):
        super().__init__()

        self.core = "C500"
        self.sm_count = 104  # C500 AP count; AP maps to TileSight SM.
        self.warp_size = 64
        self.max_warps_per_sm = 32
        self.max_threads_per_sm = 2048
        self.max_threads_per_block = 1024
        self.max_blocks_per_sm = 32

        # The tested board exposes 1125 MHz as the highest XCORE DPM level,
        # and reached that level during the official GEMM benchmark.
        self.base_freq = 1.125e9
        self.max_freq = 1.125e9
        self.freq = self.max_freq

        # Four PEUs per AP are source-backed. Mapping one PEU to one model
        # matrix lane and 512 FLOP/cycle is only a decomposition of the
        # ~240-TFLOP FP16 reference ceiling; the aggregate value below is
        # what the current TileSight compute model actually consumes.
        self.tensor_cores_per_sm = 4
        self.tensor_core_shape = (16, 16, 16)
        self.tensor_core_flops = 512
        self.fp16_tensor_flops = (
            self.sm_count
            * self.max_freq
            * self.tensor_cores_per_sm
            * self.tensor_core_flops
        )  # 239.616 TFLOP/s, approximately the 240-TFLOP reference.
        # Other matrix precisions are intentionally left uncalibrated.
        self.int8_tensor_flops = 0.0

        # The ~15-TFLOP FP32 Vector reference corresponds to approximately
        # 64 FP32 lanes/AP at 1125 MHz. This does not affect the FP16 GEMM run.
        self.fp32_cores_per_sm = 64
        self.fp32_cuda_core_flops = (
            self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        )
        # Temporary Spec fallback for the half-precision vector path.  The
        # generated Microbenchmark profile replaces this value before a
        # formal prediction is made.
        self.fp16_cuda_core_flops = self.fp32_cuda_core_flops

        self.ddr_capacity = 64 * 1024**3
        self.memory_type = "HBM2e"
        self.ddr_bandwidth = 1.8e12

        self.l2_capacity = 8 * 1024**2
        self.l2_bytes_per_cycle = 4096
        self.l2_bandwidth = self.l2_bytes_per_cycle * self.max_freq
        self.cacheline_bytes = 128

        self.vector_l1_capacity_per_sm = 32 * 1024
        self.configurable_smem_capacity = 64 * 1024
        self.l1_smem_throughput_per_cycle = 128
        self.smem_bandwidth = (
            self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        )

        # Runtime reports 131072 32-bit registers/AP = 512 KiB/AP.
        self.register_capacity_per_sm = 512 * 1024
        self.sm_sub_partitions = 4  # Uses PEU/AP as the first model mapping.
        self.warp_schedulers_per_sm = 4  # Initial mapping; not used by GEMM path.
        self.register_bandwidth = (
            self.sm_count * self.max_freq * self.sm_sub_partitions
            * self.warp_size * 4
        )

        # SFU throughput is not required by the first FP16 GEMM loop and is
        # intentionally left unknown instead of inventing a value.
        self.sfu_cores_per_sm = 0
        self.sfu_flops = 0.0

        # Spec profile: do not apply a second 0.9 discount. A later,
        # independently measured microbenchmark profile may replace ceilings
        # with effective rates or set explicit calibration coefficients.
        self.ddr_max_util = 1.0
        self.l2_max_util = 1.0
        self.l1_max_util = 1.0
        self.compute_max_util = 1.0

        # Hopper/Blackwell-specific features are not assumed on C500.
        self.l1_5_group_size = 0
        self.support_wgmma = False
        self.support_utcmma = False
        self.apply_dram_wave_quantization = False
        self.ddr_wave_bytes = 0

        # Opt into the tensor-resource equations without pretending that the
        # architecture is an NVIDIA core name.
        self.use_tensor_core_resource_model = True

        # Independent architecture measurements.  The optional compiler-static
        # GEMM model consumes the resident-Warp sweep as a latency-hiding curve;
        # the original TileSight path remains unchanged when no instruction
        # profile is supplied.
        self.matrix_instruction_latency_cycles = 16.2734
        self.shared_memory_latency_cycles = 60.0
        self.barrier_latency_cycles = 16.000488
        self.l2_latency_cycles_observed_range = (172.5, 209.625)
        # Official C500 microbenchmark guide reference.  This is an
        # architecture input, not a measurement from the target GEMM.
        self.dram_latency_cycles = 420.0
        # The issue guide states that an AP can issue either one MMA or one
        # vector-ALU (MTE) instruction in this slot per cycle.
        self.vector_alu_issue_cycles = 1.0
        self.fp16_matrix_flops_by_resident_warps = {
            1: 58.961e12,
            2: 117.922e12,
            4: 235.845e12,
            8: 237.723e12,
            16: 239.142e12,
        }
        # Optional access-pattern-specific architecture services measured by
        # independent Microbenchmarks.  Keys are the logical bytes loaded by
        # one cooperative Gather request.  These do not replace the generic
        # HBM/L2 bandwidths; an operator Wrapper must explicitly select a
        # matching service point.
        self.sparse_gather_profiles_by_block_bytes = {}

        self.set_to_spec()

    def set_to_spec(self):
        """Restore the documented/reference ceilings without a 0.9 discount."""

        self.profile_name = "C500 Spec v0"
        self.sparse_gather_profiles_by_block_bytes = {}
        self.base_freq = 1.125e9
        self.max_freq = 1.125e9
        self.freq = self.max_freq

        self.fp16_tensor_flops = (
            self.sm_count
            * self.max_freq
            * self.tensor_cores_per_sm
            * self.tensor_core_flops
        )
        self.int8_tensor_flops = 0.0
        self.fp32_cuda_core_flops = (
            self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        )
        self.fp16_cuda_core_flops = self.fp32_cuda_core_flops

        self.ddr_bandwidth = 1.8e12
        self.l2_bytes_per_cycle = 4096.0
        self.l2_bandwidth = self.l2_bytes_per_cycle * self.max_freq
        self.l1_smem_throughput_per_cycle = 128.0
        self.smem_bandwidth = (
            self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        )
        self.register_bandwidth = (
            self.sm_count * self.max_freq * self.sm_sub_partitions
            * self.warp_size * 4
        )

        self.ddr_max_util = 1.0
        self.l2_max_util = 1.0
        self.l1_max_util = 1.0
        self.compute_max_util = 1.0
        return self

    def set_to_microbench(self, profile=None):
        """Apply C500 measurements made on 2026-08-08/09.

        Values are independent architecture microbenchmarks rather than
        measurements from the Stage-2 GEMM being predicted:

        * FP16 Matrix: official ``wmma_flops``, 20 runs.
        * HBM read: official ``dram_bandwidth`` 128-bit path, 10 runs; the
          source prints MiB/ms as GB/s, so the maximum is converted to
          decimal bytes/s here.
        * L2 read: 4-MiB warmed coalesced stream, 10 runs.
        * Shared: C500-warp-compatible official pointer-chasing sweep,
          10 runs.
        * FP16/FP32 Vector and SFU: independent-chain throughput kernels,
          10 runs; required by the full FlashAttention source path.
        """

        self.profile_name = "C500 Microbenchmark v1"
        self.sparse_gather_profiles_by_block_bytes = {}
        self.base_freq = 1.125e9
        self.max_freq = 1.125e9
        self.freq = self.max_freq

        self.fp16_tensor_flops = 239.14215e12
        self.int8_tensor_flops = 0.0

        # 1517.273560 MiB/ms * 2^20 bytes/MiB * 1000 ms/s.
        self.ddr_bandwidth = 1.59097664045056e12

        self.l2_bandwidth = 3686.278e9
        self.l2_bytes_per_cycle = self.l2_bandwidth / self.max_freq

        self.l1_smem_throughput_per_cycle = 123.73
        self.smem_bandwidth = (
            self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        )

        # These are already effective measured ceilings, so no second
        # utilization discount is applied.
        self.ddr_max_util = 1.0
        self.l2_max_util = 1.0
        self.l1_max_util = 1.0
        self.compute_max_util = 1.0

        if profile is not None:
            if isinstance(profile, (str, Path)):
                profile = json.loads(Path(profile).read_text(encoding="utf-8"))
            if profile.get("schema") != "tilesight.c500.microbenchmark.v1":
                raise ValueError("unsupported C500 Microbenchmark profile schema")
            if int(profile["device"]["ap_count"]) != self.sm_count:
                raise ValueError("Microbenchmark AP count does not match C500 profile")

            fields = profile["tilesight_fields"]
            frequency = float(profile["device"]["xcore_frequency_hz"])
            self.profile_name = profile.get(
                "profile_name", "C500 Microbenchmark generated"
            )
            self.base_freq = frequency
            self.max_freq = frequency
            self.freq = frequency
            self.fp16_tensor_flops = float(fields["fp16_tensor_flops"])
            self.int8_tensor_flops = float(
                fields.get("int8_tensor_flops", self.int8_tensor_flops)
            )
            # Profiles generated before the FlashAttention extension do not
            # contain Vector/SFU fields.  Keep the Spec fallback for backward
            # compatibility; formal full-FlashAttention runs use the new
            # independently measured fields.
            self.fp32_cuda_core_flops = float(
                fields.get("fp32_cuda_core_flops", self.fp32_cuda_core_flops)
            )
            self.fp16_cuda_core_flops = float(
                fields.get("fp16_cuda_core_flops", self.fp16_cuda_core_flops)
            )
            self.sfu_flops = float(fields.get("sfu_flops", self.sfu_flops))
            self.ddr_bandwidth = float(fields["ddr_bandwidth"])
            self.l2_bandwidth = float(fields["l2_bandwidth"])
            self.l2_bytes_per_cycle = self.l2_bandwidth / self.max_freq
            self.l1_smem_throughput_per_cycle = float(
                fields["l1_smem_throughput_per_cycle"]
            )
            self.smem_bandwidth = float(fields["smem_bandwidth"])
            self.matrix_instruction_latency_cycles = float(
                fields["matrix_instruction_latency_cycles"]
            )
            self.shared_memory_latency_cycles = float(
                fields["shared_memory_latency_cycles"]
            )
            self.l2_latency_cycles_observed_range = tuple(
                float(value)
                for value in fields["l2_latency_cycles_observed_range"]
            )
            self.dram_latency_cycles = float(fields["dram_latency_cycles"])
            self.fp16_matrix_flops_by_resident_warps = {
                int(warps): float(flops)
                for warps, flops in fields[
                    "fp16_matrix_flops_by_resident_warps"
                ].items()
            }
            if "int8_matrix_flops_by_resident_warps" in fields:
                self.int8_matrix_flops_by_resident_warps = {
                    int(warps): float(flops)
                    for warps, flops in fields[
                        "int8_matrix_flops_by_resident_warps"
                    ].items()
                }
            sparse_profiles = profile.get("specialized_service_profiles", {}).get(
                "sparse_block_gather_by_block_bytes", {}
            )
            self.sparse_gather_profiles_by_block_bytes = {
                int(block_bytes): service_profile
                for block_bytes, service_profile in sparse_profiles.items()
            }
        return self

    def get_tensor_core_minimum_ptx(self, bytes=2):
        """Return only instruction shapes supported by current evidence.

        The FP16 GEMM generated by TileLang-MetaX contains
        ``__builtin_mxc_mma_16x16x16f16``. Other precisions need their own
        generated-code/ISA evidence before they are added.
        """

        if bytes == 2:
            return (16, 16, 16)
        if bytes == 1 and self.int8_tensor_flops > 0:
            # The official W4A8 TileLang-MetaX kernel compiles to
            # ``mma_16x16x16i8``; the independent INT8 Matrix microbenchmark
            # uses the same instruction shape.
            return (16, 16, 16)
        raise NotImplementedError(
            "C500 minimum matrix-instruction shape is currently verified "
            "only for the 2-byte path, with direct evidence from FP16"
        )


MetaX_C500 = C500
