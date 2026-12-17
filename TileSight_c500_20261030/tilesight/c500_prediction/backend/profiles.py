"""Load the project's canonical C500 class and its independent hardware data."""
from pathlib import Path
import hashlib
import importlib
import json

PROJECT = Path(__file__).resolve().parents[3]
DEFAULTS = PROJECT / "C500_PREDICTION_DEFAULTS.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_c500():
    config = json.loads(DEFAULTS.read_text())
    if config["architecture_class"] != "tilesight.arch.c500.C500":
        raise ValueError("The canonical architecture must be tilesight.arch.c500.C500")
    root = (PROJECT / config["tilesight_root"]).resolve()
    if root != PROJECT:
        raise ValueError("Use this source tree for C500")
    module = importlib.import_module("tilesight.arch.c500")
    source = Path(module.__file__).resolve()
    expected = (PROJECT / config["architecture_source"]).resolve()
    if source != expected or not source.is_relative_to(root):
        raise RuntimeError(f"Wrong C500 profile imported: {source}; expected {expected}")
    data = (PROJECT / config["microbenchmark_data"]).resolve()
    if not data.is_relative_to(root):
        raise ValueError("C500 microbenchmark data must be local")
    if config["profile_mode"] != "microbenchmark":
        raise ValueError("This prediction entry requires the canonical microbenchmark mode")
    arch = module.C500().set_to_microbench(data)
    if type(arch).__module__ != "tilesight.arch.c500" or arch.core != "C500":
        raise RuntimeError("Canonical C500 class was not loaded")
    return arch, {
        "architecture_class": config["architecture_class"],
        "architecture_source": str(source),
        "architecture_sha256": sha256(source),
        "configuration": str(DEFAULTS),
        "configuration_sha256": sha256(DEFAULTS),
        "mode": "C500().set_to_microbench(microbenchmark_data)",
        "microbenchmark_data": str(data),
        "microbenchmark_sha256": sha256(data),
        "parameters": {key:getattr(arch,key) for key in (
            "profile_name","core","sm_count","warp_size","freq","ddr_capacity",
            "ddr_bandwidth","l2_bandwidth","smem_bandwidth","fp16_cuda_core_flops","sfu_flops")},
        "target_measurements_used": False,
    }
