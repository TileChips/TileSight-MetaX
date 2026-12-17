"""Compatibility entry for the shared, source-local C500 profile loader."""
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tilesight.c500_prediction.backend.profiles import DEFAULTS, PROJECT, load_c500, sha256

__all__ = ["DEFAULTS", "PROJECT", "load_c500", "sha256"]
