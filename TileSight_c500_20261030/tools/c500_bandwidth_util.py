"""Historical tool import path for the C500-specific bandwidth table."""
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tilesight.c500_prediction.backend.bandwidth import (
    BandwidthTable, DEFAULT_BANDWIDTH_TABLE, load_bandwidth_table,
)

__all__ = ["BandwidthTable", "DEFAULT_BANDWIDTH_TABLE", "load_bandwidth_table"]
