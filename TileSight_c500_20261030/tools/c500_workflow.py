#!/usr/bin/env python3
"""CPU-only entry. Run with deploy/c500_20261025/run-python; no installation."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tilesight.c500_prediction.workflow import main
if __name__ == '__main__':
    raise SystemExit(main(ROOT))
