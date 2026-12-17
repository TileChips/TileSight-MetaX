#!/usr/bin/env python3
"""Explicit 18-case CPU prediction workflow. No measurement/comparison commands."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.predict18_v1.workflow import main
if __name__=='__main__':raise SystemExit(main(ROOT))
