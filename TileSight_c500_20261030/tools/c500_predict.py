#!/usr/bin/env python3
"""Explicit C500 V1 CPU stages. No publication or comparison command."""
from pathlib import Path
import sys
COPY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(COPY))
import tilesight
if not Path(tilesight.__file__).resolve().is_relative_to(COPY):raise ImportError('standalone TS import required')
from tilesight.c500_prediction.unified_workflow.batch import main
if __name__=='__main__':raise SystemExit(main())
