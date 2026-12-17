#!/usr/bin/env python3
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.stage2a_r1b.workflow import main
if __name__=='__main__':raise SystemExit(main(ROOT))
