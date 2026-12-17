#!/usr/bin/env python3
"""Versioned phase2a entry; no phase1 writer is imported."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
forbidden=[os.path.realpath(sys.argv[i+1]) for i,x in enumerate(sys.argv) if x=='--deny-root']
def deny(event,args):
 if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes,os.PathLike)):
  p=os.path.realpath(os.fsdecode(args[0]))
  if any(p==r or p.startswith(r+os.sep) for r in forbidden):raise PermissionError('denied source root: '+p)
sys.addaudithook(deny)
sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction.stage2a_v1.workflow import main
if __name__=='__main__':raise SystemExit(main(ROOT))
