"""Compatibility import for the standalone replay reader."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases._replay.sharelib import Bundle, safe_path, sha
