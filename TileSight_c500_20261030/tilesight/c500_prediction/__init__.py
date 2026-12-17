"""Isolated static C500 evidence workflow. Does not construct or analyze Programs."""

from pathlib import Path as _Path

# Preserve pre-move imports for V1 scripts and frozen packages.
__path__.append(str(_Path(__file__).with_name("frontend_for_c500")))

# Keep historical dotted imports working without loading archived modules.
__path__.append(str(_Path(__file__).with_name("old")))
