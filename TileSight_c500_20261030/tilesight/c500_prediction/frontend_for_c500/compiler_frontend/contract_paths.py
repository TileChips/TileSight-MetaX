"""Location of the optional compiler evidence bundled beside the TileSight source tree."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


CONTRACTS_DIR = Path(__file__).resolve().parents[5] / "Tilesight_c500_compiler_frontend" / "contracts"

# A receiver can supply the reviewed graph for one fixed Conv configuration.
# Other callers continue to resolve their original registry paths.
_frozen_conv = ContextVar("c500_frozen_conv_contract", default=None)


@contextmanager
def use_frozen_conv_contract(name: str, path: Path):
    if not name or Path(name).name != name:
        raise ValueError("Expected a compiler contract filename")
    token = _frozen_conv.set((name, path))
    try:
        yield
    finally:
        _frozen_conv.reset(token)


def frozen_conv_contract(default: Path) -> Path:
    binding = _frozen_conv.get()
    if binding is None:
        return default
    name, path = binding
    if default.name != name:
        raise ValueError(f"Conv configuration requires {default.name}, received {name}")
    return path
