"""C500 compiler frontend, execution IR, Program builder and V1 workflow.

Keep the original module identities for frozen code, dataclasses and registries.
Only importing this namespace enables the qualified aliases.
"""
import importlib
from importlib.util import spec_from_loader
import sys

_PACKAGES = ("compiler_frontend", "execution_ir", "program_builder", "unified_workflow")
_PREFIX = __name__ + "."


class _FrontendAliases:
    """Resolve both spellings to one module, including nested imports."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_PREFIX):
            relative = fullname[len(_PREFIX):]
            if relative.partition(".")[0] in _PACKAGES:
                return spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        original = __name__.rpartition(".")[0] + "." + name[len(_PREFIX):]
        sys.modules[name] = importlib.import_module(original)


if not any(type(f).__module__ == __name__ for f in sys.meta_path):
    sys.meta_path.insert(0, _FrontendAliases())
