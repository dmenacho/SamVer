"""Register vendored third-party packages on sys.path.

Import this module before any `from pointcept.…`
imports so that Python can find the vendored copies.

Usage (in every entry-point script):
    import third_party  # noqa: F401  — registers vendored packages
"""

import sys
from pathlib import Path

_THIRD_PARTY_DIR = Path(__file__).resolve().parent

# Pointcept is a cloned repo whose Python package lives one level down:
#   source/third_party/pointcept/          <- repo root
#   source/third_party/pointcept/pointcept <- importable package
_pointcept_root = _THIRD_PARTY_DIR / "pointcept"
if str(_pointcept_root) not in sys.path:
    sys.path.insert(0, str(_pointcept_root))
