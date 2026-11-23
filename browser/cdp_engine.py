"""Compatibility shim: the canonical implementation lives in ``core.browser``.

Aliasing the module instead of copying names keeps monkeypatches and reloads on
one object, so old imports see exactly the same state as the live engine.
"""

import sys

from core import browser as _canonical

sys.modules[__name__] = _canonical
