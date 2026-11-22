"""Compatibility entry point for the legacy cycle runner.

The implementation now lives in ``core.cycle``. Importing ``main`` returns that
module object, so operator scripts and existing integrations keep working and
still patch the same globals the real runner reads.
"""

import sys

from core import cycle as _cycle

if __name__ == "__main__":
    sys.modules["__main__"] = _cycle
    raise SystemExit(_cycle.main())

sys.modules[__name__] = _cycle
