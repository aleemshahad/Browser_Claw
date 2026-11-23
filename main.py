"""Compatibility entry point for the legacy cycle runner.

The implementation lives in ``core.cycle``. Attribute access is delegated so
existing integrations still see the same functions and can patch the same
module globals, without replacing ``sys.modules`` entries (which breaks reload,
multiprocessing spawn and ``import __main__`` consumers).
"""

from core import cycle as _cycle


def __getattr__(name):
    return getattr(_cycle, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_cycle)))


if __name__ == "__main__":
    raise SystemExit(_cycle.main())
