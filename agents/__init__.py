"""Agents package — BrowserClaw agent lifecycle components."""


def __getattr__(name: str):
    """Lazy import to avoid circular-import warnings when run as __main__."""
    if name == "BaseAgent":
        from .base_agent import BaseAgent
        return BaseAgent
    if name == "TinyBrainAgent":
        from .tiny_brain_agent import TinyBrainAgent
        return TinyBrainAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BaseAgent", "TinyBrainAgent"]
