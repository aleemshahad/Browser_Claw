"""Additional event type constants used by the TinyBrain agent layer.

EventType is defined in core.state_manager; these are plain string constants
that are published on the same event bus.
"""


TINY_BRAIN_DECISION = "TINY_BRAIN_DECISION"
TINY_BRAIN_ACTION_RESULT = "TINY_BRAIN_ACTION_RESULT"
ESCALATION_REQUIRED = "ESCALATION_REQUIRED"


def register_tiny_brain_events(event_bus) -> None:
    """Ensure the three custom events have listener lists on the bus (idempotent)."""
    if not hasattr(event_bus, "_listeners"):
        return
    for et_name in (TINY_BRAIN_DECISION, TINY_BRAIN_ACTION_RESULT, ESCALATION_REQUIRED):
        if et_name not in event_bus._listeners:
            event_bus._listeners[et_name] = []
