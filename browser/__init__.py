"""Backward-compatible browser namespace.

The real CDP engine now lives in ``core.browser``. This package is kept as a
thin compatibility layer so older imports and operator scripts keep working;
no new automation code belongs here.
"""

from core.browser import (  # noqa: F401
    CDPEngine,
    CDPSession,
    cdp_base_url,
    close_tab,
    configured_port,
    find_page_target,
    list_page_targets,
    open_tab,
)

__all__ = [
    "CDPEngine",
    "CDPSession",
    "cdp_base_url",
    "close_tab",
    "configured_port",
    "find_page_target",
    "list_page_targets",
    "open_tab",
]
