"""Compatibility shim: canonical implementation is ``core.browser``."""

from core.browser import *  # noqa: F401,F403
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
