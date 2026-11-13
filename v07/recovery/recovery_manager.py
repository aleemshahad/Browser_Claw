"""BrowserClaw V0.7 — Recovery Manager

Produces human-legible recovery HINTS for each failure kind. These are
logged per step (never force-injected), giving the run an auditable trail
consistent with the recovery layer of the V0.7 design.
"""

from .failure_detector import FailureKind


class RecoveryManager:
    DEPTH = {
        "text": "retry SEARCH_TEXT with a wider / normalized query",
        "aria": "retry SEARCH_ARIA; fall back to text if the label changed",
        "tag": "relax the expected tag for the target element",
        "selector": "refresh the stored selector before acting",
        "context": "wait for the page; keep the current reference fresh",
        "dom": "re-query the DOM; the page mutated underneath us",
    }

    def __init__(self):
        self._suggestions = {}

    def suggest(self, kind: FailureKind, reason: str = "") -> str:
        table = {
            FailureKind.ELEMENT_MISSING: (
                "element not found; SEARCH_TEXT or SEARCH_ARIA with fresh state"
            ),
            FailureKind.ELEMENT_HIDDEN: (
                "element off-screen; SCROLL toward it, then SEARCH again"
            ),
            FailureKind.NOT_CLICKABLE: (
                "element blocked; overlap/overlay present; WAIT or REFIND_ELEMENT"
            ),
            FailureKind.STALE: (
                "reference went stale; REFIND_ELEMENT to re-query the DOM"
            ),
            FailureKind.PAGE_LOADING: (
                "page still loading; WAIT for page_loaded before searching"
            ),
            FailureKind.MUTATION: (
                "DOM mutated; REFIND_ELEMENT then verify target"
            ),
            FailureKind.SCROLL_NEEDED: (
                "target below the fold; SCROLL then retry search"
            ),
            FailureKind.EXECUTION_ERROR: (
                "action errored; verify browser/CDP connection, then retry"
            ),
            FailureKind.RETRY_EXCEEDED: (
                "consecutive failures exceeded; REFIND_ELEMENT and reset state"
            ),
            FailureKind.STEP_LIMIT: (
                "max steps reached; task failed, no more recovery available"
            ),
        }
        suggestion = table.get(kind, "")
        self._suggestions[kind] = suggestion
        return suggestion

    def summary(self) -> dict:
        return self._suggestions