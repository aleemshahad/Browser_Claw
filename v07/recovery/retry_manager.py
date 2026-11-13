"""BrowserClaw V0.7 — Retry Manager

Keeps per-action retry budgets and backoff for flaky real-browser calls.
Never changes the brain's decision; it only protects against network/JS noise.
"""

from collections import defaultdict


class RetryManager:
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self._counts = defaultdict(int)

    def reset(self):
        self._counts.clear()

    def allow(self, action_name: str) -> bool:
        return self._counts[action_name] < self.max_retries

    def record_attempt(self, action_name: str):
        self._counts[action_name] += 1

    def record_success(self, action_name: str):
        self._counts[action_name] = 0

    def summary(self) -> dict:
        return dict(self._counts)