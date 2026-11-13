"""BrowserClaw V0.7 — Mission

A mission is a single, self-contained browser automation task given to the
brain. It defines WHAT the agent is hunting (target text / aria / tag), how
to arm the scenario on the local test page, and bookkeeping for the runner.

Success is defined by the goal evaluator: the target element is located in
the DOM, is visible in the viewport, and is clickable.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Mission:
    task_id: str                      # e.g. "s1"
    name: str                         # human readable
    description: str = ""             # what happens
    target_text: str = ""             # original text the automation looks for
    target_aria: str = ""             # original ARIA label the automation looks for
    target_tag: str = "button"        # expected element type
    setup_js: str = ""                # script that arms the scenario (page stays the same URL)
    expected_actions: str = ""        # narrative of the ideal action sequence
    timeout_sec: float = 30.0
    max_steps: int = 12

    def as_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "description": self.description,
            "target_text": self.target_text,
            "target_aria": self.target_aria,
            "target_tag": self.target_tag,
            "expected_actions": self.expected_actions,
        }