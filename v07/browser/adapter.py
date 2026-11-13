"""BrowserClaw V0.7 - Browser Adapter Abstract Interface

Defines the contract for browser control adapters.
The V0.6 brain NEVER imports this directly.
Adapters translate brain actions into browser operations.

Architecture:
  Brain:       decide(state) -> action
  Adapter:     observe() -> state, execute(action) -> result, verify() -> status

Future adapters can implement this for:
  - Facebook
  - Google Sheets
  - LinkedIn
  - Twitter/X
  - generic websites
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum
import numpy as np


class ActionResult(Enum):
    """Possible outcomes of executing a browser action."""
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"
    TIMEOUT = "timeout"
    ERROR = "error"
    UNKNOWN = "unknown"


class VerificationStatus(Enum):
    """Verification of whether the action achieved its goal."""
    GOAL_ACHIEVED = "goal_achieved"
    GOAL_NOT_ACHIEVED = "goal_not_achieved"
    PARTIAL_PROGRESS = "partial_progress"
    UNKNOWN = "unknown"


@dataclass
class BrowserState:
    """Raw browser observation before encoding.

    This is what the adapter observes from the browser.
    The StateEncoder converts this into the 13-feature vector for the brain.
    """
    url: str = ""
    page_loaded: bool = False
    page_load_progress: float = 0.0
    title: str = ""
    # Target element info
    target_text: str = ""
    target_aria_label: str = ""
    target_tag: str = ""
    element_visible: bool = False
    element_in_viewport: bool = False
    element_exists: bool = False
    element_clickable: bool = False
    element_count: int = 0
    stale_error_occurred: bool = False
    page_changed: bool = False
    not_clickable: bool = False
    # Context
    scroll_position: float = 0.0      # 0.0 (top) to 1.0 (bottom)
    page_height: int = 0
    viewport_height: int = 0
    # Timing
    retry_count: int = 0
    time_elapsed: float = 0.0
    consecutive_failures: int = 0
    # Search context
    text_search_result: Optional[Dict] = None
    aria_search_result: Optional[Dict] = None


class ActionContext:
    """Context for executing a brain action in the browser.

    Attributes:
        target_text: Text to search for (e.g., button label)
        target_aria_label: ARIA label to search for
        target_selector: CSS/XPath selector (fallback)
        target_tag: Expected HTML tag name
        timeout_sec: Per-action timeout
    """
    def __init__(self, target_text: str = "", target_aria_label: str = "",
                 target_selector: str = "", target_tag: str = "",
                 timeout_sec: float = 10.0):
        self.target_text = target_text
        self.target_aria_label = target_aria_label
        self.target_selector = target_selector
        self.target_tag = target_tag
        self.timeout_sec = timeout_sec


class ExecutionResult:
    """Result of executing a single action in the browser."""
    def __init__(self, action: int, status: ActionResult,
                 execution_time_ms: float = 0.0,
                 error_message: str = "",
                 details: Dict = None):
        self.action = action
        self.status = status
        self.execution_time_ms = execution_time_ms
        self.error_message = error_message
        self.details = details or {}

    def __repr__(self):
        return (f"ExecutionResult(action={self.action}, status={self.status.value}, "
                f"time={self.execution_time_ms:.1f}ms)")


class VerificationResult:
    """Result of verifying whether an action achieved its goal."""
    def __init__(self, status: VerificationStatus,
                 goal_met: bool = False,
                 details: Dict = None):
        self.status = status
        self.goal_met = goal_met
        self.details = details or {}

    def __repr__(self):
        return (f"VerificationResult(status={self.status.value}, "
                f"goal_met={self.goal_met})")


class BrowserAdapter(ABC):
    """Abstract browser adapter interface.

    The brain calls:  brain.decide(state) -> action
    The adapter calls: adapter.execute(action) -> result
    They are connected by the V0.7 control loop, never directly.
    """

    @abstractmethod
    def connect(self) -> bool:
        """Connect to the browser. Returns True on success."""
        ...

    @abstractmethod
    def navigate(self, url: str) -> bool:
        """Navigate to a URL. Returns True on success."""
        ...

    @abstractmethod
    def observe_state(self) -> BrowserState:
        """Observe the current browser state.

        Returns raw browser observations. The StateEncoder converts
        this to the 13-feature vector the brain expects.
        """
        ...

    @abstractmethod
    def execute_action(self, action: int, context: ActionContext = None) -> ExecutionResult:
        """Execute a brain action in the browser.

        Args:
            action: Action index (0-4)
            context: Target element info for search actions

        Returns:
            ExecutionResult with status, timing, details
        """
        ...

    @abstractmethod
    def verify_result(self, context: ActionContext = None) -> VerificationResult:
        """Verify whether the goal was achieved after the last action.

        Distinguishes 'action executed' from 'action successful'.
        SEARCH_TEXT may execute without error, but if the element
        is still not found, the outcome is FAILURE.
        """
        ...

    @abstractmethod
    def close(self):
        """Close the browser connection and clean up."""
        ...

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the browser is currently connected."""
        ...
