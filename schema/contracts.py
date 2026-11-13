"""Strict Action Contract Schema for BrowserClaw v09 Gemini macro-plans.

Pydantic models defining the contract between the high-level Gemini plan
and the CDP execution engine. Every instruction from Gemini is validated
against these schemas before execution.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AtomicStep(BaseModel):
    """A single atomic action within an ActionContract."""

    step_id: int
    action: str = Field(
        ...,
        pattern=(
            "^(CLICK|TYPE|SCROLL|WAIT|WAIT_UNTIL|HOTKEY|NAVIGATE|ENSURE_COMPOSER|"
            "ATTACH_BANNER|POST|CAPTURE_POST_URL|POST_COMMENT|ASSERT_MISSING|"
            "CAPTURE_BANNER)$"
        ),
    )
    condition: Optional[str] = Field(
        default=None,
        description=(
            "Required for WAIT_UNTIL. A state-driven condition name from "
            "core.conditions (e.g. COMPOSER_READY, IMAGE_RENDERED, POST_MOUNTED). "
            "The engine polls this every 250ms and continues the instant it holds."
        ),
    )
    locators: List[Dict[str, str]] = Field(
        default_factory=list,
        description='e.g. [{"type": "css", "value": "..."}, {"type": "aria", "value": "..."}]',
    )
    payload: Optional[Dict[str, Any]] = Field(
        default=None,
        description='e.g. {"text": "...", "clear_first": True}',
    )
    assertion: Optional[str] = Field(
        default=None,
        pattern="^(EXISTS|DISAPPEARS|VALUE_CONTAINS|SCROLLED|VERIFIED)$",
        description='Assertion to verify after the step',
    )
    # The ceiling is 300s because a WAIT_UNTIL for IMAGE_RENDERED legitimately
    # outlives the old 60s cap: Gemini's first generation of a 1024x1024 image is
    # routinely slower than that, and clamping it would turn a slow-but-successful
    # render into a hard failure. The timeout is a failure ceiling, not a plan.
    timeout_sec: float = Field(default=5.0, ge=0.1, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=5)

    class Config:
        json_schema_extra = {
            "example": {
                "step_id": 1,
                "action": "CLICK",
                "locators": [{"type": "css", "value": 'button[name="publish"]'}],
                "payload": None,
                "assertion": "EXISTS",
                "timeout_sec": 5.0,
                "max_retries": 2,
            }
        }


class ActionContract(BaseModel):
    """Full action contract received from Gemini for CDP execution."""

    contract_id: str = Field(..., min_length=1, max_length=64)
    target_platform: str = Field(
        ..., pattern="^(facebook|x|linkedin|mt5|twitter|instagram)$"
    )
    steps: List[AtomicStep] = Field(default_factory=list, min_length=1)
    max_retries: int = Field(default=2, ge=0, le=10)
    timeout_sec: float = Field(default=60.0, ge=5.0, le=300.0)

    class Config:
        json_schema_extra = {
            "example": {
                "contract_id": "fb-post-001",
                "target_platform": "facebook",
                "steps": [
                    {
                        "step_id": 1,
                        "action": "CLICK",
                        "locators": [{"type": "css", "value": 'div[aria-label="What is on your mind?"]'}],
                        "assertion": "EXISTS",
                    },
                    {
                        "step_id": 2,
                        "action": "TYPE",
                        "locators": [{"type": "css", "value": 'div[role="textbox"]'}],
                        "payload": {"text": "Hello from BrowserClaw v09"},
                        "assertion": "VALUE_CONTAINS",
                    },
                ],
                "max_retries": 2,
            }
        }


class RecoveryArm(str):
    """Discrete recovery arms for the Contextual Bandit."""

    ARM_WAIT = "WAIT"
    ARM_ESC_MODAL = "ESC_MODAL"
    ARM_SCROLL_DOWN = "SCROLL_DOWN"
    ARM_TRY_FALLBACK_LOCATOR = "TRY_FALLBACK_LOCATOR"
    ARM_RELOAD = "RELOAD"

    @classmethod
    def all(cls) -> List[str]:
        return [cls.ARM_WAIT, cls.ARM_ESC_MODAL, cls.ARM_SCROLL_DOWN,
                cls.ARM_TRY_FALLBACK_LOCATOR, cls.ARM_RELOAD]


class BanditDecision(BaseModel):
    """Decision produced by the Contextual Bandit for a failed step."""

    contract_id: str
    step_id: int
    chosen_arm: str
    state_vector: List[float]
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = ""
