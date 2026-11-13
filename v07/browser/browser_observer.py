"""BrowserClaw V0.7 — Browser Observer

Observes the real browser page and produces:
  1) a populated BrowserState (raw observation)
  2) ElementEvidence from the DOM scan

The V0.7 brain never reads the browser directly. It only ever sees the
encoded 13-feature vector produced by the state encoder from this output.
"""

import time
from dataclasses import dataclass
from typing import Optional

from ..browser.adapter import BrowserState, ActionContext, ActionResult, ExecutionResult
from .element_detector import ElementDetector, ElementEvidence


@dataclass
class Observation:
    """Everything captured in one observe() call."""
    state: BrowserState
    evidence: ElementEvidence
    latency_ms: float = 0.0
    raw_url: str = ""
    raw_title: str = ""

    def as_dict(self) -> dict:
        return {
            "latency_ms": round(self.latency_ms, 4),
            "url": self.raw_url,
            "title": self.raw_title,
            "evidence": self.evidence.as_dict(),
        }


class BrowserObserver:
    """Observes page + target element through a DrissionPage adapter."""

    def __init__(self, adapter, detector: ElementDetector):
        self.adapter = adapter
        self.detector = detector

    def observe(self, context: ActionContext,
                counters: Optional[dict] = None) -> Observation:
        t0 = time.perf_counter()
        adapter_state = self.adapter.observe_state()

        evidence = self.detector.scan(
            target_text=context.target_text if context else "",
            target_aria=context.target_aria_label if context else "",
            target_tag=context.target_tag if context else "",
        )

        # Attach detector staleness to the evidence
        evidence.stale_error = evidence.stale_error or self.detector.is_pinned_stale()

        counters = counters or {}
        retry_count = counters.get("retry_count", adapter_state.retry_count)
        consecutive_failures = counters.get(
            "consecutive_failures", adapter_state.consecutive_failures)
        time_elapsed = counters.get("time_elapsed", adapter_state.time_elapsed)

        # Build a unified BrowserState that the state encoder can rely on.
        state = BrowserState(
            url=adapter_state.url or "",
            title=adapter_state.title or "",
            page_loaded=evidence.page_loaded,
            page_load_progress=1.0 if evidence.page_loaded else 0.0,
            target_text=context.target_text if context else "",
            target_aria_label=context.target_aria_label if context else "",
            target_tag=context.target_tag if context else "",
            element_visible=evidence.element_visible,
            element_exists=evidence.element_exists,
            element_clickable=evidence.element_clickable,
            element_count=evidence.candidate_count,
            stale_error_occurred=evidence.stale_error,
            page_changed=evidence.page_changed,
            not_clickable=evidence.not_clickable,
            scroll_position=evidence.scroll_position,
            retry_count=retry_count,
            time_elapsed=time_elapsed,
            consecutive_failures=consecutive_failures,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        return Observation(state=state, evidence=evidence, latency_ms=latency,
                           raw_url=state.url, raw_title=state.title)