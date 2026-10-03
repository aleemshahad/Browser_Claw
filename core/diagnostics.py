"""Concise failure descriptions for logs, prompts, and model-facing payloads.

The rule this module exists to enforce: anything handed to a debugging model or
a human reading a log line is a *summary*, never a raw traceback.

A raw traceback from this codebase runs 40-80 lines of CDP frames, and three of
them look identical. Pasted into a recovery prompt it displaces the one fact
that identifies the failure, and pasted into a log it buries every other line.
Both failure modes were observed: a step exhausted its retries with no recorded
reason, because the only record was an exception object that was dropped on the
floor at the `except Exception: return False` boundary.

`summary()` keeps the exception type, the message, and the last two traceback
frames, which is where the actual cause lives (the frames nearest the raise).
The result is length-capped so a pathological message cannot flood a prompt.
"""

from __future__ import annotations

import logging
import traceback
from typing import Any, Optional

logger = logging.getLogger(__name__)

# The last N frames are the ones adjacent to the raise site; earlier frames are
# the shared call chain that every failure in this codebase walks through.
KEEP_FRAMES = 2

# A prompt or a log line has a budget. A single exception message can be an
# entire HTML error page when it comes from a network client, and that is
# precisely the payload that buries everything else.
MAX_SUMMARY_CHARS = 400

# Guards against a pathological traceback (deep recursion inside a JSON parser,
# say) where even the last frames are unhelpful and enormous.
MAX_MESSAGE_CHARS = 240


def summary(exc: BaseException, context: str = "", keep_frames: int = KEEP_FRAMES
            ) -> str:
    """Return a one-line description of `exc`, safe for a prompt or a log.

    Format: `context: ExceptionType: message (at file:line, in func)`. The
    optional trailing `where` clause is the deepest frame, so the reader learns
    which of the codebase's many CDP calls actually raised.
    """
    text = str(exc).strip()
    # Always collapse, never only when long. A short multi-line message (a
    # two-line HTTP status, a traceback message with an embedded newline) is
    # enough to reflow a prompt or break a single-line log entry, and the length
    # of the text says nothing about whether it is one line or fifty.
    text = " ".join(text.split())
    if len(text) > MAX_MESSAGE_CHARS:
        text = text[:MAX_MESSAGE_CHARS] + "..."

    where = _deepest_frame(exc, keep_frames)

    described = exc.__class__.__name__
    if text:
        described += f": {text}"
    if where:
        described += f" (at {where})"
    if context:
        described = f"{context}: {described}"
    return _cap(described)


def _cap(text: str) -> str:
    if len(text) <= MAX_SUMMARY_CHARS:
        return text
    return text[: MAX_SUMMARY_CHARS - 3] + "..."


def capped(text: Any, limit: int = MAX_SUMMARY_CHARS) -> str:
    """Collapse any value to a single length-capped line.

    For text that is already a string and carries no exception context: an
    engine's own error field, a CDP response body. Newlines become spaces so the
    result is always safe to drop into a log line or a prompt without reflowing
    it.
    """
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 3)] + "..."


def _deepest_frame(exc: BaseException, keep_frames: int = KEEP_FRAMES) -> str:
    """`file:line in func` for the frames nearest the raise, innermost last."""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return ""
    tail = frames[-max(1, int(keep_frames)):]
    return ", ".join(
        f"{_short_path(f.filename)}:{f.lineno} in {f.name}" for f in tail
    )


def _short_path(path: str) -> str:
    """Basename only: an absolute path is noise in a prompt."""
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def from_exception(exc: Optional[BaseException], context: str = "") -> str:
    """Summarize `exc`, or say plainly that there was nothing to summarize."""
    if exc is None:
        return context or "no exception recorded"
    return summary(exc, context=context)


def log_failure(logger_: logging.Logger, message: str, exc: Optional[BaseException]
                = None, context: str = "") -> None:
    """Log one concise failure line plus the summarized exception.

    Replaces the `except Exception: logger.error(..., exc)` pattern that printed
    a full traceback into a cycle log already several hundred lines long. The
    summary keeps the cause; the traceback does not add anything a reader acts on.
    """
    if exc is None:
        logger_.error("%s", message)
        return
    logger_.error("%s -- %s", message, from_exception(exc, context=context))


class VerifierError(RuntimeError):
    """A step's own verification failed to run, as opposed to the page failing.

    The distinction matters because the two demand opposite responses. "The
    element is not there" means retry or recover. "I could not evaluate the
    check" means the verifier is broken and retrying the click cannot help, so
    charging it to the page burns the whole retry budget on a page that may
    have worked perfectly.

    Before this existed, both paths returned a bare `False` from the same
    `except Exception` and were indistinguishable downstream.
    """


def describe_error(exc: BaseException, context: str = "") -> dict:
    """Structured form, for persisting a reason alongside a failure record.

    The human-readable `summary` is for logs and prompts; this is for anything
    that gets written to disk and re-read by a later cycle or a different tool.
    """
    return {
        "type": exc.__class__.__name__,
        "summary": summary(exc, context=context),
        "where": _deepest_frame(exc),
        "context": context,
    }


def as_verifier_error(exc: BaseException, context: str = "") -> VerifierError:
    """Wrap `exc` so the caller can tell a broken verifier from a missing element."""
    described = summary(exc, context=context)
    return VerifierError(described)
