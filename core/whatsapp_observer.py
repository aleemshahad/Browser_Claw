"""Read-only CDP observer for an existing WhatsApp Web session.

Authorized, passive monitoring only. It attaches to a WhatsApp tab that is
already open in the running Chrome (port 9222) and reads the DOM. It never
opens a tab, never clicks, never types, never sends a message, and never
launches a browser. If no WhatsApp tab is present it reports NOT_RUNNING and
stops -- the CDP policy is to reuse the existing instance or do nothing.

The probe is a single `Runtime.evaluate` that pulls the data BrowserClaw actually
needs for a low-resource lead-gen desk: whether the session is logged in
(and past any QR/linking wall), the visible chat list with unread counts and
last-message snippets, and the currently open chat's title and last message.

Design constraints that matter on a 4 GB / Core 2 Quad machine:

* No screenshots and no full DOM snapshots by default. One bounded JS probe
  returns a small JSON object; the full `document.documentElement.outerHTML`
  is never requested. This is the difference between ~50 KB and ~8 MB per
  poll.
* Bounded output. Chat list is capped and every string is truncated, so a
  pathological page cannot balloon the returned payload or the log.
* Polling is the caller's job (`observe_once` is a single read). A `run_loop`
  helper exists but is time-boxed and yields between polls so it never
  starves the one browser-owner lock or the CPU.

WhatsApp's DOM is not a stable public API, so the probe keys off resilient
selectors (ARIA roles, `data-testid` where present) and degrades to a summary
rather than crashing when a selector stops matching. An observer that raises
on a UI change is worse than one that reports "could not read chat list".
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.whatsapp_observer")

# Hard ceilings so one poll can never balloon memory or the log.
_MAX_CHATS = 40
_MAX_TEXT = 280
_POLL_COOLDOWN_SEC = 0.5

# A single self-contained probe. Returns a small JSON object; never the full
# DOM. Keys off ARIA roles and stable data-testid hooks, with plain-text
# fallbacks so a selector drift degrades the result instead of failing it.
_PROBE_JS = r"""
(() => {
  const out = {
    url: location.href,
    title: document.title,
    ready: false,
    logged_in: false,
    qr_wall: false,
    chat_count: 0,
    total_unread: 0,
    chats: [],
    current_chat: null,
    error: null
  };
  const clip = (s, n) => (s == null ? "" : String(s)).replace(/\s+/g, " ").trim().slice(0, n);

  // Heuristics for session state.
  const qrCanvas = document.querySelector('canvas[aria-label], canvas[data-ref]');
  const loginCopy = (document.body && document.body.innerText || "").slice(0, 4000);
  const looksLikeLogin = /to use whatsapp on your computer|link a device|qr code|keep your phone connected/i.test(loginCopy);
  out.qr_wall = !!(qrCanvas || looksLikeLogin);

  // Chat list rows. WhatsApp uses role=listcell / data-testid="cell-list-item"
  // in current builds; fall back to the side panel's anchor list.
  const rows = Array.from(document.querySelectorAll(
    '[data-testid="cell-list-item"], [role="listitem"], div[aria-label*="Chat list"], div[aria-label*="Chats"]'
  )).slice(0, 40);

  let totalUnread = 0;
  const chats = [];
  for (const row of rows) {
    const text = row.innerText || "";
    if (!text.trim()) continue;
    const nameEl = row.querySelector('[data-testid="cell-name"], span[title], [dir="auto"]');
    const name = clip(nameEl ? (nameEl.getAttribute("title") || nameEl.textContent) : text.split("\n")[0], 120);
    if (!name) continue;
    const unreadEl = row.querySelector('span[aria-label*="unread"], [data-testid="unread-count"], span[data-testid="icon-unread-count"]');
    let unread = 0;
    if (unreadEl) {
      const m = (unreadEl.getAttribute("aria-label") || unreadEl.textContent || "").match(/\d+/);
      if (m) unread = parseInt(m[0], 10);
    }
    const lines = text.split("\n").map(s => s.trim()).filter(Boolean);
    const snippet = clip(lines.length > 1 ? lines[lines.length - 1] : "", 160);
    totalUnread += unread;
    chats.push({ name: name, unread: unread, last: snippet });
    if (chats.length >= 40) break;
  }
  out.chats = chats;
  out.chat_count = chats.length;
  out.total_unread = totalUnread;

  // Currently open conversation, if the main pane is showing one.
  const header = document.querySelector('#main header, header[data-testid="conversation-info-header"], #main [data-testid="conversation-header"]');
  if (header) {
    const t = header.querySelector('span[title], [data-testid="conversation-info-header-chat-title"]');
    out.current_chat = clip(t ? (t.getAttribute("title") || t.textContent) : header.innerText, 120) || null;
  }

  // Logged in if we see real chrome (chat list or an open conversation).
  out.logged_in = out.chat_count > 0 || !!out.current_chat;
  out.ready = out.logged_in && !out.qr_wall;
  return out;
})()
"""


def _clip(value: Any, limit: int = _MAX_TEXT) -> str:
    return ("" if value is None else str(value)).replace("\n", " ")[:limit]


class WhatsAppObserver:
    """Passive read-only observer over one existing WhatsApp Web tab."""

    def __init__(self, engine: Any, *, max_chats: int = _MAX_CHATS):
        self._engine = engine
        self.max_chats = int(max_chats)
        self._last_poll = 0.0

    @property
    def engine(self) -> Any:
        return self._engine

    def _connected(self) -> bool:
        return bool(self._engine is not None and
                    getattr(self._engine, "connected", False))

    async def observe_once(self, min_interval_sec: float = _POLL_COOLDOWN_SEC
                           ) -> Dict[str, Any]:
        """One bounded read of the live WhatsApp DOM.

        Returns a normalized snapshot:
          {status, logged_in, ready, qr_wall, chat_count, total_unread,
           chats, current_chat, observed_at, error}
        status is one of: OK, NOT_CONNECTED, NOT_RUNNING, ERROR.
        """
        base = {
            "status": "OK",
            "logged_in": False,
            "ready": False,
            "qr_wall": False,
            "chat_count": 0,
            "total_unread": 0,
            "chats": [],
            "current_chat": None,
            "observed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "error": "",
        }

        if not self._connected():
            base["status"] = "NOT_CONNECTED"
            base["error"] = "no live CDP session"
            return base

        # Cooldown so a tight caller loop cannot hammer Runtime.evaluate.
        now = asyncio.get_event_loop().time()
        if min_interval_sec and (now - self._last_poll) < min_interval_sec:
            await asyncio.sleep(min_interval_sec - (now - self._last_poll))

        try:
            raw = await self._engine.eval_js(_PROBE_JS, timeout_sec=10.0)
        except Exception as exc:
            base["status"] = "ERROR"
            base["error"] = _clip(exc, 200)
            logger.warning("WhatsApp probe failed: %s", exc)
            return base
        finally:
            self._last_poll = asyncio.get_event_loop().time()

        if raw is None:
            base["status"] = "ERROR"
            base["error"] = "probe returned no result (context reset?)"
            return base
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, TypeError):
                base["status"] = "ERROR"
                base["error"] = "probe returned non-JSON"
                return base
        if not isinstance(raw, dict):
            base["status"] = "ERROR"
            base["error"] = "unexpected probe payload"
            return base

        chats: List[Dict[str, Any]] = []
        for chat in (raw.get("chats") or [])[: self.max_chats]:
            if not isinstance(chat, dict):
                continue
            chats.append({
                "name": _clip(chat.get("name"), 120),
                "unread": int(chat.get("unread") or 0),
                "last": _clip(chat.get("last"), _MAX_TEXT),
            })

        base.update({
            "logged_in": bool(raw.get("logged_in")),
            "ready": bool(raw.get("ready")),
            "qr_wall": bool(raw.get("qr_wall")),
            "chat_count": int(raw.get("chat_count") or len(chats)),
            "total_unread": int(raw.get("total_unread") or 0),
            "chats": chats,
            "current_chat": _clip(raw.get("current_chat"), 120) or None,
        })
        return base

    async def run_loop(self, *, interval_sec: float = 15.0,
                       max_polls: Optional[int] = None,
                       on_snapshot=None) -> List[Dict[str, Any]]:
        """Poll read-only at a bounded rate; yields between polls.

        `interval_sec` is the floor between polls; `_POLL_COOLDOWN_SEC`
        guarantees the browser is never hammered even if the caller passes 0.
        `max_polls` bounds the loop (None = run until the session drops). Each
        snapshot is passed to `on_snapshot` if provided and also collected.
        The loop returns early if the session disconnects, so it cannot spin
        against a closed browser.
        """
        snapshots: List[Dict[str, Any]] = []
        polls = 0
        interval = max(_POLL_COOLDOWN_SEC, float(interval_sec))
        while True:
            if not self._connected():
                logger.info("WhatsApp session gone; stopping observer loop")
                break
            snap = await self.observe_once(min_interval_sec=0.0)
            snapshots.append(snap)
            if on_snapshot is not None:
                try:
                    on_snapshot(snap)
                except Exception as exc:
                    logger.warning("on_snapshot callback raised: %s", exc)
            polls += 1
            if max_polls is not None and polls >= int(max_polls):
                break
            await asyncio.sleep(interval)
        return snapshots


def find_whatsapp_tab() -> Optional[Dict[str, Any]]:
    """Locate an already-open WhatsApp Web tab. Opens nothing.

    Returns the CDP target dict, or None if WhatsApp is not open. This is the
    only discovery step; the observer itself never navigates or opens tabs.
    """
    try:
        from core.browser import find_page_target
    except Exception:  # pragma: no cover - import guard
        return None
    for hint in ("web.whatsapp.com", "whatsapp.com"):
        target = find_page_target(hint)
        if target:
            return target
    return None


async def attach_and_observe(*, observe_seconds: float = 0.0,
                              interval_sec: float = 15.0,
                              max_polls: Optional[int] = None
                              ) -> Dict[str, Any]:
    """Convenience entry: attach to the existing WhatsApp tab and observe.

    Returns a summary dict. If no WhatsApp tab is open it reports
    status=NOT_RUNNING and does nothing else -- it never opens a tab, per the
    reuse-existing-browser policy.
    """
    target = find_whatsapp_tab()
    if not target:
        return {
            "status": "NOT_RUNNING",
            "error": "no WhatsApp tab is open in the existing Chrome",
            "chats": [],
        }

    from core.browser import CDPEngine

    engine = CDPEngine()
    try:
        attached = await engine.connect(target=target)
        if not attached:
            return {"status": "NOT_CONNECTED", "error": "could not attach",
                    "chats": []}
        observer = WhatsAppObserver(engine)
        if observe_seconds and observe_seconds > 0:
            polls = max(1, int(observe_seconds / max(_POLL_COOLDOWN_SEC,
                                                     interval_sec)))
            if max_polls is not None:
                polls = min(polls, max(1, int(max_polls)))
            snaps = await observer.run_loop(interval_sec=interval_sec,
                                            max_polls=polls)
            return snaps[-1] if snaps else {"status": "ERROR",
                                            "error": "no snapshots",
                                            "chats": []}
        return await observer.observe_once()
    finally:
        try:
            await engine.close()
        except Exception:
            pass


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: `python -m core.whatsapp_observer [--seconds N] [--interval S]`.

    Read-only status command. Exits 0 on a successful observation (even if
    not logged in), 1 if it could not observe, 2 if no WhatsApp tab is open.
    """
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m core.whatsapp_observer",
        description="Read-only observer for an existing WhatsApp Web session",
    )
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="Observe for N seconds (0 = a single poll)")
    ap.add_argument("--interval", type=float, default=15.0,
                    help="Poll interval floor in seconds")
    ap.add_argument("--max-polls", type=int, default=None,
                    help="Cap the number of polls")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    summary = asyncio.run(attach_and_observe(
        observe_seconds=args.seconds, interval_sec=args.interval,
        max_polls=args.max_polls))

    status = summary.get("status")
    print(json.dumps(summary, indent=2, default=str))
    if status == "NOT_RUNNING":
        return 2
    if status in ("NOT_CONNECTED", "ERROR"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
