"""BrowserClaw V0.7 — Decision Log

Append-only JSONL + human-readable markdown records of every decision step.
This is what main.py prints AND persists, so a run is fully auditable:
  state -> action -> q-values -> execution -> reward.
"""

import json
import os
from datetime import datetime
from typing import List

from .experience import Experience


class DecisionLog:
    def __init__(self, path: str):
        self.path = path
        self.records: List[Experience] = []
        self._fh = None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def start(self):
        if self._fh is None:
            self._fh = open(self.path, "a", encoding="utf-8")

    def write(self, exp: Experience):
        self.records.append(exp)
        if self._fh:
            rec = exp.as_dict()
            rec["ts"] = datetime.now().isoformat(timespec="seconds")
            self._fh.write(json.dumps(rec, default=str) + "\n")
            self._fh.flush()

    def finish(self):
        """Close the backing file handle. Idempotent and exception-safe."""
        fh, self._fh = self._fh, None
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    close = finish

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.finish()

    def markdown(self) -> str:
        lines = ["| step | action | q(WAIT) | q(SEARCH_TEXT) | q(SEARCH_ARIA) | "
                 "q(SCROLL) | q(REFIND) | reward | outcome |"]
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in self.records:
            q = r.q_values
            lines.append(
                f"| {r.step} | {r.action_name} | {q.get('WAIT', 0):.3f} | "
                f"{q.get('SEARCH_TEXT', 0):.3f} | {q.get('SEARCH_ARIA', 0):.3f} | "
                f"{q.get('SCROLL', 0):.3f} | {q.get('REFIND_ELEMENT', 0):.3f} | "
                f"{r.reward:+.3f} | {r.outcome or ''} |"
            )
        return "\n".join(lines)