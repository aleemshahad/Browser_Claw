"""Action policy: what may run, what needs a human, and what stops everything.

Why this module exists
----------------------
`browserclaw_control.json` declared `dry_run` and a circuit breaker, and both were
honoured. Neither of them is a *policy*. A circuit breaker stops the worker after
three failures, which is a reaction to breakage. `dry_run` is a single global
switch. Between them there was no way to express the questions that actually
matter when the loop is unattended:

  * may this run publish at all, or only ever prepare drafts?
  * a role has declared `approval_required: ["publishing"]` -- who checks it?
  * a step was produced by a model. What is it allowed to do?
  * how many posts may go out before a human has to look?

The gap was concrete. `skills/handlers.py` shipped
`RequestPublishingApprovalHandler`, which returns `BLOCKED` unconditionally, and
`config/default_config.json` declared `approval_required` for the social media
manager. Nothing ever called either. The v09 publisher went straight from
contract compilation to a live `POST` step, so an approval requirement that
every operator could see in their own config file was, in practice, decorative.

The design rule here is that **an unrecognised action is consequential**. An
action missing from `ACTION_RISK` is not assumed harmless, because that mistake
is invisible until the day it publishes something. New actions therefore fail
closed and must be classified on purpose.

Enforcement point
-----------------
`decide()` is called from exactly one place: `BanditSupervisor.supervise()`,
immediately before each step runs. That placement is the whole point. Contracts
are authored in several places -- `build_contract` in `main.py`, and any flow in
`config/flows.json` -- so gating inside the contract builder would only cover the
callers that remembered. Gating at execution covers every step of every contract,
including ones assembled at runtime.

Approvals
---------
`approve()` exists as a separate, explicit step because it is the only way to
clear a `NEEDS_APPROVAL` decision, and it is deliberately boring: it requires the
exact step id, it records who approved and when, and it cannot be reached from
the retry loop, from a recovery arm, or from model output. A model can propose
an action; only this call can authorise a consequential one.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("BrowserClaw.policy")

BASE = Path(__file__).resolve().parents[1]
# Canonical operator controls. Every caller must use these exact files; local
# copies let one entry point enforce a kill switch while another ignores it.
DEFAULT_KILL_SWITCH_PATH = BASE / "KILL_SWITCH"
DEFAULT_APPROVALS_PATH = BASE / "results" / "approvals.json"


def action_fingerprint(payload: Optional[Dict[str, Any]]) -> str:
    """Short content digest used to bind an approval to what was approved."""
    try:
        blob = json.dumps(payload or {}, sort_keys=True, default=str,
                          ensure_ascii=False)
    except Exception:
        blob = str(payload)
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()[:12]

# ---------------------------------------------------------------------------
# Risk vocabulary
# ---------------------------------------------------------------------------

# Three levels, because two do not describe reality and four do not earn their
# keep. READ_ONLY observes, REVERSIBLE can be undone by a person in a minute,
# CONSEQUENTIAL cannot be undone at all -- it publishes, comments, or contacts
# someone.
READ_ONLY = "READ_ONLY"
REVERSIBLE = "REVERSIBLE"
CONSEQUENTIAL = "CONSEQUENTIAL"

VALID_RISKS = (READ_ONLY, REVERSIBLE, CONSEQUENTIAL)

# Keyed by the exact action vocabulary `schema/contracts.py` enforces with a
# regex, so a typo cannot introduce an action the executor does not implement.
#
# TYPE is classified REVERSIBLE rather than READ_ONLY on purpose: it only mutates
# a field inside a composer the operator opened, and nothing leaves the page
# until POST runs. But it is not free either -- it can overwrite a draft the
# operator had already written by hand -- so it is tracked and rate limited rather
# than waved through.
#
# CLICK and HOTKEY are deliberately the most conservative entries. A synthetic
# click on the wrong element is indistinguishable, from inside the executor, from
# a click on the right one. The semantic finder is what makes them accurate, and
# policy cannot verify that. So an unscoped CLICK is CONSEQUENTIAL: it must be
# either approved or explicitly allowlisted by the operator.
ACTION_RISK: Dict[str, str] = {
    # Observation only. Cannot change remote state.
    "WAIT": READ_ONLY,
    "WAIT_UNTIL": READ_ONLY,
    "ASSERT_MISSING": READ_ONLY,
    "CAPTURE_BANNER": READ_ONLY,
    "CAPTURE_POST_URL": READ_ONLY,

    # Changes local page state only. A person can undo all of it by hand.
    "SCROLL": REVERSIBLE,
    "NAVIGATE": REVERSIBLE,
    "TYPE": REVERSIBLE,
    "ENSURE_COMPOSER": REVERSIBLE,
    "ATTACH_BANNER": REVERSIBLE,

    # Publishes to a third party. Irreversible.
    "POST": CONSEQUENTIAL,
    "POST_COMMENT": CONSEQUENTIAL,

    # Unknown intent from inside the executor.
    "CLICK": CONSEQUENTIAL,
    "HOTKEY": CONSEQUENTIAL,
}

# The two decisions that are not "run it".
ALLOW = "ALLOW"
NEEDS_APPROVAL = "NEEDS_APPROVAL"
DENY = "DENY"

VALID_DECISIONS = (ALLOW, NEEDS_APPROVAL, DENY)

# Why a run stopped, recorded on every halt so a post-mortem does not have to
# guess. These are strings in the ledger and in `PAUSED_FOR_HUMAN` messages.
REASON_KILL_SWITCH = "kill_switch_engaged"
REASON_LIVE_DISABLED = "live_actions_disabled"
REASON_DRY_RUN = "dry_run"
REASON_APPROVAL_REQUIRED = "approval_required"
REASON_ROLE_FORBIDS = "role_forbids_action"
REASON_APPROVAL_INVALID = "approval_record_invalid"
REASON_UNKNOWN_ACTION = "unknown_action"
REASON_LIMIT_REACHED = "consequential_limit_reached"


class PolicyViolation(Exception):
    """Raised when a step is executed despite a DENY decision.

    This is a bug-catcher, not a control path. `decide()` is supposed to prevent
    the step from running at all; if this fires, a caller bypassed the gate and
    the process should stop rather than continue with an unauthorised action.
    """


@dataclass(frozen=True)
class PolicyDecision:
    """One gate decision for one step."""

    decision: str
    reason: str
    action: str
    risk: str
    step_id: Optional[int] = None
    detail: str = ""
    approval_key: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision == ALLOW

    @property
    def needs_approval(self) -> bool:
        return self.decision == NEEDS_APPROVAL

    @property
    def denied(self) -> bool:
        return self.decision == DENY

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "action": self.action,
            "risk": self.risk,
            "step_id": self.step_id,
            "detail": self.detail,
            "approval_key": self.approval_key,
        }


@dataclass
class KillSwitch:
    """A file-backed stop that outranks config, retries, and the model.

    Backed by a file rather than a config key on purpose. A config key can be
    rewritten by the Control Panel, by a restore-from-checkpoint after a failed
    cycle, or by the next `git checkout`. A file an operator creates by hand is
    the one thing in this repository that all of those leave alone, which is what
    makes it usable as an emergency control.
    """

    path: Path
    _engaged: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._engaged = self.path.is_file()
        if self._engaged:
            logger.error(
                "KILL SWITCH engaged: %s exists. No consequential action will "
                "run. Delete the file to resume.", self.path,
            )

    @property
    def engaged(self) -> bool:
        # Re-read every time. An operator must be able to stop a running loop
        # without restarting it, and a cached flag would ignore a file created
        # after start-up.
        engaged = self.path.is_file()
        if engaged and not self._engaged:
            logger.error("KILL SWITCH engaged mid-run: %s appeared", self.path)
        self._engaged = engaged
        return engaged

    def engage(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "engaged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "note": (
                        "Delete this file to let BrowserClaw run consequential "
                        "actions again. Nothing else re-enables it."
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._engaged = True
        logger.error("Kill switch ENGAGED: %s", self.path)

    def release(self) -> bool:
        if not self.path.is_file():
            return False
        self.path.unlink()
        self._engaged = False
        logger.info("Kill switch released: %s removed", self.path)
        return True


@dataclass
class Policy:
    """Resolved, validated policy for one run.

    Defaults are the safe direction for every field: consequential actions are
    denied, live publishing is off, and dry-run only ever *reduces* what runs.
    A config file can widen this, never silently narrow it into a surprise.
    """

    allow_live_actions: bool = False
    allow_publish: bool = False
    dry_run: bool = True
    allowed_read_only: Tuple[str, ...] = ()
    allowed_reversible: Tuple[str, ...] = ()
    require_approval_for: Tuple[str, ...] = (CONSEQUENTIAL,)
    max_consequential_per_run: int = 3
    role: str = ""
    # The role's forbidden action set, resolved by the workflow registry. A
    # blocklist on purpose: it never accidentally bars observation or reversible
    # work, and it is what keeps a strategy role (no publish capability) from
    # publishing even when every other switch is open. None means "no role
    # constraint", which is what keeps pre-role callers behaving.
    forbidden_actions: Optional[frozenset] = None
    kill_switch: Optional[KillSwitch] = None
    approvals_path: Optional[Path] = None
    # Consulted for every decision so one run produces one audit trail.
    audit_sink: Optional[List[Dict[str, Any]]] = None

    # ---- classification -------------------------------------------------

    @staticmethod
    def classify(action: str) -> str:
        """Return the risk of `action`, defaulting to the most restrictive.

        An action this module has never heard of is treated as CONSEQUENTIAL.
        The alternative -- defaulting to READ_ONLY -- makes a newly added
        executor branch publish to a live account the first time anyone uses it.
        """
        return ACTION_RISK.get(str(action).upper(), CONSEQUENTIAL)

    def requires_approval(self, risk: str) -> bool:
        return risk in self.require_approval_for

    # ---- limits ---------------------------------------------------------

    def limit_for(self, risk: str) -> Optional[int]:
        return self.max_consequential_per_run if risk == CONSEQUENTIAL else None

    def limit_exceeded(self, risk: str, attempted: int) -> bool:
        cap = self.limit_for(risk)
        return cap is not None and attempted >= cap

    # ---- the gate -------------------------------------------------------

    def decide(self, action: str, step_id: Optional[int] = None,
               detail: str = "", content_hash: str = "",
               payload_hash: str = "", target: str = "") -> PolicyDecision:
        """Decide whether `action` may run. Pure: records no state, spends no budget.

        Kept free of side effects so it can be called speculatively -- by a
        planner building a plan, or by `--check` reporting what a run *would* do,
        without that counting against the run's allowance.
        """
        name = str(action or "").upper()
        risk = self.classify(name)
        payload_hash = str(payload_hash or content_hash or "")
        approval_target = str(target or detail or "")

        def verdict(decision: str, reason: str, why: str = "",
                    approval_key: str = "") -> PolicyDecision:
            return PolicyDecision(
                decision=decision, reason=reason, action=name, risk=risk,
                step_id=step_id, detail=why, approval_key=approval_key,
            )

        # The kill switch is checked before everything, including before the
        # observation that a consequential action is even on the table. Its whole
        # value is that it works when the rest of the configuration is wrong.
        if self.kill_switch is not None and self.kill_switch.engaged:
            return verdict(DENY, REASON_KILL_SWITCH,
                           "operator stop file is present")

        # A role's blocklist outranks the global switches. The kill switch says
        # "stop everything", the role says "stop *these*". Both must hold, and
        # the role is what lets a strategy role run observation while a publish
        # stays barred even when allow_publish is on.
        if self.forbidden_actions and name in self.forbidden_actions:
            return verdict(DENY, REASON_ROLE_FORBIDS,
                           f"role {self.role or '(unset)'} forbids {name}")

        if risk == READ_ONLY:
            return verdict(ALLOW, "read_only")

        if self.dry_run:
            # dry_run permits preparation only. A POST step that survived a
            # compiler bug must still be refused here: the gate is the last
            # line of defence, not a comment in a playbook.
            if risk == CONSEQUENTIAL:
                return verdict(DENY, REASON_DRY_RUN,
                               "dry_run: consequential actions are blocked")
            return verdict(ALLOW, REASON_DRY_RUN, "dry_run: no live effect")

        if risk == REVERSIBLE:
            if name in self.allowed_reversible:
                return verdict(ALLOW, "reversible_allowlisted", name)
            if self.requires_approval(REVERSIBLE):
                return verdict(NEEDS_APPROVAL, REASON_APPROVAL_REQUIRED,
                               f"{name} is classified {REVERSIBLE}")
            return verdict(ALLOW, "reversible")

        # CONSEQUENTIAL from here down.
        if not self.allow_live_actions:
            return verdict(DENY, REASON_LIVE_DISABLED,
                           "policy.allow_live_actions is false")
        if not self.allow_publish:
            return verdict(DENY, REASON_LIVE_DISABLED,
                           "policy.allow_publish is false")
        # The cap is checked before approval so that a run which has already
        # spent its allowance cannot be kept alive by re-approving the next step.
        # Approval answers "may this action happen", not "may another one".
        if self.limit_exceeded(risk, self._consequential_done):
            return verdict(
                DENY, REASON_LIMIT_REACHED,
                f"{self._consequential_done} consequential action(s) already "
                f"executed; the cap is {self.max_consequential_per_run}")
        approval_key = ""
        if self.requires_approval(CONSEQUENTIAL):
            approval_key = self._has_approval(
                name, step_id, target=approval_target,
                content_hash=payload_hash)
            if not approval_key:
                return verdict(NEEDS_APPROVAL, REASON_APPROVAL_REQUIRED,
                               f"{name} is classified {CONSEQUENTIAL}")
        return verdict(ALLOW, "consequential_allowed", name,
                       approval_key=approval_key)

    # ---- approvals ------------------------------------------------------

    def _approval_key(self, action: str, step_id: Optional[int],
                      target: str = "") -> str:
        # Bound to step AND target. Step ids repeat across platforms, so a
        # step-only key would let one approval publish on every account.
        target_key = str(target or "").strip().lower()
        return f"{str(action).upper()}#{step_id}#{target_key}"

    def _has_approval(self, action: str, step_id: Optional[int],
                      target: str = "", content_hash: str = "") -> str:
        """Return the matching approval key, or an empty string."""
        key = self._approval_key(action, step_id, target)
        record = self._approvals.get(key)
        if not isinstance(record, dict):
            return ""
        if record.get("used"):
            return ""
        expires = record.get("expires_at")
        if expires is not None:
            try:
                if float(expires) <= time.time():
                    return ""
            except (TypeError, ValueError):
                return ""
        expected = record.get("content_hash")
        if expected and content_hash and str(expected) != str(content_hash):
            return ""
        recorded_target = str(record.get("target", "")).strip().lower()
        if recorded_target and recorded_target != str(target or "").strip().lower():
            return ""
        return key

    def _write_approvals(self, approvals: Dict[str, Dict[str, Any]]) -> None:
        path = Path(self.approvals_path) if self.approvals_path else None
        if path is None:
            self._approvals = approvals
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(approvals, indent=2))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp), str(path))
        self._approvals = approvals

    def _drop_approval(self, key: str) -> None:
        """Consume an approval atomically so it can never authorise twice."""
        approvals = self._load_approvals()
        if key not in approvals:
            return
        approvals.pop(key, None)
        self._write_approvals(approvals)
        logger.warning("Approval %s consumed; it is no longer valid", key)

    def _load_approvals(self) -> Dict[str, Dict[str, Any]]:
        if not self.approvals_path or not Path(self.approvals_path).is_file():
            return {}
        try:
            data = json.loads(
                Path(self.approvals_path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            logger.error("Approval file unreadable (%s); treating as no "
                         "approvals: %s", self.approvals_path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def approve(self, action: str, step_id: Optional[int] = None,
                approver: str = "operator", note: str = "",
                target: str = "", content_hash: str = "",
                ttl_sec: float = 0.0) -> str:
        """Record a human approval for exactly one action (and step, if given).

        Returns the key that was written. Deliberately narrow: there is no
        "approve everything" and no wildcard, because a blanket approval is
        indistinguishable from having no approval at all.
        """
        target = str(target or "").strip().lower()
        key = self._approval_key(action, step_id, target)
        approvals = self._load_approvals()
        record = {
            "action": str(action).upper(),
            "step_id": step_id,
            "target": target,
            "content_hash": str(content_hash or ""),
            "nonce": secrets.token_hex(8),
            "used": False,
            "approver": approver,
            "note": note,
            "approved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if ttl_sec and ttl_sec > 0:
            record["expires_at"] = time.time() + float(ttl_sec)
        approvals[key] = record
        self._write_approvals(approvals)
        logger.info("Approval recorded for %s by %s", key, approver)
        return key

    def revoke(self, action: str, step_id: Optional[int] = None,
               target: str = "") -> bool:
        key = self._approval_key(action, step_id, target)
        approvals = self._load_approvals()
        if key not in approvals:
            return False
        approvals.pop(key)
        self._write_approvals(approvals)
        logger.info("Approval revoked for %s", key)
        return True

    # ---- accounting -----------------------------------------------------

    def record(self, decision: PolicyDecision, platform: str = "") -> None:
        """Log one decision and, if it was consequential, spend its budget."""
        entry = decision.to_dict()
        entry["platform"] = platform
        entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if self.audit_sink is not None:
            self.audit_sink.append(entry)
        if decision.allowed:
            level = (logger.error if decision.risk == CONSEQUENTIAL
                     else logger.info)
            level("POLICY ALLOW %s risk=%s step=%s reason=%s",
                   decision.action, decision.risk, decision.step_id,
                   decision.reason)
        elif decision.needs_approval:
            logger.warning(
                "POLICY PAUSE %s risk=%s step=%s -- %s. A human must approve "
                "this step; it will not run on retry.",
                decision.action, decision.risk, decision.step_id,
                decision.detail,
            )
        else:
            logger.error("POLICY DENY %s risk=%s step=%s -- %s",
                         decision.action, decision.risk, decision.step_id,
                         decision.detail or decision.reason)

    def consume(self, decision: PolicyDecision) -> None:
        """Spend one unit of allowance and destroy the approval it used."""
        if not decision.allowed:
            return
        if decision.risk != CONSEQUENTIAL or self.dry_run:
            return
        self._consequential_done += 1
        if decision.approval_key:
            self._drop_approval(decision.approval_key)

    @property
    def consequential_done(self) -> int:
        return self._consequential_done

    _approvals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _consequential_done: int = field(default=0, init=False)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

# The complete set of keys `validate_policy_block` will accept. Kept as data so
# the validator and the documentation cannot drift apart.
_POLICY_KEYS = frozenset({
    "allow_live_actions",
    "allow_publish",
    "dry_run",
    "allowed_read_only",
    "allowed_reversible",
    "require_approval_for",
    "max_consequential_per_run",
    "role",
})


# Reads `policy` out of an already-parsed control document. Kept separate from
# `Policy` construction so config validation and runtime enforcement cannot drift
# apart: both go through `validate_policy_block`.
def validate_policy_block(block: Any, where: str = "policy") -> Dict[str, Any]:
    """Validate a raw `policy` block, raising ValueError with an actionable message.

    Raises rather than repairing. A policy that is silently corrected into
    something adjacent to what was written is worse than a refusal, because the
    operator's intent is exactly what is being overridden.

    Unknown keys are an error rather than a warning, and that is the single most
    important behaviour in this function. A misspelled `allow_publsh` would
    otherwise be discarded without a sound and the operator would read their own
    config file, see publishing enabled, and be wrong. Refusing to start is the
    only safe response to a key this module cannot honour.
    """
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise ValueError(
            f"{where} must be an object, got {type(block).__name__}")

    errors: List[str] = []
    out: Dict[str, Any] = {}

    unknown = sorted(
        key for key in set(block) - set(_POLICY_KEYS)
        # Underscore-prefixed keys are this repository's documented-key
        # convention: `social_settings`, `browser`, `runtime` and
        # `default_config.json` all carry `_comment` and `_consumed_by` entries
        # explaining what reads them. Those are documentation, not settings, so
        # they are allowed through. Every real setting is still checked.
        if not str(key).startswith("_")
    )
    if unknown:
        # Spell out the nearest real key. `allow_publsh` should not cost an
        # operator a trip to the docs to work out what they meant.
        hints = []
        for key in unknown:
            near = difflib.get_close_matches(key, _POLICY_KEYS, n=1)
            hints.append(f"{key!r}"
                         + (f" (did you mean {near[0]!r}?)" if near else ""))
        errors.append(
            f"{where} contains unknown key(s): " + ", ".join(hints)
            + f". Valid keys are: {', '.join(sorted(_POLICY_KEYS))}")

    for key in ("allow_live_actions", "allow_publish", "dry_run"):
        if key in block:
            value = block[key]
            if not isinstance(value, bool):
                errors.append(
                    f"{where}.{key} must be true or false, got "
                    f"{value!r} ({type(value).__name__})")
            else:
                out[key] = value

    for key in ("allowed_read_only", "allowed_reversible"):
        if key in block:
            value = block[key]
            if not isinstance(value, list) or not all(
                    isinstance(v, str) for v in value):
                errors.append(
                    f"{where}.{key} must be a list of action names, got "
                    f"{value!r}")
            else:
                out[key] = tuple(v.strip().upper() for v in value if v.strip())

    if "require_approval_for" in block:
        value = block["require_approval_for"]
        if not isinstance(value, list) or not all(
                isinstance(v, str) for v in value):
            errors.append(
                f"{where}.require_approval_for must be a list drawn from "
                f"{list(VALID_RISKS)}, got {value!r}")
        else:
            bad = [v for v in value if v.upper() not in VALID_RISKS]
            if bad:
                errors.append(
                    f"{where}.require_approval_for contains unknown risk "
                    f"level(s) {bad}; valid levels are {list(VALID_RISKS)}")
            else:
                out["require_approval_for"] = tuple(
                    v.upper() for v in value)

    if "max_consequential_per_run" in block:
        value = block["max_consequential_per_run"]
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(
                f"{where}.max_consequential_per_run must be a whole number, "
                f"got {value!r}")
        elif value < 0:
            errors.append(
                f"{where}.max_consequential_per_run must be 0 or more "
                f"(0 forbids publishing entirely), got {value}")
        else:
            out["max_consequential_per_run"] = value

    if "role" in block:
        value = block["role"]
        if not isinstance(value, str):
            errors.append(f"{where}.role must be a string, got {value!r}")
        else:
            out["role"] = value.strip()

    if errors:
        raise ValueError(
            "Invalid policy configuration:\n  - " + "\n  - ".join(errors))
    return out


def policy_from_control(control: Dict[str, Any],
                        kill_switch_path: Optional[Path] = None,
                        approvals_path: Optional[Path] = None) -> Policy:
    """Build a `Policy` from a parsed browserclaw_control.json.

    `social_settings.dry_run` is folded in because operators set it there and
    because it is the one switch that must not be able to disagree with itself: a
    run that reads `dry_run: false` from one place and `dry_run: true` from
    another is not a run anyone can reason about.
    """
    control = control or {}
    social = control.get("social_settings") or {}
    raw = dict(control.get("policy") or {})
    if "dry_run" not in raw and "dry_run" in social:
        raw["dry_run"] = social.get("dry_run")
    fields = validate_policy_block(raw)

    policy = Policy(
        approvals_path=Path(approvals_path or DEFAULT_APPROVALS_PATH),
        kill_switch=KillSwitch(Path(kill_switch_path or DEFAULT_KILL_SWITCH_PATH)),
        **fields,
    )
    policy._approvals = policy._load_approvals()
    return policy


def summarise(policy: Policy) -> Dict[str, Any]:
    """A short, secret-free description for `--check` and run summaries."""
    return {
        "allow_live_actions": policy.allow_live_actions,
        "allow_publish": policy.allow_publish,
        "dry_run": policy.dry_run,
        "require_approval_for": list(policy.require_approval_for),
        "max_consequential_per_run": policy.max_consequential_per_run,
        "role": policy.role or "(unset)",
        "kill_switch_engaged": bool(
            policy.kill_switch and policy.kill_switch.engaged),
        "approvals_recorded": len(policy._approvals),
        "consequential_executed": policy.consequential_done,
    }
