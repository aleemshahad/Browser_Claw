"""Role -> workflow resolution and the permission checks that flow from it.

This is the object that makes a role name mean something instead of being a
label stamped on a task. It loads `config/workflows.json`, validates every
definition (so a bad file fails at load, not mid-publish), and answers the
questions the executor actually asks:

  * who is this role, and do I know them?            -> RoleResolution
  * may this role take this action?                  -> permits_action
  * does that action need a human first?             -> requires_approval
  * what must this workflow have before it runs?     -> required_inputs
  * what are its caps?                               -> limits

The safety property is in `resolve`: an unknown role does not fall through to a
default. It returns UNSUPPORTED, and the executor's rule for UNSUPPORTED is to
take no browser action at all. That is the "do not execute browser actions
automatically for an unknown or ambiguous role" requirement, made executable
rather than aspirational.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from schema.workflow import (
    RoleDefinition,
    RoleResolution,
    RoleResolutionStatus,
    WorkflowDefinition,
)


class RegistryError(Exception):
    """The workflow file is present but not loadable.

    Raised at construction so the failure happens before any browser work. A
    registry that silently returns an empty role set is worse than one that
    refuses to start: it would let every role read as unsupported, which looks
    like "the system is broken" rather than "this specific file is broken".
    """


def _normalise(name: str) -> str:
    """The one canonical form every lookup uses.

    The persona and strategy files carry role strings in a dozen casings and
    spaces ("Growth & Automation Lead for BrowserClaw Automation"), while the
    registry keys are `snake_case`. Normalising both sides is what lets a
    descriptive title resolve to a real workflow without a hard-coded match.
    """
    s = (name or "").strip().lower()
    s = s.replace("&", "and")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


class WorkflowRegistry:
    """Loads and serves the role/workflow registry."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = Path(config_path) if config_path else \
            Path(__file__).resolve().parent.parent / "config" / "workflows.json"

        raw = self._load_raw()
        self.aliases: Dict[str, str] = {
            _normalise(k): str(v).strip().lower()
            for k, v in raw.get("aliases", {}).items()
        }
        self.default_role: str = str(
            raw.get("default_workflow_role", "social_media_manager"))

        self.roles: Dict[str, RoleDefinition] = {}
        self.workflows: Dict[str, WorkflowDefinition] = {}
        for key, wf_raw in raw.get("workflows", {}).items():
            key = str(key).strip().lower()
            wf = self._build_workflow(key, wf_raw)
            self.workflows[key] = wf
            self.roles[key] = self._build_role(key, wf)

        self._validate_cross_references()

    def _load_raw(self) -> Dict[str, Any]:
        if not self.config_path.is_file():
            raise RegistryError(f"workflow registry not found: {self.config_path}")
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise RegistryError(
                f"workflow registry is not valid JSON ({self.config_path}): {exc}")
        if not isinstance(data, dict):
            raise RegistryError(
                f"workflow registry must be a JSON object, got "
                f"{type(data).__name__}")
        return data

    def _build_workflow(self, key: str, raw: Dict[str, Any]) -> WorkflowDefinition:
        raw = dict(raw)
        raw.setdefault("workflow_id", key)
        raw.setdefault("role_key", key)
        raw.setdefault("capabilities", [])
        # A workflow's capability set comes from its role. If the operator put
        # capabilities only on the role entry, inherit them here so the
        # strategy-can't-publish check still fires.
        if not raw.get("capabilities"):
            role_caps = (raw.get("role_capabilities") or [])
            raw["capabilities"] = list(role_caps)
        try:
            return WorkflowDefinition.model_validate(raw)
        except Exception as exc:
            raise RegistryError(f"workflow {key!r} failed validation: {exc}")

    def _build_role(self, key: str, wf: WorkflowDefinition) -> RoleDefinition:
        """Assemble the role view from the workflow that defines its bounds.

        A role and its workflow are two faces of one declaration, so the role
        inherits the workflow's capabilities and platforms rather than
        maintaining a second, divergent copy.
        """
        return RoleDefinition(
            role_key=key,
            name=key.replace("_", " ").title(),
            description=wf.description,
            capabilities=list(wf.capabilities),
            available_skills=[a for a in wf.permitted_actions],
            preferred_platforms=list(wf.connectors),
        )

    def _validate_cross_references(self) -> None:
        """A handoff must point at a role that actually exists in the registry.

        A workflow that hands off to a role no one defined would silently drop
        the result. Checking this here means the file cannot ship with a dead
        handoff target and have it discovered only at runtime.
        """
        for key, wf in self.workflows.items():
            target = wf.handoff_to
            if target and target not in self.workflows:
                raise RegistryError(
                    f"workflow {key!r} hands off to {target!r}, which is not a "
                    f"registered role. Register it or remove the handoff.")

    # -- resolution ---------------------------------------------------------

    def resolve(self, requested: str) -> RoleResolution:
        """Answer "who is this role?" for `requested`.

        The order of checks is deliberate. An exact registry key wins, then an
        exact alias, then a normalised substring. Only when the substring
        matches more than one role do we report AMBIGUOUS, and only when it
        matches none do we report UNSUPPORTED. A single ambiguous match is
        treated as a match: the operator typed enough to mean exactly one role.
        """
        requested = (requested or "").strip()
        if not requested:
            return RoleResolution(requested, RoleResolutionStatus.EMPTY,
                                  detail="no role named")

        known = set(self.workflows)

        # 1. Exact alias or key.
        norm = _normalise(requested)
        if norm in self.aliases and self.aliases[norm] in known:
            target = self.aliases[norm]
            return RoleResolution(requested, RoleResolutionStatus.RESOLVED,
                                  role_key=target)
        lowered = requested.strip().lower()
        if lowered in known:
            return RoleResolution(requested, RoleResolutionStatus.RESOLVED,
                                  role_key=lowered)

        # 2. Normalised substring across keys.
        matches: Set[str] = set()
        for key in known:
            if norm and (norm in _normalise(key) or _normalise(key) in norm):
                matches.add(key)
        if len(matches) == 1:
            target = next(iter(matches))
            return RoleResolution(requested, RoleResolutionStatus.RESOLVED,
                                 role_key=target,
                                 detail="matched by normalised name")
        if len(matches) > 1:
            return RoleResolution(requested, RoleResolutionStatus.AMBIGUOUS,
                                  candidates=sorted(matches),
                                  detail="matched several roles; pick one explicitly")

        return RoleResolution(requested, RoleResolutionStatus.UNSUPPORTED,
                              detail=f"not a registered role; known roles: "
                                     f"{sorted(known)}")

    # -- queries -----------------------------------------------------------

    def workflow_for(self, role_key: str) -> Optional[WorkflowDefinition]:
        return self.workflows.get(role_key.strip().lower())

    def role_for(self, role_key: str) -> Optional[RoleDefinition]:
        return self.roles.get(role_key.strip().lower())

    def known_roles(self) -> List[str]:
        return sorted(self.workflows)

    # -- the permission checks the executor asks ---------------------------

    def permits_action(self, role_key: str, action: str) -> bool:
        wf = self.workflow_for(role_key)
        if wf is None:
            # Unknown role: default-deny. This is the "must not execute browser
            # actions automatically" rule at the permission level.
            return False
        return wf.permits_action(action)

    def requires_approval(self, role_key: str, action: str) -> bool:
        wf = self.workflow_for(role_key)
        if wf is None:
            return True  # unknown role: every action is gated, because none are
        return wf.approval_required(action)

    def required_inputs(self, role_key: str) -> List[str]:
        wf = self.workflow_for(role_key)
        return list(wf.required_inputs) if wf else []

    def limits(self, role_key: str) -> Dict[str, int]:
        wf = self.workflow_for(role_key)
        return dict(wf.limits) if wf else {}

    def missing_required(self, role_key: str, provided: Dict[str, Any]) -> List[str]:
        """Which required inputs are absent or empty in `provided`.

        Empty-string / missing is the same condition here, because a required
        goal that is present but blank is not a goal. This is what turns "the
        workflow has inputs" into "this run actually supplied them".
        """
        wf = self.workflow_for(role_key)
        if wf is None:
            return []
        missing = []
        for name in wf.required_inputs:
            value = provided.get(name)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(name)
        return missing


def load_registry(config_path: Optional[Path] = None) -> WorkflowRegistry:
    """Build a registry, or raise RegistryError with the file-level cause."""
    return WorkflowRegistry(config_path)
