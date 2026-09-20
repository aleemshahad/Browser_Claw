"""Role loading and normalized role context."""

import json
from pathlib import Path
from typing import Any, Dict

from skills.roles import ROLE_SKILLS


class RoleManager:
    def __init__(self, config_path: Path):
        self.config_path = Path(config_path)

    def load(self, role: str | None = None) -> Dict[str, Any]:
        data = json.loads(self.config_path.read_text(encoding="utf-8"))
        role_name = (role or data.get("default_role") or "SOCIAL MEDIA MANAGER").strip()
        role_key = role_name.lower().replace(" ", "_")
        role_data = data.get("roles", {}).get(role_key, {})
        return {
            "role_id": role_key,
            "name": role_name.upper(),
            "description": role_data.get("description", f"Professional role: {role_name}"),
            "mission": role_data.get("mission", "Advance the role objectives with verified evidence."),
            "responsibilities": role_data.get("responsibilities", []),
            "objectives": role_data.get("objectives", []),
            "available_skills": role_data.get("available_skills", ROLE_SKILLS.get(role_key, [])),
            "preferred_platforms": role_data.get("preferred_platforms", []),
            "capabilities": role_data.get("capabilities", []),
            "success_metrics": role_data.get("success_metrics", []),
            "constraints": role_data.get("constraints", []),
            "approval_required": role_data.get("approval_required", []),
            "reporting_requirements": role_data.get("reporting_requirements", []),
        }
