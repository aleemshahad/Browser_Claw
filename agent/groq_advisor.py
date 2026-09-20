"""Structured Groq advisor for roles, objectives, and follow-up tasks."""

import json
import os
from pathlib import Path
from typing import Any, Dict


class GroqAdvisor:
    def __init__(self, model: str = "llama-3.1-8b-instant"):
        key = os.getenv("GROQ_API_KEY")
        if not key:
            self.client = None
        else:
            try:
                from groq import Groq
                self.client = Groq(api_key=key)
            except ImportError:
                self.client = None
        self.model = model

    @property
    def available(self) -> bool:
        return self.client is not None

    def generate_tasks(self, role: Dict[str, Any], state: Dict[str, Any]) -> list[Dict[str, Any]]:
        if not self.client:
            return self._fallback(role)
        prompt = {
            "role": role,
            "state": state,
            "schema": {"tasks": [{"title": "", "description": "", "objective": "",
                                   "priority": 50, "dependencies": [], "next_action": ""}]},
        }
        response = self.client.chat.completions.create(
            model=self.model, temperature=0.1, max_tokens=900,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Return only valid JSON matching the requested schema."},
                {"role": "user", "content": json.dumps(prompt)},
            ],
        )
        data = json.loads(response.choices[0].message.content or "{}")
        return data.get("tasks", [])

    def _fallback(self, role: Dict[str, Any]) -> list[Dict[str, Any]]:
        return [
            {"title": objective, "description": f"Evaluate and advance {objective.lower()}.",
             "objective": objective, "priority": 70, "dependencies": [],
             "next_action": "record observed status and next recommendation"}
            for objective in role.get("objectives", [])
        ]
