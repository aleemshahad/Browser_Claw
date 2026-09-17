"""Optional Groq supervisor for real-browser training feedback.

Groq reviews training metrics; the local DQN remains responsible for weight
updates. No API key is stored in the repository.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


class GroqTrainingAdvisor:
    """Ask Groq for concise, structured feedback at evaluation checkpoints."""

    def __init__(self, output_path: Path, model: str = "llama-3.1-8b-instant"):
        self.output_path = Path(output_path)
        self.model = model
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError(
                "Groq feedback requires the 'groq' package"
            ) from exc
        self.client = Groq(api_key=api_key)

    def review(self, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        prompt = (
            "You are a cautious reinforcement-learning supervisor. "
            "Review these browser-training metrics and return valid JSON with "
            "keys: diagnosis, risks, next_experiment. Do not claim success "
            "unless eval_solved equals eval_total. Do not suggest changing "
            "the browser goal verifier or bypassing user confirmation.\n\n"
            + json.dumps(metrics, sort_keys=True)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            max_tokens=350,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Return JSON only."},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        advice = json.loads(content)
        record = {"metrics": metrics, "advice": advice}
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        return advice
