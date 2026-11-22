"""Built-in deterministic playbooks.

Adding a platform: create one module here exporting ``PLAYBOOK`` or add a JSON
file to ~/.browserclaw/skills/. No core or CLI edit is required.
"""

from .facebook import PLAYBOOK as FACEBOOK
from .linkedin import PLAYBOOK as LINKEDIN
from .x import PLAYBOOK as X
from .gmaps import PLAYBOOK as GMAPS
from .gemini import PLAYBOOK as GEMINI

BUILTIN_PLAYBOOKS = (FACEBOOK, LINKEDIN, X, GMAPS, GEMINI)

__all__ = [
    "BUILTIN_PLAYBOOKS", "FACEBOOK", "LINKEDIN", "X", "GMAPS", "GEMINI",
]
