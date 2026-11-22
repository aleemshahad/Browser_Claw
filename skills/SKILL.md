# BrowserClaw Skill System

BrowserClaw uses two skill layers so routine automation costs **zero model
tokens** and new platforms can be added without touching the CLI or core.

## Layer 1 — deterministic playbooks

A playbook is a frozen data object (`skills/playbook.py`) describing:

- platform URL and session requirement,
- ordered actions (`NAVIGATE`, `CLICK`, `TYPE`, `WAIT_UNTIL`, `EXTRACT`,
  `VERIFY`, `SCREENSHOT`, or high-level contract intents),
- pre-mapped selectors plus fallback selectors,
- the state proof required before success is claimed.

Built-ins live in `skills/platform_skills/`:

| Skill id | Platform | Mode | Purpose |
|----------|----------|------|---------|
| `facebook.post` | facebook | contract | Verified post + first comment |
| `linkedin.post` | linkedin | contract | Verified post + first comment |
| `x.post` | x | contract | Verified post (Schedule excluded) |
| `gmaps.search` | gmaps | direct | Read-only place search/extraction |
| `gemini.draft` | gemini | direct | Draft via existing logged-in Gemini tab |

Contract-mode playbooks compile to the existing `ActionContract` +
`BanditSupervisor` pipeline, so the policy gate, retries, and `POST_MOUNTED`
proof are not duplicated. Direct-mode playbooks use the same CDP primitives
with deterministic selectors.

## Layer 2 — pluggable registration

`skills/loader.py` loads playbooks from:

1. `skills.platform_skills` (built-ins),
2. `~/.browserclaw/skills/*.json` or `BROWSERCLAW_SKILLS_DIR`,
3. `*.py` modules there exporting a `PLAYBOOK` object,
4. installed packages using the `browserclaw.skills` entry-point group.

Invalid user skills are skipped with a warning. Registration is idempotent,
keyed by `skill_id`.

### Minimal JSON skill

```json
{
  "skill_id": "myforum.post",
  "platform": "myforum",
  "name": "Post to my forum",
  "description": "Deterministic forum post",
  "url": "https://forum.example.com/",
  "mode": "direct",
  "risk_level": "low",
  "inputs": ["caption"],
  "steps": [
    {"action": "NAVIGATE"},
    {"action": "WAIT_UNTIL", "selector": "textarea[name='message']"},
    {"action": "TYPE", "selector": "textarea[name='message']", "text_key": "caption"},
    {"action": "CLICK", "selector": "button[type='submit']"},
    {"action": "VERIFY", "js": "document.body.innerText.includes('Posted')"}
  ]
}
```

Run it with `browserclaw /skill run myforum.post --prompt "Hello"`.

## Model use policy

Skills never ask a model which selector or action to use. Models are used only
for content generation (caption, comment, banner concept) through
`core.model_router`. If no model is configured, the CLI prints setup guidance
and the playbook still runs with a user-supplied `--prompt`.

## Login policy

No playbook logs in. BrowserClaw attaches to an existing CDP session or opens a
profile-backed window so the operator can log in manually. On Termux/headless
hosts it returns remote-session guidance instead of launching a GUI browser.
