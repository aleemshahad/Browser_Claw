# BrowserClaw — agent notes

Ground rules for anyone editing this repo. Read before changing code.

## What this is

BrowserClaw attaches to an **already-running** Chrome over raw CDP (default port `9222`) and executes deterministic playbooks. The live path never launches a browser blindly, never uses Selenium/Playwright, and never reports a publish without page-level verification.

## Hard rules

1. **No login automation.** No password typing, no SSO/account-chooser clicking, no 2FA handling. Session state is detected; anonymous sessions are reported as `manual_login_required`. The operator logs in manually.
2. **No Selenium / no standard ChromeDriver.** Browser control is CDP only, via `core/browser.py` (or DrissionPage only if explicitly requested outside this repo's live path).
3. **No local GUI in Termux/headless.** `core/environment.py` detects the host. If there is no display or the host is Termux, return `BROWSERCLAW_CDP_URL` guidance; never `Popen` a desktop browser. On desktop, reuse an existing session first, otherwise open a profile-backed window for manual login.
4. **No tests are run.** No test suite or test command should be invoked in this repo's workflow. Static import/compile checks are fine.
5. **Code comments and prints:** English or Roman Urdu only. Never pure Urdu script inside code, comments, or terminal output. Conversational layer can be Roman Urdu or English.
6. **Remote CDP:** `BROWSERCLAW_CDP_URL` overrides host/port in both `core/environment.py` and `core/browser.py`. Keep them consistent.

## Layout: where code goes

| Path | Owns |
|------|------|
| `cli/` | CLI parsing, slash commands, natural language, interactive menu. New commands go here. |
| `core/environment.py` | Host detection, CDP probe, remote guidance, manual-login session handling |
| `core/browser.py` | Canonical CDP engine: primitives, conditions, remote endpoint, tab helpers |
| `core/model_router.py` | Text/image provider chain, fallback, setup guidance (stdlib urllib) |
| `core/cycle.py` | Legacy v09 cycle runner (moved from root `main.py`); root `main.py` aliases it |
| `core/policy.py`, `core/intents.py`, `core/conditions.py` | Policy gate, flow vocabulary, state conditions |
| `skills/playbook.py` | Frozen deterministic playbook schema (Layer 1) |
| `skills/loader.py` | Built-in/user/entry-point registration (Layer 2) |
| `skills/executor.py` | Contract-mode -> `ActionContract`/`BanditSupervisor`; direct-mode -> CDP primitives |
| `skills/platform_skills/` | Add a built-in platform here; export a `PLAYBOOK` |
| `web/` | Canonical dashboard (`web/server.py`, `web/config_store.py`, `web/static/`) |
| `agent/bandit_supervisor.py` | Single enforcement point for every contract step |
| `schema/contracts.py` | Pydantic contract schema (`target_platform` is generic on purpose) |

Compatibility shims: `main.py` -> `core.cycle`, `browser/cdp_engine.py` -> `core.browser`, `panel/` -> `web`. Do not add features to shims.

Removed for good: `v06/`, `v07/`, `v08/`, `models/`, `autopilot/`, `mission/`, `agents/`, `workers/`, Selenium adapters, `skills/handlers.py`, `agent/runtime.py`, `agent/groq_advisor.py`. Do not reintroduce them.

## Commands

```powershell
browserclaw                              # interactive menu
browserclaw /status                      # env + CDP + models + skills
browserclaw /facebook "hello"            # slash command
browserclaw linkedin --prompt "launch" --dry-run
browserclaw /gmaps "dentists in London" # direct playbook, read-only
browserclaw /model status | set <kind> <provider> | prompt
browserclaw /skill list | run <id> --prompt "..." | add --from <file>
browserclaw /panel                       # dashboard at 127.0.0.1:8770
browserclaw /run                         # configured cycle
browserclaw /check                       # config validation, no browser
browserclaw /approve POST --step <id> --target <platform> --content-hash <hash> --approver <name>
browserclaw /kill-switch | /release-kill-switch | /rearm
python browserclaw.py ...                # without install
python -m cli ...                        # alternative entry point
```

Natural-language routing is local keyword matching (`cli/natural_language.py`), not a model call.

## Adding a skill

Create `skills/platform_skills/<name>.py` exporting a `Playbook`, or drop a JSON file in `~/.browserclaw/skills/` (override with `BROWSERCLAW_SKILLS_DIR`). Key rules:

- Use `mode="contract"` for publishing; it must include `WAIT_UNTIL POST_MOUNTED`.
- Use `mode="direct"` with fixed selectors for read-only/UI tasks.
- Never put login steps in a playbook.
- Validate selectors with fallbacks; state proof is mandatory before success.
- `target_platform` pattern is generic (`^[a-z][a-z0-9_]{0,62}$`) — no core edit needed.

## Model policy

Models generate **content only** (caption, comment, banner concept). They never decide selectors or actions. Keys come from env vars only. Missing provider prints setup guidance; `--prompt` works offline.

## Desktop manual verification checklist

Run these on the actual Windows PC with a logged-in Chrome on port 9222. No automated tests are required.

1. `browserclaw /status` — `session_mode: attach`, browser name and tab count shown.
2. `browserclaw /facebook "test post" --dry-run` — composer opens, text typed, no publish, no `POST_MOUNTED` claim.
3. `browserclaw /gmaps "cafes in Lahore"` — place cards extracted to `results/skills/gmaps_search/`, screenshot exists.
4. `browserclaw /model status` — Ollama detected when running; missing keys show env guidance.
5. `browserclaw /skill list` — all five built-ins listed.
6. `browserclaw /panel` — dashboard loads at `http://127.0.0.1:8770/`, config edits persist.
7. Live publish (only after deliberate policy change): set `policy.allow_live_actions` and `policy.allow_publish` to `true`, approve the exact step with `/approve`, then confirm post URL and first comment appear.
8. Termux/headless: unset session, run `/status` — remote guidance printed, no crash, no local browser launch.

## Current config state

`browserclaw_control.json` ships with `social_settings.dry_run: false` but policy publish switches `false` and approval required. Do not flip both policy switches without explicit operator intent.
