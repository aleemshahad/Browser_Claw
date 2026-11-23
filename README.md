# BrowserClaw

Environment-aware browser automation with **deterministic skills**, a **slash-command CLI**, a unified **model router**, and a localhost **web dashboard**.

BrowserClaw drives a browser you are already logged into through the Chrome DevTools Protocol (CDP) on port `9222`. It does **not** automate account login, does **not** use Selenium/Playwright, and does **not** claim a publish succeeded without page-level proof.

```
attach to your session  ->  run a deterministic playbook  ->  verify state  ->  report
```

## Layout

| Path | Role |
|------|------|
| `cli/` | Slash commands, subcommands, natural-language routing, interactive menu |
| `core/` | CDP engine, environment/session handling, model router, cycle runner, policy |
| `skills/` | Playbook schema, loader, executor, built-in platform skills, `SKILL.md` |
| `web/` | localhost dashboard (stdlib `http.server`), config store, static UI |
| `agent/` | Verified contract supervisor (`BanditSupervisor`) and helpers |
| `bridge/` | Gemini web-UI session/caption helpers |
| `schema/` | Pydantic action-contract and workflow schemas |
| `browser/`, `panel/`, `main.py` | Compatibility shims only — no new code belongs here |

## Install

```powershell
pip install -r requirements.txt
pip install -e .          # installs the global `browserclaw` entry point
```

Requirements are intentionally tiny: `websockets` and `pydantic`. Model calls use stdlib `urllib`; the dashboard uses stdlib `http.server`.

## Quick start

```powershell
browserclaw                         # bare invocation -> interactive menu
browserclaw /status                 # environment, CDP, models, skills
browserclaw /facebook "Hello world"
browserclaw linkedin --prompt "Launch day" --dry-run
browserclaw /gmaps "dentists in London"
browserclaw /model status
browserclaw /skill list
browserclaw /panel                  # dashboard at http://127.0.0.1:8770/
```

Without installation, use `python browserclaw.py ...` or `python -m cli ...`.

### Slash commands

| Command | Action |
|---------|--------|
| `/facebook`, `/fb` | Run the Facebook post playbook |
| `/linkedin`, `/li` | Run the LinkedIn post playbook |
| `/x`, `/twitter` | Run the X post playbook |
| `/gmaps`, `/maps` | Search Google Maps and extract visible places |
| `/gemini` | Draft content in an existing logged-in Gemini tab |
| `/model status|list|set|check|prompt` | Inspect or configure the model router |
| `/skill list|run|info|add|reload` | Manage deterministic playbooks |
| `/status`, `/env` | Show environment and session status |
| `/panel`, `/dashboard` | Start the web dashboard |
| `/run`, `/cycle` | Run the configured automation cycle |
| `/check` | Validate configuration only (no browser touched) |
| `/approve`, `/kill-switch`, `/release-kill-switch`, `/rearm` | Policy/safety controls |
| `/help` | Full command list |

### Natural language

No model call is needed to route a prompt; keywords are matched locally:

```
browserclaw "post on linkedin: our new release is live"
browserclaw "find on google maps: coffee shops in Lahore"
browserclaw "what models are configured"
browserclaw "list skills"
```

The bare invocation opens a numbered menu that also accepts any prompt above.

## Session policy (read this first)

**Login is a human action.** BrowserClaw never types passwords, never clicks SSO/account choosers, and never solves 2FA. It attaches to your existing session or opens a profile-backed window for you to log in manually.

### Desktop PC

Start Chrome with a debugging port and your real profile:

```powershell
chrome --remote-debugging-port=9222 --user-data-dir="C:\path\to\your\profile"
```

Log in to Facebook / LinkedIn / X / Gemini in that window. Then:

```
browserclaw /status            # session mode: attach
browserclaw /facebook "hello"  # reuses the same tabs
```

If no CDP endpoint is reachable on desktop, `browserclaw` opens a Chrome/Edge window with your configured profile and asks you to log in manually. Nothing is submitted by the tool.

### Termux / headless

No local GUI browser is launched. Point BrowserClaw at a browser on another machine:

```bash
# On the desktop PC (logged-in profile, remote debugging enabled):
chrome --remote-debugging-port=9222 --user-data-dir="<profile>"

# On Termux, tunnel the port and set the endpoint:
ssh -N -L 9222:127.0.0.1:9222 <user>@<desktop-pc>
export BROWSERCLAW_CDP_URL=http://127.0.0.1:9222

browserclaw /status
```

`/status` prints this guidance automatically when no session is reachable. All automation commands return `NO_SESSION` with the same guidance instead of crashing.

## Skills

Two layers keep routine work at **zero model tokens**:

1. **Deterministic playbooks** (`skills/playbook.py`): platform URL, ordered actions, pre-mapped selectors, and the state proof required before success.
2. **Pluggable registration** (`skills/loader.py`): built-ins, `~/.browserclaw/skills/*.json`, `*.py` modules exporting `PLAYBOOK`, and `browserclaw.skills` entry points.

| Skill id | Mode | Purpose |
|----------|------|---------|
| `facebook.post` | contract | Verified post + first comment |
| `linkedin.post` | contract | Verified post + first comment |
| `x.post` | contract | Verified post (Schedule excluded) |
| `gmaps.search` | direct | Read-only place extraction |
| `gemini.draft` | direct | Draft via existing Gemini tab |

Contract-mode playbooks compile to the existing `ActionContract` + `BanditSupervisor` pipeline — policy gates, retries, and `POST_MOUNTED` proof stay in one place. Direct-mode playbooks use the same CDP primitives with fixed selectors.

See [`skills/SKILL.md`](skills/SKILL.md) to add a platform without touching the CLI or core.

```powershell
browserclaw /skill run gmaps.search --prompt "cafes in Lahore"
browserclaw /skill add --from my_skill.json
```

## Model router

`core/model_router.py` + `config/models.json`. Chain is local-first:

```
text:  ollama -> gemini -> groq -> openai_compatible
image: gemini_flash_image -> ollama_vision -> data/default_banner.png
```

Keys stay in environment variables (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`) — never in config files.

```powershell
ollama pull llama3.2
browserclaw /model status
browserclaw /model set text gemini --model gemini-2.0-flash
browserclaw /model prompt
```

If no provider is available, BrowserClaw prints exact setup steps. A user-supplied `--prompt` still runs the playbook with no model configured. Text-only posting works with the bundled banner fallback.

## Web dashboard

```powershell
browserclaw /panel
# or: python run_panel.py --port 8770 --no-browser
```

Localhost-only, stdlib HTTP server. It reads and writes the same config files the runtime reads — no shadow state. Host/Origin guards block DNS-rebinding writes.

## Configuration

| File | Purpose |
|------|---------|
| `browserclaw_control.json` | Platforms, dry-run, browser/port, loop timing, policy gates |
| `config/models.json` | Provider order, model names, API-key env var names |
| `config/flows.json` | High-level platform intents for the cycle runner |
| `config/persona.json`, `config/strategy.json` | Content persona and drafting strategy |
| `config/platform_status.json`, `config/ui_anchors_cache.json` | Read-only audit results and cached anchors |

Safety defaults in `browserclaw_control.json`: `dry_run: false`, `policy.allow_live_actions: false`, `policy.allow_publish: false`, per-step approval required. Use `/approve POST --step <id> --target <platform> --content-hash <hash> --approver <name>`, `/kill-switch`, `/release-kill-switch`, and `/rearm` deliberately. Each approval is single-use and bound to one platform and content fingerprint.

## Legacy compatibility

`main.py`, `browser/cdp_engine.py`, and `panel/` remain as thin shims so old imports and operator scripts keep working. Canonical code lives in `core/cycle.py`, `core/browser.py`, and `web/`. Research/bloat directories (`v06`–`v08`, `models/`, `autopilot/`, `mission/`, `agents/`, `workers/`, Selenium adapters) were removed.

No test suites are shipped or invoked by this workflow; desktop verification is manual and documented in `AGENTS.md`.
