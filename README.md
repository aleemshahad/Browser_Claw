# BrowserClaw Tiny Automation Brain

BrowserClaw is a scratch-built browser-automation research project. It learns and evaluates recovery actions for browser failures without an API, pretrained language model, PyTorch, or TensorFlow.

The role-driven/autopilot browser path drives Chromium through Selenium, using
the configured Chrome profile and remote-debugging attach on port `9222` when
available. The current v09 social publisher uses the native CDP client on the
same port for Gemini plus a reusable social tab; the older DrissionPage runner
is retained only as a legacy research tool under `v07/`.

```text
observe -> encode -> decide -> execute -> reward
```

## Quick Start — v09 Social Cycle

The primary way to run BrowserClaw is to edit `browserclaw_control.json`, then start:

```powershell
python main.py
```

The v09 runner reads the control file, loads `config/flows.json`, drafts through
Gemini, and executes the configured platform intents. Set `runtime.loop` to
`false` for one cycle; leave it `true` for the continuous worker.

The role-driven Skill System remains available through the `autopilot/` and
`mission/` modules for planning, task generation, Selenium execution, evidence,
and reporting.

### Step 1 — Edit `browserclaw_control.json`

```jsonc
{
  "active_modules": {
    "social_media_autopilot": true,
    "trading_mt5_watchdog": false,
    "local_repos_manager": true,
    "skill_mission_runner": true
  },
  "mission": {
    "role": "SOCIAL_MEDIA_MANAGER",
    "autonomous": true,
    "max_tasks_per_tick": 2,
    "max_steps_per_task": 4,
    "evidence_dir": "results/evidence",
    "task_state_file": "results/tasks.json",
    "report_dir": "reports/autonomous"
  },
  "social_settings": {
    "platforms": ["facebook", "linkedin"],
    "start_url": "https://www.facebook.com/",
    "dry_run": true
  },
  "browser": {
    "chrome_profile_path": "E:\\Social_media_Automation\\chrome_profile",
    "debugger_port": 9222,
    "attach_first": true
  },
  "discord": {
    "enabled": false,
    "webhook_env": "DISCORD_WEBHOOK_URL"
  },
  "fail_safe": {
    "max_retries": 3,
    "alert_on_failure": true,
    "pause_on_escalation": true
  },
  "runtime": {
    "loop": true,
    "tick_seconds": 10,
    "log_to_terminal": true
  }
}
```

Key toggles:

| Key | Effect |
|-----|--------|
| `social_settings.platforms` | Platforms selected from `config/flows.json` |
| `social_settings.dry_run` | Prevents publish, attachment, and first-comment actions |
| `mission` settings | Configure the separate role → skills → tasks → Selenium evidence loop |
| `local_repos_manager` | List-check configured roots via SystemOSWorker |
| `trading_mt5_watchdog` | Placeholder; logs status but never imports MT5 |
| `mission.role` | Role loaded from `config/default_config.json` |
| `mission.max_tasks_per_tick` | How many ready tasks the skill mission executes per tick |
| `mission.max_steps_per_task` | Max real browser steps per task before the outcome is reported |
| `runtime.loop` | `true` = continuous loop, `false` = single pass then exit |
| `runtime.tick_seconds` | Delay between full cycles |
| `fail_safe.max_retries` | Per-module retry threshold before alert |
| `discord.enabled` | POST to webhook on escalation/failure |

### Step 2 — Set Discord (optional)

```powershell
$env:DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/YOUR_REAL_HOOK"
```

Do **not** commit a real webhook URL into `browserclaw_control.json`. The env var name is configured via `discord.webhook_env`.

### Step 3 — Start Chrome with Remote Debugging (for attach-first)

If your Chrome profile already has active sessions you want to reuse:

```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="E:\Social_media_Automation\chrome_profile"
```

Otherwise the autopilot will launch its own instance.

### Step 4 — Run

```powershell
python main.py
```

Terminal output shows one line per tick cycle with module results. Set `--verbose` for debug-level logging.

### Legacy path

The old role-driven runtime is still available:

```powershell
python main.py --legacy --role "SOCIAL MEDIA MANAGER"
```

## Current Status

- The autonomous production path is `main.py` → `skill_mission_runner` → role
  → skills → tasks → planner → real Selenium (attach port 9222 or auto-launch)
  → real observation → frozen V0.6 brain (read-only) → real action → real
  verification → evidence → follow-up → honest report. Publishing/scheduling is
  approval-gated and never claimed as success (NOT_VERIFIED / BLOCKED).
- The v09 direct social path is `main.py` → `config/flows.json` → Gemini caption
  and one shared cycle banner → semantic composer/publish/comment intents →
  contextual recovery/Doctor → verified post and first comment.
- V0.7 provides the real-browser mission environment and deterministic rule-based policy.
- V0.8 trains a Double-DQN policy directly against the real browser environment.
- The validated V0.8 model is stored at `models/browserclaw_brain_v08.json`.
- The controlled test page contains ten deterministic missions (`s1` through `s10`).
- Decision traces and run summaries are written to `results/`.
- TinyBrainAgent runs as a background FSM supervisor (IDLE / SOCIAL_OPS / DEBUG_ENGINE / DESKTOP_OPS).

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Google Chrome or Microsoft Edge installed
- A local Chromium browser that Selenium can launch or attach to

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

`ChromeManager` tries Selenium remote-debugging attach first, then launches a
profile-backed browser using Selenium Manager's `Service()` discovery. The v09
publisher uses `browser/cdp_engine.py`; neither path uses DrissionPage for live
execution.

## Operational Commands

```powershell
# Run autopilot from browserclaw_control.json (primary UX)
python main.py

# Single-pass autopilot (no loop)
# Set "runtime.loop": false in browserclaw_control.json

# Run the configured v09 cycle; role/mission settings remain available to the Skill System modules
python main.py

# Discord test (one-shot, exits 0 on success)
$env:DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/YOUR_REAL_HOOK"
python -m agents.tiny_brain_agent --test-discord

# Switch TinyBrain mode manually
python -c "from core.state_manager import SystemStateManager; SystemStateManager().set_mode('DESKTOP_OPS')"
```

## Test Suite

```powershell
# Local logic suites (no browser required)
python -m pytest tests/test_skill_system.py tests/test_phase1_runtime.py `
  tests/test_mission_runner.py tests/test_selenium_worker.py `
  tests/test_external_services.py -q

# Standalone low-RAM pipeline check (script, exits non-zero on failure)
python tests/test_low_ram_pipeline.py
```

The real-browser validation results live in
`reports/SELENIUM_VALIDATION.md` (REAL VERIFIED / NOT VERIFIED / FAILED).

Compile all active packages without executing browser missions:

```bash
python -m compileall -q main.py v07 v08
```

## Skill System

Skills describe reusable capabilities independently of any website. Roles map
to skills through `skills/roles.py`; the registry stores prerequisites,
platforms, outputs, evidence requirements, risk level, and success conditions.
Tasks persist `skill_id`, dependencies, evidence, rewards, retries, and parent
task relationships in `results/tasks.json`. Browser adapters remain responsible
for how a skill is executed on a particular platform.

The current safe vertical slice demonstrates the social-media-manager planning
graph and dry-run execution. Publishing, account changes, and other
consequential actions remain approval-gated capability work.

## Train V0.8

The V0.8 trainer uses online Double-DQN learning with the real browser environment:

```bash
python v08/train_real_dqn.py --episodes 200 --eval-every 50
```

Useful training options include:

```text
--from-model    warm-start from an existing V0.6/V0.8 JSON model
--out           output model path
--episodes      number of training episodes
--eval-every   greedy evaluation interval
--max-steps     maximum steps per episode
--batch-size    replay batch size
--lr            Adam learning rate
--gamma         discount factor
--tuf           target-network update frequency
--buffer        replay-buffer capacity
--seed          random seed
```

Optional Groq feedback:

```powershell
$env:GROQ_API_KEY = "your-key"
python v08/train_real_dqn.py --episodes 200 --eval-every 50 --groq-feedback --windowed
```

The API key is read only from the environment and is never written to the
repository. Groq feedback supervises experiments; it cannot declare a mission
successful or bypass the browser goal verifier.

## Test Suite

Run the V0.7 validation suite:

```bash
python v07/tests/run_tests.py
```

Compile the active Python packages without executing browser missions:

```bash
python -m compileall -q main.py v07 v08
```

The browser integration tests require a working Chromium installation and may take several minutes.

## V09 Flow Components

- `config/flows.json` defines platform URLs and ordered intents.
- `core/semantic_finder.py` finds composers, publish actions, comment boxes, and post links from accessible page semantics.
- `core/doctor.py` captures an x-ray and asks Gemini for a strict click remedy after semantic retries are exhausted.
- `bridge/gemini_session.py` generates the caption/CTA pair and one strategy-aligned banner saved as `data/current_cycle_banner.png`.
- `agent/bandit_supervisor.py` executes the contract and verifies publish, permalink, and mandatory first-comment completion.

## Project Layout

```text
main.py                         Thin autonomous role-driven entry point
agent/                          Role, task, planner, runtime, and reporting layers
config/                         Default configuration
examples/                       Small usage examples
models/                         Saved neural-network models
reports/                        Design, audit, implementation, and validation reports
results/                        Run summaries and decision logs
v06/                            Frozen neural-network and training primitives
v07/                            Real-browser environment, missions, policies, and tests
v08/                            Online real-browser DQN trainer
FINAL_PROJECT_REPORT.md         Overall project report
worklog.md                      Development worklog
```

Earlier versions (`v01` through `v05`) are retained for research history and comparison. V0.6 is the frozen neural-network core reused by the V0.8 trainer.

## Actions

The browser agent chooses among five recovery actions:

- `WAIT`
- `SEARCH_TEXT`
- `SEARCH_ARIA`
- `SCROLL`
- `REFIND_ELEMENT`

The environment verifies actual browser state and goal completion. A printed action is not treated as success unless the controlled page confirms that the mission goal was met.

## Research Notes

This project is intentionally transparent and CPU-first. Models are JSON files, decision traces are JSONL, and reports document the experiments and validation gates. Start with [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md) for the project-wide summary, or [reports/V08_DESIGN.md](reports/V08_DESIGN.md) for the current implementation.
