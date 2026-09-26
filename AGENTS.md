# NEXUS Tiny Automation Brain — Agent Instructions

## Project Overview

NEXUS is a scratch-built browser-automation research project. It learns recovery actions for browser failures without an API, pretrained language model, PyTorch, or TensorFlow. The pipeline is `observe -> encode -> decide -> execute -> reward`.

**Primary entrypoint**: `python main.py` reads `nexus_control.json` and runs the v09 Gemini/CDP social cycle. It loads platform missions from `config/flows.json`, keeps one Gemini tab plus one reusable social tab, generates one shared banner per cycle, publishes through semantic intents, and verifies the mandatory first comment.

**Skill/autopilot path**: The role-driven `mission/` and `autopilot/` modules remain available as the planning/Selenium path. They are separate from the v09 direct publisher.

## Running the Project

```powershell
# Primary UX — edit nexus_control.json toggles, then:
python main.py

# Single-pass v09 cycle (set "runtime.loop": false in nexus_control.json)
python main.py

# Compile without executing browser missions
python -m compileall -q main.py agent skills workers browser mission core autopilot

# Switch TinyBrain mode manually
python -c "from core.state_manager import SystemStateManager; SystemStateManager().set_mode('DESKTOP_OPS')"
```

## Testing

```powershell
# pytest suite
python -m pytest tests/test_skill_system.py -v

# Low-RAM pipeline smoke test (37 checks)
python tests/test_low_ram_pipeline.py

# V0.7 validation suite (custom harness, not pytest)
python v07/tests/run_tests.py

# Lint with flake8
flake8 main.py agent agents browser core skills workers tests --count --select=E9,F63,F7,F82 --show-source --statistics
flake8 main.py agent agents browser core skills workers tests --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
```

**Note**: No `pytest.ini`, `pyproject.toml`, `setup.cfg`, or `conftest.py`. Pytest uses default discovery. The v07 tests use a custom `_common.py` harness, not pytest.

## Key Configuration

- **`nexus_control.json`**: Main v09 control file. `social_settings` controls platforms and dry-run behavior; `runtime.loop` controls continuous vs single-pass. Mission/autopilot settings remain available for the role-driven path. `discord.webhook_env` names the env var for the webhook — never put a real URL in this file.
- **`config/flows.json`**: Declarative v09 mission registry; add a platform URL and ordered intents here rather than adding platform selectors to `main.py`.
- **`config/default_config.json`**: Default config with role definitions, environment features, and version-specific training parameters.
- **`config/strategy.json`**: Editorial strategy used by Gemini for captions, CTAs, and the shared cycle banner.
- **Browser**: Chrome remote-debugging on port `9222`. `attach_first: true` means ChromeManager tries to attach to an existing Chrome instance first. Start Chrome with `--remote-debugging-port=9222 --user-data-dir=<path>` to enable attach-first.

## Environment Variables

- **`DISCORD_WEBHOOK_URL`**: Discord webhook URL for alerts. Set in env, never in config files.
- **`GROQ_API_KEY`**: Groq API key for V0.8 training feedback. Read only from env, never written to repo.
- **`NEXUS_ROLE`**: Optional role override for legacy runtime.

## Architecture

```
main.py (thin entrypoint)
├── agent/       Role, task, planner, runtime, reporting, Groq advisor
├── autopilot/   Config-driven autopilot runner and modules
├── browser/     Chrome manager, Selenium adapter
├── core/        State manager, control loader, event types, config helpers
├── workers/     DesktopVisionWorker, SystemOSWorker, AlertBridge
├── skills/      Skill registry, roles, handlers
├── agents/      Base agent, TinyBrainAgent
├── v07/         Real-browser environment, missions, policies, tests (legacy research)
├── v08/         Online Double-DQN trainer with optional Groq feedback
├── models/      Saved model JSON files (V0.6 = best verified)
├── config/      default_config.json
├── results/     Run summaries, decision logs, tasks.json, evidence
└── reports/     Design, audit, validation reports
```

**Important**: Both `agent/` and `agents/` directories exist. `agent/` holds the primary role/task/runtime system. `agents/` holds `tiny_brain_agent.py` (the Discord bot agent). `autopilot/` is the config-driven runner introduced as the primary UX.

## Browser Automation

- **Selenium + Chrome is the primary browser engine**. Do not switch to Playwright.
- **v09 CDP path**: `main.py` and `bridge/gemini_session.py` use the native `browser/cdp_engine.py` WebSocket client on port `9222`; `core/semantic_finder.py` resolves browser intents and `core/doctor.py` provides screenshot-guided Gemini recovery.
- `ChromeManager` is a singleton: tries attach-first on port 9222, then auto-launch with the configured profile.
- `ChromeManager._launch_with_options()` uses `Service()` which auto-discovers chromedriver via `selenium-manager`. It does NOT use `webdriver-manager` (was removed because it hung on network downloads).
- `SeleniumWorker` provides real observation (URL, title, readyState, text, elements, aria, stale detection, screenshots), action execution, evidence capture, and honest verification.
- Five recovery actions: `WAIT`, `SEARCH_TEXT`, `SEARCH_ARIA`, `SCROLL`, `REFIND_ELEMENT`.
- Verification is strict: a printed action is not success unless the page confirms the goal was met. States: `COMPLETED`, `FAILED`, `BLOCKED`, `NOT_VERIFIED`, `SIMULATED`.

### V09 Publishing Guarantees

- `config/flows.json` is the source of platform mission order: `DRAFT_CONTENT`, `ENSURE_COMPOSER`, `TYPE_CAPTION`, `PUBLISH_POST`, and `FIRST_COMMENT`.
- `bridge/gemini_session.py` generates `data/current_cycle_banner.png` once per cycle; live contracts attach that same file through CDP `DOM.setFileInputFiles`.
- Semantic publishing handles LinkedIn's `Next` then `Post` transition without platform-specific selectors in the v09 contract.
- A live post is not considered complete until the post permalink and first CTA comment are verified. If Gemini cannot produce the banner, the cycle stops before publishing.

## V0.8 Training

```bash
python v08/train_real_dqn.py --episodes 200 --eval-every 50
```

Optional Groq feedback requires `GROQ_API_KEY` env var:
```powershell
$env:GROQ_API_KEY = "your-key"
python v08/train_real_dqn.py --episodes 200 --eval-every 50 --groq-feedback --windowed
```

Groq feedback supervises experiments only — it cannot declare a mission successful or bypass the browser goal verifier.

## Key Constraints

- **Do not put real webhook URLs in `nexus_control.json`**. Use the `DISCORD_WEBHOOK_URL` env var.
- **Do not put `GROQ_API_KEY` in the repo**. It is read only from the environment.
- **`tmp_snapshots/` is gitignored** — screenshot artifacts go here.
- **Dry-run mode** (`dry_run: true` in `nexus_control.json` social_settings) plans without browser actions. This is a testing capability, not the primary architecture.
- **V0.4 Tabular Q-Learning is the best verified version** (64.0% ± 4.8%). V0.5 DQN collapsed to 19.6%.
- The `trading_mt5_watchdog` module is a placeholder that logs status but never imports MT5.
- Browser integration tests require a working Chromium installation and may take several minutes.
- The `SkillMissionModule` in autopilot modules connects `MissionRunner` to the autopilot loop. It creates tasks from role/skills and drives them through the browser.

## Known Issues & Fixes

- **Chrome launch hangs**: If `ChromeDriverManager().install()` hangs (network timeout), the fix is to skip webdriver-manager entirely. `ChromeManager._launch_with_options()` uses `Service()` which auto-discovers chromedriver via `selenium-manager`. This was the fix applied — removed `webdriver-manager` from `requirements.txt` and `_launch_with_options`.
- **Corrupted .venv**: The `.venv` may contain corrupted `.py` files with null bytes. Use the system Python at `C:\Users\Hamza\AppData\Local\Programs\Python\Python312\python.exe` instead. If using `.venv`, delete and recreate it with `pip install -r requirements.txt`.

## CI

GitHub Actions (`.github/workflows/python-package.yml`) runs on push/PR to `main` with Python 3.9, 3.10, 3.11 on Ubuntu-latest. It installs `flake8` and `pytest`, runs flake8 linting, then `pytest`.

## Discord Test

```powershell
$env:DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/YOUR_REAL_HOOK"
python -m agents.tiny_brain_agent --test-discord
```

One-shot test that exits 0 on success.

## Skills

Skills provide specialized instructions and workflows for specific tasks.
Use the skill tool to load a skill when a task matches its description.
