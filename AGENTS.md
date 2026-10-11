# NEXUS Tiny Automation Brain — Agent Instructions

## Project Overview

NEXUS is a scratch-built browser-automation research project. It learns recovery actions for browser failures without an API, pretrained language model, PyTorch, or TensorFlow. The pipeline is `observe -> encode -> decide -> execute -> reward`.

**Primary entrypoint**: `python main.py` reads `nexus_control.json` and runs the v09 Gemini/CDP social cycle. It loads platform missions from `config/flows.json`, keeps one Gemini tab plus one reusable social tab, generates one shared banner per cycle, publishes through semantic intents, and verifies the mandatory first comment.

**Skill/autopilot path**: The role-driven `mission/` and `autopilot/` modules remain available as the planning/Selenium path. They are separate from the v09 direct publisher.

## Running the Project

```powershell
# Primary UX — edit nexus_control.json toggles, then:
python main.py

# Or start the Control Panel (no arguments, no dependencies) and edit in a browser:
python run_panel.py

# Single-pass v09 cycle (set "runtime.loop": false in nexus_control.json)
python main.py

# Compile without executing browser missions
python -m compileall -q main.py agent skills workers browser mission core autopilot panel run_panel.py

# Switch TinyBrain mode manually
python -c "from core.state_manager import SystemStateManager; SystemStateManager().set_mode('DESKTOP_OPS')"
```

## Control Panel

`python run_panel.py` serves a settings UI at `http://127.0.0.1:8770/`. It is a
settings form over the real config files — not a separate control plane, and not
a simulator. Every value it shows is read from disk at request time, and every
save goes back to the same file the runtime already reads.

- **No new dependencies.** `http.server.ThreadingHTTPServer` plus one static HTML
  file. Nothing was added to `requirements.txt`; a 4 GB machine can run it.
- **Writes the real files.** `nexus_control.json`, `config/persona.json`, and
  `config/default_config.json`, each written atomically with a `.bak` sibling.
  A save is visible to the next `python main.py` with no reload step.
- **Declared consumers.** Every field in the UI carries the module that reads it
  and a status: `LIVE` (read by v09), `LEGACY` (read only by the Selenium
  autopilot path), or `STORED` (kept for the operator, read by nothing). The API
  rejects any key `agent/role_manager.py` does not read, so the panel cannot
  accumulate settings that silently do nothing.
- **All-or-nothing saves.** Values are validated before any file is written, so a
  bad port in a batch leaves every file byte-identical.
- **No BOM.** Three of the five readers parse these files as plain `utf-8`, so
  writes never emit a BOM.
- **Localhost only.** Binds `127.0.0.1` and rejects foreign `Host`/`Origin`
  headers, which is what actually stops a DNS-rebinding page from rewriting the
  config of the machine it is running on.

### Files

- `panel/config_store.py` — field schema, validation, atomic writes, role/skill
  persistence, live runtime probe.
- `panel/server.py` — the HTTP routes.
- `panel/static/index.html` — the whole UI, self-contained, no CDN.
- `run_panel.py` — launcher.

### Routes

| Route | Purpose |
| --- | --- |
| `GET /` | the UI |
| `GET /api/state` | field schema, current values, roles, skills |
| `GET /api/runtime` | real CDP probe, task ledger, banner paths |
| `GET /api/role-skills?role_key=…` | what `RoleManager` would return |
| `GET /api/file?name=…` | read a config file back to prove a save landed |
| `POST /api/config` | save config values |
| `POST /api/role` | create or edit a role, or set `default_role` |
| `POST /api/role-skills` | write `roles.<key>.available_skills` |
| `POST /api/shutdown` | stop the server |

### What the panel does not do

- It does not launch, stop, or restart Chrome. Browser state stays under the CDP
  policy: attach to the existing instance on port `9222` or do nothing.
- It does not start a run. Use `python main.py` for that.
- It does not enforce a human-approval queue. `roles.<key>.approval_required` is
  stored and displayed, but `RequestPublishingApprovalHandler` blocks
  unconditionally and no code unblocks it, so it is not an approval gate.
- It does not store a Groq key. `runtime.groq_env_var` only names the environment
  variable; the key is read from the environment, never from config.

## Testing

```powershell
# pytest suite (skips the real-browser DOM tests automatically when Chrome is down)
python -m pytest tests/ -q

# Config validation (no browser needed)
python main.py --check

# The real-browser DOM tier: production CDPEngine + semantic_finder +
# BanditSupervisor driving local HTML fixtures (tests/fixtures/) in a live Chrome.
# No mock below the DOM. Skips, never fails, when 127.0.0.1:9222 is unreachable.
# To actually run it, start Chrome first, then:
#   chrome --remote-debugging-port=9222 --user-data-dir=<profile>
#   python -m pytest tests/test_dom_integration.py -v

# Policy + enforcement tier (pure logic, always runs):
python -m pytest tests/test_policy.py tests/test_policy_enforcement.py -v

# Local exploration tier (zero-LLM UI element resolution):
python -m pytest tests/test_local_explorer.py -v

# Platform audit + cached-selector runner (hermetic; recording CDP double):
python -m pytest tests/test_platform_audit.py -v

# Supervisor tier: durable job state, browser owner, WhatsApp observer (hermetic):
python -m pytest tests/test_job_state.py tests/test_browser_owner.py tests/test_whatsapp_observer.py -v

# Control Panel suite (config store, real HTTP, host/origin guard)
python -m pytest tests/test_control_panel.py -v

# Low-RAM pipeline smoke test (37 checks)
python tests/test_low_ram_pipeline.py

# V0.7 validation suite (custom harness, not pytest)
python v07/tests/run_tests.py

# Lint with flake8
flake8 main.py agent agents browser core skills workers tests panel run_panel.py --count --select=E9,F63,F7,F82 --show-source --statistics
flake8 main.py agent agents browser core skills workers tests panel run_panel.py --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
```

**Which tests need a browser.** Only `tests/test_dom_integration.py` touches a live
Chrome (the DOM-tier tests above). Every other test file runs hermetically: the
policy, semantic-finder, state-driven, circuit-breaker, and retry suites drive
the real logic with a recording CDP double, so they pass on a CI runner with no
browser. `test_dom_integration.py` is the only one that skips rather than fails
when the debugger port is closed, and it is the only one that should take more
than a few seconds.

**Note**: There is a `pytest.ini`, but it only registers the `probe` marker; it sets no `addopts` and no `testpaths`, so discovery is still pytest's default. There is no `pyproject.toml`, `setup.cfg`, or `conftest.py`. The v07 tests use a custom `_common.py` harness, not pytest.

## Key Configuration

- **`nexus_control.json`**: Main v09 control file. `social_settings` controls platforms and dry-run behavior; `runtime.loop` controls continuous vs single-pass. Mission/autopilot settings remain available for the role-driven path. `discord.webhook_env` names the env var for the webhook — never put a real URL in this file.
- **`config/flows.json`**: Declarative v09 mission registry; add a platform URL and ordered intents here. Never add a selector to it — `core/intents.py` rejects one at load time.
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
run_panel.py (Control Panel launcher, no arguments)
├── agent/       Role, task, planner, runtime, reporting, Groq advisor
├── panel/       Control Panel config store, HTTP server, single-file UI
├── autopilot/   Config-driven autopilot runner and modules
├── browser/     Chrome manager, Selenium adapter, CDP engine
├── core/        State manager, control loader, event types, config helpers, conditions, intents
├── workers/     DesktopVisionWorker, SystemOSWorker, AlertBridge
├── skills/      Skill registry, roles, handlers
├── agents/      Base agent, TinyBrainAgent
├── v07/         Real-browser environment, missions, policies, tests (legacy research)
├── v08/         Online Double-DQN trainer with optional Groq feedback
├── models/      Saved model JSON files (V0.6 = best verified)
├── config/      default_config.json, flows.json, persona.json, strategy.json
├── results/     Run summaries, decision logs, tasks.json, evidence
└── reports/     Design, audit, validation reports
```

**Important**: Both `agent/` and `agents/` directories exist. `agent/` holds the primary role/task/runtime system. `agents/` holds `tiny_brain_agent.py` (the Discord bot agent). `autopilot/` is the config-driven runner introduced as the primary UX.

## Browser Automation

- **CDP over WebSocket is the only browser engine**. `browser/cdp_engine.py` is what `main.py` and `bridge/gemini_session.py` actually use. `workers/selenium_worker.py` and `browser/chrome_manager.py` are the legacy Selenium path: nothing in the v09 publish path imports them, so an edit there has no effect on a real cycle. Do not add new work to them, and do not introduce Playwright.
- **v09 CDP path**: `main.py` and `bridge/gemini_session.py` use the native `browser/cdp_engine.py` WebSocket client on port `9222`; `core/semantic_finder.py` resolves browser intents.
- **Local exploration (zero-LLM UI resolution)**: `core/knowledge/local_explorer.py` provides deterministic element resolution via direct DOM queries, largest-viewport-bbox ranking, real CDP mouse clicks, and anchor caching to `config/ui_anchors_cache.json`. No LLM is ever consulted for UI troubleshooting.
- `ChromeManager` is a singleton: tries attach-first on port 9222, then auto-launch with the configured profile.
- `ChromeManager._launch_with_options()` uses `Service()` which auto-discovers chromedriver via `selenium-manager`. It does NOT use `webdriver-manager` (was removed because it hung on network downloads).
- `SeleniumWorker` provides real observation (URL, title, readyState, text, elements, aria, stale detection, screenshots), action execution, evidence capture, and honest verification.
- Five recovery actions: `WAIT`, `SEARCH_TEXT`, `SEARCH_ARIA`, `SCROLL`, `REFIND_ELEMENT`.
- Verification is strict: a printed action is not success unless the page confirms the goal was met. States: `COMPLETED`, `FAILED`, `BLOCKED`, `NOT_VERIFIED`, `SIMULATED`.

### Local Exploration Architecture (RULE 1-3)

The execution engine operates 100% locally on UI tasks:

1. **RULE 1: Gemini for text content only**. The LLM is used only for caption/CTA/banner generation (`bridge/gemini_session.py`). UI troubleshooting, DOM selectors, element finding, and error debugging NEVER call an LLM. The legacy `core/doctor.py` (screenshot-guided Gemini rescue) has been removed.

2. **RULE 2: Local heuristic intents (offline data)**. `core/knowledge/platform_signatures.py` holds the universal locator table:
   - Text boxes: `[role="textbox"]`, `[contenteditable="true"]`, `textarea`
   - Post buttons: keyword matches "Post", "Publish", "Tweet", "Share"
   - Disqualified labels prevent clicking "Schedule post" or overflow menus.

3. **RULE 3: Deterministic exploration**. When a step fails after retries:
   1. Query DOM via JS for interactive elements matching the intent.
   2. Rank candidates by viewport area (largest first), require hittability.
   3. Click via real CDP mouse events (fallback to JS click).
   4. On success: append working selector to `config/ui_anchors_cache.json`.
   5. On failure: log `[LOCAL_SKIP: Element not ready]` and back off 15s.

   The local rescue replaces the legacy Doctor/Gemini path in `agent/bandit_supervisor.py` (`_local_rescue`). WAIT_UNTIL timeouts capture an x-ray for human evidence but diagnose locally (login wall, modal, composer state) without LLM consultation.

### Platform Audit & Cached-Selector Runner

Two read-mostly entrypoints sit beside `main.py`, both driving the ONE
existing Chrome tab on port `9222` (no Selenium, no new content tabs):

- **`python -m core.audit`** (`core/audit.py`) sweeps the six target platforms
  (facebook, linkedin, x, reddit, medium, quora) sequentially through a single
  reusable tab. Per platform it: classifies the session
  (AUTHENTICATED/ANON/UNKNOWN via per-platform DOM markers), attempts a
  one-click Google OAuth sign-in when ANON (never types a password; SMS/2FA or
  a Google password challenge logs `[MANUAL_AUTH_REQUIRED: <platform>]` and the
  sweep moves on), and maps the five anchors (`post_box_trigger`, `text_input`,
  `media_upload_btn`, `submit_button`, `group_search_input`). Composer-scoped
  anchors are captured by clicking the cached trigger (policy-gated reversible)
  and pressing Escape. Results persist to `config/ui_anchors_cache.json`
  (through `AnchorCache`, so the local explorer reuses them) and
  `config/platform_status.json`. Flags: `--platforms a,b`, `--no-onboard`.
- **`python -m core.runner`** (`core/runner.py`) executes from the cache ONLY:
  no local exploration, no DOM probing for alternatives, no new tabs. Modes:
  `--list` (no browser), default verify (resolve every cached anchor; opens
  the composer via the cached trigger when text_input is composer-scoped, then
  Escape), `--type "text"` (reversible), `--media path.png`,
  `--publish` (CONSEQUENTIAL: refused unless the control-file policy allows it
  and an approval exists). Exit codes: 0 ok, 2 no reusable tab, 3 not
  authenticated, 4 policy denied, 5 required anchor missing.

Both build their probe JavaScript with string concatenation, so an inline
`//` comment would silently comment out the rest of the script (regression
test: `test_no_js_builder_contains_line_comments`).

### Supervisor, Durable Jobs, Browser Ownership

The worker is one supervisor (`main.py`, no required flags) with three
supporting components. None of them is a second entrypoint, and none of them
talks to an LLM:

- **`core/job_state.py` — durable job state machine.** Persists to
  `results/autopilot_state.json` (atomic temp-file + replace, BOM-free,
  single-writer enforced by a live-pid check). Lifecycle:
  `PENDING → RUNNING → VERIFYING → COMPLETED` plus `RETRY_WAIT`, `FAILED`,
  `UNKNOWN`, `PAUSED`, `CANCELLED`; transitions outside the table are refused.
  On startup `main.py` calls `recover_interrupted_jobs()`: a job found
  `RUNNING`/`VERIFYING` goes to `UNKNOWN` if its in-flight step is
  non-idempotent (`SUBMIT_POST` etc. — it may have landed, so `reconcile()`
  with evidence decides COMPLETED vs RETRY_WAIT, never a blind repeat) and to
  `RETRY_WAIT` otherwise. Bounded attempts with exponential backoff
  (`backoff_seconds`, capped at 300s); transient vs permanent failure is the
  caller's classification, recorded as `last_error`/`next_action`. One store
  writes the file — a second live pid raises. `prune(keep)` bounds growth.
- **`browser/browser_owner.py` — serialized browser ownership.** `BrowserOwner`
  hands out token-scoped `session()` context managers over ONE automation tab,
  so concurrent workers cannot navigate/type over each other; the lock is
  released in `finally` even on task exceptions. It adds real health checks
  (live `location.href` probe, not a stale `connected` flag), bounded
  reconnect with backoff (`max_reconnect_attempts`, then fail loudly), and
  stale-session detection when the tab navigates away from the recorded URL.
  `TabRegistry` maps tab names to owners. Workers never own the browser
  directly; they borrow the owner for one task. Screenshots/DOM snapshots stay
  out of the hot path.
- **`core/whatsapp_observer.py` — read-only WhatsApp Web observer.** Attaches
  to an ALREADY-OPEN WhatsApp tab on port 9222 (opens nothing, clicks nothing,
  sends nothing; reports `NOT_RUNNING` if no tab exists). One bounded
  `Runtime.evaluate` returns session state, chat list with unread counts, and
  the open chat — no screenshots, no full DOM, capped payload. `run_loop()`
  polls at a bounded rate with cooldown so it cannot starve the browser owner
  or the CPU. CLI: `python -m core.whatsapp_observer [--seconds N]`.

`main.py` remains the single entry point: startup runs interrupted-job
recovery, each cycle records a `cycle-*` job through `PENDING→RUNNING→…`, and
graceful shutdown relies on the existing `KeyboardInterrupt`/`finally` paths
plus the durable ledger, so a crash mid-cycle is recovered on the next start.

### V09 Publishing Guarantees

`flows.json` is state-driven. The user writes only high-level intents; the
engine resolves every element itself. There are no CSS selectors anywhere in the
config and no tuned sleeps anywhere in the flow.

- **Intents** (the complete vocabulary): `INJECT_PROMPT`, `WAIT_UNTIL`,
  `CAPTURE_BANNER`, `OPEN_COMPOSER`, `TYPE_CAPTION`, `ATTACH_MEDIA`,
  `SUBMIT_POST`, `POST_FIRST_COMMENT`. Unknown names fail at compile time.
- **Conditions** (`core/conditions.py`): `IMAGE_RENDERED`, `COMPOSER_READY`,
  `POST_MOUNTED`, `PROMPT_READY`. A `WAIT_UNTIL` names a state, never a
  duration; its `timeout_sec` is a failure ceiling, not a plan.
- `CDPEngine.wait_until()` polls the condition every 250ms and returns the
  instant it holds, so a fast page costs one probe and a slow one still fits
  inside its ceiling. This single primitive replaces every `sleep N` guess.
- A `WAIT_UNTIL` is never retried. A timeout is a diagnosis, not a hiccup, and
  on expiry it captures an x-ray and performs local DOM diagnosis (no LLM).
- `core/intents.py` rejects any selector, locator, or inline JS found in a flow,
  so the architecture cannot silently regress to hand-tuned selectors.
- A flow containing `SUBMIT_POST` must also wait for `POST_MOUNTED`; otherwise a
  dismissed dialog is indistinguishable from a published post and the CTA
  comment lands on the previous post.
- `bridge/gemini_session.py` generates `data/current_cycle_banner.png` once per
  cycle and captures it with a CDP bounding-box screenshot; live contracts
  attach that file through CDP `DOM.setFileInputFiles`.
- Semantic publishing handles LinkedIn's `Next` then `Post` transition without
  platform-specific selectors in the v09 contract.
- A live post is not considered complete until the post permalink and first CTA
  comment are verified. If Gemini cannot produce the banner, the cycle degrades
  to text-only publishing rather than dropping the platform.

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

GitHub Actions (`.github/workflows/python-package.yml`) runs on **every** branch (`branches: ["**"]`), on push and pull request, across a 2x2 matrix of Ubuntu and Windows on Python 3.11 and 3.12. It installs `flake8`, `pytest`, and `pytest-timeout`, then byte-compiles, hard-lints, runs the suite under `--timeout=120`, and runs the low-RAM checks.

Two rules the workflow exists to enforce:

- **The target list is the whole repository.** `panel/`, `run_panel.py`, and the `v01`-`v08` research dirs used to be excluded, which is how a file whose first line was a markdown title instead of a docstring, and an `np.array()` call with no numpy import, both survived in the tree. If you add a directory, add it to `TARGETS` too.
- **Windows is checked on purpose.** Every encoding failure this project has had was Windows-only: the BOM that blanked the config files, and em-dash corruption from PowerShell rewrites. Ubuntu was the only platform being tested while the code runs on Windows. Steps set `shell: bash` because they use POSIX test syntax and rely on `$TARGETS` word-splitting.

3.9 and 3.10 are deliberately excluded: the live path uses PEP 604 annotations (`str | None`), which is a `SyntaxError` on those versions.

A separate `config-integrity` job asserts the five JSON config files are UTF-8, BOM-free, and parse, and scans the tree for credential-shaped strings. Its Discord pattern matches a numeric id plus a long token rather than the bare `/webhooks/` path, so the documented `YOUR_REAL_HOOK` placeholder in `README.md` and this file do not trip it.

## Discord Test

```powershell
$env:DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/YOUR_REAL_HOOK"
python -m agents.tiny_brain_agent --test-discord
```

One-shot test that exits 0 on success.

## Skills

Skills provide specialized instructions and workflows for specific tasks.
Use the skill tool to load a skill when a task matches its description.
