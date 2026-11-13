# BrowserClaw — agent notes

BrowserClaw publishes to Facebook / X / LinkedIn by driving an **already-running** Chrome over raw CDP (default port 9222). The live path never launches a browser, never uses Selenium/Playwright, and never reports a publish as successful without page-level verification.

## Commands

```powershell
python main.py                 # the only production entry point
python main.py --check         # config + policy validation, no browser touched
python run_panel.py            # settings UI at http://127.0.0.1:8770/ (edits the same files)

python main.py --kill-switch              # stop every consequential action (creates KILL_SWITCH)
python main.py --release-kill-switch
python main.py --approve POST --step 5 --approver <name>   # one step only
python main.py --revoke POST --step 5
python main.py --rearm                    # clear a latched circuit breaker

python -m core.audit           # session check + anchor map, 6 platforms, one reused tab
python -m core.runner          # executes cached anchors only (--list, --type, --publish)
python -m core.whatsapp_observer   # read-only, needs an already-open WhatsApp tab

python -m compileall -q main.py run_panel.py agent agents autopilot browser bridge core mission panel schema skills workers v06 v07 v08
```

Exit codes: `0` ok / standby, `1` config or cycle failure, `2` policy violation or latched breaker.

`main.py --control <file>` is only partly honoured: `browser/cdp_engine.py` and `run_config_check()` always read the repo-root `browserclaw_control.json`, so the browser port cannot be redirected that way.

## Live path vs legacy (edit the right layer)

- Live: `main.py` → `browser/cdp_engine.py` → `core/semantic_finder.py` + `core/knowledge/local_explorer.py` + `agent/bandit_supervisor.py` → `bridge/gemini_session.py`.
- `workers/selenium_worker.py`, `browser/chrome_manager.py`, `autopilot/`, `mission/`, `agent/runtime.py` are the legacy role/Selenium path. Nothing on the v09 publish path imports them, so edits there do not change a real cycle. Do not add new work to them.
- `agent/` (singular) is the live planner/supervisor/reporting layer; `agents/` is the TinyBrain/Discord agent. Both exist — keep them separate.
- `README.md` is partly stale (still describes v01–v05, `core/doctor.py`, Selenium attach-first). Trust code and config.
- Research only: `python v07/tests/run_tests.py` (custom harness), `python v08/train_real_dqn.py --episodes N`.

## Config invariants

- `config/flows.json` is an intent registry, not a selector file. `core/intents.py` rejects CSS/XPath/locators/`document.querySelector` and unknown intents/conditions at load time. Vocabulary: `INJECT_PROMPT`, `WAIT_UNTIL`, `CAPTURE_MEDIA` (alias `CAPTURE_BANNER`), `OPEN_COMPOSER`, `TYPE_CAPTION`, `ATTACH_MEDIA`, `SUBMIT_POST`, `POST_FIRST_COMMENT`.
- A flow containing `SUBMIT_POST` must also contain `WAIT_UNTIL: POST_MOUNTED`; otherwise a dismissed dialog looks like a published post.
- Conditions are defined in `core/conditions.py` (`IMAGE_RENDERED`, `COMPOSER_READY`, `POST_MOUNTED`, `PROMPT_READY`, plus aliases). `timeout_sec` is a failure ceiling, not a delay.
- `daily_prep` is a phase (no `url`), not a platform. Add a platform in `config/flows.json` **and** `social_settings.platforms`.
- Roles are validated against `config/workflows.json`; an unknown/ambiguous role stops the run before any browser action. `growth_manager` is intentionally forbidden from posting — add roles/aliases there, not in code.
- Flow artwork names `data/today_banner.png`; `bridge/gemini_session.py` generates `data/current_cycle_banner.png` and `main.py` copies it to the declared path. Missing artwork must degrade to a text-only post, never abort a cycle.
- `browserclaw_control.json` is the single control file (the old `nexus_control.json` is gone). It ships with `policy.allow_live_actions` and `allow_publish` **false** on purpose.

## Safety model — do not weaken

- `core/policy.py` is enforced in `agent/bandit_supervisor.py` immediately before every contract step. Approvals are per action + step and are not reusable.
- `KILL_SWITCH` at the repo root stops consequential actions even inside a running loop, and is gitignored. Never commit it.
- `results/circuit_breaker.json` persists strikes across restarts; after a halt the operator must run `--rearm`. Do not self-rearm.
- `results/tasks.json` is the shared task ledger and is deliberately not rolled back: a `COMPLETED` task means a real post exists. Reverting it republishes.
- Never commit webhook URLs or API keys: CI greps for Discord webhooks, `gsk_…`, GitHub/Google tokens, and PEM keys. Use `DISCORD_WEBHOOK_URL` / `GROQ_API_KEY` from the environment.

## Tests

Requires more than `requirements.txt`: `python -m pip install -r requirements.txt pytest pytest-timeout pytest-asyncio`.
`pytest-asyncio` is missing from both `requirements.txt` and the CI install step; without it every `@pytest.mark.asyncio` test in `test_local_explorer`, `test_platform_audit` and `test_dom_integration` fails with "async def functions are not natively supported".

```powershell
python -m pytest -q --timeout=120        # discovery scoped to tests/ by pytest.ini
python -m pytest tests/test_policy.py -q # one file
python -m pytest tests/test_policy.py::test_name -q
python tests/test_low_ram_pipeline.py    # standalone 37-check script, ignored by pytest on purpose
```

- With Chrome live on 9222, `tests/test_control_panel.py::test_main_exits_zero_when_disabled_and_not_when_enabled` can enter a real cycle (the CDP port comes from the repo-root control file, not the sandbox copy) and hang or type into a real composer. Deselect it or run with Chrome closed:
  `python -m pytest -q --timeout=120 --deselect "tests/test_control_panel.py::test_main_exits_zero_when_disabled_and_not_when_enabled"`
- `tests/test_dom_integration.py` is the only suite needing a live browser; it opens local fixtures from `tests/fixtures/` in the 9222 instance and skips when the port is closed.
- `v07/tests/*` are `__main__` scripts importing a sibling `_common`; do not run bare `pytest` outside `tests/`.
- CI (`.github/workflows/python-package.yml`) runs every branch on Ubuntu + Windows, py3.11/3.12: byte-compile → flake8 `E9,F63,F7,F82` → `pytest --timeout=120` → low-RAM script, plus a config-integrity job. Python 3.9/3.10 are unsupported (PEP 604 annotations). Add any new directory to `TARGETS`.

## Encoding and generated files

- Readers use `utf-8-sig`, but the five JSON config files must stay **BOM-free** (CI enforces it). On Windows avoid `Set-Content -Encoding UTF8`; it writes a BOM, which has broken config loading twice.
- `results/`, `reports/`, `*.jsonl`, `*.png`, `*.json.bak`, `*.checkpoint` are gitignored. `data/default_banner.png` is a tracked source asset, not an output.
- Store throwaway screenshots in `tmp_snapshots/`.
