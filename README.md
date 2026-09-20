# NEXUS Tiny Automation Brain

NEXUS is a scratch-built browser-automation research project. It learns and evaluates recovery actions for browser failures without an API, pretrained language model, PyTorch, or TensorFlow.

The primary browser path drives Chromium through Selenium, using the configured
Chrome profile and remote-debugging attach on port `9222` when available. The
older DrissionPage runner is retained only as a legacy research tool under
`v07/`.

```text
observe -> encode -> decide -> execute -> reward
```

## Current Status

- V0.7 provides the real-browser mission environment and deterministic rule-based policy.
- V0.8 trains a Double-DQN policy directly against the real browser environment.
- The validated V0.8 model is stored at `models/nexus_brain_v08.json`.
- The controlled test page contains ten deterministic missions (`s1` through `s10`).
- Decision traces and run summaries are written to `results/`.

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
profile-backed browser with webdriver-manager. The main path does not use
DrissionPage.

## Run The Autonomous Agent

The production entry point is role-driven:

```bash
python main.py
```

The default role is `SOCIAL MEDIA MANAGER`. The first pass safely runs in
dry-run mode, creates a persistent task queue, and writes a structured report.
Use `--role` to select a configured role:

```bash
python main.py --role "SOCIAL MEDIA MANAGER" --dry-run
```

Operational options are limited to:

```text
--config       configuration file
--role         high-level role name
--dry-run      plan and persist work without browser actions
--verbose      detailed runtime output
--version      print the runtime version
```

Tasks persist in `results/tasks.json`; autonomous reports are written to
`reports/autonomous/`. Groq is optional: without `GROQ_API_KEY`, the advisor
uses configured role objectives as a deterministic fallback.

Discord escalation uses constructor configuration first, then
`tiny_brain.discord_webhook`, then `DISCORD_WEBHOOK_URL`. Test a real webhook
with `python -m agents.tiny_brain_agent --test-discord`.

The lower-level controlled browser runner and V0.8 trainer remain available as
research tools in `v07/` and `v08/`; they are not required for normal startup.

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
