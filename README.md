# NEXUS Tiny Automation Brain

NEXUS is a scratch-built browser-automation research project. It learns and evaluates recovery actions for browser failures without an API, pretrained language model, PyTorch, or TensorFlow.

The current system drives a real Chromium-based browser through DrissionPage and follows this loop:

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
- A local Chromium browser that DrissionPage can launch

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

`DrissionPage` launches the browser on an isolated automation port (`9338`). It does not attach to a user's debugging session on port `9222`.

## Run The Browser Agent

Run the default rule-based policy on the first mission:

```bash
python main.py
```

Run every controlled mission:

```bash
python main.py --task all
```

Run selected missions in a visible browser window:

```bash
python main.py --task s3,s5 --windowed
```

Run the trained V0.8 brain:

```bash
python main.py --policy brain --model models/nexus_brain_v08.json --task all
```

Useful options:

```text
--task         all or a comma-separated list such as s1,s3,s5
--policy       rule or brain
--model        JSON model path used with --policy brain
--windowed     show the browser instead of running headless
--max-steps    maximum steps per mission
--timeout      browser timeout in seconds
--browser-path explicit Chrome/Edge executable path
--quiet        reduce logging
```

A successful run exits with code `0` only when every requested mission is solved. The run summary is saved to `results/v07_real_browser.json`; each decision is appended to `results/decisions/` as JSONL.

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

Training decision logs are saved under `results/decisions/`. See [reports/V08_DESIGN.md](reports/V08_DESIGN.md) for the locked architecture, hyperparameters, validation history, and model format.

### Optional Groq Training Supervisor

The DQN performs the actual local weight updates. An optional Groq module can
review metrics at each evaluation checkpoint and save structured feedback to
`results/groq_feedback.jsonl`:

PowerShell:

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
main.py                         Single browser-agent entry point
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
