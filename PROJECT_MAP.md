# NEXUS Project Map

NEXUS is organized around an observe -> encode -> decide -> execute -> reward pipeline, with the v09 Gemini/CDP publisher layered over the earlier V0.1-V0.8 research implementations.

## Runtime Entry Points

- `main.py` - Primary v09 cycle runner; loads control and declarative platform flows, manages the two-tab Gemini/social layout, drafts content, attaches banners, publishes, and verifies first comments.
- `nexus_control.json` - Runtime toggles, platform selection, dry-run/live mode, loop settings, and cooldowns.
- `config/flows.json` - Declarative platform mission definitions and ordered intent steps.
- `bridge/gemini_session.py` - Gemini CDP bridge for caption/CTA drafting and the shared cycle banner.
- `agent/bandit_supervisor.py` - Executes atomic browser actions, applies contextual-bandit recovery, and invokes Doctor rescue after semantic failures.

## Core

- `core/__init__.py` - Core package marker.
- `core/checkpoint.py` - Checkpoint and resumable-run state helpers.
- `core/config_helpers.py` - Shared configuration lookup and normalization helpers.
- `core/control_loader.py` - Loads and validates the main control configuration.
- `core/doctor.py` - Screenshot-guided rescue physician; captures an x-ray, asks Gemini for a strict click remedy, and applies it to the social tab.
- `core/event_types.py` - Shared event and lifecycle type definitions.
- `core/semantic_finder.py` - Platform-neutral intent discovery for composers, publish actions, comment boxes, and post permalinks.
- `core/sentinel.py` - Browser modal/stale-page watchdog and context-state encoder used by recovery.
- `core/state_manager.py` - Persists and updates the TinyBrain operating state and mode.

## Agent

- `agent/__init__.py` - Agent package marker.
- `agent/bandit_supervisor.py` - Supervises CDP contracts, retries failed steps, learns recovery rewards, and routes unresolved intents to Doctor.
- `agent/groq_advisor.py` - Optional Groq advisor for experiment/training feedback.
- `agent/planner.py` - Builds task plans from roles, goals, and available skills.
- `agent/platform_specs.py` - Legacy compatibility registry for platform limits and fallback hooks; v09 flow execution uses semantic intents instead of platform CSS selectors.
- `agent/reporting.py` - Formats mission, run, and performance reports.
- `agent/role_manager.py` - Loads and manages configured agent roles.
- `agent/runtime.py` - Legacy autonomous runtime that coordinates planning, execution, and reporting.
- `agent/task_manager.py` - Creates, queues, and tracks agent tasks.

## Browser

- `browser/__init__.py` - Browser package marker.
- `browser/adapter.py` - Browser adapter interface and shared browser operations.
- `browser/cdp_engine.py` - Native async WebSocket Chrome DevTools Protocol engine; implements live tab attach, JavaScript evaluation, native clicks, typing, scrolling, navigation, screenshots/file assignment, and key events.
- `browser/chrome_manager.py` - Selenium-backed Chrome lifecycle manager for the legacy/browser-worker path.

## Models

- `models/nexus_brain_v02.json` - Saved V0.2 neural-network model.
- `models/nexus_brain_v05.json` - Saved V0.5 model artifact.
- `models/nexus_brain_v06.json` - Frozen V0.6 Dueling DQN used by the primary recovery brain.
- `models/nexus_brain_v08.json` - Trained V0.8 real-browser DQN artifact.
- `models/nexus_brain_v08_smoke.json` - Small V0.8 smoke-test model artifact.

### Trained Model Loading Highlight

- **V0.8 model load:** `v08/real_site_demo.py` calls `BrainAdapter().load(args.model)`; pass `models/nexus_brain_v08.json` with `--model` to load this trained artifact for the V0.8 real-site demo.
- **Primary runtime model load:** `workers/brain_glue.py` constructs `V06Brain()` and calls `brain.load(model_path)`, normally resolving the frozen `models/nexus_brain_v06.json` through `v07/brain/v06/loader.py`. The primary v09 social publisher does not implicitly load `nexus_brain_v08.json`.
- `v07/brain/v06/loader.py` - Reads the selected frozen model JSON, reconstructs the DuelingQNetwork, and loads its weights and biases.
- `v07/brain/adapter.py` - Wraps the V0.6 brain behind the V0.7 inference interface; its `load(model_path)` entry point is used by the V0.8 demo.

## Workers

- `workers/__init__.py` - Workers package marker.
- `workers/alert_bridge.py` - Sends operational alerts to configured notification channels.
- `workers/anchor_cache.py` - Stores and retrieves discovered UI anchors.
- `workers/brain_glue.py` - Connects browser observations to the frozen V0.6 recovery brain and falls back to deterministic recovery rules.
- `workers/desktop_vision_worker.py` - Handles desktop-vision observation and related worker tasks.
- `workers/mt5_worker.py` - Placeholder/status worker for the MT5 watchdog integration.
- `workers/selenium_worker.py` - Observes and executes browser actions through Selenium, including evidence capture and verification.
- `workers/state_encoder.py` - Converts Selenium/browser observations into the fixed state vector used by recovery decisions.
- `workers/system_os_worker.py` - Performs system/desktop operating-system work outside the browser.

## Schema

- `schema/__init__.py` - Schema package marker.
- `schema/contracts.py` - Pydantic definitions for `ActionContract`, `AtomicStep`, recovery arms, and bandit decisions.

## Config

- `config/default_config.json` - Default roles, environment features, and version-specific training parameters.
- `config/flows.json` - Only mission-definition file for the v09 platform flow registry.
- `config/persona.json` - Agent persona and voice configuration.
- `config/strategy.json` - Audience, role, editorial, and strategy inputs used by Gemini prompts and banner generation.
- `config/ui_anchors_cache.json` - Persisted UI-anchor cache data.

## Live CDP Wiring

1. `main.py` imports `CDPEngine`, `list_page_targets`, `find_page_target`, and `open_tab` from `browser/cdp_engine.py`.
2. `main.py` enforces the two-tab layout and attaches a reusable social target with `CDPEngine.connect(target=...)`.
3. `bridge/gemini_session.py` attaches to the Gemini target with `CDPEngine.connect(url_contains="gemini.google.com")` for captions and banners.
4. `agent/bandit_supervisor.py` receives the connected `CDPEngine` and executes each flow step.
5. `core/semantic_finder.py` and `core/doctor.py` use that same CDP session for semantic discovery and screenshot-guided recovery.
6. `browser/cdp_engine.py` is the low-level live wire to Chrome DevTools on `127.0.0.1:9222` using the `websockets` package; it does not use Selenium or Playwright in this v09 path.

## V01-V09 Research Map

### V01

- `v01/brain_v01.py` - First tabular/brain implementation for recovery decisions.
- `v01/environment_v01.py` - V01 environment and state-transition simulation.
- `v01/evaluate_v01.py` - Evaluates V01 behavior and reports metrics.
- `v01/README.md` - V01 design, usage, and experiment notes.
- `v01/tests/` - V01 regression tests.
- Version artifacts: no JSON files; the V01 model output is represented by the repository's later model artifacts.

### V02

- `v02/neural_network_v02.py` - Numpy-only neural-network implementation and JSON serialization.
- `v02/environment_v02.py` - V02 environment simulation.
- `v02/train_v02.py` - Trains and saves the V02 model.
- `v02/evaluate_v02.py` - Evaluates a saved V02 model.
- `v02/gradient_check_v02.py` - Checks V02 gradient calculations.
- `v02/README.md` - V02 architecture and experiment notes.
- `v02/tests/` - V02 unit and model save/load tests.
- Version artifacts: no JSON files inside `v02/`; the saved model is `models/nexus_brain_v02.json`.

### V03

- `v03/brain_v03.py` - V03 decision brain implementation.
- `v03/environment_v03.py` - V03 environment and mission simulation.
- `v03/train_v03.py` - V03 training entry point.
- `v03/evaluate_v03.py` - V03 evaluation entry point.
- `v03/leakage_check_v03.py` - Checks for training/evaluation leakage.
- `v03/tests/` - V03 tests.
- Version artifacts: no Markdown or JSON files inside `v03/`; results are stored under `results/` and `reports/`.

### V031

- `v031/brain_v031.py` - V0.31 brain implementation.
- `v031/environment_v031.py` - V0.31 environment simulation.
- `v031/train_v031.py` - V0.31 training entry point.
- `v031/leakage_check_v031.py` - V0.31 leakage validation.
- Version artifacts: no Markdown or JSON files inside `v031/`.

### V04

- `v04/q_learning_v04.py` - V0.4 tabular Q-learning implementation.
- `v04/environment_v04.py` - V0.4 environment and task scenarios.
- `v04/scenarios_v04.py` - V0.4 scenario definitions.
- `v04/train_v04.py` - V0.4 training entry point.
- `v04/evaluate_v04.py` - V0.4 evaluation entry point.
- Version artifacts: no Markdown or JSON files inside `v04/`; V0.4 results are in `results/` and `reports/`.

### V05

- `v05/neural_q_network_v05.py` - V0.5 neural Q-network implementation.
- `v05/replay_buffer_v05.py` - V0.5 replay-memory implementation.
- `v05/train_v05.py` - V0.5 training and model-save entry point.
- Version artifacts: no Markdown or JSON files inside `v05/`; the saved model is `models/nexus_brain_v05.json`.

### V06

- `v06/core/neural_network.py` - V0.6 neural-network core.
- `v06/core/optimizer.py` - V0.6 optimizer implementation.
- `v06/core/replay_buffer.py` - V0.6 replay buffer.
- `v06/training/experiments_v06.py` - V0.6 training experiments.
- `v06/evaluation/gradient_check.py` - V0.6 gradient validation.
- `v06/save_model.py` - Saves the frozen V0.6 model to `models/nexus_brain_v06.json`.
- Version artifacts: no Markdown or JSON files inside `v06/`; the model JSON is under `models/`.

### V07

- `v07/brain/` - V0.7 brain adapter, action selection, state encoding, and frozen V0.6 inference wrapper.
- `v07/brain/v06/` - V0.6 model definition, inference, and JSON loader used by V0.7.
- `v07/browser/` - Browser manager, observation, element detection, execution, and verification.
- `v07/environment/` - Browser environments, transitions, rewards, and local test HTML.
- `v07/mission/` - Mission, planner, and task-manager abstractions.
- `v07/learning/` - Reward-learning helpers.
- `v07/memory/` - Decision logs, experiences, and replay memory.
- `v07/policies/` - Rule-based fallback policy.
- `v07/recovery/` - Failure detection, recovery, and retry managers.
- `v07/evaluation/` - V0.7 evaluation and state-bridge tooling.
- `v07/tests/` - V0.7 browser, encoding, reward, observer, and integration tests.
- Version artifacts: no Markdown or JSON files inside `v07/`; it loads `models/nexus_brain_v06.json` through `v07/brain/v06/loader.py`.

### V08

- `v08/train_real_dqn.py` - Online V0.8 DQN training against the real-browser environment.
- `v08/real_site_demo.py` - Runs the trained V0.8 brain against real-site missions; accepts `models/nexus_brain_v08.json` through `--model`.
- `v08/real_site_missions.py` - V0.8 real-site mission and URL definitions.
- `v08/groq_advisor.py` - Optional Groq feedback for V0.8 training checkpoints.
- `v08/train_log.txt` - V0.8 training log.
- Version artifacts: no Markdown or JSON files inside `v08/`; trained models are under `models/` and metrics under `results/`.

### V09

- `main.py` - Current v09 production-style publisher and cycle orchestrator.
- `config/flows.json` - v09 declarative platform intent flows.
- `bridge/gemini_session.py` - v09 Gemini content/banner generation.
- `core/semantic_finder.py` - v09 platform-neutral intent discovery.
- `core/doctor.py` - v09 screenshot-guided recovery.
- `agent/bandit_supervisor.py` - v09 contract execution and contextual recovery.
- Version artifacts: v09 has no separate `v09/` directory; cycle data is written to `data/`, `results/`, and `tmp_snapshots/`.

## Markdown And JSON Locations

- Version-local Markdown/JSON: `v01/README.md` and `v02/README.md`; no other `.md` or `.json` files exist inside `v01/` through `v08/` at this snapshot.
- Model JSON: `models/nexus_brain_v02.json`, `models/nexus_brain_v05.json`, `models/nexus_brain_v06.json`, `models/nexus_brain_v08.json`, and `models/nexus_brain_v08_smoke.json`.
- Configuration JSON: `nexus_control.json`, `config/default_config.json`, `config/flows.json`, `config/persona.json`, `config/strategy.json`, and `config/ui_anchors_cache.json`.
- Documentation Markdown: root project docs plus the design, audit, implementation, and validation documents under `reports/`.
- Runtime/result JSON: generated activity, cycle, task, evaluation, decision, and evidence files under `data/`, `results/`, and related research output directories.

## Adjacent Research Areas

- `agents/` - TinyBrain agent and base-agent implementations.
- `autopilot/` - Config-driven autopilot runner and modules.
- `bridge/` - External/session bridges, primarily Gemini for the current publisher.
- `data/` - Activity history and generated cycle artifacts.
- `mission/` - Mission runner and task orchestration.
- `reports/` - Design, audit, implementation, and validation reports.
- `results/` - Run summaries, decision logs, model/training outputs, and evidence.
- `skills/` - Skill registry, role definitions, and handlers.
- `tests/` - Regression and pipeline tests.
- `v01/` through `v08/` - Historical and experimental learning/browser implementations.
