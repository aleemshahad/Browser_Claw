# NEXUS — SKILL SYSTEM IMPLEMENTATION

You are working on the NEXUS Tiny AI Automation Brain project.

IMPORTANT:
Do NOT redesign the whole project.
Do NOT add unnecessary CLI flags.
Do NOT create a command-driven system where the user must specify every action.
Do NOT hardcode a fixed daily workflow.

The core design goal is:

USER gives NEXUS a ROLE / MISSION.
NEXUS understands what that role is responsible for.
NEXUS converts the role into executable SKILLS.
NEXUS creates and manages TASKS from those skills.
NEXUS plans execution.
NEXUS executes tasks through the browser/automation layer.
NEXUS observes results.
NEXUS records evidence/results.
NEXUS evaluates progress.
NEXUS creates follow-up tasks when required.
NEXUS continues until the mission/task queue is completed or a genuine blocker requires human intervention.

Example:

Role:
SOCIAL MEDIA MANAGER

The user should NOT need to say:

--post-facebook
--post-x
--create-caption
--schedule-post
--check-analytics
--find-leads

Instead, NEXUS should understand the role and build the appropriate task/skill plan.

============================================================
1. CORE CONCEPT
============================================================

Implement a modular Skill System.

Architecture:

ROLE
  ↓
ROLE DEFINITION
  ↓
SKILL REGISTRY
  ↓
SKILL SELECTION
  ↓
TASK GENERATION
  ↓
TASK PLANNER
  ↓
BROWSER / TOOL EXECUTION
  ↓
OBSERVATION
  ↓
RESULT / EVIDENCE
  ↓
EVALUATION
  ↓
NEW TASKS OR COMPLETION
  ↓
REPORT

The Skill System must be independent from any single browser website.

Skills describe WHAT capability is required.

Browser adapters describe HOW that capability is performed on a specific website.

For example:

Skill:
"Schedule Social Media Post"

Possible execution targets:
Facebook
Instagram
LinkedIn
X
TikTok

The skill itself must not contain Facebook-specific selectors.

============================================================
2. ROLE SYSTEM
============================================================

Create a Role abstraction.

A role contains:

- role_id
- name
- description
- mission
- objectives
- responsibilities
- available_skills
- preferred platforms/tools
- success metrics
- constraints
- reporting requirements

Initial roles should include:

1. SOCIAL_MEDIA_MANAGER
2. SEO_SPECIALIST
3. GUEST_POST_OUTREACH
4. LEAD_GENERATION_SPECIALIST
5. DATA_RESEARCHER
6. TRADING_RESEARCHER

Do not overbuild the role definitions.

They must be modular and extendable.

A future role should be addable without modifying the core planner.

============================================================
3. SKILL SYSTEM
============================================================

Create a Skill abstraction.

Each skill should have:

- skill_id
- name
- description
- purpose
- required_inputs
- optional_inputs
- supported_platforms
- prerequisites
- expected_outputs
- success_conditions
- failure_conditions
- retry_policy
- evidence_requirements
- risk_level

Skills should represent reusable capabilities.

Examples:

SOCIAL MEDIA:

- research_content_topics
- create_content_plan
- create_caption
- create_social_post
- create_content_batch
- schedule_social_post
- publish_social_post
- monitor_comments
- respond_to_comments
- monitor_engagement
- collect_social_analytics
- analyze_social_performance
- update_content_calendar
- generate_social_report

SEO:

- keyword_research
- competitor_research
- website_research
- backlink_prospecting
- backlink_qualification
- guest_post_prospecting
- collect_contact_data
- outreach_research
- outreach_tracking
- backlink_monitoring
- seo_report

LEAD GENERATION:

- discover_prospects
- extract_business_data
- qualify_lead
- enrich_lead
- deduplicate_leads
- store_lead
- update_lead_status
- generate_lead_report

DATA RESEARCH:

- discover_sources
- extract_data
- normalize_data
- validate_data
- deduplicate_data
- store_dataset
- generate_dataset_report

Do not assume all skills must be implemented immediately.

Create the architecture so they can be implemented incrementally.

============================================================
4. SKILL REGISTRY
============================================================

Create a central Skill Registry.

The registry must allow:

register(skill)
get(skill_id)
list()
find_by_role(role_id)
find_by_platform(platform)
find_by_capability(capability)
validate(skill)

Avoid hardcoding skill logic inside main.py.

Example conceptual structure:

skills/
    registry.py
    base.py
    social_media/
    seo/
    lead_generation/
    research/

Keep the implementation simple and Python-native.

============================================================
5. ROLE → SKILL MAPPING
============================================================

A role should automatically expose relevant skills.

Example:

SOCIAL_MEDIA_MANAGER

Primary skills:

- research_content_topics
- create_content_plan
- create_content_batch
- schedule_social_post
- monitor_comments
- monitor_engagement
- collect_social_analytics
- analyze_social_performance
- update_content_calendar
- generate_social_report

Secondary skills:

- discover_prospects
- lead_generation
- competitor_research

The system should NOT blindly execute every available skill.

The planner decides which skills are relevant to the current mission/objectives.

============================================================
6. TASK GENERATION
============================================================

Create a Task abstraction.

A task should contain at minimum:

- task_id
- mission_id
- skill_id
- objective
- inputs
- dependencies
- priority
- status
- retry_count
- max_retries
- created_at
- started_at
- completed_at
- result
- evidence
- error
- next_action

Task states:

PENDING
READY
RUNNING
COMPLETED
FAILED
BLOCKED
SKIPPED
CANCELLED

Tasks must support dependencies.

Example:

Research topics
    ↓
Create content batch
    ↓
Review/validate content
    ↓
Schedule posts
    ↓
Verify scheduled posts
    ↓
Update content calendar
    ↓
Generate report

============================================================
7. AUTONOMOUS TASK PLANNING
============================================================

The planner must be able to create a task graph instead of a simple linear list.

Example mission:

"Operate as Social Media Manager for the next 30 days."

The system should reason at the planning level:

1. Determine objectives.
2. Determine required skills.
3. Determine missing inputs.
4. Create tasks.
5. Resolve dependencies.
6. Prioritize tasks.
7. Execute ready tasks.
8. Observe results.
9. Verify completion.
10. Create follow-up tasks when required.
11. Update mission progress.
12. Produce final report.

IMPORTANT:

Do not make the planner infinitely autonomous without safeguards.

Every task must have:

- clear objective
- bounded execution
- success condition
- failure condition
- retry limit
- evidence/result

============================================================
8. LEARNING / ADAPTATION
============================================================

Integrate the existing NEXUS brain conceptually.

The AI brain should help with:

- action selection
- recovery decisions
- choosing among available skills/actions
- handling changing browser states

The Skill System should handle:

WHAT needs to be accomplished.

The Brain should help determine:

HOW to recover or choose the next action when executing.

Do NOT replace the verified V0.6 brain unnecessarily.

Treat the existing brain as frozen unless the repository explicitly requires a change.

============================================================
9. BROWSER EXECUTION LAYER
============================================================

The Skill System must NOT directly manipulate browser selectors.

Use an execution abstraction.

Example:

Skill
  ↓
Execution Request
  ↓
Browser Adapter (SeleniumWorker)
  ↓
ChromeManager (Selenium, attach port 9222 or auto-launch)
  ↓
Real Browser
  ↓
Observation
  ↓
Verification

The real browser implementation must use Selenium Python (DrissionPage is
legacy research only; it is not used on the execution path).

The architecture should allow additional adapters later.

Possible structure:

browser/
    chrome_manager.py
    workers/
        selenium_worker.py
        state_encoder.py
        brain_glue.py

Do not assume selectors for real websites unless already present in the repository.

============================================================
10. SOCIAL MEDIA MANAGER EXAMPLE
============================================================

The system must support a mission such as:

ROLE:
Social Media Manager

MISSION:
"Manage the client's social media presence."

The system should be able to derive tasks such as:

- inspect existing content/calendar
- inspect available platforms
- research topics
- create content plan
- generate a batch of posts
- validate posts
- schedule posts
- verify scheduled posts
- update tracking sheet
- monitor engagement
- collect analytics
- analyze results
- identify improvement opportunities
- create follow-up tasks
- generate report

The user should NOT have to manually issue each command.

============================================================
11. GOOGLE SHEETS / DATA TRACKING
============================================================

Tasks may produce structured outputs.

Example:

Post scheduled successfully.

Output:

{
    "platform": "facebook",
    "post_id": "...",
    "scheduled_time": "...",
    "status": "scheduled",
    "url": "...",
    "evidence": "..."
}

The system can then create a follow-up task:

"Update tracking sheet with scheduling result."

After that:

"Verify tracking sheet update."

Then:

"Include completed result in final report."

============================================================
12. HUMAN INTERVENTION
============================================================

Do not ask the user for every small decision.

Ask for human intervention only when necessary.

Examples:

- login required
- CAPTCHA
- permission denied
- ambiguous destructive action
- missing required credentials
- irreversible action requiring confirmation
- genuine blocker that automation cannot resolve

Normal browser failures should first go through the existing recovery mechanism.

============================================================
13. MAIN.PY DESIGN
============================================================

Keep main.py extremely simple.

The intended UX is:

python main.py

The system starts.

It loads configuration.
It loads the selected role/mission.
It loads skills.
It creates a mission.
It generates the initial task graph.
It starts the autonomous execution loop.

Do NOT create a large collection of mandatory CLI flags.

The system should support configuration through a simple config file/environment where appropriate.

The user's primary interaction should be:

ROLE + MISSION

not:

ROLE + 20 commands.

============================================================
14. AUTONOMOUS LOOP
============================================================

Implement the conceptual loop:

while mission_not_complete:

    observe_system()

    update_state()

    review_task_queue()

    generate_missing_tasks_if_required()

    select_next_ready_task()

    execute_task()

    verify_result()

    record_evidence()

    update_metrics()

    if task_failed:
        attempt_recovery()

    if recovery_failed:
        mark_blocked_or_request_human()

    if new_followup_work_is_required:
        create_task()

    update_mission_progress()

At mission completion:

generate_final_report()

The loop must remain bounded and observable.

============================================================
15. TASK MEMORY / HISTORY
============================================================

Every completed task should leave structured history.

Store:

- what was attempted
- when
- skill used
- platform
- result
- evidence
- errors
- recovery actions
- final status

This history will later allow the system to learn from previous executions.

Do not implement a complicated vector database unless already required.

A lightweight JSON/SQLite approach is sufficient for now.

============================================================
16. METRICS
============================================================

Track mission-level metrics such as:

- tasks_total
- tasks_completed
- tasks_failed
- tasks_blocked
- success_rate
- retry_count
- execution_time
- platform_activity
- leads_found
- posts_scheduled
- engagement_results
- data_collected
- report_generated

Allow roles to define role-specific metrics.

============================================================
17. FILE STRUCTURE
============================================================

Inspect the existing repository first.

Do NOT blindly create duplicate modules.

Adapt to the current architecture.

Target conceptual structure:

nexus/
    brain/
    browser/
    skills/
        base.py
        registry.py
        social_media/
        seo/
        outreach/
        lead_generation/
        research/
    roles/
        base.py
        registry.py
        social_media_manager.py
        seo_specialist.py
        guest_post_outreach.py
        lead_generation.py
        data_researcher.py
        trading_researcher.py
    tasks/
        model.py
        queue.py
        planner.py
        executor.py
    mission/
        mission.py
        manager.py
    memory/
        history.py
        storage.py
    reporting/
    main.py

Use the actual existing repository structure where appropriate.

============================================================
18. TESTING REQUIREMENTS
============================================================

Create tests for:

1. Skill registration
2. Skill lookup
3. Role loading
4. Role → skill mapping
5. Task creation
6. Task dependency resolution
7. Task prioritization
8. Task state transitions
9. Mission creation
10. Autonomous task generation
11. Failed task handling
12. Retry limits
13. Evidence recording
14. Mission completion
15. No mandatory CLI flags
16. main.py startup

Add a dry-run mode for testing the planner without opening a real browser.

IMPORTANT:

Dry-run is a TESTING capability.
It must not become the primary architecture.

============================================================
19. BACKWARD COMPATIBILITY
============================================================

Do not break:

- V0.6 frozen brain
- V0.7 corrective work
- existing browser abstractions
- existing tests
- existing reports
- existing model files

Before modifying anything:

1. Inspect repository.
2. Identify production path.
3. Identify frozen components.
4. Identify tests.
5. Implement Skill System around the existing architecture.

============================================================
20. DELIVERABLES
============================================================

Implement the Skill System completely enough to demonstrate:

ROLE:
SOCIAL_MEDIA_MANAGER

MISSION:
"Prepare and manage a 30-day social media content operation."

The demo does not need to actually publish to every platform yet.

It must demonstrate:

ROLE
→ SKILLS
→ TASK GRAPH
→ TASK EXECUTION
→ RESULT
→ FOLLOW-UP TASK
→ PROGRESS
→ FINAL REPORT

Use mock/dry-run execution where real credentials or websites are unavailable.

Then prepare:

- implementation files
- tests
- example role configuration
- example mission configuration
- documentation
- architecture diagram/documentation
- Skill System report

Do NOT fabricate performance numbers.

Run the full test suite after implementation.

Report:

- files created
- files modified
- tests run
- tests passed/failed
- remaining limitations
- next recommended implementation step

MOST IMPORTANT DESIGN PRINCIPLE:

NEXUS is not a command executor.

NEXUS is a role-driven autonomous task system.

The user gives it a role and mission.

The system determines the required work, creates tasks, executes them, observes results, adapts, records evidence, and reports completion.

The browser is the execution environment.
The Skill System defines capabilities.
The Task Planner defines work.
The Brain helps with decisions and recovery.
The Mission Manager controls the overall objective.

Keep these responsibilities separated.

============================================================
21. CURRENT V09 PUBLISHER INTEGRATION
============================================================

The repository also contains a focused v09 social publishing path. It does
not replace the role-driven Skill System described above; it is an execution
surface for the configured social publishing mission.

Its boundaries are:

- `config/flows.json` defines platform URLs and ordered intent names.
- `main.py` orchestrates the two-tab Gemini/social cycle and supplies content,
  CTA, and banner payloads.
- `core/semantic_finder.py` resolves composer, publish, comment, and permalink
  intents without platform-specific selector logic in the flow contract.
- `agent/bandit_supervisor.py` executes atomic actions and learns from recovery.
- `core/doctor.py` uses a screenshot and Gemini consultation only after normal
  semantic retries fail.
- `bridge/gemini_session.py` produces one shared banner per cycle; live
  publishing stops if that banner cannot be generated.

The existing Selenium worker and frozen V0.6 recovery brain remain the
role-driven/autopilot path and are not replaced by the v09 CDP publisher.