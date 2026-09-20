# NEXUS AUTONOMOUS AI WORK AGENT — FINAL IMPLEMENTATION PROMPT

You are working inside the NEXUS Tiny AI Automation Brain repository.

This is NOT a CLI-command automation project.

The final product is an autonomous work agent that the user can start simply with:

    python main.py

The user should provide a high-level ROLE such as:

    SOCIAL MEDIA MANAGER

The system must then understand that role, determine objectives, generate tasks, execute them through real browser capabilities, verify results, learn from outcomes, monitor analytics, generate reports, and create follow-up tasks autonomously.

============================================================
1. FIRST: INSPECT THE ENTIRE EXISTING REPOSITORY
============================================================

Before modifying anything, inspect the complete repository.

Identify and understand:

- main.py
- current V0.6/V0.7 brain implementation
- brain/state encoder
- planner
- task/mission system
- browser modules
- DrissionPage integration
- observer
- executor
- verifier
- reward engine
- state management
- persistence
- configuration
- Groq/LLM integration
- reports
- tests
- existing CLI arguments
- current entry-point behavior

Do NOT blindly rewrite working components.

Preserve verified functionality where possible.

Do not fabricate results.

Run tests after implementation and report actual results.

============================================================
2. CORE PRODUCT MODEL
============================================================

The architecture must be:

    USER
      ↓
    ROLE
      ↓
    LLM / GROQ ADVISOR
      ↓
    OBJECTIVES
      ↓
    TASK GENERATOR
      ↓
    TASK QUEUE
      ↓
    PLANNER
      ↓
    TINY AI BRAIN
      ↓
    ACTION
      ↓
    DRISSIONPAGE
      ↓
    REAL BROWSER
      ↓
    REAL WEBSITE
      ↓
    OBSERVE
      ↓
    VERIFY
      ↓
    REWARD
      ↓
    TASK UPDATE
      ↓
    ANALYTICS
      ↓
    NEW TASKS / NEXT OBJECTIVE
      ↓
    CONTINUE

The system must operate as an autonomous loop.

============================================================
3. MAIN.PY MUST BE SIMPLE
============================================================

The normal production workflow must be:

    python main.py

Do NOT turn main.py into a command dispatcher.

Do NOT require commands such as:

    python main.py --facebook
    python main.py --twitter
    python main.py --post
    python main.py --schedule
    python main.py --search
    python main.py --scrape
    python main.py --report
    python main.py --task

These are capabilities, not user commands.

If CLI options are genuinely required, keep them limited to operational concerns such as:

    --help
    --version
    --config
    --dry-run
    --verbose

The normal autonomous operation remains:

    python main.py

main.py should be a thin entry point that initializes the application and starts the autonomous runtime.

============================================================
4. ROLE SYSTEM
============================================================

The user gives the agent a ROLE, not hundreds of individual instructions.

Example:

    SOCIAL MEDIA MANAGER

The role defines a professional responsibility domain.

Do NOT hardcode a giant fixed task list for every role.

Instead, use the Groq/LLM advisor to understand:

- responsibilities
- objectives
- recurring activities
- KPIs
- research requirements
- reporting requirements
- optimization opportunities
- dependencies
- normal workflows
- platform-specific responsibilities

The role knowledge should become structured objectives/capabilities that the agent can reason over.

Example:

    ROLE:
    SOCIAL MEDIA MANAGER

Possible objectives:

    Content Operations
    Audience Research
    Content Planning
    Publishing/Scheduling
    Engagement Monitoring
    Analytics
    Optimization
    Reporting

These are examples, not a hardcoded mandatory sequence.

============================================================
5. GROQ / LLM ADVISOR
============================================================

A Groq API integration already exists / has been introduced into the project.

Use it as the high-level ADVISOR and PLANNER, not as a replacement for the Tiny Brain.

The LLM should help answer questions such as:

- What does this role normally do?
- What objectives belong to this role?
- What tasks should be created?
- Which tasks are relevant to the current state?
- What information is missing?
- What should be investigated?
- What follow-up tasks should be created?
- How should analytics influence future work?

The LLM should return structured data wherever practical.

Prefer validated JSON/schema output rather than uncontrolled natural-language parsing.

Example conceptual output:

    {
        "objectives": [...],
        "tasks": [...],
        "priorities": [...],
        "dependencies": [...],
        "success_metrics": [...]
    }

Do not make the LLM responsible for every low-level browser click.

============================================================
6. IMPORTANT SEPARATION OF RESPONSIBILITIES
============================================================

Maintain this distinction:

ROLE
    Who/what the agent is.

LLM / GROQ
    Understands the role, reasons at high level, creates objectives/tasks,
    analyzes results and proposes follow-up work.

TASK MANAGER
    Stores, prioritizes, tracks and updates tasks.

PLANNER
    Converts objectives/tasks into executable plans.

TINY AI BRAIN
    Makes low-level state → action decisions where its learned capability
    applies.

DRISSIONPAGE
    Physically controls the real browser.

OBSERVER
    Reads browser/page state.

VERIFIER
    Determines whether the intended goal actually happened.

REWARD ENGINE
    Calculates outcome/reward.

ANALYTICS
    Measures results.

REPORT ENGINE
    Produces mission/session reports.

PERSISTENCE
    Stores tasks, state, results, evidence and history.

Do not collapse all of these responsibilities into one giant module.

============================================================
7. AUTONOMOUS TASK GENERATION
============================================================

The agent must dynamically create tasks.

Example:

User gives:

    SOCIAL MEDIA MANAGER

The agent may determine:

    Research current content
    Analyze previous performance
    Build monthly content strategy
    Create content calendar
    Prepare content
    Schedule content
    Update tracking data
    Monitor analytics
    Analyze engagement
    Identify problems
    Create optimization tasks
    Generate report

But these tasks must be generated according to the current environment.

For example:

If the monthly content is already scheduled:

    Do NOT blindly recreate it.

Instead:

    inspect current state
        ↓
    detect scheduling already complete
        ↓
    mark objective complete
        ↓
    create next useful objective

If analytics show low engagement:

    detect low engagement
        ↓
    create investigation task
        ↓
    research cause
        ↓
    create optimization task
        ↓
    execute
        ↓
    measure result

This dynamic behavior is essential.

============================================================
8. PERSISTENT TASK QUEUE
============================================================

Implement or improve a persistent task manager.

Each task should support at minimum:

- id
- title
- description
- objective
- role
- priority
- status
- dependencies
- created_at
- started_at
- completed_at
- retry_count
- max_retries
- result
- evidence
- error
- reward
- next_action
- parent_task_id where useful

Statuses should clearly distinguish states such as:

    PENDING
    READY
    RUNNING
    BLOCKED
    COMPLETED
    FAILED
    RETRYING
    CANCELLED

The queue must survive application restarts.

============================================================
9. AUTONOMOUS LOOP
============================================================

Implement a real mission loop:

    START
      ↓
    Load role
      ↓
    Load persistent state
      ↓
    Observe current environment
      ↓
    Evaluate objectives
      ↓
    Ask LLM for role/objective/task guidance when necessary
      ↓
    Generate/update task queue
      ↓
    Select highest-value READY task
      ↓
    Plan
      ↓
    Execute
      ↓
    Observe
      ↓
    Verify
      ↓
    Calculate reward
      ↓
    Update task
      ↓
    Update mission state
      ↓
    Analyze results
      ↓
    Generate follow-up tasks
      ↓
    Continue

Do not implement a fake infinite loop.

Provide:

- completion conditions
- retry limits
- blocked-task handling
- failure recovery
- safe stopping conditions
- mission timeout/budget
- persistence
- logging

============================================================
10. REAL BROWSER IS THE TARGET
============================================================

The actual purpose of NEXUS is REAL BROWSER AUTOMATION.

Use DrissionPage for browser automation where appropriate.

Target architecture:

    Agent
      ↓
    Planner
      ↓
    Tiny Brain
      ↓
    Browser Adapter
      ↓
    DrissionPage
      ↓
    Real Browser
      ↓
    Real Website

Do not build the system around fake browser commands.

Local/test pages can be used for automated testing, but the architecture must remain compatible with real websites.

The browser adapter should abstract DrissionPage from the rest of the agent.

============================================================
11. BRAIN INTEGRATION
============================================================

The Tiny AI Brain is NOT the entire agent.

It is a decision component.

Its conceptual loop remains:

    Observe
      ↓
    Encode State
      ↓
    Brain Decision
      ↓
    Action
      ↓
    Browser Executor
      ↓
    Result
      ↓
    Goal Verification
      ↓
    Reward
      ↓
    Next State

Use the currently verified/frozen brain where appropriate.

Do not silently claim that an unsupported model can solve a task.

If the current brain cannot safely handle a decision, use an explicit, observable fallback mechanism.

Do not hide model failure.

Do not replace the brain with a huge collection of if/else statements merely to produce impressive demo results.

============================================================
12. BROWSER ACTION ABSTRACTION
============================================================

Create a clean capability/action interface.

Examples of capabilities may include:

    navigate
    observe
    find element
    search text
    search aria
    scroll
    refind element
    click
    type
    extract data
    upload where explicitly supported
    verify
    wait

The Tiny Brain should select low-level recovery actions where appropriate.

Higher-level tasks such as:

    "Schedule this month's Facebook content"

must be decomposed by the planner into browser-capable operations.

Do not expose each operation as a CLI command.

============================================================
13. VERIFICATION
============================================================

Never assume:

    click executed

means:

    task succeeded.

Always distinguish:

    ACTION EXECUTED
    ACTION VERIFIED
    GOAL ACHIEVED

Goal detection must be based on actual state/evidence.

Preserve the V0.7 corrective principle:

A page element being present/visible/clickable must NOT automatically mean that the intended goal was achieved.

Verification should be tied to the actual task goal and relevant state transition.

============================================================
14. LEARNING / REWARD
============================================================

The system should preserve the:

    State → Action → Result → Reward → Next State

concept.

Rewards must represent actual outcomes.

Do not create artificial rewards simply to make metrics look better.

Log:

- selected action
- state
- result
- reward
- verification result
- task outcome

This data should later support future V0.8+ training.

============================================================
15. ANALYTICS → TASK GENERATION
============================================================

Analytics are not just reports.

They must feed the autonomous task system.

Example:

    Analytics:
    Engagement dropped

        ↓

    Agent analysis

        ↓

    New task:
    Investigate engagement decline

        ↓

    Research

        ↓

    New task:
    Test alternative content strategy

        ↓

    Execute

        ↓

    Monitor

        ↓

    Compare results

        ↓

    Report

This is a core requirement.

============================================================
16. MONTHLY / LONG-RUN MISSIONS
============================================================

The agent must support long-running objectives.

Example:

    SOCIAL MEDIA MANAGER

    Objective:
    Manage social media operations for one month.

The agent should be able to prepare/schedule appropriate work in advance where possible, rather than artificially restricting itself to one day's actions.

For example:

    create monthly calendar
    prepare content
    schedule content
    record URLs/evidence
    update tracking sheet
    monitor available analytics
    create follow-up tasks

The mission state must persist so the agent knows what has already been completed.

============================================================
17. REPORTING
============================================================

Generate structured reports containing:

- role
- objectives
- tasks created
- tasks completed
- tasks failed
- tasks blocked
- retries
- browser operations
- evidence/links
- analytics
- rewards
- detected problems
- follow-up tasks
- recommendations
- final mission status

Reports must reflect actual execution.

Do not fabricate successful actions.

============================================================
18. CONFIGURATION
============================================================

Move static configuration outside main.py.

Suggested structure:

    config/
        default_config.json
        roles/
            social_media_manager.json

The role configuration may contain:

- role name
- responsibilities
- objectives
- capabilities
- allowed platforms
- constraints
- success metrics
- reporting requirements

Do not make it a giant hardcoded task list.

============================================================
19. SECURITY / APPROVAL BOUNDARIES
============================================================

Real browser automation can perform consequential actions.

Implement configurable approval boundaries for:

- destructive actions
- financial actions
- security-sensitive actions
- irreversible account changes
- publishing where approval is required

Routine autonomous actions may run automatically when explicitly permitted by configuration.

The system must never bypass authentication, CAPTCHAs, access controls, or website security mechanisms.

============================================================
20. PROJECT STRUCTURE
============================================================

Use the existing repository where sensible.

If restructuring is necessary, prefer a clean architecture similar to:

    main.py

    agent/
        runtime.py
        mission.py
        planner.py
        role_manager.py
        task_manager.py

    brain/
        ...
    
    llm/
        groq_advisor.py
        schemas.py

    browser/
        adapter.py
        drissionpage_adapter.py
        observer.py
        executor.py
        verifier.py

    learning/
        reward.py
        experience.py

    analytics/
        ...

    reporting/
        ...

    storage/
        ...

    config/
        default_config.json
        roles/
            social_media_manager.json

    tests/
        ...

Do not create unnecessary duplication.

============================================================
21. TESTING
============================================================

Add/run tests for:

- role loading
- Groq advisor parsing
- task generation
- task persistence
- priority selection
- dependencies
- retry handling
- mission state
- brain integration
- browser adapter
- goal verification
- reward calculation
- follow-up task generation
- report generation
- main.py startup
- dry-run autonomous mission

Create an end-to-end test that demonstrates:

    ROLE
      ↓
    OBJECTIVE
      ↓
    TASK
      ↓
    PLAN
      ↓
    ACTION
      ↓
    VERIFY
      ↓
    REWARD
      ↓
    TASK UPDATE
      ↓
    FOLLOW-UP TASK

Do not fabricate test results.

============================================================
22. DRY RUN
============================================================

Provide a safe dry-run mode for development.

Example:

    python main.py --dry-run

Dry-run should execute the complete autonomous planning/task lifecycle without performing dangerous real-world actions.

However, the normal production path remains:

    python main.py

============================================================
23. USER EXPERIENCE
============================================================

When main.py starts, the output should look conceptually like:

    NEXUS AUTONOMOUS AGENT
    Role: SOCIAL MEDIA MANAGER

    Loading mission...
    Loading persistent state...
    Analyzing objectives...
    Building task queue...

    [1] Analyze current social media state
    [2] Build monthly content plan
    [3] Schedule content
    [4] Update tracking data
    ...

    Autonomous execution started.

    Current Objective:
    Monthly Content Operations

    Current Task:
    Analyze current social media state

    Status:
    OBSERVING → PLANNING → EXECUTING → VERIFYING

    Result:
    ...

    Reward:
    ...

    Next Task:
    ...

The exact UI is flexible, but it must clearly show what the autonomous agent is doing.

============================================================
24. DO NOT OVERENGINEER THE FIRST PASS
============================================================

Do not introduce unnecessary frameworks.

Use the simplest reliable implementation compatible with the existing project.

Do not add another AI framework merely for abstraction.

Do not replace working scratch-built brain components with external ML/RL libraries.

Do not rewrite historical V0.1–V0.7 reports merely to make the new architecture look cleaner.

Preserve historical integrity.

============================================================
25. IMPLEMENTATION ORDER
============================================================

Work in this order:

PHASE 1
    Inspect repository and existing architecture.

PHASE 2
    Fix/clean main.py into a thin entry point.

PHASE 3
    Implement/clean Role Manager.

PHASE 4
    Integrate Groq Advisor for role understanding,
    objective generation and task generation.

PHASE 5
    Implement persistent Task Manager.

PHASE 6
    Implement autonomous Planner/Mission Runtime.

PHASE 7
    Integrate Tiny AI Brain.

PHASE 8
    Integrate DrissionPage real-browser adapter.

PHASE 9
    Implement Observe → Decide → Act → Verify → Reward.

PHASE 10
    Implement analytics-driven follow-up tasks.

PHASE 11
    Implement reporting.

PHASE 12
    Add tests and dry-run.

PHASE 13
    Perform a real-browser integration test using a safe test target.

============================================================
26. FINAL ACCEPTANCE TEST
============================================================

The implementation should ultimately make this possible:

    python main.py

The system loads:

    SOCIAL MEDIA MANAGER

Then autonomously:

    understands the role
        ↓
    determines objectives
        ↓
    generates tasks
        ↓
    prioritizes them
        ↓
    plans execution
        ↓
    opens/uses the real browser through DrissionPage
        ↓
    observes browser state
        ↓
    uses the Tiny Brain for appropriate low-level decisions
        ↓
    executes actions
        ↓
    verifies actual results
        ↓
    calculates reward
        ↓
    updates persistent task state
        ↓
    analyzes analytics/results
        ↓
    creates new tasks when necessary
        ↓
    continues working
        ↓
    produces a final report

The user should NOT have to tell it:

    "post this"
    "search this"
    "click this"
    "open Facebook"
    "schedule this"
    "update the sheet"

Those are implementation-level actions.

The user's high-level input is the ROLE / MISSION.

The agent must turn that high-level role into autonomous work.

============================================================
27. FINAL DELIVERABLE
============================================================

After implementation, provide a concise report containing:

1. Files created
2. Files modified
3. Architecture implemented
4. Groq integration status
5. Task system status
6. DrissionPage status
7. Brain integration status
8. Tests executed
9. Actual test results
10. Known limitations
11. Exact command to run the system

The final run command should be:

    python main.py

unless there is a genuine technical reason otherwise.

Do not claim real-browser success unless an actual browser integration test was executed and verified.