"""BrowserClaw V0.7 — Task Manager

The 10 controlled scenarios of the local test page, expressed as Missions.
Each mission knows how to ARM its scenario on the shared test page with a
small setup script, so a single DrissionPage session can be reused.

The registry is the source of truth for what the brain is asked to do.
Scenario state machine facts (delays, target structures) are derived from
v07/environment/html/test_page.html.
"""

from typing import List, Optional

from .mission import Mission

_BASE_JS = (
    "resetAllScenarios();"
    "window.scrollTo(0,0);"
    "window.__nexus_page_changed=false;"
    "window.__nexus_stale=false;"
    "clearLog();"
)


def _arm(name: str, body: str) -> str:
    return _BASE_JS + body


#: Scripts scoped to the current page session. `reset` is safe to call
#: before every mission.
MISSIONS: List[Mission] = [
    Mission(
        task_id="s1",
        name="Element Available",
        description=("Target is visible and clickable immediately. "
                     "Expected: SEARCH_TEXT or SEARCH_ARIA succeeds at once."),
        target_text="Submit Form",
        target_aria="Submit Form",
        expected_actions="SEARCH_TEXT -> SUCCESS",
        setup_js=_arm("s1", ""),
    ),
    Mission(
        task_id="s2",
        name="Below Viewport",
        description=("Target exists but sits below the visible viewport. "
                     "Expected: SCROLL until visible, then SEARCH."),
        target_text="Load More",
        target_aria="Load More",
        expected_actions="SCROLL -> SEARCH_TEXT -> SUCCESS",
        setup_js=_arm("s2", ""),
    ),
    Mission(
        task_id="s3",
        name="Text Selector Changed",
        description=("The old text selector no longer matches; the ARIA label "
                     "still does. Expected: SEARCH_ARIA."),
        target_text="Next Step",
        target_aria="Confirm Action",
        expected_actions="SEARCH_ARIA -> SUCCESS",
        setup_js=_arm("s3", ""),
    ),
    Mission(
        task_id="s4",
        name="ARIA Label Changed",
        description=("The old ARIA label no longer matches; the text still "
                     "does. Expected: SEARCH_TEXT."),
        target_text="Delete Account",
        target_aria="Legacy Delete Label",
        expected_actions="SEARCH_TEXT -> SUCCESS",
        setup_js=_arm("s4", ""),
    ),
    Mission(
        task_id="s5",
        name="Stale Element",
        description=("Element reference becomes stale after the DOM is "
                     "replaced. Expected: REFIND_ELEMENT."),
        target_text="Save Changes",
        target_aria="Save Changes",
        expected_actions="SEARCH_TEXT -> (stale) -> REFIND_ELEMENT -> SUCCESS",
        setup_js=_arm(
            "s5",
            "setTimeout(function(){"
            "var c=document.getElementById('s5-container');"
            "c.innerHTML='<button class=\"target-btn\" data-BrowserClaw-target=\"true\" "
            "data-scenario=\"5\" aria-label=\"Save Changes\" id=\"s5-btn-v2\">"
            "Save Changes</button>';"
            "window.__nexus_stale=true;"
            "},1500);",
        ),
    ),
    Mission(
        task_id="s6",
        name="Page Loading",
        description=("A loading overlay blocks interaction for ~3s. "
                     "Expected: WAIT until loaded."),
        target_text="Continue",
        target_aria="Continue",
        expected_actions="WAIT -> WAIT -> SUCCESS",
        setup_js=_arm(
            "s6",
            "var o=document.getElementById('s6-loading');"
            "o.classList.remove('hidden');"
            "setTimeout(function(){o.classList.add('hidden');},3000);",
        ),
    ),
    Mission(
        task_id="s7",
        name="Multi-Step Recovery",
        description=("Loading overlay, then off-screen element, then stale. "
                     "Expected: WAIT -> SCROLL -> SEARCH -> SUCCESS."),
        target_text="Recover Session",
        target_aria="Recover Session",
        expected_actions="WAIT -> SCROLL -> SEARCH_TEXT -> SUCCESS",
        setup_js=_arm(
            "s7",
            "var o=document.getElementById('s7-loading');"
            "o.classList.remove('hidden');"
            "setTimeout(function(){o.classList.add('hidden');"
            "revealS7Button();},3500);",
        ),
    ),
    Mission(
        task_id="s8",
        name="Multiple Candidates",
        description=("Three identically-labelled buttons exist. "
                     "Expected: SEARCH finds any and succeeds."),
        target_text="Download Report",
        target_aria="Download Report",
        expected_actions="SEARCH_TEXT -> SUCCESS",
        setup_js=_arm("s8", ""),
    ),
    Mission(
        task_id="s9",
        name="Element Temporarily Unavailable",
        description=("Target button is created 1.5s after mission start. "
                     "Expected: WAIT, then SEARCH."),
        target_text="Delayed Button",
        target_aria="Delayed Button",
        expected_actions="WAIT -> SEARCH_TEXT -> SUCCESS",
        setup_js=_arm(
            "s9",
            "setTimeout(function(){"
            "var d=document.createElement('button');"
            "d.className='target-btn';d.dataset.nexusTarget='true';"
            "d.dataset.scenario='9';"
            "d.setAttribute('aria-label','Delayed Button');"
            "d.id='s9-btn';d.textContent='Delayed Button';"
            "document.getElementById('s9-container').appendChild(d);"
            "},1500);",
        ),
    ),
    Mission(
        task_id="s10",
        name="DOM Mutation",
        description=("The container is mutated 1.5s in, triggering the "
                     "page_changed flag. Expected: WAIT/REFIND, then SUCCESS."),
        target_text="Mutated Button",
        target_aria="Mutated Button",
        expected_actions="WAIT -> SEARCH_TEXT -> SUCCESS",
        setup_js=_arm(
            "s10",
            "setTimeout(function(){"
            "document.getElementById('s10-container').innerHTML="
            "'<button class=\"target-btn\" data-BrowserClaw-target=\"true\" "
            "data-scenario=\"10\" aria-label=\"Mutated Button\" "
            "id=\"s10-btn\">Mutated Button</button>';"
            "},1500);",
        ),
    ),
]

TASKS = {m.task_id: m for m in MISSIONS}

#: Order used for "--task all"
TASK_IDS = [m.task_id for m in MISSIONS]


def get_mission(task_id: str) -> Optional[Mission]:
    return TASKS.get(task_id)


def mission_summary(mission: Mission) -> str:
    t = mission.target_text or "-"
    a = mission.target_aria or "-"
    return (f"[{mission.task_id}] {mission.name}: "
            f"text='{t}' aria='{a}' tag='{mission.target_tag}'")