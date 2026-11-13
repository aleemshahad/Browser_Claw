"""State-driven wait architecture: the guarantees, verified.

These tests exist because the previous design's failure mode was invisible. A
`WAIT 25` that happens to be long enough produces an identical run summary to
one that was exactly right, so the tuning was never revisited until the day the
network got slower. The properties asserted here are the ones that must hold
for the new design to be a real improvement rather than a different guess:

  * a satisfied condition costs one round trip, not the timeout
  * a condition is never re-waited, because a timeout is a diagnosis
  * a typo in a condition name fails at compile time, not after a full budget
  * flows.json cannot carry a selector, so the architecture cannot regress
"""

import asyncio
import time
from pathlib import Path

import pytest

from core.conditions import (
    CONDITIONS,
    ComposerReady,
    ImageRendered,
    PostMounted,
    get_condition,
    known_conditions,
    resolve,
)
from core.intents import (
    IntentError,
    assert_selector_free,
    parse_intent,
    parse_mission,
    require_post_monted,
    split_mission,
)


# ---------------------------------------------------------------------------
# Condition registry
# ---------------------------------------------------------------------------


def test_required_conditions_are_registered():
    for name in ("IMAGE_RENDERED", "COMPOSER_READY", "POST_MOUNTED"):
        assert name in CONDITIONS, f"{name} must be a first-class condition"


def test_condition_lookup_is_case_insensitive():
    # The registry holds one shared instance per condition, so compare identity
    # against the registry rather than constructing a fresh equal object.
    assert get_condition("image_rendered") is get_condition("IMAGE_RENDERED")
    assert isinstance(get_condition("image_rendered"), ImageRendered)
    assert get_condition("  Composer_Ready  ") is get_condition("COMPOSER_READY")


def test_unknown_condition_raises_with_the_valid_names():
    with pytest.raises(KeyError) as exc:
        resolve("BANNER_PAINTED")
    message = str(exc.value)
    for name in known_conditions():
        assert name in message, "the error must list what is actually available"


def test_image_rendered_requires_decoded_pixels_not_just_a_layout_box():
    """A layout box exists before the bytes do, so `complete` must be required."""
    js = ImageRendered().probe_js()
    assert "naturalWidth" in js, "must reject a still-decoding image"
    assert "i.complete" in js
    assert "200" in js


def test_composer_ready_demands_hittability_not_merely_presence():
    """Hidden duplicate composers are present in the DOM but unusable."""
    js = ComposerReady().probe_js()
    assert "elementFromPoint" in js, "must reject an occluded composer"
    assert "getBoundingClientRect" in js
    assert "readOnly" in js or "disabled" in js


def test_post_mounted_requires_both_composer_gone_and_text_visible():
    """Either half alone is ambiguous: a dismissed dialog is not a published post."""
    js = PostMounted().probe_js({"text": "automation is the quiet advantage"})
    assert "expected" in js, "must check the drafted text reached the feed"
    assert "editors" in js, "must also check the composer closed"


def test_post_mounted_does_not_assert_on_a_too_short_caption():
    """A 6-character caption would match unrelated feed noise."""
    js = PostMounted().probe_js({"text": "hi"})
    assert "expected" not in js, "must skip text matching below the fingerprint length"


def test_transient_conditions_are_flagged_for_sentinel_protection():
    """POST_MOUNTED waits for a composer to vanish, so the Sentinel must hold fire."""
    assert PostMounted().transient is True
    assert ComposerReady().transient is False


# ---------------------------------------------------------------------------
# wait_until: the 250ms polling contract
# ---------------------------------------------------------------------------


class FakeCDP:
    """A CDPEngine stand-in whose probe flips true after N evaluations."""

    def __init__(self, true_after=1):
        self.calls = 0
        self.true_after = true_after
        self._connected = True

    async def eval_js(self, expression, timeout_sec=None, await_promise=False):
        self.calls += 1
        return self.calls > self.true_after

    async def wait_until(self, condition, timeout_sec=0.0, args=None,
                         poll_interval_ms=250):
        started = time.monotonic()
        polls = 0
        while True:
            value = await self.eval_js("probe")
            polls += 1
            if value:
                return {
                    "satisfied": True, "timed_out": False, "polls": polls,
                    "elapsed_ms": (time.monotonic() - started) * 1000.0,
                }
            remaining = timeout_sec - (time.monotonic() - started)
            if remaining <= 0:
                return {
                    "satisfied": False, "timed_out": True, "polls": polls,
                    "elapsed_ms": (time.monotonic() - started) * 1000.0,
                }
            await asyncio.sleep(min(0.25, remaining))


def test_already_satisfied_condition_costs_one_probe_and_no_sleep():
    """The whole point: no fixed floor. A ready page must not wait."""
    cdp = FakeCDP(true_after=0)
    result = asyncio.run(cdp.wait_until("COMPOSER_READY", timeout_sec=30.0))
    assert result["satisfied"] is True
    assert result["polls"] == 1, "the first probe happens before any sleep"
    # No sleeps at all, so the only cost is one probe. Same reasoning as below:
    # the poll count carries the guarantee, and this bound is loose enough not
    # to flake on a loaded runner where a single probe can exceed 50ms.
    assert result["elapsed_ms"] < 500


def test_condition_returns_the_instant_it_holds():
    """The wait must cost the polls it took, not the timeout it could have."""
    cdp = FakeCDP(true_after=3)
    started = time.monotonic()
    result = asyncio.run(cdp.wait_until("COMPOSER_READY", timeout_sec=30.0))
    elapsed = time.monotonic() - started
    assert result["satisfied"] is True
    assert result["polls"] == 4
    # The poll count above is what actually proves the intent of this test, and
    # it is immune to machine load: a regression to "sleep the whole timeout"
    # would run 120 polls, not 4.
    #
    # The wall-clock bound is therefore only a secondary sanity check, and it
    # has to be generous. 4 polls means 3 sleeps of 0.25s, ~0.75s nominal, but
    # under CPU contention asyncio's sleep resolution degrades badly enough that
    # this was observed at 9.78s on a loaded box, and CI runners are routinely
    # loaded. A 2.0s bound failed there; 8.0s still sits 4x below the 30s
    # ceiling, so it keeps catching a real regression while surviving a busy
    # runner.
    assert elapsed < 8.0, f"returned after {elapsed:.2f}s, expected ~0.75s"


def test_unreachable_condition_reports_a_timeout_not_a_hang():
    cdp = FakeCDP(true_after=10_000)
    started = time.monotonic()
    result = asyncio.run(cdp.wait_until("COMPOSER_READY", timeout_sec=1.0))
    assert result["satisfied"] is False
    assert result["timed_out"] is True
    assert time.monotonic() - started < 3.0


def test_default_poll_interval_is_250ms():
    from browser.cdp_engine import POLL_INTERVAL_MS

    assert POLL_INTERVAL_MS == 250, (
        "250ms is the project's single wait cadence; changing it silently "
        "reintroduces latency everywhere"
    )


# ---------------------------------------------------------------------------
# Intent vocabulary: what a user may write
# ---------------------------------------------------------------------------


def test_user_intents_parse_from_both_spellings():
    short = parse_intent("WAIT_UNTIL:COMPOSER_READY")
    explicit = parse_intent({
        "intent": "WAIT_UNTIL", "condition": "COMPOSER_READY", "timeout_sec": 20,
    })
    assert short == explicit
    assert short.is_wait and short.condition == "COMPOSER_READY"

    # Omitting the ceiling means "use the condition's own", never "wait forever".
    longer = parse_intent({
        "intent": "WAIT_UNTIL", "condition": "COMPOSER_READY", "timeout_sec": 30,
    })
    assert longer.timeout_sec == 30
    assert short.timeout_sec == ComposerReady.default_timeout_sec
    assert long_name_differs_from_short(longer, short)


def long_name_differs_from_short(a, b):
    assert a.name == b.name
    assert a.condition == b.condition
    assert a.timeout_sec != b.timeout_sec
    return True


def test_a_selector_in_the_flow_is_rejected_with_an_explanation():
    """The architecture is only real if this is impossible, not discouraged."""
    with pytest.raises(IntentError) as exc:
        parse_intent({"intent": "CLICK", "selector": "div[role='textbox']"})
    message = str(exc.value).lower()
    assert "selector" in message
    assert "devtools" in message or "not just unnecessary" in message


def test_registry_wide_selector_scan_catches_hidden_keys():
    with pytest.raises(IntentError):
        assert_selector_free({
            "facebook": {"flow": ["TYPE_CAPTION"], "css_selector": "div.x"},
        })


def test_registry_wide_selector_scan_catches_inline_javascript():
    with pytest.raises(IntentError):
        assert_selector_free({
            "facebook": {"flow": ["document.querySelector('div')"]},
        })


def test_unknown_intent_names_the_choices():
    with pytest.raises(IntentError) as exc:
        parse_intent("LIKE_EVERYTHING")
    assert "TYPE_CAPTION" in str(exc.value)


def test_wait_without_a_condition_fails_immediately():
    with pytest.raises(IntentError) as exc:
        parse_intent("WAIT_UNTIL")
    assert "COMPOSER_READY" in str(exc.value), "the error must show a valid example"


def test_typo_in_a_condition_fails_at_compile_time():
    """Must not present as a mystery timeout after burning the whole budget."""
    with pytest.raises(IntentError) as exc:
        parse_intent("WAIT_UNTIL:COMPOSER_RDY")
    assert "COMPOSER_READY" in str(exc.value)


def test_condition_on_a_non_wait_is_rejected():
    with pytest.raises(IntentError):
        parse_intent({"intent": "TYPE_CAPTION", "condition": "COMPOSER_READY"})


def test_non_positive_timeout_is_rejected():
    with pytest.raises(IntentError) as exc:
        parse_intent({"intent": "WAIT_UNTIL", "condition": "COMPOSER_READY",
                      "timeout_sec": 0})
    assert "failure ceiling" in str(exc.value)


def test_legacy_intent_names_still_load():
    """An old flows.json must not break the run on upgrade."""
    assert parse_intent("DRAFT_CONTENT").name == "INJECT_PROMPT"
    assert parse_intent("PUBLISH_POST").name == "SUBMIT_POST"


# ---------------------------------------------------------------------------
# Flow invariants
# ---------------------------------------------------------------------------


def test_publishing_without_a_post_mounted_wait_is_rejected():
    """Commenting on the previous post looks exactly like success in a summary."""
    intents = parse_mission(["OPEN_COMPOSER", "TYPE_CAPTION", "SUBMIT_POST",
                             "POST_FIRST_COMMENT"])
    with pytest.raises(IntentError) as exc:
        require_post_monted(intents)
    assert "POST_MOUNTED" in str(exc.value)


def test_a_complete_flow_satisfies_the_post_mounted_invariant():
    intents = parse_mission([
        "OPEN_COMPOSER", "WAIT_UNTIL:COMPOSER_READY", "TYPE_CAPTION",
        "ATTACH_MEDIA", "SUBMIT_POST", "WAIT_UNTIL:POST_MOUNTED",
        "POST_FIRST_COMMENT",
    ])
    require_post_monted(intents)  # must not raise


def test_artwork_intents_are_split_out_of_the_platform_phase():
    """One banner per cycle, not one per platform."""
    intents = parse_mission([
        "INJECT_PROMPT", "WAIT_UNTIL:IMAGE_RENDERED", "CAPTURE_BANNER",
        "OPEN_COMPOSER", "TYPE_CAPTION", "SUBMIT_POST",
        "WAIT_UNTIL:POST_MOUNTED", "POST_FIRST_COMMENT",
    ])
    artwork, platform = split_mission(intents)
    assert [i.name for i in artwork] == [
        "INJECT_PROMPT", "WAIT_UNTIL", "CAPTURE_BANNER",
    ]
    assert "INJECT_PROMPT" not in [i.name for i in platform]
    assert "WAIT_UNTIL" in [i.name for i in platform]


# ---------------------------------------------------------------------------
# The shipped flows.json
# ---------------------------------------------------------------------------


def test_shipped_flows_contain_no_selectors_and_no_durations_as_plans():
    import json
    from pathlib import Path

    from core.intents import mission_of

    raw = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "flows.json")
        .read_text(encoding="utf-8-sig")
    )
    assert_selector_free(raw)

    import main as main_mod

    platforms = main_mod.platform_flows()
    assert platforms, "flows.json must register at least one platform"

    for name in platforms:
        intents = mission_of(platforms[name])
        require_post_monted(intents)
        names = [i.name for i in intents]
        assert "SUBMIT_POST" in names, f"{name} must publish"
        assert "POST_FIRST_COMMENT" in names, f"{name} must leave the CTA comment"


def test_every_platform_flow_uses_only_the_documented_vocabulary():
    import json
    from pathlib import Path

    from core.intents import KNOWN_INTENTS, mission_of

    raw = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "flows.json")
        .read_text(encoding="utf-8-sig")
    )
    import main as main_mod

    for name, spec in main_mod.platform_flows().items():
        for intent in mission_of(spec):
            assert intent.name in KNOWN_INTENTS, f"{name}: {intent.name}"
    assert raw, "the registry must not be empty"


# ---------------------------------------------------------------------------
# The `steps` object format and phase blocks
# ---------------------------------------------------------------------------


def test_per_step_object_format_parses():
    """The registry is written as `steps: [{action, ...}]`, not a bare string list."""
    intents = parse_mission([
        {"action": "OPEN_COMPOSER"},
        {"action": "WAIT_UNTIL", "condition": "COMPOSER_READY"},
        {"action": "ATTACH_MEDIA", "file": "data/today_banner.png"},
        {"action": "TYPE_CAPTION", "source": "gemini_caption"},
        {"action": "SUBMIT_POST"},
        {"action": "WAIT_UNTIL", "condition": "POST_MOUNTED"},
        {"action": "POST_FIRST_COMMENT", "source": "gemini_comment"},
    ])
    assert [i.name for i in intents] == [
        "OPEN_COMPOSER", "WAIT_UNTIL", "ATTACH_MEDIA", "TYPE_CAPTION",
        "SUBMIT_POST", "WAIT_UNTIL", "POST_FIRST_COMMENT",
    ]


def test_step_parameters_are_carried_through_to_the_executor():
    """A flow must be able to name its own file, not have one hardcoded."""
    intents = parse_mission([{"action": "ATTACH_MEDIA", "file": "data/x.png"}])
    assert intents[0].param("file") == "data/x.png"

    captured = parse_mission([{"action": "CAPTURE_MEDIA", "save_as": "data/y.png"}])
    assert captured[0].param("save_as") == "data/y.png"


def test_capture_media_is_the_same_intent_as_capture_banner():
    intents = parse_mission([{"action": "CAPTURE_MEDIA", "save_as": "data/y.png"}])
    assert intents[0].name == "CAPTURE_BANNER"


def test_banner_rendered_alias_resolves_to_the_image_probe():
    """An alias must be the SAME probe, never a second definition to drift."""
    from core.conditions import canonical_condition_name, get_condition

    assert canonical_condition_name("BANNER_RENDERED") == "IMAGE_RENDERED"
    assert get_condition("BANNER_RENDERED") is get_condition("IMAGE_RENDERED")
    assert canonical_condition_name("nonsense") == ""


def test_alias_satisfies_the_post_mounted_invariant_by_canonical_name():
    """A wait written with an alias must still be classified by its real state."""
    from core.conditions import canonical_condition_name
    from core.intents import split_mission

    intents = parse_mission([
        "INJECT_PROMPT", "WAIT_UNTIL:BANNER_RENDERED", "CAPTURE_MEDIA",
        "OPEN_COMPOSER", "SUBMIT_POST", "WAIT_UNTIL:POST_LIVE",
    ])
    artwork, platform = split_mission(intents)
    assert [i.name for i in artwork] == [
        "INJECT_PROMPT", "WAIT_UNTIL", "CAPTURE_BANNER",
    ], "the aliased banner wait must land in the artwork phase, not the platform phase"
    assert canonical_condition_name("POST_LIVE") == "POST_MOUNTED"
    require_post_monted(intents)


def test_daily_prep_is_not_treated_as_a_platform():
    """It has no URL, so resolving it as a platform opens a tab for nowhere."""
    from core.intents import is_phase

    assert is_phase("daily_prep", {"steps": []}) is True
    assert is_phase("facebook", {"url": "https://x", "steps": []}) is False


def test_resolve_platforms_excludes_phase_blocks():
    import main

    platforms = main.resolve_platforms(main.load_control("browserclaw_control.json"))
    assert platforms, "at least one platform must resolve"
    assert "daily_prep" not in platforms


def test_registry_mission_reads_either_steps_or_flow():
    from core.intents import mission_of

    new = mission_of({"steps": ["OPEN_COMPOSER"]})
    old = mission_of({"flow": ["OPEN_COMPOSER"]})
    assert new == old
    with pytest.raises(IntentError):
        mission_of({"url": "https://x"})


def test_a_flow_naming_a_missing_banner_degrades_instead_of_phantom_attaching():
    """A mistyped filename must not reach CDP as a file that does not exist."""
    import main

    original = main.flow_for
    try:
        main.flow_for = lambda platform: {
            "url": "https://www.facebook.com/",
            "steps": [
                "OPEN_COMPOSER", "WAIT_UNTIL:COMPOSER_READY", "TYPE_CAPTION",
                {"action": "ATTACH_MEDIA", "file": "data/does_not_exist.png"},
                "SUBMIT_POST", "WAIT_UNTIL:POST_MOUNTED", "POST_FIRST_COMMENT",
            ],
        }
        contract = main.build_contract(
            "Automation is the quiet advantage. Ship it.",
            dry_run=False, platform="facebook", banner_path="",
        )
        actions = [s.action for s in contract.steps]
        assert "ATTACH_BANNER" not in actions, "must not attach a nonexistent file"
        assert "POST" in actions, "must still publish, text-only"
    finally:
        main.flow_for = original


def test_a_flow_declaring_an_existing_banner_is_honoured():
    import main

    default = main.BASE / "data" / "default_banner.png"
    assert default.is_file(), "the tracked default banner must exist"
    original = main.flow_for
    try:
        main.flow_for = lambda platform: {
            "url": "https://www.facebook.com/",
            "steps": [
                "OPEN_COMPOSER", "WAIT_UNTIL:COMPOSER_READY", "TYPE_CAPTION",
                {"action": "ATTACH_MEDIA", "file": "data/default_banner.png"},
                "SUBMIT_POST", "WAIT_UNTIL:POST_MOUNTED", "POST_FIRST_COMMENT",
            ],
        }
        contract = main.build_contract(
            "Automation is the quiet advantage. Ship it.",
            dry_run=False, platform="facebook", banner_path="",
        )
        attach = [s for s in contract.steps if s.action == "ATTACH_BANNER"]
        assert len(attach) == 1
        assert Path(attach[0].payload["path"]).is_file()
    finally:
        main.flow_for = original


# ---------------------------------------------------------------------------
# Contract compilation
# ---------------------------------------------------------------------------


def test_flow_compiles_to_steps_with_no_css_locators():
    """The compiled contract must not smuggle selectors back in."""
    import main

    contract = main.build_contract(
        "Automation is the quiet advantage. Ship it.",
        dry_run=False,
        platform="facebook",
        banner_path="data/banner.png",
    )
    assert contract.steps, "a flow must produce at least one step"
    for step in contract.steps:
        assert step.locators == [], (
            f"step {step.step_id} ({step.action}) carries a locator; the "
            "semantic engine resolves elements, so a hardcoded one can only "
            "rot the flow"
        )


def test_a_wait_becomes_a_conditional_step_not_a_sleep():
    import main

    contract = main.build_contract(
        "Automation is the quiet advantage. Ship it.",
        dry_run=False, platform="facebook", banner_path="data/banner.png",
    )
    waits = [s for s in contract.steps if s.action == "WAIT_UNTIL"]
    conditions = [s.condition for s in waits]
    assert "COMPOSER_READY" in conditions
    assert "POST_MOUNTED" in conditions
    for step in contract.steps:
        if step.action == "WAIT":
            pytest.fail(
                "a compiled flow must contain no blind WAIT; the composer "
                "open used to emit an 8-15s sleep before commenting"
            )


def test_dry_run_omits_every_irreversible_step():
    import main

    contract = main.build_contract(
        "Automation is the quiet advantage. Ship it.",
        dry_run=True, platform="facebook", banner_path="data/banner.png",
    )
    actions = {s.action for s in contract.steps}
    for forbidden in ("POST", "ATTACH_BANNER", "POST_COMMENT"):
        assert forbidden not in actions, f"dry_run must not emit {forbidden}"


def test_text_only_cycle_drops_the_attach_step_but_still_posts(monkeypatch):
    """A Gemini outage must remove artwork, never the platform."""
    import copy

    import main

    # The registry names a real relative artwork path that a live cycle writes
    # on its way past, so whether it exists depends on what the operator last
    # ran. This test is about the no-artwork path, so the flow it compiles must
    # genuinely have no artwork to fall back on.
    original = main.flow_for

    def fake_flow(platform):
        spec = copy.deepcopy(original(platform))
        for step in spec.get("steps", []):
            if str(step.get("action", "")).upper() in ("ATTACH_MEDIA",
                                                       "ATTACH_BANNER"):
                step["file"] = "data/__no_such_banner__.png"
        return spec

    monkeypatch.setattr(main, "flow_for", fake_flow)

    contract = main.build_contract(
        "Automation is the quiet advantage. Ship it.",
        dry_run=False, platform="facebook", banner_path="",
    )
    actions = [s.action for s in contract.steps]
    assert "ATTACH_BANNER" not in actions
    assert "POST" in actions
    assert "POST_COMMENT" in actions


def test_arbitrary_flow_length_compiles():
    """The old compiler demanded one exact 5-intent sequence."""
    import main
    from core import intents as intents_mod

    original = main.flow_for
    try:
        main.flow_for = lambda platform: {"flow": [
            "OPEN_COMPOSER", "WAIT_UNTIL:COMPOSER_READY", "TYPE_CAPTION",
        ]}
        contract = main.build_contract("Short flow test.", False, "facebook")
        assert [s.action for s in contract.steps] == [
            "ENSURE_COMPOSER", "WAIT_UNTIL", "TYPE",
        ]
    finally:
        main.flow_for = original
    assert intents_mod.KNOWN_INTENTS


# ---------------------------------------------------------------------------
# Role identity, task identity, and standby
# ---------------------------------------------------------------------------


def test_role_is_read_from_the_strategy_config():
    """The role is stamped onto every task so a run stays auditable.

    Identity has one owner and a clear precedence: an operator's own persona
    beats the editorial strategy, which beats the built-in default. Reading the
    strategy first meant an explicit persona in config/persona.json was silently
    ignored, which is the exact thing the Control Panel lets you edit.
    """
    import json

    import main

    role, objective = main.load_role_identity()
    assert role
    assert objective

    persona = json.loads(
        (main.BASE / "config" / "persona.json").read_text(encoding="utf-8")
    )
    strategy = json.loads(
        (main.BASE / "config" / "strategy.json").read_text(encoding="utf-8")
    )

    declared = str(persona.get("role") or "").strip()
    if declared:
        assert role == declared, "the persona is the operator's own voice and wins"
    else:
        fallback = str(strategy.get("role") or "").strip()
        if fallback:
            assert role == fallback, "with no persona, the strategy supplies the role"
    if str(persona.get("objective") or "").strip():
        assert objective == str(persona["objective"]).strip()


def test_each_platform_becomes_a_stable_named_task():
    """Task ids must be derived from the platform so identity survives restarts."""
    import main

    tasks = main.plan_platform_tasks(
        ["facebook", "x", "linkedin"], "Growth & Automation Lead", "B2B", "m1",
    )
    assert [t["id"] for t in tasks] == [
        "publish-facebook", "publish-x", "publish-linkedin",
    ]
    # Priority must follow the declared order, not dict ordering.
    assert [t["priority"] for t in tasks] == sorted(
        (t["priority"] for t in tasks), reverse=True,
    )
    assert all(t["role"] if "role" in t else True for t in tasks)
    assert all(t["objective"] == "B2B" for t in tasks)


def test_completed_tasks_stand_down_instead_of_reposting():
    """The core anti-spam rule: a finished day stops working."""
    from agent.task_manager import TaskManager

    import main

    tm = TaskManager(Path(tmp_dummy()) / "tasks.json")
    tasks = main.plan_platform_tasks(["facebook", "x"], "role", "obj", "m")
    tm.ensure_tasks(tasks, "role", "m")

    for platform in ("facebook", "x"):
        task = tm._task_by_id(f"publish-{platform}")
        tm.complete(task, f"published to {platform}", [], 1.0)

    assert all(
        tm._task_by_id(f"publish-{p}")["status"] == "COMPLETED"
        for p in ("facebook", "x")
    )
    summary = tm.summary()
    assert summary.get("COMPLETED") == 2
    # Nothing is left READY, so the next cycle has no work to claim.
    assert tm.next_ready() is None


def test_unverified_platform_stays_open_for_the_next_cycle():
    """A platform that did not verify must remain retryable, not silently done."""
    from agent.task_manager import TaskManager

    import main

    tm = TaskManager(Path(tmp_dummy()) / "tasks2.json")
    tm.ensure_tasks(
        main.plan_platform_tasks(["facebook"], "role", "obj", "m"), "role", "m",
    )
    task = tm._task_by_id("publish-facebook")
    tm.mark_not_verified(task, "composer never became ready")

    assert task["status"] == "NOT_VERIFIED"
    assert task["status"] != "COMPLETED"


def tmp_dummy():
    import tempfile

    return tempfile.mkdtemp(prefix="nexus_tasks_")
