"""The main.py role gate, exercised through its real helpers with no browser.

This is the seam between the registry and the executor: an unknown or ambiguous
role must stop the run, and a resolved role must contribute its blocklist to
the policy. Testing the helpers directly (rather than the whole `_run_cycle`,
which needs two live tabs and a caption drafter) keeps the assertion on the
decision and not on the machinery around it.
"""

import pytest

import main
from core.workflow_registry import WorkflowRegistry, _normalise


@pytest.fixture(scope="module")
def registry():
    return WorkflowRegistry()


def test_social_role_contributes_no_publish_block(registry):
    block = main._role_forbidden_actions(registry, "social_media_manager")
    assert "POST" not in block
    assert "POST_COMMENT" not in block


def test_growth_role_blocks_publishing(registry):
    block = main._role_forbidden_actions(registry, "growth_manager")
    assert "POST" in block
    assert "POST_COMMENT" in block


def test_synonyms_translate_to_executor_action_names(registry):
    """A role that forbids 'PUBLISH' must block the executor's 'POST'."""
    block = main._role_forbidden_actions(registry, "growth_manager")
    # 'PUBLISH' and 'SCHEDULE' are registry spellings; the executor knows POST.
    assert "POST" in block
    assert "PUBLISH" not in block, "synonym already folded into POST"


def test_unknown_role_contributes_an_empty_block(registry):
    assert main._role_forbidden_actions(registry, "no_such_role") == frozenset()


def test_default_role_comes_from_the_registry_not_the_persona():
    """The live loop must keep working by default.

    If this ever fell back to the persona's descriptive title, it would resolve
    to the strategy role and quietly stop publishing. Pinning the default to
    the registry's execution role is what keeps that from happening.
    """
    import json

    control = json.loads(
        (main.BASE / "browserclaw_control.json").read_text(encoding="utf-8-sig"))
    control.pop("policy", None)          # no explicit role
    control.pop("social_settings", None)
    role = main.role_for_control(control)
    assert role == "social_media_manager"


def test_explicit_policy_role_wins():
    role = main.role_for_control({"policy": {"role": "growth_manager"}})
    assert role == "growth_manager"
