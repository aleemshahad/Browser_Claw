import json
import logging

import main


def test_config_check_uses_the_requested_control_file(
    tmp_path, monkeypatch, caplog
):
    control_path = tmp_path / "alternate-control.json"
    control_path.write_text(
        json.dumps({
            "social_settings": {"dry_run": False},
            "policy": {
                "role": "growth_manager",
                "allow_live_actions": True,
                "allow_publish": True,
                "require_approval_for": [],
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "KILL_SWITCH_FILE", tmp_path / "KILL_SWITCH")
    monkeypatch.setattr(main, "APPROVALS_FILE", tmp_path / "approvals.json")

    with caplog.at_level(logging.INFO):
        result = main.run_config_check(str(control_path))

    assert result == 0
    assert f"CONTROL FILE: loaded {control_path}" in caplog.text
    assert "ROLE RESOLUTION: 'growth_manager' -> growth_manager" in caplog.text
    assert "POLICY CHECK: action=POST risk=CONSEQUENTIAL decision=DENY " \
           "reason=role_forbids_action" in caplog.text
