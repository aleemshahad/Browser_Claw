"""Control Panel: the guarantees, verified against the real config files.

Every test here proves a property the operator depends on:

  * the panel reads and writes the SAME files main.py reads, so a save is real
    configuration and not panel-local state that the runtime ignores
  * an invalid value is rejected before anything is written (all-or-nothing)
  * the panel refuses keys the runtime never reads, so it cannot store a setting
    that silently does nothing
  * enable/disable is honest about the empty case: "no skills" must survive a
    round trip instead of falling back to the default map
  * saving through HTTP lands on disk and is visible to main.load_control()
  * the endpoint is reachable only from the machine that owns the config
    (Host/Origin guard), so a DNS-rebinding page cannot rewrite the runtime
  * nothing is simulated: the runtime report probes real CDP and real files

Reads/writes are redirected into a tmp copy so the developer's live config is
never touched. The two tests that must touch the real persona.json save it and
restore it in a finally block, because main.load_role_identity() hardcodes that
path and a sandboxed copy would not prove the integration.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

CONFIG_FILES = (
    "browserclaw_control.json",
    "config/persona.json",
    "config/default_config.json",
    "config/strategy.json",
)

REAL_PERSONA = BASE / "config" / "persona.json"


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """A private copy of every config file the panel can touch."""
    for rel in CONFIG_FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / rel, dst)

    from panel import config_store as cs

    monkeypatch.setattr(cs, "BROWSERCLAW_CONTROL", tmp_path / "browserclaw_control.json")
    monkeypatch.setattr(cs, "PERSONA_FILE", tmp_path / "config" / "persona.json")
    monkeypatch.setattr(cs, "DEFAULT_CONFIG", tmp_path / "config" / "default_config.json")
    monkeypatch.setattr(cs, "STRATEGY_FILE", tmp_path / "config" / "strategy.json")
    monkeypatch.setattr(cs, "BASE", tmp_path)
    return tmp_path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


# --------------------------------------------------------------------- load


def test_state_exposes_real_roles_skills_and_fields(sandbox):
    from panel.config_store import read_state

    state = read_state()
    assert len(state["fields"]) >= 35
    assert len(state["roles"]["roles"]) == 6
    assert len(state["skills"]) == 14
    assert all(f["consumer"] for f in state["fields"])
    assert all(f["status"] in ("live", "legacy", "stored") for f in state["fields"])


def test_existing_control_values_are_read_not_defaulted(sandbox):
    from panel.config_store import read_state

    values = read_state()["values"]
    assert values["browser.port"] == 9222
    assert values["social_settings.dry_run"] is False
    assert values["runtime.loop"] is True


def test_role_skills_match_role_manager(sandbox):
    from agent.role_manager import RoleManager
    from panel.config_store import DEFAULT_CONFIG, read_roles, role_skills

    for role in read_roles()["roles"]:
        key = role["role_id"]
        assert role_skills(key) == RoleManager(DEFAULT_CONFIG).load(key)["available_skills"]


# ------------------------------------------------------------------ writing


def test_invalid_value_is_rejected_and_nothing_is_written(sandbox):
    from panel.config_store import ConfigError, BROWSERCLAW_CONTROL, save_fields

    before = Path(BROWSERCLAW_CONTROL).read_text(encoding="utf-8-sig")
    with pytest.raises(ConfigError):
        save_fields({"browser.port": 99999})
    assert Path(BROWSERCLAW_CONTROL).read_text(encoding="utf-8-sig") == before


def test_unknown_field_id_is_rejected(sandbox):
    from panel.config_store import ConfigError, save_fields

    with pytest.raises(ConfigError):
        save_fields({"no.such.field": 1})


def test_multi_file_save_is_all_or_nothing(sandbox):
    """One bad value in a batch must not leave the good ones written."""
    from panel.config_store import ConfigError, BROWSERCLAW_CONTROL, save_fields

    before = Path(BROWSERCLAW_CONTROL).read_text(encoding="utf-8-sig")
    with pytest.raises(ConfigError):
        save_fields({"browser.port": 9333, "runtime.tick_seconds": "abc"})
    assert Path(BROWSERCLAW_CONTROL).read_text(encoding="utf-8-sig") == before


def test_save_lands_on_disk_and_is_read_by_main(sandbox):
    from panel.config_store import BROWSERCLAW_CONTROL, save_fields

    import main as nexus_main

    save_fields({
        "browser.port": 9333,
        "runtime.tick_seconds": 120,
        "runtime.cycle_timeout_seconds": 420,
        "runtime.enabled": False,
        "social_settings.dry_run": True,
        "runtime.loop": False,
    })
    on_disk = read(BROWSERCLAW_CONTROL)
    assert on_disk["browser"]["port"] == 9333
    assert on_disk["runtime"]["cycle_timeout_seconds"] == 420
    assert on_disk["social_settings"]["dry_run"] is True

    ctl = nexus_main.load_control(str(BROWSERCLAW_CONTROL))
    assert ctl["browser"]["port"] == 9333
    assert ctl["runtime"]["enabled"] is False
    assert ctl["runtime"]["cycle_timeout_seconds"] == 420


def test_unknown_keys_and_comments_survive_a_save(sandbox):
    from panel.config_store import BROWSERCLAW_CONTROL, save_fields

    save_fields({"browser.port": 9334})
    on_disk = read(BROWSERCLAW_CONTROL)
    assert on_disk["_comment"]
    assert "social_settings" in on_disk


def test_backup_is_written(sandbox):
    from panel.config_store import BROWSERCLAW_CONTROL, save_fields

    save_fields({"browser.port": 9335})
    assert (Path(BROWSERCLAW_CONTROL).with_suffix(".json.bak")).is_file()


def test_saved_files_have_no_bom(sandbox):
    """Five readers parse these files; three of them use plain utf-8."""
    from panel.config_store import BROWSERCLAW_CONTROL, PERSONA_FILE, save_fields

    save_fields({"browser.port": 9336})
    for f in (BROWSERCLAW_CONTROL, PERSONA_FILE):
        assert not Path(f).read_bytes().startswith(b"\xef\xbb\xbf")


def test_cdp_engine_reads_the_saved_port(sandbox, monkeypatch):
    from browser import cdp_engine
    from panel.config_store import BROWSERCLAW_CONTROL, save_fields

    save_fields({"browser.port": 9337})
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", BROWSERCLAW_CONTROL)
    assert cdp_engine.configured_port() == 9337


def test_main_exits_zero_when_disabled_and_not_when_enabled(sandbox, caplog):
    from panel.config_store import BROWSERCLAW_CONTROL, save_fields

    import main as nexus_main

    control = str(BROWSERCLAW_CONTROL)
    # loop=False is load-bearing: with loop=True an enabled run is *supposed* to
    # never return, which would hang the suite instead of failing it.
    save_fields({"runtime.enabled": False, "runtime.loop": False})
    with caplog.at_level("INFO"):
        assert nexus_main.main(["--control", control]) == 0
    assert "runtime.enabled is false" in caplog.text

    # Enabling must let the run past the guard. Point the sandbox at a CDP port
    # nothing is listening on so the run fails fast and deterministically: the
    # previous version of this test assumed an enabled run could never succeed,
    # which is only true while the operator's own Chrome is closed. With Chrome
    # live on 9222 it really did drive a cycle, which is both a slow test and a
    # real publishing attempt. The guard is what's under test, not the browser.
    save_fields({
        "runtime.enabled": True,
        "runtime.loop": False,
        "browser.port": 59999,
    })
    caplog.clear()
    with caplog.at_level("INFO"):
        result = nexus_main.main(["--control", control])
    assert "runtime.enabled is false" not in caplog.text, (
        "the master switch must stop gating an explicitly enabled run"
    )
    assert result != 0, "no CDP endpoint on 59999, so the cycle cannot succeed"


# ------------------------------------------------------------------ persona


def test_panel_persona_path_is_the_file_main_reads():
    from panel.config_store import PERSONA_FILE

    assert Path(PERSONA_FILE).resolve() == REAL_PERSONA.resolve()


def test_persona_save_is_seen_by_main_and_restored():
    from panel.config_store import save_fields

    import main as nexus_main

    backup = REAL_PERSONA.read_text(encoding="utf-8-sig")
    try:
        save_fields({
            "persona.role": "Panel Test Role",
            "persona.objective": "Verify the panel writes persona correctly",
        })
        role, objective = nexus_main.load_role_identity()
        assert role == "Panel Test Role"
        assert objective.startswith("Verify")
    finally:
        REAL_PERSONA.write_text(backup, encoding="utf-8")
    assert read(REAL_PERSONA) == json.loads(backup)


def test_persona_objective_overrides_strategy():
    """persona must win for BOTH fields, or a persona objective is inert."""
    from panel.config_store import save_fields

    import main as nexus_main

    strategy = read(BASE / "config/strategy.json")
    strategy_objective = strategy["agent_directives"]["objective"]
    backup = REAL_PERSONA.read_text(encoding="utf-8-sig")
    try:
        save_fields({"persona.objective": "A distinctive objective"})
        _, objective = nexus_main.load_role_identity()
        assert objective == "A distinctive objective"
        assert objective != strategy_objective
    finally:
        REAL_PERSONA.write_text(backup, encoding="utf-8")


# ------------------------------------------------------------------- skills


def test_skill_toggle_writes_the_lever_runtime_reads(sandbox):
    from agent.role_manager import RoleManager
    from panel.config_store import DEFAULT_CONFIG, role_skills, set_role_skills

    set_role_skills("seo_specialist", ["research_content_topics"])
    assert read(DEFAULT_CONFIG)["roles"]["seo_specialist"]["available_skills"] == [
        "research_content_topics"
    ]
    assert RoleManager(DEFAULT_CONFIG).load("seo_specialist")["available_skills"] == [
        "research_content_topics"
    ]
    assert role_skills("seo_specialist") == ["research_content_topics"]


def test_unchecking_every_skill_persists_as_no_skills(sandbox):
    """Regression: role_skills() tested truthiness, so [] fell back to defaults."""
    from agent.role_manager import RoleManager
    from panel.config_store import DEFAULT_CONFIG, role_skills, set_role_skills

    assert role_skills("seo_specialist"), "precondition: defaults are non-empty"
    set_role_skills("seo_specialist", [])
    assert role_skills("seo_specialist") == []
    assert RoleManager(DEFAULT_CONFIG).load("seo_specialist")["available_skills"] == []


def test_unknown_skill_id_is_rejected(sandbox):
    from panel.config_store import ConfigError, set_role_skills

    with pytest.raises(ConfigError):
        set_role_skills("seo_specialist", ["not_a_real_skill"])


# --------------------------------------------------------------------- role


def test_role_save_rejects_keys_role_manager_never_reads(sandbox):
    from panel.config_store import ConfigError, save_role

    with pytest.raises(ConfigError) as exc:
        save_role("seo_specialist", {"not_a_real_key": 1})
    assert "does not read" in str(exc.value)


def test_role_fields_round_trip_through_role_manager(sandbox):
    from agent.role_manager import RoleManager
    from panel.config_store import DEFAULT_CONFIG, save_role

    save_role("seo_specialist", {"description": "Made by the panel"})
    assert RoleManager(DEFAULT_CONFIG).load("seo_specialist")["description"] == "Made by the panel"


def test_make_default_is_accepted_and_sets_default_role(sandbox):
    """Regression: make_default was popped after the unknown-key check."""
    from panel.config_store import DEFAULT_CONFIG, save_role

    save_role("seo_specialist", {"make_default": True})
    assert read(DEFAULT_CONFIG)["default_role"] == "SEO SPECIALIST"


def test_make_default_still_validates_the_rest_of_the_patch(sandbox):
    from panel.config_store import ConfigError, save_role

    with pytest.raises(ConfigError):
        save_role("seo_specialist", {"make_default": True, "bogus": 1})


def test_custom_role_can_be_created_and_loads(sandbox):
    from agent.role_manager import RoleManager
    from panel.config_store import DEFAULT_CONFIG, read_roles, save_role

    save_role("guest_post_seller", {
        "description": "Sells guest posts",
        "responsibilities": ["prospecting", "outreach"],
    })
    assert "guest_post_seller" in [r["role_id"] for r in read_roles()["roles"]]
    loaded = RoleManager(DEFAULT_CONFIG).load("guest_post_seller")
    assert loaded["description"] == "Sells guest posts"
    assert loaded["responsibilities"] == ["prospecting", "outreach"]


def test_role_key_slug_matches_role_manager_normalization():
    """The UI derives the key from the name; it must agree with RoleManager."""
    from panel.config_store import slugify_role

    assert slugify_role("Guest Post Seller") == "guest_post_seller"
    # RoleManager lowercases and turns spaces into underscores.
    assert slugify_role("SEO Specialist") == "seo_specialist"


# ------------------------------------------------------------------ the UI


def _ui_script():
    html = (BASE / "panel" / "static" / "index.html").read_text(encoding="utf-8")
    blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(blocks) == 1, "expected exactly one inline script block"
    return blocks[0]


NODE = shutil.which("node")

requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def test_ui_script_has_valid_javascript(tmp_path):
    """The UI is one inline script; a syntax error means a blank page."""
    if NODE is None:
        pytest.skip("node is not installed")
    script = tmp_path / "panel_ui.js"
    script.write_text(_ui_script(), encoding="utf-8")
    result = subprocess.run([NODE, "--check", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_ui_slug_matches_backend_slug():
    """A key the UI invents that RoleManager cannot match is a dead role."""
    if NODE is None:
        pytest.skip("node is not installed")
    from panel.config_store import slugify_role

    names = [
        "Guest Post Seller", "SEO Specialist", "  Trading Researcher  ",
        "Social Media Manager", "Data Engineer", "Role", "A B C",
        "Ünïcödé Röle", "123 Numeric", "--weird--", "Multiple   Spaces",
    ]
    snippet = _ui_script()
    match = re.search(r"function slugifyRole\(name\) \{(.*?)\n\}", snippet, re.S)
    assert match, "slugifyRole disappeared from the UI"
    harness = "const fn = (name) => {" + match.group(1) + "\n};\n"
    harness += "const names = " + json.dumps(names) + ";\n"
    harness += "process.stdout.write(JSON.stringify(names.map(n => [n, fn(n)])));"

    script = Path(tempfile.gettempdir()) / "nexus_slug_check.js"
    script.write_text(harness, encoding="utf-8")
    try:
        result = subprocess.run([NODE, str(script)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        pairs = json.loads(result.stdout)
    finally:
        script.unlink(missing_ok=True)

    mismatches = [(n, got, slugify_role(n)) for n, got in pairs if got != slugify_role(n)]
    assert not mismatches, mismatches


# ------------------------------------------------------------------ runtime


def test_runtime_report_is_real_and_honest(sandbox, monkeypatch):
    from browser import cdp_engine
    from panel import config_store as cs

    # cdp_engine keeps its own module-level path to the control file; in
    # production both point at the same file, so point it at the sandbox too.
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", sandbox / "browserclaw_control.json")
    cs.save_fields({"browser.port": 9338})
    report = cs.runtime_report()

    assert "ok" in report["cdp"]
    assert report["cdp"]["port"] == 9338
    assert "tasks" in report
    assert set(report["banner"]) == {"today", "cycle", "default"}
    assert report["control"]["browser.port"] == 9338


def test_cdp_probe_reports_down_as_down_not_as_zero_targets(sandbox, monkeypatch):
    """Regression: the probe used list_page_targets(), which swallows the
    connection error and returns [], so a dead browser looked like a healthy
    one with no tabs."""
    from browser import cdp_engine
    from panel import config_store as cs

    # Port 1 is reserved and never has Chrome on it.
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", sandbox / "browserclaw_control.json")
    cs.save_fields({"browser.port": 1})
    cdp = cs.runtime_report()["cdp"]

    assert cdp["ok"] is False, cdp
    assert cdp["port"] == 1
    assert "no Chrome debugger" in cdp["error"]
    assert cdp.get("targets") is None
    assert "remote-debugging-port" in cdp["hint"]


# --------------------------------------------------------------------- HTTP


class PanelClient:
    def __init__(self, port):
        self.root = f"http://127.0.0.1:{port}"

    def get(self, path, host=None):
        req = urllib.request.Request(self.root + path)
        if host:
            req.add_header("Host", host)
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read()

    def post(self, path, payload, host=None, origin=None):
        req = urllib.request.Request(
            self.root + path,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        if host:
            req.add_header("Host", host)
        if origin:
            req.add_header("Origin", origin)
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())


@pytest.fixture()
def client(sandbox, monkeypatch):
    """A real socket server bound to localhost, serving the sandbox copy."""
    from panel import config_store as cs
    from panel import server

    monkeypatch.setattr(server, "config_store", cs)
    port = 8791
    httpd = server.ThreadingHTTPServer(("127.0.0.1", port), server.PanelHandler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield PanelClient(port)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_page_is_self_contained(client):
    status, body = client.get("/")
    html = body.decode("utf-8")
    assert status == 200
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "BrowserClaw Control Panel" in html
    for section in ("CONFIG", "USER PERSONA", "ROLE / SKILLS", "SETTINGS"):
        assert section in html
    # No asset may be fetched from another origin: this must work offline on a
    # 4 GB machine. Check the attributes themselves, not the prose, which
    # mentions "no cdn." in a comment.
    external = re.findall(r'(?:src|href)\s*=\s*["\']([^"\']+)["\']', html, re.I)
    assert external == [], external
    assert "//cdn" not in html.lower()
    for host in ("unpkg", "googleapis", "jsdelivr", "cdnjs"):
        assert host not in html.lower()


def test_state_endpoint_returns_real_data(client):
    _, body = client.get("/api/state")
    state = json.loads(body)
    assert len(state["fields"]) >= 35
    assert len(state["roles"]["roles"]) == 6
    assert len(state["skills"]) == 14
    assert state["values"]["browser.port"] == 9222
    assert len(state["sections"]) == 4


def test_runtime_endpoint_probes_the_machine(client):
    _, body = client.get("/api/runtime")
    runtime = json.loads(body)["runtime"]
    assert "ok" in runtime["cdp"]
    assert "tasks" in runtime


def test_http_save_lands_on_disk_and_is_visible_to_main(client):
    from panel.config_store import BROWSERCLAW_CONTROL

    import main as nexus_main

    status, res = client.post("/api/config", {"values": {
        "browser.port": 9444,
        "runtime.tick_seconds": 90,
        "runtime.enabled": False,
        "social_settings.dry_run": True,
    }})
    assert status == 200 and res["ok"] is True
    assert read(BROWSERCLAW_CONTROL)["browser"]["port"] == 9444

    ctl = nexus_main.load_control(str(BROWSERCLAW_CONTROL))
    assert ctl["browser"]["port"] == 9444
    assert ctl["runtime"]["enabled"] is False

    _, body = client.get("/api/state")
    assert json.loads(body)["values"]["browser.port"] == 9444


def test_http_rejection_leaves_the_file_untouched(client):
    from panel.config_store import BROWSERCLAW_CONTROL

    before = Path(BROWSERCLAW_CONTROL).read_text(encoding="utf-8")
    with pytest.raises(urllib.error.HTTPError) as exc:
        client.post("/api/config", {"values": {"browser.port": 0}})
    assert exc.value.code == 400
    assert "CDP debugger port" in json.loads(exc.value.read())["error"]
    assert Path(BROWSERCLAW_CONTROL).read_text(encoding="utf-8") == before


def test_role_skill_and_role_create_over_http(client):
    from agent.role_manager import RoleManager
    from panel.config_store import DEFAULT_CONFIG

    client.post("/api/role-skills", {
        "role_key": "seo_specialist",
        "skill_ids": ["research_content_topics", "generate_social_report"],
    })
    assert RoleManager(DEFAULT_CONFIG).load("seo_specialist")["available_skills"] == [
        "generate_social_report", "research_content_topics",
    ]

    status, _ = client.post("/api/role", {
        "role_key": "guest_post_seller",
        "patch": {"description": "Sells guest posts"},
    })
    assert status == 200
    _, body = client.get("/api/state")
    assert "guest_post_seller" in [r["role_id"] for r in json.loads(body)["roles"]["roles"]]

    with pytest.raises(urllib.error.HTTPError) as exc:
        client.post("/api/role", {"role_key": "x", "patch": {"bogus_key": 1}})
    assert exc.value.code == 400


def test_file_endpoint_proves_the_save_landed(client):
    _, body = client.get("/api/file?name=browserclaw_control")
    payload = json.loads(body)
    assert payload["ok"] is True
    assert "runtime" in payload["content"]
    with pytest.raises(urllib.error.HTTPError) as exc:
        client.get("/api/file?name=nope")
    assert exc.value.code == 400


def test_foreign_host_and_origin_are_refused(client):
    with pytest.raises(urllib.error.HTTPError) as exc:
        client.get("/", host="evil.example.com")
    assert exc.value.code == 403

    with pytest.raises(urllib.error.HTTPError) as exc:
        client.post("/api/config", {"values": {"runtime.tick_seconds": 30}},
                    origin="http://evil.example.com")
    assert exc.value.code == 403


def test_unknown_route_404s(client):
    with pytest.raises(urllib.error.HTTPError) as exc:
        client.get("/api/nope")
    assert exc.value.code == 404


def test_panel_added_no_web_framework_dependency():
    requirements = (BASE / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("flask", "fastapi", "uvicorn", "django", "tornado", "aiohttp"):
        assert pkg not in requirements
