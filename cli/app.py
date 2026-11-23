"""BrowserClaw CLI: slash commands, subcommands and natural-language prompts.

Examples::

    browserclaw                         # interactive menu
    browserclaw /facebook "Hello world"
    browserclaw linkedin --prompt "Launch day"
    browserclaw /gmaps "dentists in London"
    browserclaw /model status
    browserclaw "find on google maps: cafes in Lahore"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core import environment
from core.model_router import ModelNotConfigured, router
from skills import loader

logger = logging.getLogger("BrowserClaw.cli")

BASE = Path(__file__).resolve().parents[1]
CONTROL_FILE = BASE / "browserclaw_control.json"

SLASH_COMMANDS: Dict[str, str] = {
    "/facebook": "facebook", "/fb": "facebook",
    "/linkedin": "linkedin", "/li": "linkedin",
    "/x": "x", "/twitter": "x",
    "/gmaps": "gmaps", "/maps": "gmaps",
    "/gemini": "gemini",
    "/model": "model", "/models": "model",
    "/skill": "skill", "/skills": "skill",
    "/status": "status", "/env": "status",
    "/panel": "panel", "/dashboard": "panel",
    "/run": "run", "/cycle": "run",
    "/check": "check",
    "/approve": "approve", "/kill-switch": "kill-switch",
    "/release-kill-switch": "release-kill-switch", "/rearm": "rearm",
    "/help": "help",
}

PLATFORM_COMMANDS = ("facebook", "linkedin", "x", "gmaps", "gemini")
KNOWN_COMMANDS = set(SLASH_COMMANDS.values()) | {"run", "cycle", "help"} | set(PLATFORM_COMMANDS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="browserclaw",
        description="BrowserClaw CLI (slash commands, subcommands, natural language)",
    )
    sub = parser.add_subparsers(dest="command")

    for platform in PLATFORM_COMMANDS:
        item = sub.add_parser(platform, help=f"Run the {platform} playbook")
        item.add_argument("text", nargs="*", help="prompt or query words")
        item.add_argument("--prompt", default="", help="prompt / query text")
        item.add_argument("--dry-run", action="store_true")
        item.add_argument("--live", action="store_true",
                          help="allow the configured policy to publish")
        item.add_argument("--image", default="", help="local artwork path")
        item.add_argument("--no-launch", action="store_true",
                          help="never launch a desktop browser; attach/remote only")

    run_cmd = sub.add_parser("run", aliases=["cycle"], help="run the configured cycle")
    run_cmd.add_argument("--control", default=str(CONTROL_FILE))
    run_cmd.add_argument("--loop", action="store_true")
    run_cmd.add_argument("--dry-run", action="store_true")
    run_cmd.add_argument("--prompt", default="", help="optional caption for this run")

    model = sub.add_parser("model", help="model router configuration")
    model.add_argument("action", nargs="?", default="status",
                       choices=("status", "list", "set", "check", "prompt"))
    model.add_argument("kind", nargs="?", default="",
                       help="text or image (for set/check/prompt)")
    model.add_argument("provider", nargs="?", default="",
                       help="ollama, gemini, groq, openai_compatible, ...")
    model.add_argument("--model", default="", help="model name")
    model.add_argument("--api-key-env", default="", help="env var holding the API key")
    model.add_argument("--base-url", default="", help="provider base URL")

    skill = sub.add_parser("skill", help="list and run playbooks")
    skill.add_argument("action", nargs="?", default="list",
                       choices=("list", "run", "info", "add", "reload"))
    skill.add_argument("skill_id", nargs="?", default="")
    skill.add_argument("--prompt", default="")
    skill.add_argument("--dry-run", action="store_true")
    skill.add_argument("--live", action="store_true",
                       help="allow a published post (default: dry run)")
    skill.add_argument("--from", dest="from_path", default="",
                       help="source JSON/python file for 'skill add'")

    sub.add_parser("status", help="environment, CDP, models and skills")
    sub.add_parser("panel", help="start the localhost web dashboard")
    sub.add_parser("check", help="validate configuration; no browser touched")
    sub.add_parser("help", help="show all commands")

    approve = sub.add_parser("approve", help="approve one consequential step")
    approve.add_argument("action_name", nargs="?", default="POST")
    approve.add_argument("--step", type=int, default=None)
    approve.add_argument("--approver", default="operator")
    approve.add_argument("--target", default="",
                         help="target platform the approval is bound to")
    approve.add_argument("--content-hash", default="",
                         help="fingerprint printed with the NEEDS_APPROVAL warning")
    approve.add_argument("--ttl", type=float, default=0.0,
                         help="optional approval lifetime in seconds")

    sub.add_parser("kill-switch", help="stop all consequential actions")
    sub.add_parser("release-kill-switch", help="lift the kill switch")
    sub.add_parser("rearm", help="re-arm a latched circuit breaker")
    return parser


def _normalize(raw: Sequence[str]) -> List[str]:
    args = list(raw)
    if not args:
        return args
    first = args[0]
    if first.startswith("/"):
        canonical = SLASH_COMMANDS.get(first.lower())
        if not canonical:
            print(f"Unknown slash command: {first}")
            print("Run 'browserclaw /help' for the command list.")
            raise SystemExit(2)
        return [canonical] + args[1:]
    alias = {
        "fb": "facebook", "twitter": "x", "maps": "gmaps",
        "dashboard": "panel", "ls": "skill", "session": "status",
        "cycle": "run",
    }.get(first.lower(), first.lower())
    return [alias] + args[1:]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point. Bare invocation opens the interactive menu."""
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    raw = list(argv) if argv is not None else sys.argv[1:]
    if not raw:
        from cli.interactive import run as interactive_run
        return interactive_run()
    normalized = _normalize(raw)
    if normalized[0] not in KNOWN_COMMANDS and not normalized[0].startswith("-"):
        from cli.natural_language import parse as parse_natural
        intent = parse_natural(" ".join(raw))
        if intent is None:
            print(f"Could not understand: {' '.join(raw)}")
            print("Try: browserclaw /facebook \"hello\"  or  browserclaw /help")
            return 2
        print(f"Understood: {intent.explanation}")
        normalized = [intent.command] + list(intent.args)
    try:
        args = build_parser().parse_args(normalized)
    except SystemExit as exc:
        return int(exc.code or 0)
    return run_command(tuple(normalized), args=args)


def run_command(argv: Sequence[str], *, args: Optional[argparse.Namespace] = None):
    """Run one command; accepts raw argv so the interactive menu can reuse it."""
    normalized = _normalize(argv)
    parsed = args or build_parser().parse_args(normalized)
    command = parsed.command or "status"
    if command == "help":
        build_parser().print_help()
        _print_slash_help()
        return 0
    if command in PLATFORM_COMMANDS:
        return _run_platform(parsed)
    if command in ("run", "cycle"):
        return _run_cycle(parsed)
    if command == "model":
        return _run_model(parsed)
    if command == "skill":
        return _run_skill(parsed)
    if command == "status":
        return _show_status()
    if command == "panel":
        return _run_panel()
    if command == "check":
        from core import cycle
        return cycle.main(["--check", "--control", str(CONTROL_FILE)])
    if command == "approve":
        from core import cycle
        argv_flags = ["--approve", parsed.action_name]
        if parsed.step is not None:
            argv_flags += ["--step", str(parsed.step)]
        argv_flags += ["--approver", parsed.approver]
        if getattr(parsed, "target", ""):
            argv_flags += ["--target", parsed.target]
        if getattr(parsed, "content_hash", ""):
            argv_flags += ["--content-hash", parsed.content_hash]
        if getattr(parsed, "ttl", 0):
            argv_flags += ["--ttl", str(parsed.ttl)]
        return cycle.main(argv_flags)
    if command in ("kill-switch", "release-kill-switch", "rearm"):
        from core import cycle
        return cycle.main(["--" + command])
    print(f"Unhandled command: {command}")
    return 2


def _print_slash_help() -> None:
    print("\nSlash commands:")
    for slash, canonical in SLASH_COMMANDS.items():
        print(f"  {slash:<22} -> {canonical}")
    print("\nNatural language examples:")
    print('  browserclaw "post on linkedin: our new release is live"')
    print('  browserclaw "find on google maps: coffee shops in Lahore"')


def _control() -> Dict[str, Any]:
    try:
        return json.loads(CONTROL_FILE.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def _prompt_from_model(prompt_hint: str = "") -> Optional[str]:
    """Draft a caption through the router, with setup guidance on failure."""
    cfg = _control()
    persona: Dict[str, Any] = {}
    try:
        persona = json.loads((BASE / "config" / "persona.json").read_text(encoding="utf-8-sig"))
    except Exception:
        pass
    system = str(persona.get("objective", "Write concise, useful social copy."))
    prompt = prompt_hint or "Write one concise social post about automation and technical SEO."
    try:
        return router().complete_text(prompt, system=system).strip() or None
    except ModelNotConfigured as exc:
        print(str(exc))
        print(exc.guidance)
        if sys.stdin.isatty():
            typed = input("Or paste a caption now (blank to cancel): ").strip()
            return typed or None
        return None


def _ensure_session(parsed) -> bool:
    status = environment.ensure_session(
        launch_on_desktop=not getattr(parsed, "no_launch", False)
    )
    print(status.message)
    if not status.ok:
        print(status.guidance or "Point BrowserClaw at an existing CDP session.")
        return False
    return True


def _run_platform(parsed) -> int:
    platform = parsed.command
    skill_id = f"{platform}.post" if platform in ("facebook", "linkedin", "x") \
        else f"{platform}.search" if platform == "gmaps" else "gemini.draft"
    playbook = loader.load_playbooks().get(skill_id)
    if playbook is None:
        print(f"No playbook registered for {platform} ({skill_id}).")
        return 2

    prompt = " ".join(parsed.text or []).strip() or str(parsed.prompt or "").strip()
    if not prompt:
        prompt = _prompt_from_model() or ""
    if not prompt:
        print("No prompt available. Pass --prompt or configure a text model.")
        return 2

    if not _ensure_session(parsed):
        return 2

    from skills.executor import execute
    import asyncio

    control = _control()
    # One-shot CLI commands are dry by default; --live is the only opt-in.
    dry_run = bool(getattr(parsed, "dry_run", False)) or \
        not bool(getattr(parsed, "live", False))
    context: Dict[str, Any] = {
        "caption": prompt, "query": prompt, "prompt": prompt,
        "dry_run": dry_run,
    }
    if getattr(parsed, "image", ""):
        context["image_path"] = parsed.image
    try:
        result = asyncio.run(execute(playbook, context, ensure_session=False))
    except Exception as exc:
        print(f"Skill execution failed: {exc}")
        return 1
    print(f"[{playbook.skill_id}] {result['status']}: {result['message']}")
    for name, path in (result.get("artifacts") or {}).items():
        print(f"  artifact {name}: {path}")
    if result.get("guidance"):
        print(result["guidance"])
    return 0 if result.get("ok") else 2


def _run_cycle(parsed) -> int:
    from core import cycle

    control_path = Path(parsed.control)
    if parsed.dry_run or parsed.prompt:
        try:
            control = json.loads(control_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            print(f"Could not read control file: {exc}")
            return 2
        if parsed.dry_run:
            control.setdefault("social_settings", {})["dry_run"] = True
        if parsed.prompt:
            control["_cli_prompt"] = parsed.prompt
    temp_path: Optional[Path] = None
    if parsed.dry_run or parsed.prompt:
        # Private, unique file: no symlink clobber and no cross-run collisions.
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".json", delete=False)
        try:
            json.dump(control, handle, indent=2)
            handle.flush()
        finally:
            handle.close()
        temp_path = Path(handle.name)
        control_path = temp_path
    flags = ["--control", str(control_path)]
    if parsed.loop:
        # The control file is authoritative; --loop only documents intent here.
        print("--loop: set runtime.loop=true in browserclaw_control.json.")
    try:
        return cycle.main(flags)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _run_model(parsed) -> int:
    manager = router()
    action = parsed.action
    if action in ("status", "list", "check"):
        report = manager.status()
        for kind in ("text", "image"):
            data = report[kind]
            print(f"\n{kind.upper()} chain: {' -> '.join(data['order'])}")
            for entry in data["providers"]:
                state = "READY" if entry["available"] else "missing"
                print(f"  {entry['provider']:<22} {state:<8} {entry['detail']}")
            if data["guidance"]:
                print(data["guidance"])
        return 0
    if action == "prompt":
        print(manager.guidance(parsed.kind or "text"))
        print(manager.guidance("image"))
        return 0
    if action == "set":
        if not parsed.kind or not parsed.provider:
            print("Usage: browserclaw /model set text|image <provider> [--model NAME]")
            return 2
        if parsed.kind not in ("text", "image"):
            print("Kind must be 'text' or 'image'.")
            return 2
        try:
            manager.set_provider(parsed.kind, parsed.provider, model=parsed.model,
                                 api_key_env=parsed.api_key_env,
                                 base_url=parsed.base_url)
        except ValueError as exc:
            print(f"Invalid model configuration: {exc}")
            return 2
        print(f"Updated {parsed.kind} chain with {parsed.provider}.")
        return 0
    print(f"Unknown model action: {action}")
    return 2


def _run_skill(parsed) -> int:
    manager = loader.load_playbooks()
    action = parsed.action
    if action == "list":
        print(f"{'skill_id':<24} {'platform':<12} {'mode':<10} name")
        for playbook in sorted(manager.values(), key=lambda p: p.skill_id):
            print(f"{playbook.skill_id:<24} {playbook.platform:<12} "
                  f"{playbook.mode:<10} {playbook.name}")
        print(f"\nUser skill dir: {loader.user_skill_dir()}")
        return 0
    if action == "reload":
        print(f"Loaded {len(manager)} playbooks.")
        return 0
    if action == "add":
        target_dir = loader.user_skill_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        if not parsed.from_path:
            print(f"Copy a JSON playbook into {target_dir} or use --from PATH.")
            return 0
        source = Path(parsed.from_path).expanduser()
        if not source.is_file():
            print(f"Source file not found: {source}")
            return 2
        destination = target_dir / source.name
        shutil.copy2(source, destination)
        print(f"Installed skill file: {destination}")
        return 0
    playbook = manager.get(parsed.skill_id)
    if playbook is None:
        print(f"Unknown skill: {parsed.skill_id}")
        return 2
    if action == "info":
        print(json.dumps(playbook.to_dict(), indent=2))
        return 0
    if action == "run":
        prompt = parsed.prompt or _prompt_from_model() or ""
        if not prompt and "query" in playbook.inputs:
            print("A query/prompt is required for this skill.")
            return 2
        if not _ensure_session(parsed):
            return 2
        from skills.executor import execute
        import asyncio

        context = {
            "caption": prompt, "query": prompt, "prompt": prompt,
            "dry_run": bool(parsed.dry_run) or not bool(getattr(parsed, "live", False)),
        }
        try:
            result = asyncio.run(execute(playbook, context, ensure_session=False))
        except Exception as exc:
            print(f"Skill execution failed: {exc}")
            return 1
        print(f"[{playbook.skill_id}] {result['status']}: {result['message']}")
        for name, path in (result.get("artifacts") or {}).items():
            print(f"  artifact {name}: {path}")
        return 0 if result.get("ok") else 2
    return 2


def _show_status() -> int:
    state = environment.describe()
    env = state["environment"]
    cdp = state["cdp"]
    print("BrowserClaw status")
    print(f"  OS:              {env['system']}")
    print(f"  Termux:          {env['is_termux']}")
    print(f"  Desktop display: {env['has_display']}")
    print(f"  Session mode:    {state['session_mode']}")
    print(f"  Login policy:    {state['login_policy']}")
    from core.browser import redact_url
    print(f"  CDP endpoint:    {redact_url(cdp['url'])} (reachable={cdp['reachable']})")
    if cdp["browser"]:
        print(f"  Browser:         {cdp['browser']} | tabs={cdp['tabs']}")
    if state["guidance"]:
        print("\n" + state["guidance"])
    models = router().status()
    print(f"\nModels: text ready={models['text']['ready']} "
          f"image ready={models['image']['ready']}")
    if not models["text"]["ready"]:
        print(models["text"]["guidance"])
    print(f"Skills loaded: {len(loader.load_playbooks())}")
    return 0


def _run_panel() -> int:
    from web.server import serve

    info = environment.detect()
    try:
        port = int(os.environ.get("BROWSERCLAW_PANEL_PORT", "8770"))
        if not 1 <= port <= 65535:
            raise ValueError("port out of range")
    except (TypeError, ValueError):
        print("BROWSERCLAW_PANEL_PORT must be an integer between 1 and 65535.")
        return 2
    url = f"http://127.0.0.1:{port}/"
    print(f"BrowserClaw dashboard -> {url}")
    if info.can_launch_desktop_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    else:
        print("No local display: open the URL through an SSH tunnel if needed.")
    try:
        serve(host="127.0.0.1", port=port)
    except OSError as exc:
        print(f"Could not start dashboard: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
