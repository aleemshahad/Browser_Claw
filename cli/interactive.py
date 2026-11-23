"""Bare-invocation interactive menu.

Simple numbered menus keep this dependency-free and usable over SSH/Termux,
where arrow-key prompts and rich TUIs are unreliable.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

MENU: List[Tuple[str, str, str]] = [
    ("1", "Run one automation cycle", "run"),
    ("2", "Check session / environment", "status"),
    ("3", "List available skills", "skill list"),
    ("4", "Run a skill by id", "_skill_run"),
    ("5", "Model status and configuration", "model status"),
    ("6", "Open the web dashboard", "panel"),
    ("7", "Exit", "_exit"),
]


def _print_menu() -> None:
    print("\nBrowserClaw")
    print("----------------------------------------")
    for key, label, _ in MENU:
        print(f"  {key}. {label}")
    print("----------------------------------------")
    print("Tip: type any natural-language prompt, or '/help' for slash commands.")


def _ask(prompt: str) -> Optional[str]:
    """Read one line; None means EOF/Ctrl+C, an empty string means blank line."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _dispatch(text: str, default_argv: Tuple[str, ...] = ()) -> int:
    """Route a menu choice without ever exiting the whole CLI on bad input."""
    from cli import app
    from cli.natural_language import parse

    parts = text.split()
    if default_argv:
        argv = tuple(default_argv)
    elif parts and parts[0].startswith(("/", "-")):
        argv = tuple(parts)
    elif parts and parts[0].lower() in app.KNOWN_COMMANDS | {"q", "quit", "exit"}:
        argv = tuple(parts)
    else:
        intent = parse(text)
        if intent is None:
            print(f"Could not understand: {text}")
            print("Try '/help' for the command list.")
            return 2
        print(f"Understood: {intent.explanation}")
        argv = (intent.command,) + tuple(intent.args)
    try:
        return int(app.run_command(argv) or 0)
    except SystemExit as exc:
        print(f"Command exited with status {exc.code}")
        return int(exc.code or 0)
    except Exception as exc:
        print(f"Command failed: {exc}")
        return 1


def run(default_argv: Tuple[str, ...] = ()) -> int:
    """Prompt repeatedly until the operator exits."""
    _print_menu()
    while True:
        choice = _ask("\nbrowserclaw> ")
        if choice is None:
            print("bye")
            return 0
        if not choice:
            continue
        if choice in ("/q", "q", "quit", "exit"):
            return 0
        if choice == "/help" or choice.lower() == "help":
            _dispatch(("/help",))
            _print_menu()
            continue
        selected = next((cmd for key, _, cmd in MENU if key == choice), None)
        if selected == "_exit":
            return 0
        if selected == "_skill_run":
            skill_id = _ask("skill id (e.g. gmaps.search): ")
            if skill_id is None:
                print("bye")
                return 0
            prompt = _ask("prompt / query: ") or ""
            if not skill_id:
                print("No skill id entered.")
                continue
            _dispatch(("/skill", "run", skill_id, "--prompt", prompt))
        else:
            _dispatch(selected or choice, default_argv)
        _print_menu()


def _as_argv(text: str) -> Tuple[str, ...]:
    """Compatibility helper: free-form text stays free-form (no synthetic '/')."""
    return tuple(text.split())
