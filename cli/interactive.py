"""Bare-invocation interactive menu.

Simple numbered menus keep this dependency-free and usable over SSH/Termux,
where arrow-key prompts and rich TUIs are unreliable.
"""

from __future__ import annotations

from typing import List, Tuple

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


def run(default_argv: Tuple[str, ...] = ()) -> int:
    """Prompt repeatedly until the operator exits."""
    from cli.app import run_command

    _print_menu()
    while True:
        try:
            choice = input("\nbrowserclaw> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return 0
        if not choice:
            continue
        if choice in ("/q", "q", "quit", "exit"):
            return 0
        if choice == "/help" or choice.lower() == "help":
            run_command(("/help",))
            _print_menu()
            continue
        selected = next((cmd for key, _, cmd in MENU if key == choice), None)
        if selected == "_exit":
            return 0
        if selected == "_skill_run":
            skill_id = input("skill id (e.g. gmaps.search): ").strip()
            prompt = input("prompt / query: ").strip()
            if not skill_id:
                print("No skill id entered.")
                continue
            run_command(("/skill", "run", skill_id, "--prompt", prompt))
        elif selected:
            run_command(tuple(default_argv) if default_argv else _as_argv(selected))
        else:
            run_command(_as_argv(choice))
        _print_menu()


def _as_argv(text: str) -> Tuple[str, ...]:
    parts = text.split()
    if parts and not parts[0].startswith(("/", "-")):
        parts[0] = "/" + parts[0]
    return tuple(parts)
