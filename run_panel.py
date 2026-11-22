"""Launcher for the BrowserClaw localhost Control Panel (web dashboard).

Run with no arguments::

    python run_panel.py

Then open http://127.0.0.1:8770/

This starts only the dashboard. It does not start automation: the panel edits
the real config files that the CLI and the cycle runner read. Keeping the two
separate means settings can be inspected and changed safely while no browser
session is live.

Preferred entry points:

    browserclaw /panel          # CLI command (opens the same dashboard)
    python run_panel.py         # direct launcher, kept for compatibility

Flags are optional: --host, --port, --no-browser.
"""

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from web.server import serve  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_panel.py",
        description="BrowserClaw localhost Control Panel",
    )
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (default: 127.0.0.1, localhost only)")
    parser.add_argument("--port", type=int, default=8770,
                        help="port (default: 8770)")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser tab automatically")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    if not args.no_browser:
        url = f"http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}/"
        try:
            webbrowser.open(url)
        except Exception:
            pass  # headless box: the printed URL is enough

    try:
        serve(host=args.host, port=args.port)
    except OSError as exc:
        print(f"Could not bind {args.host}:{args.port} - {exc}", file=sys.stderr)
        print("Is another panel already running? Try: python run_panel.py --port 8771",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
