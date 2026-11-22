"""Allow `python -m cli` as an alternative entry point."""

from cli.app import main

if __name__ == "__main__":
    raise SystemExit(main())
