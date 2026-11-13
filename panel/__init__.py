"""BrowserClaw localhost Control Panel.

A dependency-free configuration front end for the existing BrowserClaw codebase.

This package deliberately owns *nothing* about BrowserClaw behaviour. It reads and
writes the same configuration files the real agent already consumes, so a change
made here changes what `python main.py` does. No simulation, no shadow config.

Layout:
    panel/config_store.py  typed field schema + real-file read/write
    panel/server.py        stdlib HTTP server and JSON API
    panel/static/          the single-page UI (no build step, no CDN)
"""

__all__ = ["config_store", "server"]
