"""BrowserClaw localhost Control Panel / web dashboard.

A dependency-free configuration front end built on the stdlib ``http.server``.
It owns nothing about BrowserClaw behaviour: it reads and writes the same config
files the runtime consumes, so a change made here changes what the CLI and the
cycle runner do. No simulation, no shadow config.

Layout:
    web/config_store.py  typed field schema + real-file read/write
    web/server.py        stdlib HTTP server and JSON API
    web/static/          the single-page UI (no build step, no CDN)

The old ``panel`` package is kept only as a compatibility namespace; canonical
imports should use ``web``.
"""

__all__ = ["config_store", "server"]
