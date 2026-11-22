"""Compatibility namespace for the Control Panel (canonical package: web)."""

import sys

from web import config_store as _config_store
from web import server as _server

sys.modules[__name__ + ".config_store"] = _config_store
sys.modules[__name__ + ".server"] = _server

__all__ = ["config_store", "server"]
