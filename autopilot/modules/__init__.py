"""Autopilot module exports — each module exposes a constructor callable."""

from ._modules import LocalReposManager, SocialMediaAutopilot, TradingMt5Watchdog

MODULE_FACTORIES = {
    "social_media_autopilot": SocialMediaAutopilot,
    "trading_mt5_watchdog": TradingMt5Watchdog,
    "local_repos_manager": LocalReposManager,
}

__all__ = ["MODULE_FACTORIES", "SocialMediaAutopilot", "LocalReposManager", "TradingMt5Watchdog"]
