"""Autopilot module exports — each module exposes a constructor callable."""

from ._modules import (LocalReposManager, SkillMissionModule,
                       SocialMediaAutopilot, TradingMt5Watchdog)

MODULE_FACTORIES = {
    "social_media_autopilot": SocialMediaAutopilot,
    "trading_mt5_watchdog": TradingMt5Watchdog,
    "local_repos_manager": LocalReposManager,
    "skill_mission_runner": SkillMissionModule,
}

__all__ = ["MODULE_FACTORIES", "SocialMediaAutopilot", "LocalReposManager",
           "TradingMt5Watchdog", "SkillMissionModule"]
