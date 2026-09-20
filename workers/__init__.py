"""Workers package — low-ram, lazy-import automation primitives."""

from .desktop_vision_worker import DesktopVisionWorker
from .system_os_worker import SystemOSWorker
from .alert_bridge import AlertBridge

__all__ = ["DesktopVisionWorker", "SystemOSWorker", "AlertBridge"]
