"""Thin browser adapter contracts for website-independent skills."""

from typing import Any, Protocol


class BrowserAdapter(Protocol):
    def launch(self) -> bool:
        ...

    def is_running(self) -> bool:
        ...

    def get(self, url: str) -> dict[str, Any]:
        ...


class SeleniumAdapter:
    """Delegate browser lifecycle and navigation to the existing ChromeManager."""

    def __init__(self, manager=None):
        if manager is None:
            from browser.chrome_manager import ChromeManager
            manager = ChromeManager()
        self.manager = manager

    def launch(self) -> bool:
        return self.manager.launch()

    def is_running(self) -> bool:
        return self.manager.is_running()

    def get(self, url: str) -> dict[str, Any]:
        return self.manager.get(url)


class PlaywrightAdapter:
    """Reserved compatibility surface; Selenium remains the primary browser."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Playwright is not enabled; use SeleniumAdapter")