"""Alert bridge — Discord webhook and optional WhatsApp notifier."""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


class AlertBridge:
    """Send alert messages via Discord webhook and optionally WhatsApp."""

    def __init__(
        self,
        discord_webhook_url: Optional[str] = None,
        whatsapp_notifier: Optional[str] = None,
    ):
        self.discord_webhook_url = discord_webhook_url or os.getenv("DISCORD_WEBHOOK_URL", "")
        self.whatsapp_notifier = whatsapp_notifier

    def _import_requests(self):
        import requests
        return requests

    # ------------------------------------------------------------------
    # Discord
    # ------------------------------------------------------------------

    def send_discord(self, content: str, embed: Optional[dict] = None) -> bool:
        if not self.discord_webhook_url:
            logger.info("send_discord: no webhook URL configured, skipping")
            return False
        try:
            req = self._import_requests()
            truncated = content[:1900]
            payload: dict = {"content": truncated}
            if embed:
                payload["embeds"] = [embed]
            resp = req.post(
                self.discord_webhook_url,
                json=payload,
                timeout=8.0,
            )
            if resp.status_code not in (200, 204):
                logger.warning("Discord POST returned %d: %s", resp.status_code, resp.text[:200])
                return False
            return True
        except Exception as exc:
            logger.error("send_discord failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # WhatsApp (lightweight — expects a callable or URL template)
    # ------------------------------------------------------------------

    def _send_whatsapp(self, message: str) -> bool:
        if not self.whatsapp_notifier:
            return False
        try:
            if callable(self.whatsapp_notifier):
                self.whatsapp_notifier(message)
                return True
            # Fallback: print for manual review
            logger.info("WhatsApp notifier (raw): %s", message)
            return True
        except Exception as exc:
            logger.error("whatsapp send failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Escalation helper
    # ------------------------------------------------------------------

    def escalate(
        self,
        title: str,
        summary: str,
        snapshot_path: Optional[str] = None,
        mode: str = "UNKNOWN",
        retry_count: int = 0,
    ) -> bool:
        try:
            lines = [f"**[{mode.upper()}] {title}**", "", f"> {summary}"]
            if snapshot_path:
                lines.append(f"\nSnapshot: `{snapshot_path}`")
            if retry_count > 0:
                lines.append(f"\nRetries: {retry_count}")
            content = "\n".join(lines)
            ok = self.send_discord(content)
            if self.whatsapp_notifier:
                self._send_whatsapp(content)
            return ok
        except Exception as exc:
            logger.error("escalate failed: %s", exc)
            return False
