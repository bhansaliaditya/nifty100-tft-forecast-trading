"""Telegram alerts. Missing tokens turn every send into a no-op."""

from __future__ import annotations

import logging
import os
from typing import Any

import requests

logger = logging.getLogger("trading.alerts.telegram")


def send_alert(config: dict[str, Any], text: str) -> bool:
    """Send `text` when Telegram is enabled and the bot token and chat id exist."""
    settings = config.get("alerts", {}).get("telegram", {})
    if not settings.get("enabled"):
        return False
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        logger.info("Telegram is enabled but .env has no bot token or chat id")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        response = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=15)
    except requests.RequestException as exc:
        logger.warning("Telegram send failed: %s", exc)
        return False
    if response.status_code != 200:
        logger.warning("Telegram HTTP %s: %s", response.status_code, response.text[:200])
        return False
    return True
