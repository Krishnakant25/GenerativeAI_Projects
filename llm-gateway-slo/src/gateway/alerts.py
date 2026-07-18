"""Operational alerting (ARCHITECTURE.md control plane).

Fires on budget burn (a key crossing 80% of a limit) and circuit-breaker opens. The default
:class:`LoggingAlerter` writes to the log — always safe, no external dependency. A
:class:`TelegramAlerter` delivers to a chat when a bot token is configured; delivery is
best-effort and never raises into the request path.
"""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger("gateway.alerts")


class Alerter:
    async def budget_warning(self, key_name: str, dimension: str) -> None:  # pragma: no cover
        ...

    async def breaker_opened(self, provider: str) -> None:  # pragma: no cover
        ...

    async def spend_anomaly(  # pragma: no cover
        self, key_name: str, today_usd: float, baseline_usd: float
    ) -> None:
        ...


class LoggingAlerter(Alerter):
    async def budget_warning(self, key_name: str, dimension: str) -> None:
        logger.warning("budget 80%%: key=%s dimension=%s", key_name, dimension)

    async def breaker_opened(self, provider: str) -> None:
        logger.warning("circuit breaker opened: provider=%s", provider)

    async def spend_anomaly(self, key_name: str, today_usd: float, baseline_usd: float) -> None:
        logger.warning(
            "spend anomaly: key=%s today=$%.4f baseline=$%.4f/day",
            key_name, today_usd, baseline_usd,
        )


class TelegramAlerter(Alerter):
    """Best-effort Telegram delivery; falls back to logging on any failure."""

    def __init__(self, bot_token: str, chat_id: str):
        self._url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        self._chat_id = chat_id
        self._fallback = LoggingAlerter()

    async def _send(self, text: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(self._url, json={"chat_id": self._chat_id, "text": text})
        except httpx.HTTPError as exc:
            logger.warning("telegram alert failed (%s); message: %s", exc, text)

    async def budget_warning(self, key_name: str, dimension: str) -> None:
        await self._fallback.budget_warning(key_name, dimension)
        await self._send(f"⚠️ budget 80%: key={key_name} dimension={dimension}")

    async def breaker_opened(self, provider: str) -> None:
        await self._fallback.breaker_opened(provider)
        await self._send(f"🔴 circuit breaker opened: provider={provider}")

    async def spend_anomaly(self, key_name: str, today_usd: float, baseline_usd: float) -> None:
        await self._fallback.spend_anomaly(key_name, today_usd, baseline_usd)
        await self._send(
            f"💸 spend anomaly: key={key_name} today=${today_usd:.4f} "
            f"(baseline ${baseline_usd:.4f}/day) — runaway loop?"
        )


def build_alerter(env: dict[str, str]) -> Alerter:
    """Telegram if TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID are set, else logging."""
    token = env.get("TELEGRAM_BOT_TOKEN")
    chat = env.get("TELEGRAM_CHAT_ID")
    if token and chat:
        return TelegramAlerter(token, chat)
    return LoggingAlerter()
