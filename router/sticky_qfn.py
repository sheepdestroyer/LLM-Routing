"""Sticky session + slot-overflow + cooldown router for pooled LAN LLM traffic.

Splits pooled chat requests (``local-llm``) across x570 (``x570-llm``, primary up to
``LOCAL_LLM_PRIMARY_MAX_SLOTS`` concurrent requests) and GX10 (``gx10-llm``, overflow),
keeping multi-turn sessions pinned to one host via Valkey (``qfn:pin:chat:{session_id}``)
with bounded in-memory fallback.

Home Assistant Assist requests (``local-llm-hass``) default to GX10 (``gx10-llm-hass``)
and fail over strictly within the LAN to x570 (``x570-llm-hass``).
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

logger = logging.getLogger("sticky-qfn")

HOSTS: tuple[str, str] = ("x570", "gx10")
CHAT_POOL_MODELS: frozenset[str] = frozenset({"local-llm", "local-llm-x570", "local-llm-gx10"})
CHAT_POOL_FIXED_PRIMARY: dict[str, str] = {
    "local-llm-x570": "x570",
    "local-llm-gx10": "gx10",
}
HASS_POOL_MODEL = "local-llm-hass"

CHAT_TARGETS: dict[str, str] = {
    "x570": "x570-llm",
    "gx10": "gx10-llm",
}
HASS_TARGETS: dict[str, str] = {
    "gx10": "gx10-llm-hass",
    "x570": "x570-llm-hass",
}

_TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})
_ROUTE_REASONS: tuple[str, ...] = (
    "pinned",
    "primary",
    "overflow",
    "failover_cooldown",
    "failover",
    "hass_primary",
    "hass_failover",
)


def make_pin_session_key(session_id: str | None, tenant: object = None) -> str | None:
    """Return a tenant-scoped, Redis-safe key for session pinning."""
    if not session_id:
        return None
    session_clean = session_id.strip()[:256]
    if not session_clean:
        return None
    tenant_clean = str(tenant).strip()[:128] if tenant is not None else ""
    tenant_part = quote(tenant_clean, safe="-_.") if tenant_clean else "anon"
    session_part = quote(session_clean, safe="-_.")
    return f"{tenant_part}:{session_part}"


def is_transient_status(status_code: int) -> bool:
    """Return True for transient upstream status codes that justify failover."""
    return status_code in _TRANSIENT_STATUS_CODES


def _peer(host: str) -> str:
    return "gx10" if host == "x570" else "x570"


def _env_bool(name: str, default: bool, *, legacy_name: str | None = None) -> bool:
    raw = os.getenv(name)
    if (raw is None or not raw.strip()) and legacy_name:
        raw = os.getenv(legacy_name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in _FALSE_VALUES


def _env_pos_int(name: str, default: int, *, legacy_name: str | None = None) -> int:
    raw = os.getenv(name)
    if (raw is None or not raw.strip()) and legacy_name:
        raw = os.getenv(legacy_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
        if value > 0:
            return value
    except ValueError:
        pass
    logger.warning("Invalid %s=%r; defaulting to %d", name, raw, default)
    return default


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Routing plan for one QFN request."""

    primary_host: str
    fallback_host: str
    primary_model: str
    fallback_model: str
    reason: str


class StickyQfnRouter:
    """Tracks per-host in-flight slots, cooldowns, and session pins for QFN."""

    def __init__(self, max_local_pins: int = 4096) -> None:
        """Initialize empty slot counters, cooldowns, local pin cache, and metrics."""
        self._max_local_pins = max_local_pins
        self._inflight: dict[str, int] = {h: 0 for h in HOSTS}
        self._cooldown_until: dict[str, float] = {h: 0.0 for h in HOSTS}
        self._local_pins: dict[str, tuple[str, float]] = {}
        self.metrics: dict[str, int] = {reason: 0 for reason in _ROUTE_REASONS}

    def reset(self) -> None:
        """Reset all mutable routing state (primarily for tests)."""
        self._inflight = {h: 0 for h in HOSTS}
        self._cooldown_until = {h: 0.0 for h in HOSTS}
        self._local_pins.clear()
        self.metrics = {reason: 0 for reason in _ROUTE_REASONS}

    @property
    def enabled(self) -> bool:
        """Return whether sticky primary+overflow LAN LLM routing is enabled."""
        return _env_bool("LOCAL_LLM_STICKY_ROUTING", True, legacy_name="LOCAL_QWEN_STICKY_ROUTING")

    def primary_max_slots(self) -> int:
        """Return max concurrent chat slots on primary x570 before overflowing to gx10."""
        return _env_pos_int("LOCAL_LLM_PRIMARY_MAX_SLOTS", 1, legacy_name="LOCAL_QWEN_PRIMARY_MAX_SLOTS")

    def gx10_max_slots(self) -> int:
        """Return max concurrent chat slots on GX10 before overflowing to x570."""
        return _env_pos_int("LOCAL_LLM_GX10_MAX_SLOTS", 4)

    def host_max_slots(self, host: str) -> int:
        """Return max concurrent chat slots configured for the given host."""
        return self.gx10_max_slots() if host == "gx10" else self.primary_max_slots()

    def sticky_ttl_seconds(self) -> int:
        """Return sliding session pin TTL in seconds."""
        return _env_pos_int("LOCAL_LLM_STICKY_TTL_SECONDS", 1800, legacy_name="LOCAL_QWEN_STICKY_TTL_SECONDS")

    def cooldown_seconds(self) -> int:
        """Return host cooldown window in seconds after transient failure."""
        return _env_pos_int("LOCAL_LLM_COOLDOWN_SECONDS", 60, legacy_name="LOCAL_QWEN_COOLDOWN_SECONDS")

    def hass_primary(self) -> str:
        """Return configured primary host for HASS Assist requests ('gx10' or 'x570')."""
        val = (os.getenv("LOCAL_LLM_HASS_PRIMARY") or os.getenv("LOCAL_QWEN_HASS_PRIMARY") or "gx10").strip().lower()
        return val if val in HOSTS else "gx10"

    def is_cooled_down(self, host: str) -> bool:
        """Return True while host is inside its transient-failure cooldown window."""
        return time.monotonic() < self._cooldown_until[host]

    def mark_transient_failure(self, host: str) -> None:
        """Place host into cooldown after a transient upstream failure."""
        self._cooldown_until[host] = time.monotonic() + self.cooldown_seconds()

    def acquire(self, host: str) -> Callable[[], None]:
        """Increment host in-flight counter and return an idempotent release callback."""
        self._inflight[host] += 1
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._inflight[host] = max(0, self._inflight[host] - 1)

        return release

    def _evict_local_pins(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._local_pins.items() if exp <= now]
        for k in expired:
            del self._local_pins[k]
        while len(self._local_pins) >= self._max_local_pins:
            oldest = next(iter(self._local_pins))
            del self._local_pins[oldest]

    async def get_pin(self, redis: Any, pool: str, session_id: str | None) -> str | None:
        """Look up pinned host for (pool, session_id) in Redis, falling back to local memory."""
        if not session_id:
            return None
        key = f"qfn:pin:{pool}:{session_id}"
        if redis is not None:
            try:
                val = await redis.get(key)
                if val in HOSTS:
                    return str(val)
            except Exception as exc:
                logger.warning("Sticky QFN Redis get_pin failed (pool=%s): %s", pool, type(exc).__name__)
        entry = self._local_pins.get(key)
        if entry is not None:
            host, exp = entry
            if exp > time.monotonic():
                return host
            self._local_pins.pop(key, None)
        return None

    async def set_pin(
        self,
        redis: Any,
        pool: str,
        session_id: str | None,
        host: str,
        ttl_seconds: int | None = None,
    ) -> None:
        """Persist host pin in local memory and Redis with sliding TTL."""
        if not session_id or host not in HOSTS:
            return
        ttl = ttl_seconds if ttl_seconds is not None and ttl_seconds > 0 else self.sticky_ttl_seconds()
        now = time.monotonic()
        key = f"qfn:pin:{pool}:{session_id}"
        self._local_pins.pop(key, None)
        self._evict_local_pins(now)
        self._local_pins[key] = (host, now + ttl)
        if redis is not None:
            try:
                await redis.setex(key, ttl, host)
            except Exception as exc:
                logger.warning("Sticky QFN Redis set_pin failed (pool=%s): %s", pool, type(exc).__name__)

    def _plan_chat_decision(
        self, pinned: str | None, *, primary_host: str = "x570"
    ) -> tuple[RouteDecision, str | None, str]:
        if pinned is not None:
            fb = _peer(pinned)
            if not self.is_cooled_down(pinned):
                decision = RouteDecision(pinned, fb, CHAT_TARGETS[pinned], CHAT_TARGETS[fb], "pinned")
                return decision, pinned, "pinned"
            # Pinned host is cooled down: try peer first without overwriting pin until fallback succeeds.
            decision = RouteDecision(fb, pinned, CHAT_TARGETS[fb], CHAT_TARGETS[pinned], "failover_cooldown")
            return decision, None, "failover_cooldown"

        primary = primary_host if primary_host in HOSTS else "x570"
        secondary = _peer(primary)
        primary_cooled = self.is_cooled_down(primary)
        secondary_cooled = self.is_cooled_down(secondary)
        primary_avail = not primary_cooled and self._inflight[primary] < self.host_max_slots(primary)

        if primary_avail:
            chosen, fallback, reason = primary, secondary, "primary"
        elif not secondary_cooled:
            reason = "failover_cooldown" if primary_cooled else "overflow"
            chosen, fallback = secondary, primary
        else:
            chosen, fallback, reason = primary, secondary, "primary"

        decision = RouteDecision(chosen, fallback, CHAT_TARGETS[chosen], CHAT_TARGETS[fallback], reason)
        return decision, chosen, reason

    async def _resolve_chat_route(
        self,
        redis: Any,
        session_id: str | None,
        *,
        acquire_slot: bool,
        primary_host: str = "x570",
        pool: str = "chat",
    ) -> tuple[RouteDecision, Callable[[], None] | None]:
        pinned = await self.get_pin(redis, pool, session_id)
        decision, pin_target, metric_key = self._plan_chat_decision(pinned, primary_host=primary_host)
        release = self.acquire(decision.primary_host) if acquire_slot else None
        self.metrics[metric_key] += 1
        if pin_target is not None:
            try:
                await self.set_pin(redis, pool, session_id, pin_target)
            except BaseException:
                if release is not None:
                    release()
                raise
        return decision, release

    async def reserve_chat_route(
        self,
        redis: Any,
        session_id: str | None,
        *,
        primary_host: str = "x570",
        pool: str = "chat",
    ) -> tuple[RouteDecision, Callable[[], None]]:
        """Atomically plan, acquire the primary slot, and persist the pin for a chat request."""
        decision, release = await self._resolve_chat_route(
            redis,
            session_id,
            acquire_slot=True,
            primary_host=primary_host,
            pool=pool,
        )
        assert release is not None
        return decision, release

    async def select_chat_route(
        self,
        redis: Any,
        session_id: str | None,
        *,
        primary_host: str = "x570",
        pool: str = "chat",
    ) -> RouteDecision:
        """Select primary and fallback chat targets honoring sticky pins, slots, and cooldowns."""
        decision, _ = await self._resolve_chat_route(
            redis,
            session_id,
            acquire_slot=False,
            primary_host=primary_host,
            pool=pool,
        )
        return decision

    async def repin(self, redis: Any, pool: str, session_id: str | None, host: str) -> None:
        """Update session pin after successful fallback and increment failover counter."""
        await self.set_pin(redis, pool, session_id, host)
        self.metrics["failover"] += 1

    def select_hass_route(self) -> RouteDecision:
        """Select primary and fallback HASS targets honoring cooldowns."""
        primary = self.hass_primary()
        fallback = _peer(primary)
        if self.is_cooled_down(primary) and not self.is_cooled_down(fallback):
            self.metrics["hass_failover"] += 1
            return RouteDecision(fallback, primary, HASS_TARGETS[fallback], HASS_TARGETS[primary], "hass_failover")
        self.metrics["hass_primary"] += 1
        return RouteDecision(primary, fallback, HASS_TARGETS[primary], HASS_TARGETS[fallback], "hass_primary")

    def record_hass_failover(self) -> None:
        """Increment HASS failover counter after runtime fallback succeeds."""
        self.metrics["hass_failover"] += 1

    def dashboard_snapshot(self) -> dict[str, Any]:
        """Return live local-LLM pool status, active pins, cooldowns, and routing counters."""
        now = time.monotonic()
        pin_counts: dict[str, int] = {h: 0 for h in HOSTS}
        for host, exp in list(self._local_pins.values()):
            if exp > now:
                pin_counts[host] += 1
        hosts_info: list[dict[str, Any]] = []
        for host in HOSTS:
            remaining = max(0, math.ceil(self._cooldown_until[host] - now))
            hosts_info.append(
                {
                    "host": host,
                    "model": CHAT_TARGETS[host],
                    "inflight": self._inflight[host],
                    "max_slots": self.host_max_slots(host),
                    "cooldown_remaining_s": remaining,
                    "active_pins": pin_counts[host],
                }
            )
        return {
            "enabled": self.enabled,
            "sticky_ttl_seconds": self.sticky_ttl_seconds(),
            "cooldown_seconds": self.cooldown_seconds(),
            "hass_primary": self.hass_primary(),
            "hosts": hosts_info,
            "metrics": dict(self.metrics),
        }

    def prometheus_lines(self) -> list[str]:
        """Format sticky QFN inflight and route counters in Prometheus text format."""
        lines = [
            "# HELP qfn_inflight_requests Current in-flight requests per Qwen3.8-Flash-Next host",
            "# TYPE qfn_inflight_requests gauge",
        ]
        for host in HOSTS:
            lines.append(f'qfn_inflight_requests{{host="{host}"}} {self._inflight[host]}')
        lines.append("# HELP qfn_route_total Cumulative Qwen3.8-Flash-Next sticky/overflow routing decisions")
        lines.append("# TYPE qfn_route_total counter")
        for reason, count in self.metrics.items():
            lines.append(f'qfn_route_total{{reason="{reason}"}} {count}')
        return lines
