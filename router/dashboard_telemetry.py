"""Telemetry collectors and summary builders for the LLM-Routing Control Center dashboard.

All external probes (local inference engines, OpenRouter spend, Google AI Ultra quota log)
are strictly fail-open, read-only, bounded by short timeouts, and TTL-cached so ``/dashboard``
never blocks or leaks credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import asyncpg

logger = logging.getLogger("llm-routing-dashboard")

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
OPENROUTER_SPEND_CACHE_TTL = 60.0
BACKEND_HEALTH_CACHE_TTL = 10.0
LOCAL_BACKEND_USAGE_CACHE_TTL = 60.0
MAX_RECENT_DECISIONS = 15
MAX_RECENT_ACTIVITY = 25
LOCAL_MODEL_PREFIXES: tuple[str, ...] = ("local-", "x570-", "gx10-")
LOCAL_POOL_HOSTS: tuple[str, str] = ("x570", "gx10")
LOCAL_POOL_ORIGINS: tuple[str, ...] = ("direct", "pooled", "overflow", "failover", "hass")
DEFAULT_X570_MODEL_LABEL = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL"
DEFAULT_GX10_MODEL_LABEL = "Mistral-5-Nano-95B-A7B-MXFP4"
DEFAULT_GOOGLE_ULTRA_QUOTA_LOG = "/config/google-ultra-quota/quota.jsonl"

_openrouter_spend_cache: dict[str, Any] = {"data": None, "fetched_at": 0.0}
_backend_health_cache: dict[str, Any] = {"data": None, "fetched_at": 0.0}
_local_backend_usage_cache: dict[str, Any] = {"data": None, "fetched_at": 0.0}

_LOCAL_BACKEND_USAGE_SQL = """
SELECT
    CASE
        WHEN model LIKE '%x570%' OR model_group LIKE 'x570-%' THEN 'x570'
        WHEN model LIKE '%gx10%' OR model_group LIKE 'gx10-%' THEN 'gx10'
    END AS host,
    COUNT(*) FILTER (WHERE "startTime" >= NOW() - INTERVAL '24 hours')::bigint AS calls_24h,
    COUNT(*) FILTER (
        WHERE "startTime" >= NOW() - INTERVAL '24 hours'
          AND COALESCE(status, 'success') != 'success'
    )::bigint AS errors_24h,
    COALESCE(SUM(prompt_tokens) FILTER (WHERE "startTime" >= NOW() - INTERVAL '24 hours'), 0)::bigint AS prompt_tokens_24h,
    COALESCE(SUM(completion_tokens) FILTER (WHERE "startTime" >= NOW() - INTERVAL '24 hours'), 0)::bigint AS completion_tokens_24h,
    COALESCE(
        SUM(COALESCE((metadata->'usage_object'->'prompt_tokens_details'->>'cached_tokens')::bigint, 0))
        FILTER (WHERE "startTime" >= NOW() - INTERVAL '24 hours'),
        0
    )::bigint AS cached_tokens_24h,
    COALESCE(
        AVG(COALESCE(request_duration_ms::double precision, EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000.0))
        FILTER (WHERE "startTime" >= NOW() - INTERVAL '24 hours'),
        0.0
    )::double precision AS avg_latency_ms_24h,
    COUNT(*)::bigint AS calls_7d,
    COUNT(*) FILTER (WHERE COALESCE(status, 'success') != 'success')::bigint AS errors_7d,
    COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens_7d,
    COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens_7d,
    COALESCE(
        SUM(COALESCE((metadata->'usage_object'->'prompt_tokens_details'->>'cached_tokens')::bigint, 0)),
        0
    )::bigint AS cached_tokens_7d,
    COALESCE(
        AVG(COALESCE(request_duration_ms::double precision, EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000.0)),
        0.0
    )::double precision AS avg_latency_ms_7d
FROM "LiteLLM_SpendLogs"
WHERE "startTime" >= NOW() - INTERVAL '7 days'
  AND (
      model LIKE '%x570%'
      OR model LIKE '%gx10%'
      OR model_group LIKE 'x570-%'
      OR model_group LIKE 'gx10-%'
  )
GROUP BY 1
"""


def reset_telemetry_caches() -> None:
    """Clear in-memory dashboard telemetry caches (primarily for tests)."""
    _openrouter_spend_cache["data"] = None
    _openrouter_spend_cache["fetched_at"] = 0.0
    _backend_health_cache["data"] = None
    _backend_health_cache["fetched_at"] = 0.0
    _local_backend_usage_cache["data"] = None
    _local_backend_usage_cache["fetched_at"] = 0.0


def is_local_model(model: str) -> bool:
    """Return True when a target model name executes on the local LAN inference pool."""
    return model.startswith(LOCAL_MODEL_PREFIXES)


def strip_v1_suffix(url: str) -> str:
    """Normalize a base endpoint URL by removing trailing slashes and an optional '/v1' suffix."""
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3].rstrip("/")
    return cleaned


def parse_replica_urls(raw: str | None) -> list[str]:
    """Parse comma-separated replica URLs, normalizing trailing slashes and optional '/v1' suffixes."""
    if not raw or not raw.strip():
        return []
    urls: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        cleaned = strip_v1_suffix(part)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def extract_port_label(url: str, default_label: str = "") -> str:
    """Format a compact ':port' or 'host:port' display label for a service URL."""
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = parsed.hostname or ""
    port = parsed.port
    if port is not None:
        if host in ("", "127.0.0.1", "localhost", "::1"):
            return f":{port}"
        return f"{host}:{port}"
    return default_label or host or "https"


def _as_non_negative_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num >= 0.0 else None


def resolve_monthly_budget_usd(now_utc: datetime | None = None) -> float:
    """Return active OpenRouter monthly guardrail cap ($20 in Dec 2026, $10 thereafter unless overridden)."""
    raw = os.getenv("OPENROUTER_MONTHLY_BUDGET_USD")
    if raw is not None and raw.strip():
        parsed = _as_non_negative_float(raw.strip())
        if parsed is not None and parsed > 0.0:
            return round(parsed, 2)
    now = now_utc or datetime.now(UTC)
    if now.year == 2026 and now.month == 12:
        return 20.0
    return 10.0


def default_local_pool_usage() -> dict[str, dict[str, int]]:
    """Build an empty persistent dispatch-origin counter map for x570 and gx10."""
    return {host: {origin: 0 for origin in LOCAL_POOL_ORIGINS} for host in LOCAL_POOL_HOSTS}


def ensure_local_pool_usage(stats: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Ensure ``stats['local_pool_usage']`` has normalized per-host dispatch origin counters."""
    raw = stats.get("local_pool_usage")
    if not isinstance(raw, dict):
        raw = default_local_pool_usage()
        stats["local_pool_usage"] = raw
    for host in LOCAL_POOL_HOSTS:
        bucket = raw.get(host)
        if not isinstance(bucket, dict):
            raw[host] = {origin: 0 for origin in LOCAL_POOL_ORIGINS}
        else:
            for origin in LOCAL_POOL_ORIGINS:
                val = bucket.get(origin)
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    bucket[origin] = 0
    return raw


def record_local_backend_dispatch(stats: dict[str, Any], *, host: str, origin: str) -> None:
    """Increment persistent Valkey-backed dispatch origin counter for a local inference host."""
    if host not in LOCAL_POOL_HOSTS or origin not in LOCAL_POOL_ORIGINS:
        return
    usage = ensure_local_pool_usage(stats)
    usage[host][origin] += 1


def direct_local_host_for_model(model: str) -> str | None:
    """Return 'x570' or 'gx10' for direct single-host / local-llm-vl targets, else None."""
    cleaned = model.strip()
    if cleaned.startswith("x570-"):
        return "x570"
    if cleaned.startswith("gx10-") or cleaned == "local-llm-vl":
        return "gx10"
    return None


def origin_for_sticky_reason(reason: str) -> str:
    """Map a StickyQfnRouter route reason into a persistent dispatch origin bucket."""
    if reason in ("primary", "pinned"):
        return "pooled"
    if reason in ("overflow", "context_overflow"):
        return "overflow"
    if reason.startswith("hass_"):
        return "hass"
    return "failover"


def _empty_backend_window() -> dict[str, Any]:
    return {
        "calls": 0,
        "errors": 0,
        "error_rate_pct": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cache_hit_pct": 0.0,
        "avg_latency_ms": 0.0,
    }


def _empty_local_backend_usage(*, available: bool = False) -> dict[str, Any]:
    return {
        "available": available,
        "x570_24h": _empty_backend_window(),
        "gx10_24h": _empty_backend_window(),
        "x570_7d": _empty_backend_window(),
        "gx10_7d": _empty_backend_window(),
        "total_calls_24h": 0,
        "total_calls_7d": 0,
        "x570_pct_24h": 0.0,
        "gx10_pct_24h": 0.0,
        "x570_pct_7d": 0.0,
        "gx10_pct_7d": 0.0,
    }


def _build_backend_window(
    *,
    calls: int,
    errors: int,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    avg_latency_ms: float,
) -> dict[str, Any]:
    calls_i = max(0, int(calls))
    errors_i = max(0, int(errors))
    prompt_i = max(0, int(prompt_tokens))
    comp_i = max(0, int(completion_tokens))
    cached_i = max(0, int(cached_tokens))
    err_pct = round((errors_i / calls_i) * 100.0, 1) if calls_i > 0 else 0.0
    cache_pct = round(min(100.0, (cached_i / prompt_i) * 100.0), 1) if prompt_i > 0 else 0.0
    return {
        "calls": calls_i,
        "errors": errors_i,
        "error_rate_pct": err_pct,
        "prompt_tokens": prompt_i,
        "completion_tokens": comp_i,
        "cached_tokens": cached_i,
        "cache_hit_pct": cache_pct,
        "avg_latency_ms": round(max(0.0, float(avg_latency_ms)), 1),
    }


async def get_local_backend_usage_from_db(
    database_url: str | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Query 24h and 7d per-host (x570 vs gx10) usage from LiteLLM_SpendLogs (fail-open, 60s TTL)."""
    url = (database_url if database_url is not None else os.getenv("DATABASE_URL") or "").strip()
    if not url:
        return _empty_local_backend_usage(available=False)

    now = time.monotonic()
    cached = _local_backend_usage_cache["data"]
    if (
        not force_refresh
        and cached is not None
        and (now - _local_backend_usage_cache["fetched_at"] < LOCAL_BACKEND_USAGE_CACHE_TTL)
    ):
        return dict(cached)

    try:
        conn = await asyncpg.connect(url, timeout=2.0)
        try:
            rows = await conn.fetch(_LOCAL_BACKEND_USAGE_SQL)
        finally:
            try:
                await conn.close()
            except Exception:
                pass
    except Exception as exc:
        logger.debug("Local backend DB usage query failed (non-fatal): %s", type(exc).__name__)
        if cached is not None:
            return dict(cached)
        return _empty_local_backend_usage(available=False)

    result = _empty_local_backend_usage(available=True)
    for row in rows:
        host = row.get("host")
        if host not in LOCAL_POOL_HOSTS:
            continue
        result[f"{host}_24h"] = _build_backend_window(
            calls=row.get("calls_24h") or 0,
            errors=row.get("errors_24h") or 0,
            prompt_tokens=row.get("prompt_tokens_24h") or 0,
            completion_tokens=row.get("completion_tokens_24h") or 0,
            cached_tokens=row.get("cached_tokens_24h") or 0,
            avg_latency_ms=row.get("avg_latency_ms_24h") or 0.0,
        )
        result[f"{host}_7d"] = _build_backend_window(
            calls=row.get("calls_7d") or 0,
            errors=row.get("errors_7d") or 0,
            prompt_tokens=row.get("prompt_tokens_7d") or 0,
            completion_tokens=row.get("completion_tokens_7d") or 0,
            cached_tokens=row.get("cached_tokens_7d") or 0,
            avg_latency_ms=row.get("avg_latency_ms_7d") or 0.0,
        )

    tot_24h = result["x570_24h"]["calls"] + result["gx10_24h"]["calls"]
    tot_7d = result["x570_7d"]["calls"] + result["gx10_7d"]["calls"]
    result["total_calls_24h"] = tot_24h
    result["total_calls_7d"] = tot_7d
    if tot_24h > 0:
        result["x570_pct_24h"] = round((result["x570_24h"]["calls"] / tot_24h) * 100.0, 1)
        result["gx10_pct_24h"] = round((result["gx10_24h"]["calls"] / tot_24h) * 100.0, 1)
    if tot_7d > 0:
        result["x570_pct_7d"] = round((result["x570_7d"]["calls"] / tot_7d) * 100.0, 1)
        result["gx10_pct_7d"] = round((result["gx10_7d"]["calls"] / tot_7d) * 100.0, 1)

    _local_backend_usage_cache["data"] = result
    _local_backend_usage_cache["fetched_at"] = now
    return dict(result)


def default_switchyard_stats(routes: Sequence[str]) -> dict[str, Any]:
    """Build an empty Switchyard telemetry dictionary keyed by configured routes."""
    return {
        "routes": {route_id: {"total": 0, "local": 0, "escalated": 0, "lan_only": 0} for route_id in routes},
        "recent_decisions": [],
    }


def ensure_switchyard_stats(stats: dict[str, Any], routes: Sequence[str]) -> dict[str, Any]:
    """Ensure ``stats['switchyard']`` has normalized per-route counters and a decisions list."""
    sy = stats.get("switchyard")
    if not isinstance(sy, dict):
        sy = default_switchyard_stats(routes)
        stats["switchyard"] = sy
    route_map = sy.get("routes")
    if not isinstance(route_map, dict):
        route_map = {}
        sy["routes"] = route_map
    for route_id in routes:
        bucket = route_map.get(route_id)
        if not isinstance(bucket, dict):
            route_map[route_id] = {"total": 0, "local": 0, "escalated": 0, "lan_only": 0}
        else:
            for field in ("total", "local", "escalated", "lan_only"):
                if not isinstance(bucket.get(field), int):
                    bucket[field] = 0
    if not isinstance(sy.get("recent_decisions"), list):
        sy["recent_decisions"] = []
    return sy


def record_switchyard_decision(
    stats: dict[str, Any],
    routes: Sequence[str],
    *,
    route: str,
    selected_model: str,
    algorithm: str,
    lan_only: bool,
    capable_score: float | None,
    cutoff: float,
    latency_ms: float,
    client: str,
) -> dict[str, Any]:
    """Record one Switchyard route decision into persistent in-memory telemetry."""
    sy = ensure_switchyard_stats(stats, routes)
    bucket = sy["routes"].setdefault(route, {"total": 0, "local": 0, "escalated": 0, "lan_only": 0})
    escalated = not is_local_model(selected_model)
    bucket["total"] += 1
    if escalated:
        bucket["escalated"] += 1
    else:
        bucket["local"] += 1
    if lan_only:
        bucket["lan_only"] += 1

    verdict = {
        "ts": time.strftime("%H:%M:%S"),
        "route": route,
        "selected_model": selected_model,
        "algorithm": algorithm,
        "escalated": escalated,
        "lan_only": bool(lan_only),
        "capable_score": round(capable_score, 3) if capable_score is not None else None,
        "cutoff": round(float(cutoff), 2),
        "latency_ms": round(latency_ms),
        "client": client,
    }
    decisions: list[dict[str, Any]] = sy["recent_decisions"]
    decisions.append(verdict)
    if len(decisions) > MAX_RECENT_DECISIONS:
        del decisions[:-MAX_RECENT_DECISIONS]
    return verdict


def record_recent_activity(
    stats: dict[str, Any],
    *,
    client: str,
    requested_model: str,
    routed_model: str,
    served_model: str | None,
    lan_only: bool,
    latency_ms: float,
    tokens: int,
    cost_usd: float | None,
    generation_id: str | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    """Append a completed routed request entry to ``stats['recent_activity']``."""
    activity = stats.get("recent_activity")
    if not isinstance(activity, list):
        activity = []
        stats["recent_activity"] = activity
    entry = {
        "ts": time.strftime("%H:%M:%S"),
        "client": client,
        "requested_model": requested_model,
        "routed_model": routed_model,
        "served_model": served_model or routed_model,
        "lan_only": bool(lan_only),
        "latency_ms": round(latency_ms),
        "tokens": max(0, int(tokens)),
        "cost_usd": round(cost_usd, 6) if cost_usd is not None else None,
        "generation_id": generation_id,
        "status": status,
    }
    activity.append(entry)
    if len(activity) > MAX_RECENT_ACTIVITY:
        del activity[:-MAX_RECENT_ACTIVITY]
    return entry


def update_recent_activity_openrouter(
    stats: dict[str, Any],
    *,
    generation_id: str,
    served_model: str | None,
    billed_cost_usd: float | None,
) -> bool:
    """Update a recent activity row in place when async OpenRouter generation backfill settles."""
    activity = stats.get("recent_activity")
    if not isinstance(activity, list):
        return False
    for entry in reversed(activity):
        if isinstance(entry, dict) and entry.get("generation_id") == generation_id:
            if served_model:
                entry["served_model"] = served_model
            if billed_cost_usd is not None:
                entry["cost_usd"] = round(billed_cost_usd, 6)
            return True
    return False


def summarize_switchyard_stats(stats: Mapping[str, Any], routes: Sequence[str]) -> dict[str, Any]:
    """Compute dashboard-ready per-route Switchyard breakdowns, percentages, and recent verdicts."""
    sy_raw = stats.get("switchyard")
    sy_routes = sy_raw.get("routes") if isinstance(sy_raw, Mapping) else None
    raw_decisions = sy_raw.get("recent_decisions") if isinstance(sy_raw, Mapping) else None

    route_rows: list[dict[str, Any]] = []
    total_all = 0
    local_all = 0
    escalated_all = 0
    lan_only_all = 0

    for route_id in routes:
        bucket = sy_routes.get(route_id) if isinstance(sy_routes, Mapping) else None
        total = int(bucket.get("total", 0)) if isinstance(bucket, Mapping) else 0
        local = int(bucket.get("local", 0)) if isinstance(bucket, Mapping) else 0
        escalated = int(bucket.get("escalated", 0)) if isinstance(bucket, Mapping) else 0
        lan_only = int(bucket.get("lan_only", 0)) if isinstance(bucket, Mapping) else 0
        local_pct = round((local / total) * 100.0, 1) if total > 0 else 0.0
        escalated_pct = round((escalated / total) * 100.0, 1) if total > 0 else 0.0
        route_rows.append(
            {
                "route": route_id,
                "total": total,
                "local": local,
                "escalated": escalated,
                "lan_only": lan_only,
                "local_pct": local_pct,
                "escalated_pct": escalated_pct,
            }
        )
        total_all += total
        local_all += local
        escalated_all += escalated
        lan_only_all += lan_only

    local_pct_all = round((local_all / total_all) * 100.0, 1) if total_all > 0 else 0.0
    escalated_pct_all = round((escalated_all / total_all) * 100.0, 1) if total_all > 0 else 0.0
    recent = list(reversed(raw_decisions)) if isinstance(raw_decisions, list) else []

    return {
        "total": total_all,
        "local": local_all,
        "escalated": escalated_all,
        "lan_only": lan_only_all,
        "local_pct": local_pct_all,
        "escalated_pct": escalated_pct_all,
        "routes": route_rows,
        "recent_decisions": recent[:MAX_RECENT_DECISIONS],
    }


async def get_openrouter_spend_snapshot(
    http_client_fn: Callable[[], Any],
    *,
    allowed_models: Sequence[str],
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch cached daily/weekly/monthly OpenRouter spend vs active monthly cap (fail-open, zero secrets)."""
    budget_usd = resolve_monthly_budget_usd()
    allowed_list = list(allowed_models)
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        return {
            "available": False,
            "reason": "no_api_key",
            "daily_usd": None,
            "weekly_usd": None,
            "monthly_usd": None,
            "monthly_budget_usd": budget_usd,
            "monthly_pct": 0.0,
            "limit_remaining_usd": None,
            "allowed_models": allowed_list,
            "stale": False,
        }

    now = time.monotonic()
    cached = _openrouter_spend_cache["data"]
    if (
        not force_refresh
        and cached is not None
        and (now - _openrouter_spend_cache["fetched_at"] < OPENROUTER_SPEND_CACHE_TTL)
    ):
        result = dict(cached)
        result["monthly_budget_usd"] = budget_usd
        result["allowed_models"] = allowed_list
        return result

    try:
        client = http_client_fn()
        resp = await client.get(
            OPENROUTER_KEY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=3.0,
        )
        if resp.status_code == 200:
            payload = resp.json()
            data = payload.get("data") if isinstance(payload, Mapping) else None
            if isinstance(data, Mapping):
                daily = _as_non_negative_float(data.get("usage_daily"))
                weekly = _as_non_negative_float(data.get("usage_weekly"))
                monthly = _as_non_negative_float(data.get("usage_monthly"))
                remaining = _as_non_negative_float(data.get("limit_remaining"))
                monthly_pct = round(min(999.0, (monthly / budget_usd) * 100.0), 1) if monthly is not None else 0.0
                snapshot = {
                    "available": True,
                    "reason": "ok",
                    "daily_usd": round(daily, 4) if daily is not None else None,
                    "weekly_usd": round(weekly, 4) if weekly is not None else None,
                    "monthly_usd": round(monthly, 4) if monthly is not None else None,
                    "monthly_budget_usd": budget_usd,
                    "monthly_pct": monthly_pct,
                    "limit_remaining_usd": round(remaining, 4) if remaining is not None else None,
                    "allowed_models": allowed_list,
                    "stale": False,
                }
                _openrouter_spend_cache["data"] = snapshot
                _openrouter_spend_cache["fetched_at"] = now
                return dict(snapshot)
        logger.debug("OpenRouter key spend check returned HTTP %s", resp.status_code)
    except Exception as exc:
        logger.debug("OpenRouter key spend check failed (non-fatal): %s", type(exc).__name__)

    if cached is not None:
        stale_copy = dict(cached)
        stale_copy["monthly_budget_usd"] = budget_usd
        stale_copy["allowed_models"] = allowed_list
        stale_copy["stale"] = True
        return stale_copy

    return {
        "available": False,
        "reason": "unavailable",
        "daily_usd": None,
        "weekly_usd": None,
        "monthly_usd": None,
        "monthly_budget_usd": budget_usd,
        "monthly_pct": 0.0,
        "limit_remaining_usd": None,
        "allowed_models": allowed_list,
        "stale": False,
    }


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def load_google_ultra_quota(path: str | None = None) -> dict[str, Any]:
    """Read the mounted Google AI Ultra quota JSONL log (read-only, fail-open)."""
    log_path = Path(path or os.getenv("GOOGLE_ULTRA_QUOTA_LOG") or DEFAULT_GOOGLE_ULTRA_QUOTA_LOG)
    empty = {
        "available": False,
        "used_pct": None,
        "delta_24h_pct": None,
        "reset_at": None,
        "reset_label": None,
        "latest_ts": None,
        "latest_label": None,
        "samples": 0,
    }
    try:
        if not log_path.is_file():
            return empty
        raw_lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return empty

    valid_rows: list[tuple[datetime, float, str | None]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, Mapping) or parsed.get("ok") is not True:
            continue
        ts_dt = _parse_iso_utc(parsed.get("ts"))
        used = _as_non_negative_float(parsed.get("used_pct"))
        if ts_dt is None or used is None:
            continue
        reset_raw = parsed.get("reset_at")
        reset_str = reset_raw.strip() if isinstance(reset_raw, str) and reset_raw.strip() else None
        valid_rows.append((ts_dt, round(used, 2), reset_str))

    if not valid_rows:
        return empty

    valid_rows.sort(key=lambda item: item[0])
    latest_dt, latest_pct, latest_reset = valid_rows[-1]
    cutoff_24h = latest_dt - timedelta(hours=24)
    recent_24h = [row_pct for row_dt, row_pct, _ in valid_rows if row_dt >= cutoff_24h]
    baseline_pct = recent_24h[0]

    reset_dt = _parse_iso_utc(latest_reset)
    reset_label = reset_dt.strftime("%Y-%m-%d %H:%M UTC") if reset_dt is not None else latest_reset
    return {
        "available": True,
        "used_pct": latest_pct,
        "delta_24h_pct": round(latest_pct - baseline_pct, 2),
        "reset_at": latest_reset,
        "reset_label": reset_label,
        "latest_ts": latest_dt.isoformat(),
        "latest_label": latest_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "samples": len(valid_rows),
    }


async def _probe_json_health(client: Any, url: str) -> tuple[bool, dict[str, Any]]:
    try:
        resp = await client.get(url, timeout=2.0)
        if resp.status_code >= 500:
            return False, {}
        try:
            payload = resp.json()
        except Exception:
            payload = {}
        return True, payload if isinstance(payload, dict) else {}
    except Exception:
        return False, {}


async def _probe_strata_slots(
    client: Any,
    base_url: str,
    *,
    model_query: str | None = None,
) -> list[dict[str, Any]]:
    """Probe llama-server (with ?model=... fallback on HTTP 400) or Basalt /slots."""
    try:
        resp = await client.get(f"{base_url}/slots", timeout=2.0)
        if resp.status_code == 400 and model_query:
            resp = await client.get(f"{base_url}/slots?model={model_query}", timeout=2.0)
        if resp.status_code != 200:
            return []
        payload = resp.json()
        if not isinstance(payload, list):
            return []
        slots: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            raw_tok_s = _as_non_negative_float(item.get("tok_s"))
            slots.append(
                {
                    "id": item.get("id", 0),
                    "is_processing": bool(item.get("is_processing", False)),
                    "n_ctx": int(item.get("n_ctx", 0) or 0),
                    "n_prompt_tokens": int(item.get("n_prompt_tokens") or item.get("prompt_tokens") or 0),
                    "n_prompt_tokens_cache": int(item.get("n_prompt_tokens_cache") or item.get("reused") or 0),
                    "tok_s": round(raw_tok_s, 1) if raw_tok_s is not None else None,
                }
            )
        return slots
    except Exception:
        return []


def _parse_cli_flag(args: Sequence[Any], flag: str) -> str | None:
    """Return the string argument immediately following ``flag`` in a CLI args list."""
    for idx, token in enumerate(args[:-1]):
        if token == flag and isinstance(args[idx + 1], str) and args[idx + 1].strip():
            return str(args[idx + 1]).strip()
    return None


def _parse_positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


async def _probe_models_metadata(client: Any, base_url: str) -> dict[str, Any]:
    """Probe /v1/models on llama-server router mode or Basalt for true loaded state and metadata."""
    ok, payload = await _probe_json_health(client, f"{base_url}/v1/models")
    if not ok:
        return {}
    raw_data = payload.get("data")
    if not isinstance(raw_data, list):
        return {}
    entries = [item for item in raw_data if isinstance(item, Mapping)]
    if not entries:
        return {}

    chosen = entries[0]
    for entry in entries:
        st = entry.get("status")
        if isinstance(st, Mapping) and str(st.get("value") or "").strip().lower() == "loaded":
            chosen = entry
            break

    status_obj = chosen.get("status")
    status_val: str | None = None
    args: Sequence[Any] = ()
    if isinstance(status_obj, Mapping):
        raw_st = str(status_obj.get("value") or "").strip().lower()
        status_val = raw_st or None
        raw_args = status_obj.get("args")
        if isinstance(raw_args, list):
            args = raw_args

    meta_obj = chosen.get("meta")
    basalt_obj = chosen.get("basalt")
    # Prefer actual runtime context (meta.n_ctx / --ctx-size) over top-level context_length,
    # because llama.cpp reports the model's training window (n_ctx_train) in context_length.
    max_ctx = (
        (_parse_positive_int(meta_obj.get("n_ctx")) if isinstance(meta_obj, Mapping) else None)
        or _parse_positive_int(_parse_cli_flag(args, "--ctx-size"))
        or _parse_positive_int(chosen.get("context_length"))
    )
    kv_format: str | None = None
    if isinstance(basalt_obj, Mapping) and isinstance(basalt_obj.get("kv"), str) and basalt_obj["kv"].strip():
        kv_format = basalt_obj["kv"].strip()
    else:
        kv_format = _parse_cli_flag(args, "--cache-type-k")

    total_slots = (
        _parse_positive_int(basalt_obj.get("slots")) if isinstance(basalt_obj, Mapping) else None
    ) or _parse_positive_int(_parse_cli_flag(args, "--parallel"))
    model_path = _parse_cli_flag(args, "--model")
    model_label = Path(model_path).stem if model_path else None
    model_id = str(chosen.get("id") or "").strip() or None

    return {
        "model_id": model_id,
        "status_value": status_val,
        "max_context": max_ctx,
        "kv_format": kv_format,
        "total_slots": total_slots,
        "model_label": model_label,
    }


async def _probe_x570_props(client: Any, base_url: str, model_id: str) -> dict[str, Any]:
    """Probe llama-server /props?model=... to extract human model filename stem and total_slots."""
    ok, payload = await _probe_json_health(client, f"{base_url}/props?model={model_id}")
    if not ok:
        return {}
    raw_path = payload.get("model_path")
    model_label = Path(raw_path).stem if isinstance(raw_path, str) and raw_path.strip() else None
    total_slots = _parse_positive_int(payload.get("total_slots"))
    return {
        "model_label": model_label,
        "total_slots": total_slots,
    }


def _is_engine_loaded(ok: bool, payload: Mapping[str, Any]) -> bool:
    """Return True when a local LLM /health response indicates the engine is ready.

    Handles both Basalt/Strata (``{"loaded": true, ...}``) and stock ``llama-server``
    (``{"status": "ok"}`` with HTTP 503 while loading).
    """
    if not ok:
        return False
    if "loaded" in payload:
        return bool(payload["loaded"])
    status = payload.get("status")
    if isinstance(status, str):
        return status.strip().lower() in ("ok", "healthy", "ready")
    return True


def _resolve_backend_state(
    health_ok: bool,
    health_payload: Mapping[str, Any],
    models_status_value: str | None,
) -> tuple[bool, str]:
    """Return ``(loaded, status)`` where status is 'online', 'unloaded', 'loading', or 'offline'."""
    if not health_ok:
        return False, "offline"
    if models_status_value in ("unloaded", "loading"):
        return False, models_status_value
    if models_status_value == "loaded":
        return True, "online"
    if health_payload.get("loading") is True:
        return False, "loading"
    if _is_engine_loaded(health_ok, health_payload):
        return True, "online"
    return False, "unloaded"


def _format_tokens_short(max_ctx: int | None) -> str:
    """Format a token window count as '1M' (exact MiB >= 1048576) or '{n}k'."""
    if not isinstance(max_ctx, int) or max_ctx <= 0:
        return ""
    if max_ctx >= 1_048_576 and max_ctx % 1_048_576 == 0:
        return f"{max_ctx // 1_048_576}M"
    return f"{max_ctx // 1024}k"


def _format_context_label(max_ctx: int | None) -> str:
    """Format a context window token count as '1M ctx' (exact MiB >= 1048576) or '{n}k ctx'."""
    short = _format_tokens_short(max_ctx)
    return f"{short} ctx" if short else ""


def _format_engine_detail(
    payload: Mapping[str, Any],
    *,
    fallback: str = "",
    max_context: int | None = None,
    kv_format: str | None = None,
) -> str:
    parts: list[str] = []
    service = payload.get("service") or payload.get("engine")
    if isinstance(service, str) and service.strip():
        parts.append(service.strip())
    elif fallback:
        parts.append(fallback)
    ctx_val = _parse_positive_int(payload.get("max_context")) or _parse_positive_int(max_context)
    ctx_label = _format_context_label(ctx_val)
    if ctx_label:
        if kv_format:
            parts.append(f"{ctx_label} ({kv_format} KV)")
        else:
            parts.append(ctx_label)
    return " · ".join(parts) if parts else fallback


async def _probe_x570_replica(
    llama_client: Any,
    base_url: str,
    *,
    replica_index: int | None = None,
) -> dict[str, Any]:
    """Probe one x570 llama-server instance for /health, /v1/models, /slots, and /props."""
    (ok, payload), models = await asyncio.gather(
        _probe_json_health(llama_client, f"{base_url}/health"),
        _probe_models_metadata(llama_client, base_url),
    )
    ready, status = _resolve_backend_state(ok, payload, models.get("status_value"))
    model_id = str(models.get("model_id") or "x570-llm")
    if ready:
        slots_raw, props = await asyncio.gather(
            _probe_strata_slots(llama_client, base_url, model_query=model_id),
            _probe_x570_props(llama_client, base_url, model_id),
        )
    else:
        slots_raw, props = [], {}

    port = extract_port_label(base_url, ":8087")
    slots: list[dict[str, Any]] = []
    for slot in slots_raw:
        entry = dict(slot)
        if replica_index is not None:
            entry["replica"] = replica_index
            entry["replica_port"] = port
        slots.append(entry)

    slot_ctx = _parse_positive_int(slots[0]["n_ctx"]) if slots else None
    max_ctx = slot_ctx or _parse_positive_int(payload.get("max_context")) or models.get("max_context")
    live_slots: int | None = (
        len(slots) if ready and slots else (props.get("total_slots") or models.get("total_slots")) if ready else 0
    )
    active_slots = sum(1 for s in slots if s.get("is_processing"))
    return {
        "url": base_url,
        "port": port,
        "online": ready,
        "loaded": ready,
        "status": status,
        "payload": payload,
        "model_id": model_id,
        "model_label": props.get("model_label") or models.get("model_label"),
        "max_context": max_ctx,
        "kv_format": models.get("kv_format"),
        "slots": slots,
        "live_slots": live_slots,
        "active_slots": active_slots,
    }


def _aggregate_x570_replicas(
    replicas: Sequence[Mapping[str, Any]],
    *,
    gateway_base: str,
) -> dict[str, Any]:
    """Aggregate health, slots, active slots, and context across DP=N x570 llama-server replicas."""
    replicas_total = len(replicas)
    online_replicas = [rep for rep in replicas if rep["online"]]
    replicas_online = len(online_replicas)
    ready = replicas_online > 0

    if replicas_online == replicas_total:
        status = "online"
        replica_status = f"{replicas_online}/{replicas_total} replicas online"
    elif replicas_online > 0:
        status = "degraded"
        if replicas_total == 2 and replicas[0]["online"] and not replicas[1]["online"]:
            replica_status = "1/2 GPU-0 lease fallback"
        else:
            replica_status = f"{replicas_online}/{replicas_total} replicas online"
    else:
        if any(rep["status"] == "loading" for rep in replicas):
            status = "loading"
        elif any(rep["status"] == "unloaded" for rep in replicas):
            status = "unloaded"
        else:
            status = "offline"
        replica_status = f"0/{replicas_total} replicas {status}"

    slots = [slot for rep in online_replicas for slot in rep["slots"]]
    active_slots = sum(int(rep["active_slots"]) for rep in online_replicas)
    known_live = [int(rep["live_slots"]) for rep in online_replicas if rep["live_slots"] is not None]
    live_slots: int | None = sum(known_live) if known_live else (None if ready else 0)

    ctx_values = [int(rep["max_context"]) for rep in online_replicas if _parse_positive_int(rep.get("max_context"))]
    per_replica_ctx = min(ctx_values) if ctx_values else None
    aggregate_ctx = sum(ctx_values) if ctx_values else None
    if per_replica_ctx is None:
        context_label = ""
    elif aggregate_ctx is not None and aggregate_ctx > per_replica_ctx:
        context_label = f"{_format_tokens_short(per_replica_ctx)}/rep · {_format_tokens_short(aggregate_ctx)} agg"
    else:
        context_label = _format_context_label(per_replica_ctx)

    ordered = [*online_replicas, *(rep for rep in replicas if not rep["online"])]
    kv_format = next((rep["kv_format"] for rep in ordered if rep.get("kv_format")), None)
    model_label = (
        next((rep["model_label"] for rep in ordered if rep.get("model_label")), None)
        or (os.getenv("X570_LLM_MODEL_LABEL") or "").strip()
        or DEFAULT_X570_MODEL_LABEL
    )
    model_id = str(next((rep["model_id"] for rep in ordered if rep.get("model_id")), "x570-llm"))

    engine_name = "llama-server"
    for rep in online_replicas:
        payload = rep.get("payload")
        if isinstance(payload, Mapping):
            svc = payload.get("service") or payload.get("engine")
            if isinstance(svc, str) and svc.strip():
                engine_name = svc.strip()
                break

    detail_parts = [engine_name, replica_status]
    if context_label:
        detail_parts.append(f"{context_label} ({kv_format} KV)" if kv_format else context_label)

    replicas_summary = [
        {
            "index": idx,
            "port": rep["port"],
            "online": rep["online"],
            "loaded": rep["loaded"],
            "status": rep["status"],
            "live_slots": rep["live_slots"],
            "active_slots": rep["active_slots"],
            "max_context": rep["max_context"],
            "context_label": _format_context_label(rep["max_context"]),
            "kv_format": rep["kv_format"],
        }
        for idx, rep in enumerate(replicas)
    ]

    return {
        "online": ready,
        "loaded": ready,
        "status": status,
        "port": extract_port_label(gateway_base, ":8087"),
        "detail": " · ".join(detail_parts),
        "model_label": model_label,
        "active_model_id": model_id,
        "max_context": per_replica_ctx,
        "aggregate_context": aggregate_ctx,
        "context_label": context_label,
        "kv_format": kv_format,
        "slots": slots,
        "live_slots": live_slots,
        "active_slots": active_slots,
        "replicas": replicas_summary,
        "replicas_online": replicas_online,
        "replicas_total": replicas_total,
        "replica_status": replica_status,
    }


async def probe_backend_health(
    llama_client_fn: Callable[[], Any],
    http_client_fn: Callable[[], Any],
    *,
    endpoints: Mapping[str, str],
    x570_replica_urls: Sequence[str] | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Concurrently probe local inference and companion services with short timeouts and 10s cache."""
    now = time.monotonic()
    cached = _backend_health_cache["data"]
    if (
        not force_refresh
        and cached is not None
        and (now - _backend_health_cache["fetched_at"] < BACKEND_HEALTH_CACHE_TTL)
    ):
        return cached

    llama_client = llama_client_fn()
    http_client = http_client_fn()

    x570_base = strip_v1_suffix(endpoints["x570_llm"])
    gx10_base = strip_v1_suffix(endpoints["gx10_llm"])
    embed_base = strip_v1_suffix(endpoints["local_embed"])
    clf_base = strip_v1_suffix(endpoints["local_classifier"])
    stt_base = strip_v1_suffix(endpoints["local_stt"])
    free_base = strip_v1_suffix(endpoints["freellmapi"])
    hindsight_base = strip_v1_suffix(endpoints["hindsight"])

    resolved_replicas = (
        [strip_v1_suffix(url) for url in x570_replica_urls if strip_v1_suffix(url)]
        if x570_replica_urls is not None
        else parse_replica_urls(os.getenv("X570_LLM_REPLICA_URLS"))
    )

    x570_probe_tasks = (
        [_probe_x570_replica(llama_client, url, replica_index=idx) for idx, url in enumerate(resolved_replicas)]
        if resolved_replicas
        else [_probe_x570_replica(llama_client, x570_base)]
    )

    x570_probed, other_health, gx10_models, gx10_slots_raw = await asyncio.gather(
        asyncio.gather(*x570_probe_tasks),
        asyncio.gather(
            _probe_json_health(llama_client, f"{gx10_base}/health"),
            _probe_json_health(llama_client, f"{embed_base}/health"),
            _probe_json_health(llama_client, f"{clf_base}/health"),
            _probe_json_health(http_client, f"{stt_base}/health"),
            _probe_json_health(http_client, f"{free_base}/"),
            _probe_json_health(http_client, f"{hindsight_base}/health"),
        ),
        _probe_models_metadata(llama_client, gx10_base),
        _probe_strata_slots(llama_client, gx10_base),
    )
    (
        (gx10_ok, gx10_payload),
        (embed_ok, embed_payload),
        (clf_ok, clf_payload),
        (stt_ok, stt_payload),
        (free_ok, _),
        (hindsight_ok, hindsight_payload),
    ) = other_health

    if resolved_replicas:
        x570_entry = _aggregate_x570_replicas(x570_probed, gateway_base=x570_base)
    else:
        rep = x570_probed[0]
        x570_label = rep["model_label"] or (os.getenv("X570_LLM_MODEL_LABEL") or "").strip() or DEFAULT_X570_MODEL_LABEL
        x570_entry = {
            "online": rep["online"],
            "loaded": rep["loaded"],
            "status": rep["status"],
            "port": rep["port"],
            "detail": _format_engine_detail(
                rep["payload"],
                fallback="llama-server",
                max_context=rep["max_context"],
                kv_format=rep["kv_format"],
            ),
            "model_label": x570_label,
            "active_model_id": rep["model_id"],
            "max_context": rep["max_context"],
            "aggregate_context": rep["max_context"],
            "context_label": _format_context_label(rep["max_context"]),
            "kv_format": rep["kv_format"],
            "slots": rep["slots"],
            "live_slots": rep["live_slots"],
            "active_slots": rep["active_slots"],
            "replicas": [],
            "replicas_online": 1 if rep["online"] else 0,
            "replicas_total": 1,
            "replica_status": "",
        }

    gx10_ready, gx10_status = _resolve_backend_state(gx10_ok, gx10_payload, gx10_models.get("status_value"))
    gx10_slots = gx10_slots_raw if gx10_ready else []
    gx10_slot_ctx = _parse_positive_int(gx10_slots[0]["n_ctx"]) if gx10_slots else None
    gx10_max_ctx = (
        _parse_positive_int(gx10_payload.get("max_context")) or gx10_models.get("max_context") or gx10_slot_ctx
    )
    gx10_label = (
        gx10_models.get("model_label") or (os.getenv("GX10_LLM_MODEL_LABEL") or "").strip() or DEFAULT_GX10_MODEL_LABEL
    )
    gx10_kv = gx10_models.get("kv_format")
    gx10_live_slots: int | None = (
        len(gx10_slots) if gx10_ready and gx10_slots else gx10_models.get("total_slots") if gx10_ready else 0
    )

    result: dict[str, Any] = {
        "x570_llm": x570_entry,
        "gx10_llm": {
            "online": gx10_ready,
            "loaded": gx10_ready,
            "status": gx10_status,
            "port": extract_port_label(gx10_base, "192.168.0.31:8080"),
            "detail": _format_engine_detail(
                gx10_payload, fallback="basalt", max_context=gx10_max_ctx, kv_format=gx10_kv
            ),
            "model_label": gx10_label,
            "active_model_id": str(gx10_models.get("model_id") or "gx10-llm"),
            "max_context": gx10_max_ctx,
            "aggregate_context": gx10_max_ctx,
            "context_label": _format_context_label(gx10_max_ctx),
            "kv_format": gx10_kv,
            "slots": gx10_slots,
            "live_slots": gx10_live_slots,
            "active_slots": sum(1 for s in gx10_slots if s.get("is_processing")),
            "replicas": [],
            "replicas_online": 1 if gx10_ready else 0,
            "replicas_total": 1,
            "replica_status": "",
        },
        "local_embed": {
            "online": embed_ok,
            "port": extract_port_label(embed_base, ":8083"),
            "detail": _format_engine_detail(embed_payload, fallback="llama-router"),
        },
        "local_classifier": {
            "online": clf_ok,
            "port": extract_port_label(clf_base, ":8086"),
            "detail": _format_engine_detail(clf_payload, fallback="system-one"),
        },
        "local_stt": {
            "online": stt_ok,
            "port": extract_port_label(stt_base, ":8084"),
            "detail": _format_engine_detail(stt_payload, fallback="whisper"),
        },
        "freellmapi": {
            "online": free_ok,
            "port": extract_port_label(free_base, ":3015"),
            "detail": "free overflow",
        },
        "hindsight": {
            "online": hindsight_ok,
            "port": extract_port_label(hindsight_base, ":8888"),
            "detail": str(hindsight_payload.get("status") or "memory API"),
        },
    }
    _backend_health_cache["data"] = result
    _backend_health_cache["fetched_at"] = now
    return result


def build_health_groups(
    *,
    core_statuses: Mapping[str, bool],
    backend_health: Mapping[str, Mapping[str, Any]],
    ports: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build grouped System Health Map rows for rendering and polling updates."""

    def _entry(key: str, default_port: str, default_detail: str) -> tuple[bool, str, str, str]:
        info = backend_health.get(key)
        if isinstance(info, Mapping):
            online = bool(info.get("online", False))
            status = str(info.get("status") or ("online" if online else "offline"))
            return (
                online,
                str(info.get("port") or default_port),
                str(info.get("detail") or default_detail),
                status,
            )
        return False, default_port, default_detail, "offline"

    x570_ok, x570_port, x570_detail, x570_status = _entry("x570_llm", ":8087", "llama-server")
    gx10_ok, gx10_port, gx10_detail, gx10_status = _entry("gx10_llm", "192.168.0.31:8080", "basalt")
    embed_ok, embed_port, embed_detail, _ = _entry("local_embed", ":8083", "llama-router")
    clf_ok, clf_port, clf_detail, _ = _entry("local_classifier", ":8086", "system-one")
    stt_ok, stt_port, stt_detail, _ = _entry("local_stt", ":8084", "whisper")
    free_ok, free_port, free_detail, _ = _entry("freellmapi", ":3015", "free overflow")
    hs_ok, hs_port, hs_detail, _ = _entry("hindsight", ":8888", "memory API")

    return [
        {
            "title": "Core Gateway",
            "services": [
                {
                    "id": "router-status",
                    "name": "Triage Router",
                    "port": f":{ports.get('router', '5000')}",
                    "detail": "Switchyard + sticky pool",
                    "online": True,
                },
                {
                    "id": "litellm-status",
                    "name": "LiteLLM Proxy",
                    "port": f":{ports.get('litellm', '4000')}",
                    "detail": "DB model registry",
                    "online": bool(core_statuses.get("litellm", False)),
                },
                {
                    "id": "valkey-status",
                    "name": "Valkey Cache",
                    "port": f":{ports.get('valkey', '6379')}",
                    "detail": "pins + stats + cutoff",
                    "online": bool(core_statuses.get("valkey", False)),
                },
                {
                    "id": "langfuse-status",
                    "name": "Langfuse Traces",
                    "port": f":{ports.get('langfuse', '3001')}",
                    "detail": "v4 OTEL observability",
                    "online": bool(core_statuses.get("langfuse", False)),
                },
            ],
        },
        {
            "title": "Local Inference Pool",
            "services": [
                {
                    "id": "x570-llm-status",
                    "name": "x570-llm",
                    "port": x570_port,
                    "detail": x570_detail,
                    "online": x570_ok,
                    "status": x570_status,
                },
                {
                    "id": "gx10-llm-status",
                    "name": "gx10-llm",
                    "port": gx10_port,
                    "detail": gx10_detail,
                    "online": gx10_ok,
                    "status": gx10_status,
                },
                {
                    "id": "llama-server-status",
                    "name": "local-embed",
                    "port": embed_port,
                    "detail": embed_detail,
                    "online": embed_ok,
                },
                {
                    "id": "classifier-status",
                    "name": "local-classifier",
                    "port": clf_port,
                    "detail": clf_detail,
                    "online": clf_ok,
                },
                {
                    "id": "stt-status",
                    "name": "local-stt",
                    "port": stt_port,
                    "detail": stt_detail,
                    "online": stt_ok,
                },
            ],
        },
        {
            "title": "Overflow & Memory",
            "services": [
                {
                    "id": "freellmapi-status",
                    "name": "FreeLLMAPI",
                    "port": free_port,
                    "detail": free_detail,
                    "online": free_ok,
                },
                {
                    "id": "hindsight-status",
                    "name": "Hindsight",
                    "port": hs_port,
                    "detail": hs_detail,
                    "online": hs_ok,
                },
            ],
        },
    ]


def resolve_console_links(
    request: Any,
    *,
    langfuse_url: str,
    litellm_url: str,
) -> list[dict[str, str]]:
    """Build quick console links for all active LAN observability, proxy, agent, and memory UIs."""
    domain = (os.getenv("ROUTING_DOMAIN") or "vendeuvre.lan").strip() or "vendeuvre.lan"
    base_url_env = os.getenv("PUBLIC_BASE_URL") or os.getenv("BASEURL") or os.getenv("BASE_URL") or ""
    if base_url_env:
        parsed = urlparse(base_url_env if "://" in base_url_env else f"https://{base_url_env}")
        host = parsed.hostname or ""
        scheme = parsed.scheme if parsed.scheme in ("http", "https") else "https"
    else:
        host = getattr(getattr(request, "base_url", None), "hostname", None) or "localhost"
        req_scheme = getattr(getattr(request, "url", None), "scheme", None)
        scheme = req_scheme if req_scheme in ("http", "https") else "https"

    is_lan_domain = bool(host == domain or host.endswith("." + domain))
    if is_lan_domain:
        clean_domain = re.sub(r"^(?:dashboard|llm-routing|llm|dev)\.", "", domain)
        hermes_url = f"{scheme}://hermes.{clean_domain}"
        hindsight_url = f"{scheme}://hindsight.{clean_domain}"
        freellmapi_url = f"{scheme}://freellmapi.{clean_domain}"
        coroot_url = f"{scheme}://coroot.{clean_domain}"
    else:
        host_fmt = f"[{host}]" if ":" in host else (host or "localhost")
        hermes_url = f"http://{host_fmt}:9119"
        hindsight_url = f"http://{host_fmt}:9999"
        freellmapi_url = f"http://{host_fmt}:3015"
        coroot_url = f"http://{host_fmt}:8080"

    return [
        {"badge": "LANGFUSE", "color": "#e879f9", "label": "Observability UI", "url": langfuse_url},
        {"badge": "LITELLM", "color": "#34d399", "label": "Admin UI", "url": litellm_url},
        {"badge": "HERMES", "color": "#38bdf8", "label": "Agent Webapp", "url": hermes_url},
        {"badge": "HINDSIGHT", "color": "#a78bfa", "label": "Memory Control Plane", "url": hindsight_url},
        {"badge": "FREELLMAPI", "color": "#fbbf24", "label": "Free Overflow UI", "url": freellmapi_url},
        {"badge": "COROOT", "color": "#fb923c", "label": "APM & Metrics", "url": coroot_url},
    ]
