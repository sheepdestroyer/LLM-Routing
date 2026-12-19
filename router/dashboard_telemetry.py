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

logger = logging.getLogger("llm-routing-dashboard")

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
OPENROUTER_SPEND_CACHE_TTL = 60.0
BACKEND_HEALTH_CACHE_TTL = 10.0
MAX_RECENT_DECISIONS = 15
MAX_RECENT_ACTIVITY = 25
LOCAL_MODEL_PREFIXES: tuple[str, ...] = ("local-", "x570-", "gx10-")
DEFAULT_GOOGLE_ULTRA_QUOTA_LOG = "/config/google-ultra-quota/quota.jsonl"

_openrouter_spend_cache: dict[str, Any] = {"data": None, "fetched_at": 0.0}
_backend_health_cache: dict[str, Any] = {"data": None, "fetched_at": 0.0}


def reset_telemetry_caches() -> None:
    """Clear in-memory dashboard telemetry caches (primarily for tests)."""
    _openrouter_spend_cache["data"] = None
    _openrouter_spend_cache["fetched_at"] = 0.0
    _backend_health_cache["data"] = None
    _backend_health_cache["fetched_at"] = 0.0


def is_local_model(model: str) -> bool:
    """Return True when a target model name executes on the local LAN inference pool."""
    return model.startswith(LOCAL_MODEL_PREFIXES)


def strip_v1_suffix(url: str) -> str:
    """Normalize a base endpoint URL by removing trailing slashes and an optional '/v1' suffix."""
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3].rstrip("/")
    return cleaned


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
    """Return active OpenRouter monthly guardrail cap ($15 in Dec 2026, $10 thereafter unless overridden)."""
    raw = os.getenv("OPENROUTER_MONTHLY_BUDGET_USD")
    if raw is not None and raw.strip():
        parsed = _as_non_negative_float(raw.strip())
        if parsed is not None and parsed > 0.0:
            return round(parsed, 2)
    now = now_utc or datetime.now(UTC)
    if now.year == 2026 and now.month == 12:
        return 15.0
    return 10.0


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


async def _probe_strata_slots(client: Any, base_url: str) -> list[dict[str, Any]]:
    try:
        resp = await client.get(f"{base_url}/slots", timeout=2.0)
        if resp.status_code != 200:
            return []
        payload = resp.json()
        if not isinstance(payload, list):
            return []
        slots: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            slots.append(
                {
                    "id": item.get("id", 0),
                    "is_processing": bool(item.get("is_processing", False)),
                    "n_ctx": int(item.get("n_ctx", 0) or 0),
                    "n_prompt_tokens": int(item.get("n_prompt_tokens", 0) or 0),
                }
            )
        return slots
    except Exception:
        return []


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


def _format_engine_detail(payload: Mapping[str, Any], *, fallback: str = "") -> str:
    parts: list[str] = []
    service = payload.get("service") or payload.get("engine")
    if isinstance(service, str) and service.strip():
        parts.append(service.strip())
    max_ctx = payload.get("max_context")
    if isinstance(max_ctx, int) and max_ctx > 0:
        parts.append(f"{max_ctx // 1024}k ctx")
    return " · ".join(parts) if parts else fallback


async def probe_backend_health(
    llama_client_fn: Callable[[], Any],
    http_client_fn: Callable[[], Any],
    *,
    endpoints: Mapping[str, str],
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

    health_results, x570_slots = await asyncio.gather(
        asyncio.gather(
            _probe_json_health(llama_client, f"{x570_base}/health"),
            _probe_json_health(llama_client, f"{gx10_base}/health"),
            _probe_json_health(llama_client, f"{embed_base}/health"),
            _probe_json_health(llama_client, f"{clf_base}/health"),
            _probe_json_health(http_client, f"{stt_base}/health"),
            _probe_json_health(http_client, f"{free_base}/"),
            _probe_json_health(http_client, f"{hindsight_base}/health"),
        ),
        _probe_strata_slots(llama_client, x570_base),
    )
    (
        (x570_ok, x570_payload),
        (gx10_ok, gx10_payload),
        (embed_ok, embed_payload),
        (clf_ok, clf_payload),
        (stt_ok, stt_payload),
        (free_ok, _),
        (hindsight_ok, hindsight_payload),
    ) = health_results

    x570_ready = _is_engine_loaded(x570_ok, x570_payload)
    gx10_ready = _is_engine_loaded(gx10_ok, gx10_payload)

    result: dict[str, Any] = {
        "x570_llm": {
            "online": x570_ready,
            "port": extract_port_label(x570_base, ":8087"),
            "detail": _format_engine_detail(x570_payload, fallback="llama-server"),
            "slots": x570_slots,
            "loaded": x570_ready,
        },
        "gx10_llm": {
            "online": gx10_ready,
            "port": extract_port_label(gx10_base, "192.168.0.31:8080"),
            "detail": _format_engine_detail(gx10_payload, fallback="basalt"),
            "loaded": gx10_ready,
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

    def _entry(key: str, default_port: str, default_detail: str) -> tuple[bool, str, str]:
        info = backend_health.get(key)
        if isinstance(info, Mapping):
            return (
                bool(info.get("online", False)),
                str(info.get("port") or default_port),
                str(info.get("detail") or default_detail),
            )
        return False, default_port, default_detail

    x570_ok, x570_port, x570_detail = _entry("x570_llm", ":8087", "llama-server")
    gx10_ok, gx10_port, gx10_detail = _entry("gx10_llm", "192.168.0.31:8080", "basalt")
    embed_ok, embed_port, embed_detail = _entry("local_embed", ":8083", "llama-router")
    clf_ok, clf_port, clf_detail = _entry("local_classifier", ":8086", "system-one")
    stt_ok, stt_port, stt_detail = _entry("local_stt", ":8084", "whisper")
    free_ok, free_port, free_detail = _entry("freellmapi", ":3015", "free overflow")
    hs_ok, hs_port, hs_detail = _entry("hindsight", ":8888", "memory API")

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
                },
                {
                    "id": "gx10-llm-status",
                    "name": "gx10-llm",
                    "port": gx10_port,
                    "detail": gx10_detail,
                    "online": gx10_ok,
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
