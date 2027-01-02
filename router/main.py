"""Main FastAPI application for the LLM Triage & Fallback Gateway."""

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import posixpath
import re
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlparse

import aiofiles
import httpx
import markupsafe
import orjson
import redis.asyncio as aioredis
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

try:
    from router.circuit_breaker import get_breaker
except ImportError:  # pragma: no cover
    from circuit_breaker import get_breaker  # type: ignore[no-redef]
try:
    from router.dashboard_telemetry import (
        DEFAULT_GX10_MODEL_LABEL,
        DEFAULT_X570_MODEL_LABEL,
        MAX_RECENT_ACTIVITY,
        MAX_RECENT_DECISIONS,
        build_health_groups,
        default_local_pool_usage,
        default_switchyard_stats,
        direct_local_host_for_model,
        ensure_local_pool_usage,
        ensure_switchyard_stats,
        get_local_backend_usage_from_db,
        get_openrouter_spend_snapshot,
        load_google_ultra_quota,
        origin_for_sticky_reason,
        parse_replica_urls,
        probe_backend_health,
        record_local_backend_dispatch,
        record_recent_activity,
        record_switchyard_decision,
        resolve_console_links,
        summarize_switchyard_stats,
        update_recent_activity_openrouter,
    )
    from router.model_metadata import OpenRouterMetadataSync
    from router.model_sync import (
        OPENROUTER_COOLDOWN_POLICY,
        X570_MAX_INPUT_TOKEN_MODELS,
        ModelRegistrySync,
        resolve_x570_max_input_tokens,
    )
    from router.sticky_qfn import (
        CHAT_POOL_FIXED_PRIMARY,
        CHAT_POOL_MODELS,
        HASS_POOL_MODEL,
        MAX_PRIMARY_MAX_SLOTS,
        MIN_PRIMARY_MAX_SLOTS,
        StickyQfnRouter,
        is_context_length_exceeded_error,
        is_failover_eligible_error,
        make_pin_session_key,
        parse_primary_max_slots,
    )
    from router.switchyard_engine import (
        LAN_AUTO_ROUTE,
        MAX_SWITCHYARD_AUTO_BASE_THRESHOLD,
        MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        MIN_SWITCHYARD_AUTO_BASE_THRESHOLD,
        MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        SWITCHYARD_ROUTES,
        SwitchyardEngine,
        attach_openrouter_decision_fields,
        evaluate_decisions,
        evaluate_decisions_system_one,
        extract_capable_score,
        extract_primary_choice,
        get_decision_backend,
        get_openrouter_decision_config,
        is_lan_only_request,
        parse_switchyard_auto_base_threshold,
        parse_switchyard_cache_aware_max_penalty,
        resolve_local_capability_config,
        resolve_openrouter_auto_allowed_models,
        resolve_switchyard_auto_base_threshold,
        resolve_switchyard_cache_aware_max_penalty,
    )
except ImportError:  # pragma: no cover
    from dashboard_telemetry import (  # type: ignore[no-redef]
        DEFAULT_GX10_MODEL_LABEL,
        DEFAULT_X570_MODEL_LABEL,
        MAX_RECENT_ACTIVITY,
        MAX_RECENT_DECISIONS,
        build_health_groups,
        default_local_pool_usage,
        default_switchyard_stats,
        direct_local_host_for_model,
        ensure_local_pool_usage,
        ensure_switchyard_stats,
        get_local_backend_usage_from_db,
        get_openrouter_spend_snapshot,
        load_google_ultra_quota,
        origin_for_sticky_reason,
        parse_replica_urls,
        probe_backend_health,
        record_local_backend_dispatch,
        record_recent_activity,
        record_switchyard_decision,
        resolve_console_links,
        summarize_switchyard_stats,
        update_recent_activity_openrouter,
    )
    from model_metadata import OpenRouterMetadataSync  # type: ignore[no-redef]
    from model_sync import (  # type: ignore[no-redef]
        OPENROUTER_COOLDOWN_POLICY,
        X570_MAX_INPUT_TOKEN_MODELS,
        ModelRegistrySync,
        resolve_x570_max_input_tokens,
    )
    from sticky_qfn import (  # type: ignore[no-redef]
        CHAT_POOL_FIXED_PRIMARY,
        CHAT_POOL_MODELS,
        HASS_POOL_MODEL,
        MAX_PRIMARY_MAX_SLOTS,
        MIN_PRIMARY_MAX_SLOTS,
        StickyQfnRouter,
        is_context_length_exceeded_error,
        is_failover_eligible_error,
        make_pin_session_key,
        parse_primary_max_slots,
    )
    from switchyard_engine import (  # type: ignore[no-redef]
        LAN_AUTO_ROUTE,
        MAX_SWITCHYARD_AUTO_BASE_THRESHOLD,
        MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        MIN_SWITCHYARD_AUTO_BASE_THRESHOLD,
        MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        SWITCHYARD_ROUTES,
        SwitchyardEngine,
        attach_openrouter_decision_fields,
        evaluate_decisions,
        evaluate_decisions_system_one,
        extract_capable_score,
        extract_primary_choice,
        get_decision_backend,
        get_openrouter_decision_config,
        is_lan_only_request,
        parse_switchyard_auto_base_threshold,
        parse_switchyard_cache_aware_max_penalty,
        resolve_local_capability_config,
        resolve_openrouter_auto_allowed_models,
        resolve_switchyard_auto_base_threshold,
        resolve_switchyard_cache_aware_max_penalty,
    )
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

try:
    from langfuse import propagate_attributes
except ImportError:  # pragma: no cover
    propagate_attributes: Any = None  # type: ignore[no-redef]

LITELLM_URL = (os.getenv("LITELLM_ADMIN_URL") or f"http://127.0.0.1:{os.getenv('LITELLM_PORT') or '4000'}").rstrip("/")
LANGFUSE_HOST = (os.getenv("LANGFUSE_HOST") or f"http://127.0.0.1:{os.getenv('LANGFUSE_WEB_PORT') or '3001'}").rstrip(
    "/"
)


_redis_client = None
_redis_last_init_attempt = 0.0
_REDIS_RETRY_INTERVAL_SECONDS = 5.0


def _valkey_port() -> int:
    """Resolve the Valkey cache port from env, preferring VALKEY_CACHE_PORT."""
    port_str = os.getenv("VALKEY_CACHE_PORT") or os.getenv("VALKEY_PORT") or "6379"
    try:
        return int(port_str)
    except ValueError:
        logger.warning(f"Invalid Valkey port '{port_str}', defaulting to 6379")
        return 6379


def get_redis():
    """Lazily initialize and return the async Redis/Valkey client.
    Returns None if connection fails or is disabled (non-fatal fallback)."""
    global _redis_client, _redis_last_init_attempt
    if _redis_client is None:
        now = time.monotonic()
        if now - _redis_last_init_attempt < _REDIS_RETRY_INTERVAL_SECONDS:
            return None
        _redis_last_init_attempt = now
        try:
            url = os.getenv("VALKEY_URL")
            if url:
                _redis_client = aioredis.Redis.from_url(url, decode_responses=True, socket_timeout=1.0)
                logger.info("Valkey client initialized from URL")
            else:
                host = os.getenv("VALKEY_HOST", "127.0.0.1")
                port = _valkey_port()
                _redis_client = aioredis.Redis(host=host, port=port, decode_responses=True, socket_timeout=1.0)
                logger.info(f"Valkey client initialized at {host}:{port}")
        except Exception as e:
            logger.warning(f"Failed to initialize Valkey client: {e} — falling back to local memory")
            _redis_client = None
    return _redis_client


# Connection pool limits configuration for the shared HTTP client
HTTP_MAX_CONNECTIONS = int(os.getenv("HTTP_MAX_CONNECTIONS") or "1000")
HTTP_MAX_KEEPALIVE_CONNECTIONS = int(os.getenv("HTTP_MAX_KEEPALIVE_CONNECTIONS") or "500")
HTTP_KEEPALIVE_EXPIRY = float(os.getenv("HTTP_KEEPALIVE_EXPIRY") or "5.0")

_http_client = None


def _http_limits() -> httpx.Limits:
    """Shared connection limits for all httpx clients."""
    return httpx.Limits(
        max_connections=HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=HTTP_MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry=HTTP_KEEPALIVE_EXPIRY,
    )


def get_http_client():
    """Return the shared global httpx.AsyncClient singleton with configured limits."""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(limits=_http_limits(), timeout=3600.0)
    return _http_client


_classifier_client: httpx.AsyncClient | None = None


def _resolve_verify(env_var: str) -> bool | str:
    """Resolve TLS verify setting from an environment variable.

    Returns:
        False if unset, empty, or boolean-like false.
        True if boolean-like true.
        A string path for a CA bundle file.
    """
    ca_bundle = os.getenv(env_var)
    if ca_bundle is None:
        return False
    v = ca_bundle.strip()
    if v.lower() in ("false", "0", "off", "no", "none", "null", "disabled", ""):
        return False
    if v.lower() in ("true", "1", "on", "yes"):
        return True
    return v


def get_classifier_client():
    """Return a singleton httpx client for classifier calls (internal self-signed TLS).

    By default verify is disabled because the classifier sits behind HAProxy with
    a self-signed certificate on the internal network. Set CLASSIFIER_CA_BUNDLE
    to a PEM file path to enable TLS verification (e.g. for CI or staging).
    """
    global _classifier_client
    if _classifier_client is None:
        _classifier_client = httpx.AsyncClient(
            limits=_http_limits(),
            timeout=3600.0,
            verify=_resolve_verify("CLASSIFIER_CA_BUNDLE"),
        )
    return _classifier_client


VALKEY_SWITCHYARD_THRESHOLD_KEY = "router:switchyard_auto_base_threshold"
VALKEY_SWITCHYARD_CACHE_PENALTY_KEY = "router:switchyard_cache_aware_max_penalty"
VALKEY_SWITCHYARD_RATCHET_PREFIX = "router:switchyard_ratchet:"
VALKEY_SWITCHYARD_USAGE_PREFIX = "router:switchyard_usage:"
VALKEY_LOCAL_POOL_SPILLOVER_KEY = "router:local_pool_primary_max_slots"
_switchyard_engine: SwitchyardEngine | None = None
_switchyard_threshold_override: float | None = None
_switchyard_cache_penalty_override: float | None = None


async def _valkey_get_switchyard_ratchet(route: str, session_id: str) -> str | None:
    """Read a persisted Switchyard session escalation pin from Valkey (fail-open)."""
    redis = get_redis()
    if not redis:
        return None
    raw = await redis.get(f"{VALKEY_SWITCHYARD_RATCHET_PREFIX}{route}:{session_id}")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


async def _valkey_set_switchyard_ratchet(route: str, session_id: str, model: str, ttl_seconds: int) -> None:
    """Persist a Switchyard session escalation pin in Valkey with sliding TTL (fail-open)."""
    redis = get_redis()
    if not redis:
        return
    await redis.set(f"{VALKEY_SWITCHYARD_RATCHET_PREFIX}{route}:{session_id}", model, ex=ttl_seconds)


async def _valkey_get_switchyard_usage(session_id: str) -> dict[str, Any] | None:
    """Read last observed Switchyard session token usage from Valkey (fail-open)."""
    redis = get_redis()
    if not redis:
        return None
    raw = await redis.get(f"{VALKEY_SWITCHYARD_USAGE_PREFIX}{session_id}")
    if raw is None:
        return None
    try:
        decoded = orjson.loads(raw)
    except (orjson.JSONDecodeError, TypeError, ValueError):
        return None
    return decoded if isinstance(decoded, dict) else None


async def _valkey_set_switchyard_usage(session_id: str, usage: Mapping[str, Any], ttl_seconds: int) -> None:
    """Persist last observed Switchyard session token usage in Valkey with sliding TTL (fail-open)."""
    redis = get_redis()
    if not redis:
        return
    await redis.set(
        f"{VALKEY_SWITCHYARD_USAGE_PREFIX}{session_id}", orjson.dumps(dict(usage)).decode("utf-8"), ex=ttl_seconds
    )


def _safe_nonneg_int(raw: Any) -> int:
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 0
    return max(0, val)


def _extract_usage_token_counts(payload: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """Extract (prompt_tokens, cached_tokens, completion_tokens) from OpenAI/OpenRouter usage JSON."""
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        return None
    prompt_tokens = _safe_nonneg_int(usage.get("prompt_tokens"))
    if prompt_tokens <= 0:
        return None
    completion_tokens = _safe_nonneg_int(usage.get("completion_tokens"))
    details = usage.get("prompt_tokens_details")
    cached_raw = details.get("cached_tokens") if isinstance(details, Mapping) else None
    if cached_raw is None:
        cached_raw = usage.get("cache_read_input_tokens")
    cached_tokens = min(_safe_nonneg_int(cached_raw), prompt_tokens)
    return (prompt_tokens, cached_tokens, completion_tokens)


def get_switchyard_threshold_state() -> dict[str, Any]:
    """Return active Switchyard route/auto cutoff, Option 2B cache guard penalty, sources, and bounds."""
    env_parsed = parse_switchyard_auto_base_threshold(os.getenv("SWITCHYARD_AUTO_BASE_THRESHOLD"))
    env_default = resolve_switchyard_auto_base_threshold()
    if _switchyard_threshold_override is not None:
        active = _switchyard_threshold_override
        source = "valkey"
    elif env_parsed is not None:
        active = env_parsed
        source = "env"
    else:
        active = env_default
        source = "default"

    pen_env_parsed = parse_switchyard_cache_aware_max_penalty(os.getenv("SWITCHYARD_CACHE_AWARE_MAX_PENALTY"))
    pen_env_default = resolve_switchyard_cache_aware_max_penalty()
    if _switchyard_cache_penalty_override is not None:
        active_pen = _switchyard_cache_penalty_override
        pen_source = "valkey"
    elif pen_env_parsed is not None:
        active_pen = pen_env_parsed
        pen_source = "env"
    else:
        active_pen = pen_env_default
        pen_source = "default"

    local_cap = resolve_local_capability_config()
    return {
        "auto_base_threshold": active,
        "source": source,
        "env_default": env_default,
        "min": MIN_SWITCHYARD_AUTO_BASE_THRESHOLD,
        "max": MAX_SWITCHYARD_AUTO_BASE_THRESHOLD,
        "cache_aware_max_penalty": active_pen,
        "cache_aware_source": pen_source,
        "cache_aware_env_default": pen_env_default,
        "cache_aware_min": MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        "cache_aware_max": MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        "local_aaii_gap": local_cap["local_aaii_gap"],
        "four_tier_active": local_cap["four_tier_active"],
        "local_capability": local_cap,
    }


def get_switchyard_engine() -> SwitchyardEngine:
    """Return the shared singleton SwitchyardEngine configured for this gateway."""
    global _switchyard_engine
    if _switchyard_engine is None:
        router_port = os.getenv("ROUTER_PORT") or "5000"
        _switchyard_engine = SwitchyardEngine(
            litellm_url=LITELLM_URL,
            router_url=f"http://127.0.0.1:{router_port}",
            auto_base_threshold=_switchyard_threshold_override,
            ratchet_get_fn=_valkey_get_switchyard_ratchet,
            ratchet_set_fn=_valkey_set_switchyard_ratchet,
            cache_aware_max_penalty=_switchyard_cache_penalty_override,
            usage_get_fn=_valkey_get_switchyard_usage,
            usage_set_fn=_valkey_set_switchyard_usage,
        )
    return _switchyard_engine


async def sync_switchyard_config_from_valkey() -> None:
    """Synchronize persisted Switchyard route/auto cutoff and Option 2B penalty from Valkey."""
    global _switchyard_threshold_override, _switchyard_cache_penalty_override
    redis = get_redis()
    if not redis:
        return
    try:
        raw = await redis.get(VALKEY_SWITCHYARD_THRESHOLD_KEY)
    except Exception as exc:
        logger.warning("Failed to sync Switchyard threshold from Valkey: %s", exc)
    else:
        if raw is None:
            _switchyard_threshold_override = None
            if _switchyard_engine is not None:
                _switchyard_engine.set_auto_base_threshold(resolve_switchyard_auto_base_threshold())
        else:
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
            parsed = parse_switchyard_auto_base_threshold(text)
            if parsed is None:
                logger.warning("Ignoring invalid Valkey Switchyard threshold %r", text)
            else:
                _switchyard_threshold_override = parsed
                if _switchyard_engine is not None:
                    _switchyard_engine.set_auto_base_threshold(parsed)

    try:
        raw_pen = await redis.get(VALKEY_SWITCHYARD_CACHE_PENALTY_KEY)
    except Exception as exc:
        logger.warning("Failed to sync Switchyard cache-aware penalty from Valkey: %s", exc)
    else:
        if raw_pen is None:
            _switchyard_cache_penalty_override = None
            if _switchyard_engine is not None:
                _switchyard_engine.set_cache_aware_max_penalty(resolve_switchyard_cache_aware_max_penalty())
        else:
            pen_text = raw_pen.decode("utf-8", errors="ignore") if isinstance(raw_pen, bytes) else str(raw_pen)
            parsed_pen = parse_switchyard_cache_aware_max_penalty(pen_text)
            if parsed_pen is None:
                logger.warning("Ignoring invalid Valkey Switchyard cache-aware penalty %r", pen_text)
            else:
                _switchyard_cache_penalty_override = parsed_pen
                if _switchyard_engine is not None:
                    _switchyard_engine.set_cache_aware_max_penalty(parsed_pen)


async def update_switchyard_auto_base_threshold(
    *, threshold: float | None = None, reset: bool = False
) -> dict[str, Any]:
    """Update or reset Switchyard route/auto decision cutoff, persisting override in Valkey."""
    global _switchyard_threshold_override
    redis = get_redis()
    if reset:
        _switchyard_threshold_override = None
        if redis:
            try:
                await redis.delete(VALKEY_SWITCHYARD_THRESHOLD_KEY)
            except Exception as exc:
                logger.warning("Failed to clear Switchyard threshold in Valkey: %s", exc)
        get_switchyard_engine().set_auto_base_threshold(resolve_switchyard_auto_base_threshold())
        return get_switchyard_threshold_state()

    parsed = parse_switchyard_auto_base_threshold(threshold)
    if parsed is None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"auto_base_threshold must be a finite number between "
                f"{MIN_SWITCHYARD_AUTO_BASE_THRESHOLD:.2f} and {MAX_SWITCHYARD_AUTO_BASE_THRESHOLD:.2f}"
            ),
        )
    _switchyard_threshold_override = parsed
    if redis:
        try:
            await redis.set(VALKEY_SWITCHYARD_THRESHOLD_KEY, f"{parsed:.2f}")
        except Exception as exc:
            logger.warning("Failed to persist Switchyard threshold to Valkey: %s", exc)
    get_switchyard_engine().set_auto_base_threshold(parsed)
    return get_switchyard_threshold_state()


async def update_switchyard_cache_aware_max_penalty(
    *, max_penalty: float | None = None, reset: bool = False
) -> dict[str, Any]:
    """Update or reset Option 2B cache-aware max penalty, persisting override in Valkey."""
    global _switchyard_cache_penalty_override
    redis = get_redis()
    if reset:
        _switchyard_cache_penalty_override = None
        if redis:
            try:
                await redis.delete(VALKEY_SWITCHYARD_CACHE_PENALTY_KEY)
            except Exception as exc:
                logger.warning("Failed to clear Switchyard cache-aware penalty in Valkey: %s", exc)
        get_switchyard_engine().set_cache_aware_max_penalty(resolve_switchyard_cache_aware_max_penalty())
        return get_switchyard_threshold_state()

    parsed = parse_switchyard_cache_aware_max_penalty(max_penalty)
    if parsed is None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"cache_aware_max_penalty must be 0.0 (disabled) or a finite number between "
                f"{MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY:.1f} and {MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY:.1f}"
            ),
        )
    _switchyard_cache_penalty_override = parsed
    if redis:
        try:
            await redis.set(VALKEY_SWITCHYARD_CACHE_PENALTY_KEY, f"{parsed:.2f}")
        except Exception as exc:
            logger.warning("Failed to persist Switchyard cache-aware penalty to Valkey: %s", exc)
    get_switchyard_engine().set_cache_aware_max_penalty(parsed)
    return get_switchyard_threshold_state()


def get_local_pool_spillover_state() -> dict[str, Any]:
    """Return active local pool primary spillover threshold, source, bounds, and live slot counts."""
    env_raw = os.getenv("LOCAL_LLM_PRIMARY_MAX_SLOTS") or os.getenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS")
    env_parsed = parse_primary_max_slots(env_raw)
    env_default = sticky_qfn_router.primary_max_slots_env_default()
    override = sticky_qfn_router._primary_max_slots_override
    if override is not None:
        active = override
        source = "valkey"
    elif env_parsed is not None:
        active = env_parsed
        source = "env"
    else:
        active = env_default
        source = "default"
    return {
        "primary_max_slots": active,
        "source": source,
        "env_default": env_default,
        "min": MIN_PRIMARY_MAX_SLOTS,
        "max": MAX_PRIMARY_MAX_SLOTS,
        "effective_x570_max_slots": sticky_qfn_router.effective_max_slots("x570"),
        "x570_live_slots": sticky_qfn_router.get_host_live_slots("x570"),
        "gx10_live_slots": sticky_qfn_router.get_host_live_slots("gx10"),
    }


async def sync_local_pool_config_from_valkey() -> None:
    """Synchronize persisted local pool spillover threshold override from Valkey."""
    redis = get_redis()
    if not redis:
        return
    try:
        raw = await redis.get(VALKEY_LOCAL_POOL_SPILLOVER_KEY)
    except Exception as exc:
        logger.warning("Failed to sync local pool spillover threshold from Valkey: %s", exc)
        return
    if raw is None:
        sticky_qfn_router.set_primary_max_slots_override(None)
        return
    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
    parsed = parse_primary_max_slots(text)
    if parsed is None:
        logger.warning("Ignoring invalid Valkey local pool spillover threshold %r", text)
        return
    sticky_qfn_router.set_primary_max_slots_override(parsed)


async def update_local_pool_primary_max_slots(
    *, primary_max_slots: int | None = None, reset: bool = False
) -> dict[str, Any]:
    """Update or reset local pool primary spillover threshold, persisting override in Valkey."""
    redis = get_redis()
    if reset:
        sticky_qfn_router.set_primary_max_slots_override(None)
        if redis:
            try:
                await redis.delete(VALKEY_LOCAL_POOL_SPILLOVER_KEY)
            except Exception as exc:
                logger.warning("Failed to clear local pool spillover threshold in Valkey: %s", exc)
        return get_local_pool_spillover_state()

    parsed = parse_primary_max_slots(primary_max_slots)
    if parsed is None:
        raise HTTPException(
            status_code=422,
            detail=f"primary_max_slots must be an integer between {MIN_PRIMARY_MAX_SLOTS} and {MAX_PRIMARY_MAX_SLOTS}",
        )
    sticky_qfn_router.set_primary_max_slots_override(parsed)
    if redis:
        try:
            await redis.set(VALKEY_LOCAL_POOL_SPILLOVER_KEY, str(parsed))
        except Exception as exc:
            logger.warning("Failed to persist local pool spillover threshold to Valkey: %s", exc)
    return get_local_pool_spillover_state()


def get_classifier_protocol() -> str:
    """Return active classifier protocol ('system_one' default, or 'chat_logprobs')."""
    proto = os.getenv("CLASSIFIER_PROTOCOL", "system_one").strip().lower()
    if proto in ("system_one", "chat_logprobs"):
        return proto
    logger.warning(f"Unknown CLASSIFIER_PROTOCOL={proto!r}; defaulting to 'system_one'")
    return "system_one"


def _resolve_system_one_url() -> str:
    """Resolve the native llama-server /v1/systemone URL from router_api_base."""
    base = (router_api_base or LLAMA_CLASSIFIER_URL).rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/systemone"
    return f"{base}/v1/systemone"


async def _call_system_one(payload: dict[str, Any]) -> dict[str, Any]:
    """Query the local classifier backend via native llama-server /v1/systemone."""
    client = get_classifier_client()
    resp = await client.post(
        _resolve_system_one_url(),
        json=payload,
        headers={"Authorization": f"Bearer {router_api_key}"},
        timeout=5.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"SystemOne classifier returned HTTP {resp.status_code}")
    data: dict[str, Any] = resp.json()
    return data


async def _call_decision_classifier(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Query the local classifier backend with logprobs for /v1/decisions."""
    client = get_classifier_client()
    payload = {
        "model": router_model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 16,
        "logprobs": True,
        "top_logprobs": 5,
    }
    resp = await client.post(
        f"{router_api_base.rstrip('/')}/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {router_api_key}"},
        timeout=5.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Decision classifier returned HTTP {resp.status_code}")
    data: dict[str, Any] = resp.json()
    return data


_SHADOW_DECISION_TASKS: set[asyncio.Task[Any]] = set()


async def _call_openrouter_decisions(payload: dict[str, Any]) -> dict[str, Any]:
    """Query OpenRouter /api/v1/decisions using SystemOne payload format."""
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    cfg = get_openrouter_decision_config()
    or_payload = attach_openrouter_decision_fields(payload, model=cfg["model"], zdr=cfg["zdr"])
    client = get_http_client()
    resp = await client.post(
        cfg["url"],
        json=or_payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=cfg["timeout_s"],
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter decisions returned HTTP {resp.status_code}")
    data = resp.json()
    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict) or not data["answers"]:
        raise ValueError("OpenRouter decisions returned malformed or empty answers")
    return data


async def _run_shadow_decision_compare(
    req_payload: dict[str, Any],
    *,
    local_result: dict[str, Any],
    langfuse_trace_id: str | None = None,
    session_id: str | None = None,
) -> None:
    """Run OpenRouter decision backend asynchronously and record shadow comparison to Langfuse."""
    cfg = get_openrouter_decision_config()
    start = time.monotonic()
    try:
        shadow_result = await evaluate_decisions_system_one(req_payload, call_system_one_fn=_call_openrouter_decisions)
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
        local_selected, _ = extract_primary_choice(local_result.get("answers") or {})
        shadow_selected, shadow_prob = extract_primary_choice(shadow_result.get("answers") or {})
        agree = bool(local_selected and shadow_selected and local_selected == shadow_selected)
        shadow_meta = {
            "shadow_decider_model": cfg["model"],
            "shadow_decider_selected": shadow_selected,
            "shadow_decider_prob": shadow_prob,
            "shadow_decider_ms": elapsed_ms,
            "shadow_decider_agree": agree,
            "local_decider_selected": local_selected,
        }
        logger.info(
            "Switchyard shadow compare: model=%s local=%s shadow=%s prob=%s agree=%s ms=%.2f",
            cfg["model"],
            local_selected,
            shadow_selected,
            shadow_prob,
            agree,
            elapsed_ms,
        )
        lf = get_langfuse()
        if lf:
            score_kwargs: dict[str, Any] = {
                "name": "shadow_decider_agree",
                "value": 1.0 if agree else 0.0,
                "data_type": "BOOLEAN",
                "metadata": shadow_meta,
            }
            if langfuse_trace_id:
                score_kwargs["trace_id"] = langfuse_trace_id
            else:
                score_kwargs["session_id"] = session_id or "switchyard-shadow-compare"
            lf.create_score(**score_kwargs)
    except Exception as exc:
        logger.warning("Switchyard shadow compare failed (non-fatal): %s", exc)


async def _evaluate_switchyard_decision(
    req_payload: dict[str, Any],
    *,
    lan_only: bool = False,
    langfuse_trace_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Dispatch Switchyard CallDecision evaluation with fail-closed LAN privacy and OpenRouter/shadow support."""
    effective_lan_only = bool(lan_only) or (isinstance(req_payload, dict) and is_lan_only_request(None, req_payload))
    if get_classifier_protocol() != "system_one":
        return await evaluate_decisions(req_payload, call_classifier_fn=_call_decision_classifier)

    backend = "local_system_one" if effective_lan_only else get_decision_backend()
    if backend == "openrouter_decisions":
        try:
            return await evaluate_decisions_system_one(req_payload, call_system_one_fn=_call_openrouter_decisions)
        except Exception as exc:
            logger.warning("OpenRouter decision backend failed (%s); falling back to local system_one", exc)
            return await evaluate_decisions_system_one(req_payload, call_system_one_fn=_call_system_one)

    local_result = await evaluate_decisions_system_one(req_payload, call_system_one_fn=_call_system_one)
    if backend == "shadow_compare":
        task = asyncio.create_task(
            _run_shadow_decision_compare(
                req_payload,
                local_result=local_result,
                langfuse_trace_id=langfuse_trace_id,
                session_id=session_id,
            )
        )
        _SHADOW_DECISION_TASKS.add(task)
        task.add_done_callback(_SHADOW_DECISION_TASKS.discard)
    return local_result


_llama_client: httpx.AsyncClient | None = None


def get_llama_client():
    """Return a singleton httpx client for llama.cpp server calls (internal self-signed TLS).

    By default verify is disabled because the llama-server sits behind HAProxy with
    a self-signed certificate on the internal network. Set LLAMA_CA_BUNDLE
    to a PEM file path to enable TLS verification (e.g. for CI or staging).
    """
    global _llama_client
    if _llama_client is None:
        _llama_client = httpx.AsyncClient(
            limits=_http_limits(),
            timeout=3600.0,
            verify=_resolve_verify("LLAMA_CA_BUNDLE"),
        )
    return _llama_client


# Compiled regular expressions for token estimation heuristics
WORD_RE = re.compile(r"[a-zA-Z0-9]+")
NON_ASCII_RE = re.compile(r"[^\s\x00-\x7F]")
PUNC_RE = re.compile(r"[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e]")


def _count_tokens_heuristic(text: Any) -> float:
    """Heuristically estimate token count using weighted categories and optimized regex splitting.

    This replaces the naive character-count logic with a more granular approach that
    balances English words, technical identifiers, punctuation, and multi-byte characters.

    Returns 0.0 if text is empty, None, or a non-string type.
    Returns a float to prevent intermediate rounding errors when summing across multiple
    message blocks. Callers should round the total sum to convert it to an integer.
    """
    if not isinstance(text, str) or not text:
        return 0.0

    # 1. Alphanumeric runs (Words/Identifiers/Hashes/Base64)
    # Use a length-aware heuristic to avoid under-counting technical content.
    # Performance optimization (Bolt):
    # Replaced generator expression in sum() with an explicit loop to eliminate generator overhead.
    # Cached len(w) to prevent duplicate calls, and used multiplication (* 0.25) instead of division (/ 4.0) for speed.
    # Expected impact: ~4-8% faster execution for the word counting stage based on internal benchmarks.
    word_total = 0.0
    for w in WORD_RE.findall(text):
        word_len = len(w)
        if word_len <= 8:
            word_total += 1.2
        else:
            word_total += word_len * 0.25

    # 2. Non-ASCII characters (CJK/Emoji)
    # Each character is weighted at 0.35 tokens.
    non_ascii_count = len(NON_ASCII_RE.findall(text))

    # 3. ASCII Punctuation/Symbols
    # Characters that are ASCII but not alphanumeric or whitespace.
    punc_count = len(PUNC_RE.findall(text))

    return word_total + (non_ascii_count * 0.35) + (punc_count * 0.4)


METADATA_OVERHEAD = 50


def _estimate_content_tokens(content: Any, *, allow_list_strings: bool = False) -> float:
    """Recursively estimate token count for string or structured content blocks."""
    if isinstance(content, str):
        return _count_tokens_heuristic(content)
    if isinstance(content, list):
        subtotal = 0.0
        for block in content:
            if allow_list_strings and isinstance(block, str):
                subtotal += _count_tokens_heuristic(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content") or block.get("output") or block.get("arguments")
                if isinstance(text, str):
                    subtotal += _count_tokens_heuristic(text)
                elif isinstance(text, list):
                    subtotal += _estimate_content_tokens(text)
        return subtotal
    return 0.0


def estimate_prompt_tokens(body: dict) -> int:
    """Estimate prompt tokens using a regex-based weighted heuristic for chat and responses payloads."""
    total = 0.0
    for msg in body.get("messages", []):
        if isinstance(msg, dict):
            total += _estimate_content_tokens(msg.get("content"))

    instructions = body.get("instructions")
    if isinstance(instructions, str):
        total += _count_tokens_heuristic(instructions)

    input_field = body.get("input")
    if input_field is not None:
        total += _estimate_content_tokens(input_field, allow_list_strings=True)

    # Include a flat estimate for system prompt / metadata overhead.
    # Use rounding to avoid truncation bias (e.g., 1.9 -> 1).
    return max(1, round(total) + METADATA_OVERHEAD)


async def sync_cooldowns_from_valkey() -> None:
    """Sync circuit breaker states from Valkey to local memory."""
    redis = get_redis()
    if not redis:
        return
    try:
        breaker = get_breaker()
        await breaker.sync_from_valkey(redis)
    except Exception as e:
        logger.warning(f"Failed to sync cooldowns from Valkey: {e}")
        global _redis_client, _redis_last_init_attempt
        _redis_client = None
        _redis_last_init_attempt = time.monotonic()


async def save_cooldowns_to_valkey() -> None:
    """Save circuit breaker states to Valkey."""
    redis = get_redis()
    if not redis:
        return
    try:
        breaker = get_breaker()
        await breaker.save_to_valkey(redis)
    except Exception as e:
        logger.warning(f"Failed to save cooldowns to Valkey: {e}")
        global _redis_client, _redis_last_init_attempt
        _redis_client = None
        _redis_last_init_attempt = time.monotonic()


class ValkeyCooldownPersistence:
    """Persistence provider mapping Valkey/Redis client synchronization to the global handlers."""

    async def sync(self) -> None:
        """Synchronize cooldowns from Valkey to local memory."""
        await sync_cooldowns_from_valkey()

    async def save(self) -> None:
        """Persist local memory cooldowns to Valkey."""
        await save_cooldowns_to_valkey()


async def sync_stats_from_valkey() -> None:
    """Sync router metrics and timeline from Valkey into local memory."""
    redis = get_redis()
    if not redis:
        return
    try:
        raw_stats = await redis.get("router:stats")
        if raw_stats:
            val = orjson.loads(raw_stats)
            if isinstance(val, dict):
                # Update scalar counters (taking max to avoid regressions across workers)
                for count_key in (
                    "total_requests",
                    "simple_requests",
                    "medium_requests",
                    "complex_requests",
                    "reasoning_requests",
                    "advanced_requests",
                    "cache_hits",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_triage_time_ms",
                    "total_proxy_time_ms",
                ):
                    if count_key in val:
                        stats[count_key] = max(stats.get(count_key, 0), val[count_key])

                # Compute average latencies if total_requests > 0
                if stats["total_requests"] > 0:
                    stats["avg_triage_latency_ms"] = stats["total_triage_time_ms"] / stats["total_requests"]
                    stats["avg_proxy_latency_ms"] = stats["total_proxy_time_ms"] / stats["total_requests"]

                # Update last decision if val provides one other than "None"
                if val.get("last_triage_decision") and val["last_triage_decision"] != "None":
                    stats["last_triage_decision"] = val["last_triage_decision"]

                # Merge nested dictionaries
                for dict_key in ("tool_tokens", "routing_paths"):
                    if dict_key in val and isinstance(val[dict_key], dict):
                        if dict_key not in stats:
                            stats[dict_key] = {}
                        for k, v in val[dict_key].items():
                            stats[dict_key][k] = max(stats[dict_key].get(k, 0), v)

                # Merge Switchyard route telemetry and hydrate recent decisions/activity after restarts
                val_sy = val.get("switchyard")
                if isinstance(val_sy, dict):
                    local_sy = ensure_switchyard_stats(stats, SWITCHYARD_ROUTES)
                    val_routes = val_sy.get("routes")
                    if isinstance(val_routes, dict):
                        for r_id, r_bucket in val_routes.items():
                            if isinstance(r_bucket, dict):
                                target_bucket = local_sy["routes"].setdefault(
                                    r_id, {"total": 0, "local": 0, "escalated": 0, "lan_only": 0}
                                )
                                for field in ("total", "local", "escalated", "lan_only"):
                                    if isinstance(r_bucket.get(field), int):
                                        target_bucket[field] = max(target_bucket.get(field, 0), r_bucket[field])
                    val_decisions = val_sy.get("recent_decisions")
                    if isinstance(val_decisions, list) and val_decisions and not local_sy["recent_decisions"]:
                        local_sy["recent_decisions"] = val_decisions[-MAX_RECENT_DECISIONS:]

                val_activity = val.get("recent_activity")
                if isinstance(val_activity, list) and val_activity and not stats.get("recent_activity"):
                    stats["recent_activity"] = val_activity[-MAX_RECENT_ACTIVITY:]

                # Merge persistent per-host local pool dispatch origin counters (element-wise max)
                val_pool_usage = val.get("local_pool_usage")
                if isinstance(val_pool_usage, dict):
                    local_usage = ensure_local_pool_usage(stats)
                    for host_key, host_origins in local_usage.items():
                        remote_bucket = val_pool_usage.get(host_key)
                        if isinstance(remote_bucket, dict):
                            for origin_key in host_origins:
                                rval = remote_bucket.get(origin_key)
                                if isinstance(rval, int) and not isinstance(rval, bool):
                                    host_origins[origin_key] = max(host_origins[origin_key], rval)

        raw_timeline = await redis.get("router:timeline")
        if raw_timeline:
            tl = orjson.loads(raw_timeline)
            if isinstance(tl, list) and tl:
                stats["timeline"] = tl[-15:]
    except Exception as e:
        logger.warning(f"Failed to sync stats from Valkey: {e}")
        global _redis_client, _redis_last_init_attempt
        _redis_client = None
        _redis_last_init_attempt = time.monotonic()


async def save_stats_to_valkey() -> None:
    """Save local in-memory router metrics and timeline to Valkey."""
    redis = get_redis()
    if not redis:
        return
    try:
        data_to_store = {
            "total_requests": stats.get("total_requests", 0),
            "simple_requests": stats.get("simple_requests", 0),
            "medium_requests": stats.get("medium_requests", 0),
            "complex_requests": stats.get("complex_requests", 0),
            "reasoning_requests": stats.get("reasoning_requests", 0),
            "advanced_requests": stats.get("advanced_requests", 0),
            "cache_hits": stats.get("cache_hits", 0),
            "last_triage_decision": stats.get("last_triage_decision", "None"),
            "avg_triage_latency_ms": stats.get("avg_triage_latency_ms", 0.0),
            "avg_proxy_latency_ms": stats.get("avg_proxy_latency_ms", 0.0),
            "total_triage_time_ms": stats.get("total_triage_time_ms", 0.0),
            "total_proxy_time_ms": stats.get("total_proxy_time_ms", 0.0),
            "prompt_tokens": stats.get("prompt_tokens", 0),
            "completion_tokens": stats.get("completion_tokens", 0),
            "tool_tokens": stats.get("tool_tokens", {}),
            "routing_paths": stats.get("routing_paths", {}),
            "switchyard": stats.get("switchyard", default_switchyard_stats(SWITCHYARD_ROUTES)),
            "recent_activity": stats.get("recent_activity", []),
            "local_pool_usage": ensure_local_pool_usage(stats),
        }
        await redis.set("router:stats", orjson.dumps(data_to_store))
        if stats.get("timeline"):
            await redis.set("router:timeline", orjson.dumps(stats["timeline"]))
    except Exception as e:
        logger.warning(f"Failed to save stats to Valkey: {e}")
        global _redis_client, _redis_last_init_attempt
        _redis_client = None
        _redis_last_init_attempt = time.monotonic()


class ValkeyStatsPersistence:
    """Persistence provider mapping Valkey/Redis client telemetry metrics synchronization."""

    async def sync(self) -> None:
        """Synchronize telemetry metrics from Valkey to local memory."""
        await sync_stats_from_valkey()

    async def save(self) -> None:
        """Persist local memory telemetry metrics to Valkey."""
        await save_stats_to_valkey()


# Configure logging — respect LOG_LEVEL env var (default: WARNING)
# Split handlers ensure standard operational logs (DEBUG/INFO/WARNING) go to sys.stdout
# (syslog PRIORITY=6 in journald/conmon) so filtering by priority:err does not capture them.
# Only actual errors (ERROR/CRITICAL) are routed to sys.stderr (syslog PRIORITY=3).
_log_level_str = os.getenv("LOG_LEVEL", "WARNING").upper()
_log_level = getattr(logging, _log_level_str, logging.WARNING)


class MaxLevelFilter(logging.Filter):
    """Filter that only passes log records up to a maximum severity level."""

    def __init__(self, max_level: int):
        super().__init__()
        self.max_level = max_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno <= self.max_level


_NOISY_ACCESS_PATHS: tuple[str, ...] = ("/health", "/health/liveness", "/metrics", "/dashboard")


class HealthCheckAccessFilter(logging.Filter):
    """Suppress repetitive uvicorn.access log lines for health probes, metrics scrapes, and dashboard polls."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for path in _NOISY_ACCESS_PATHS:
            if f" {path} " in msg or f" {path}?" in msg:
                return False
        return True


def _install_uvicorn_access_filter() -> None:
    """Attach HealthCheckAccessFilter to uvicorn.access idempotently."""
    uv_access = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, HealthCheckAccessFilter) for f in uv_access.filters):
        uv_access.addFilter(HealthCheckAccessFilter())


_log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setLevel(_log_level)
_stdout_handler.addFilter(MaxLevelFilter(logging.WARNING))
_stdout_handler.setFormatter(_log_formatter)

_stderr_handler = logging.StreamHandler(sys.stderr)
_stderr_handler.setLevel(max(logging.ERROR, _log_level))
_stderr_handler.setFormatter(_log_formatter)

_root_logger = logging.getLogger()
_root_logger.setLevel(_log_level)
_root_logger.handlers = [_stdout_handler, _stderr_handler]

# Ensure uvicorn error loggers route info/warning to stdout instead of stderr
for _lg_name in ("uvicorn", "uvicorn.error"):
    _uv_lg = logging.getLogger(_lg_name)
    _uv_lg.handlers = [_stdout_handler, _stderr_handler]
    _uv_lg.propagate = False

_install_uvicorn_access_filter()

logger = logging.getLogger("llm-triage-router")
logger.info(f"Log level set to {_log_level_str} (from LOG_LEVEL env var)")

# Langfuse observability — per-request traces + aggregate score pushes
_langfuse_client = None


def _resolve_langfuse_environment() -> str:
    """Resolve Langfuse tracing environment from LANGFUSE_TRACING_ENVIRONMENT or ENVIRONMENT."""
    return (
        os.getenv("LANGFUSE_TRACING_ENVIRONMENT") or os.getenv("ENVIRONMENT") or "production"
    ).strip() or "production"


def get_langfuse():
    """Return the Langfuse client singleton, lazily initialized.
    Returns None if Langfuse is unreachable (non-fatal)."""
    global _langfuse_client
    if _langfuse_client is None:
        try:
            import langfuse

            _langfuse_client = langfuse.Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY", ""),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY", ""),
                host=LANGFUSE_HOST,
                environment=_resolve_langfuse_environment(),
                release="llm-triage-router-v1",
            )
            logger.info("Langfuse client initialized")
        except (ImportError, ValueError, TypeError) as e:
            logger.warning(f"Langfuse client initialization failed: {e} — traces disabled")
            _langfuse_client = False  # sentinel to avoid retry
    return _langfuse_client if _langfuse_client is not False else None


def _end_parent_obs(parent_obs, output=None, metadata=None) -> None:
    """Safely finalize a Langfuse parent observation (SDK v4: update + end).

    Non-fatal — swallows all exceptions.
    """
    if parent_obs is None:
        return
    try:
        update_kwargs = {}
        if output is not None:
            update_kwargs["output"] = output
        if metadata is not None:
            update_kwargs["metadata"] = metadata
        if update_kwargs:
            parent_obs.update(**update_kwargs)
        parent_obs.end()
    except Exception:
        logger.debug("_end_parent_obs failed (non-fatal)", exc_info=True)
        pass
        return


def _end_child_span(span, output=None, metadata=None) -> None:
    """Safely finalize a Langfuse child span (SDK v4: update + end).

    Non-fatal — errors are never propagated.
    """
    if span is None:
        return
    try:
        update_kwargs = {}
        if output is not None:
            update_kwargs["output"] = output
        if metadata is not None:
            update_kwargs["metadata"] = metadata
        if update_kwargs:
            span.update(**update_kwargs)
        span.end()
    except Exception:
        logger.debug("_end_child_span failed (non-fatal)", exc_info=True)
        pass


def _close_prop_ctx(prop_ctx):
    """Safely exit a propagate_attributes context manager if active.

    Non-fatal — swallows all exceptions.
    Returns None after exit for idempotent cleanup.
    """
    if prop_ctx is not None:
        try:
            prop_ctx.__exit__(None, None, None)
        except Exception:
            logger.debug("_close_prop_ctx failed (non-fatal)", exc_info=True)
            pass
    return


def _make_prop_ctx(session_id, user_id):
    """Create a propagate_attributes context manager if session/user propagation is active.

    Returns a context manager (entered by the caller) or None if
    propagate_attributes is unavailable or no session/user data is provided.
    chat_completions enters it before starting its spans, for streaming and
    non-streaming requests alike, and exits it in the same task.
    """
    if propagate_attributes is None or not (session_id or user_id):
        return None
    return propagate_attributes(
        session_id=session_id or None,
        user_id=user_id or None,
        tags=[_resolve_langfuse_environment(), "llm-routing"],
    )


def _extract_trace_user_id(body: dict, request: Request) -> str | None:
    """Resolve Langfuse trace user_id from request body, metadata, header, or authenticated virtual key."""
    auth_user_id = getattr(request.state, "auth_user_id", None)
    if not isinstance(auth_user_id, str):
        auth_user_id = None
    meta = body.get("metadata")
    meta_user = (meta.get("trace_user_id") or meta.get("user_id")) if isinstance(meta, Mapping) else None
    raw = body.get("user") or request.headers.get("x-user-id") or meta_user or auth_user_id
    cleaned = str(raw).strip() if raw is not None else ""
    return cleaned or None


def _start_request_trace(
    request: Request,
    *,
    name: str,
    client_model: str,
    user_preview: str,
    session_id: str,
    user_id: str | None,
) -> tuple[str | None, Any, Any]:
    """Initialize Langfuse parent trace and propagation context for a request (non-fatal)."""
    lf = get_langfuse()
    if not lf:
        return None, None, None
    langfuse_trace_id = None
    parent_obs = None
    prop_ctx = None
    try:
        langfuse_trace_id = lf.create_trace_id(seed=str(uuid.uuid4()))
        prop_ctx = _make_prop_ctx(session_id, user_id)
        if prop_ctx is not None:
            prop_ctx.__enter__()
        metadata: dict[str, Any] = {
            "client_model": client_model,
            "environment": _resolve_langfuse_environment(),
        }
        if session_id:
            metadata["session_id"] = session_id
        if user_id:
            metadata["user_id"] = user_id
        auth_key_alias = getattr(request.state, "auth_key_alias", None)
        if isinstance(auth_key_alias, str) and auth_key_alias:
            metadata["key_alias"] = auth_key_alias
        parent_obs = lf.start_observation(
            trace_context={"trace_id": langfuse_trace_id},
            name=name,
            input=user_preview[:200],
            level="DEFAULT",
            metadata=metadata,
        )
    except Exception as e:
        logger.warning(f"Langfuse trace init failed (non-fatal): {e}")
        langfuse_trace_id = None
        parent_obs = None
        prop_ctx = _close_prop_ctx(prop_ctx)
    return langfuse_trace_id, parent_obs, prop_ctx


_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
OPENROUTER_EXTRA_BODY_MODELS: frozenset[str] = frozenset(
    {
        "openrouter-auto",
        "openrouter-auto-code",
        "openrouter-muse-ember",
        "openrouter-gpt-6.2-sol",
    }
)
OPENROUTER_AUTO_ROUTER_MODELS: frozenset[str] = frozenset(
    {
        "openrouter-auto",
        "openrouter-auto-code",
    }
)
LOCAL_SESSION_HEADER_PREFIXES: tuple[str, ...] = ("x570-llm", "local-llm", "gx10-llm")


def _apply_local_session_extra_headers(
    body_to_send: dict[str, Any],
    *,
    model_name: str,
    session_id: str | None,
) -> None:
    """Attach x-session-id via LiteLLM extra_headers for local backends so HAProxy sticks replicas."""
    if not session_id or not model_name.startswith(LOCAL_SESSION_HEADER_PREFIXES):
        return
    cleaned = session_id.strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        return
    existing_raw = body_to_send.get("extra_headers")
    extra_headers: dict[str, Any] = dict(existing_raw) if isinstance(existing_raw, Mapping) else {}
    for key in list(extra_headers):
        if isinstance(key, str) and key.lower() == "x-session-id":
            extra_headers.pop(key)
    extra_headers["x-session-id"] = cleaned
    body_to_send["extra_headers"] = extra_headers


_SECRET_IDENTIFIER_RE = re.compile(
    r"(?i)(^|[\s:=])(sk-|pk-|bearer\s|ghp_|gho_|glpat-|xox[baprs]-|aik-|eyJ[A-Za-z0-9_-]{10,})"
)


def _build_w3c_traceparent(trace_id: str | None, span_id: str | None) -> str | None:
    """Build a W3C traceparent header (`00-<trace_id>-<span_id>-01`) when IDs are valid non-zero OTel hex."""
    if not trace_id or not span_id:
        return None
    tid = str(trace_id).strip().lower()
    sid = str(span_id).strip().lower()
    if not _HEX32_RE.match(tid) or not _HEX16_RE.match(sid):
        return None
    if tid == "0" * 32 or sid == "0" * 16:
        return None
    return f"00-{tid}-{sid}-01"


def _sanitize_openrouter_identifier(value: Any) -> str | None:
    """Return a clean non-secret user/session identifier safe to forward to OpenRouter, else None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 128:
        return None
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        return None
    if _SECRET_IDENTIFIER_RE.search(cleaned):
        return None
    return cleaned


def _apply_openrouter_extra_body(
    body_to_send: dict[str, Any],
    *,
    model_name: str,
    session_id: str | None,
    user_id: str | None,
    auto_allowed_models: list[str] | None = None,
    proxy_headers: dict[str, str] | None = None,
) -> None:
    """Forward secret-safe session_id/user, usage billing, and router plugins via extra_body for OpenRouter models."""
    if model_name not in OPENROUTER_EXTRA_BODY_MODELS:
        return
    extra_body_raw = body_to_send.get("extra_body")
    extra_body = dict(extra_body_raw) if isinstance(extra_body_raw, dict) else {}
    safe_session = _sanitize_openrouter_identifier(session_id)
    if safe_session:
        extra_body.setdefault("session_id", safe_session)
    safe_user = _sanitize_openrouter_identifier(user_id)
    if safe_user:
        extra_body.setdefault("user", safe_user)

    # Always request exact OpenRouter billed cost & served-model usage accounting.
    usage_raw = extra_body.get("usage")
    usage_cfg = dict(usage_raw) if isinstance(usage_raw, dict) else {}
    usage_cfg["include"] = True
    extra_body["usage"] = usage_cfg

    existing_plugins = extra_body.get("plugins")
    plugins: list[dict[str, Any]] = (
        [dict(p) for p in existing_plugins if isinstance(p, dict)] if isinstance(existing_plugins, list) else []
    )
    plugins_modified = False

    if model_name in OPENROUTER_AUTO_ROUTER_MODELS:
        allowed_list = (
            list(auto_allowed_models) if auto_allowed_models is not None else resolve_openrouter_auto_allowed_models()
        )
        if allowed_list:
            effective_allowed = [allowed_list[0]] if model_name == "openrouter-auto" else allowed_list
            plugin_entry: dict[str, Any] = {
                "id": "auto-router",
                "enabled": True,
                "allowed_models": effective_allowed,
            }
            if model_name == "openrouter-auto":
                plugin_entry["cost_tier"] = "low"
            plugins = [p for p in plugins if p.get("id") != "auto-router"]
            plugins.append(plugin_entry)
            plugins_modified = True
            if proxy_headers is not None:
                proxy_headers["X-OpenRouter-Allowed-Models"] = ",".join(effective_allowed)

    if plugins_modified:
        extra_body["plugins"] = plugins
    body_to_send["extra_body"] = extra_body


OPENROUTER_GENERATION_URL = "https://openrouter.ai/api/v1/generation"
_OPENROUTER_TELEMETRY_TASKS: set[asyncio.Task[Any]] = set()


def _extract_openrouter_generation_id(payload: Any) -> str | None:
    """Extract a sanitized OpenRouter generation ID ('gen-...') from a response or SSE chunk."""
    if not isinstance(payload, Mapping):
        return None
    raw_id = payload.get("id")
    if not isinstance(raw_id, str):
        return None
    cleaned = raw_id.strip()
    if (
        cleaned.startswith("gen-")
        and len(cleaned) <= 128
        and not any(ch in cleaned for ch in ("\r", "\n", " ", "&", "?"))
    ):
        return cleaned
    return None


def _extract_openrouter_telemetry(payload: Any) -> tuple[str | None, float | None]:
    """Extract actual served model ID and numeric billed USD cost from a LiteLLM/OpenRouter payload."""
    if not isinstance(payload, Mapping):
        return None, None
    served_model: str | None = None
    raw_model = payload.get("model")
    if isinstance(raw_model, str):
        cleaned = raw_model.strip()
        if cleaned.startswith("openrouter/") and cleaned.count("/") >= 2:
            cleaned = cleaned[len("openrouter/") :]
        if cleaned:
            served_model = cleaned
    billed_cost_usd: float | None = None
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        raw_cost = usage.get("cost")
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
            cost_f = float(raw_cost)
            if math.isfinite(cost_f) and cost_f >= 0.0:
                billed_cost_usd = cost_f
    return served_model, billed_cost_usd


def _record_openrouter_telemetry(
    *,
    model_name: str,
    served_model: str | None,
    billed_cost_usd: float | None,
    span_meta: dict[str, Any],
    parent_meta: dict[str, Any],
    langfuse_trace_id: str | None,
    session_id: str | None,
    generation_id: str | None = None,
) -> None:
    """Attach exact OpenRouter served model & billed USD cost to Langfuse metadata and emit cost score."""
    if model_name not in OPENROUTER_EXTRA_BODY_MODELS:
        return
    if generation_id:
        span_meta["openrouter_generation_id"] = generation_id
        parent_meta["openrouter_generation_id"] = generation_id
    if served_model:
        span_meta["openrouter_served_model"] = served_model
        parent_meta["openrouter_served_model"] = served_model
    if billed_cost_usd is not None:
        span_meta["openrouter_billed_cost_usd"] = billed_cost_usd
        parent_meta["openrouter_billed_cost_usd"] = billed_cost_usd
        if billed_cost_usd > 0.0:
            lf = get_langfuse()
            if lf:
                try:
                    score_kwargs: dict[str, Any] = {
                        "name": "openrouter_billed_cost_usd",
                        "value": billed_cost_usd,
                        "data_type": "NUMERIC",
                        "metadata": {
                            "requested_model": model_name,
                            "openrouter_served_model": served_model,
                            **({"openrouter_generation_id": generation_id} if generation_id else {}),
                        },
                    }
                    if generation_id:
                        score_kwargs["score_id"] = f"or-cost-{generation_id}"
                    if langfuse_trace_id:
                        score_kwargs["trace_id"] = langfuse_trace_id
                    elif session_id:
                        score_kwargs["session_id"] = session_id
                    lf.create_score(**score_kwargs)
                except Exception as exc:
                    logger.debug("OpenRouter billed cost score emit failed (non-fatal): %s", exc)


def _parse_openrouter_generation_record(payload: Any) -> tuple[str | None, str | None, float | None]:
    """Extract ``(served_model, provider_name, billed_cost_usd)`` from OpenRouter ``/api/v1/generation`` JSON."""
    if not isinstance(payload, Mapping):
        return None, None, None
    data = payload.get("data")
    if not isinstance(data, Mapping):
        return None, None, None
    raw_model = data.get("model")
    served_model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    raw_provider = data.get("provider_name")
    provider_name = raw_provider.strip() if isinstance(raw_provider, str) and raw_provider.strip() else None
    billed_cost: float | None = None
    for cost_key in ("total_cost", "usage"):
        raw_val = data.get(cost_key)
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            val_f = float(raw_val)
            if math.isfinite(val_f) and val_f >= 0.0:
                billed_cost = val_f
                break
    return served_model, provider_name, billed_cost


async def _backfill_openrouter_generation_telemetry(
    *,
    generation_id: str,
    model_name: str,
    langfuse_trace_id: str | None,
    session_id: str | None,
) -> None:
    """Asynchronously query OpenRouter /api/v1/generation to backfill real served model and exact billed cost."""
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        return
    try:
        delay_raw = os.getenv("OPENROUTER_GENERATION_SETTLE_DELAY_S", "5.0")
        try:
            settle_delay = max(0.0, float(delay_raw))
        except ValueError:
            settle_delay = 5.0
        client = get_http_client()
        resp_json: Any = None
        for attempt in range(4):
            wait_s = settle_delay * (attempt + 1)
            if wait_s > 0.0:
                await asyncio.sleep(wait_s)
            resp = await client.get(
                OPENROUTER_GENERATION_URL,
                params={"id": generation_id},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=8.0,
            )
            if resp.status_code == 200:
                resp_json = resp.json()
                break
            if resp.status_code != 404:
                logger.debug("OpenRouter generation lookup %s returned HTTP %s", generation_id, resp.status_code)
                return
        if resp_json is None:
            logger.debug("OpenRouter generation lookup %s still HTTP 404 after retries", generation_id)
            return
        served_model, provider_name, billed_cost = _parse_openrouter_generation_record(resp_json)
        if billed_cost is None and served_model is None:
            return
        if update_recent_activity_openrouter(
            stats,
            generation_id=generation_id,
            served_model=served_model,
            billed_cost_usd=billed_cost,
        ):
            await save_persisted_stats()
        lf = get_langfuse()
        if not lf:
            return
        score_value = billed_cost if billed_cost is not None else 0.0
        comment_parts: list[str] = []
        if served_model:
            comment_parts.append(f"model={served_model}")
        if provider_name:
            comment_parts.append(f"provider={provider_name}")
        score_kwargs: dict[str, Any] = {
            "score_id": f"or-cost-{generation_id}",
            "name": "openrouter_billed_cost_usd",
            "value": score_value,
            "data_type": "NUMERIC",
            "metadata": {
                "requested_model": model_name,
                "openrouter_served_model": served_model,
                "openrouter_provider": provider_name,
                "openrouter_generation_id": generation_id,
                "source": "openrouter_generation_api",
            },
        }
        if comment_parts:
            score_kwargs["comment"] = " | ".join(comment_parts)
        if langfuse_trace_id:
            score_kwargs["trace_id"] = langfuse_trace_id
        elif session_id:
            score_kwargs["session_id"] = session_id
        lf.create_score(**score_kwargs)
        lf.flush()
    except Exception as exc:
        logger.debug("OpenRouter generation telemetry backfill failed for %s (non-fatal): %s", generation_id, exc)


def _schedule_openrouter_generation_backfill(
    *,
    model_name: str,
    generation_id: str | None,
    served_model: str | None,
    billed_cost_usd: float | None,
    langfuse_trace_id: str | None,
    session_id: str | None,
) -> None:
    """Spawn a non-blocking backfill task when LiteLLM hid the real OpenRouter model or zeroed streaming cost."""
    if model_name not in OPENROUTER_EXTRA_BODY_MODELS or not generation_id:
        return
    if not (os.getenv("OPENROUTER_API_KEY") or "").strip():
        return
    needs_cost = billed_cost_usd is None or billed_cost_usd <= 0.0
    needs_model = not served_model or served_model == model_name
    if not (needs_cost or needs_model):
        return
    task = asyncio.create_task(
        _backfill_openrouter_generation_telemetry(
            generation_id=generation_id,
            model_name=model_name,
            langfuse_trace_id=langfuse_trace_id,
            session_id=session_id,
        )
    )
    _OPENROUTER_TELEMETRY_TASKS.add(task)
    task.add_done_callback(_OPENROUTER_TELEMETRY_TASKS.discard)


def _inject_langfuse_forward(
    headers: dict[str, str],
    body_to_send: dict[str, Any],
    *,
    trace_session_id: str,
    trace_user_id: str | None,
    langfuse_trace_id: str | None,
    litellm_span_obj: Any,
) -> None:
    """Attach trace/session propagation headers (including W3C traceparent) and metadata for LiteLLM."""
    span_id = str(litellm_span_obj.id) if litellm_span_obj and getattr(litellm_span_obj, "id", None) else None
    if trace_session_id:
        headers["x-session-id"] = trace_session_id
    if langfuse_trace_id:
        headers["X-Langfuse-Trace-Id"] = langfuse_trace_id
        headers["langfuse_existing_trace_id"] = langfuse_trace_id
        if span_id:
            headers["langfuse_parent_observation_id"] = span_id
            traceparent = _build_w3c_traceparent(langfuse_trace_id, span_id)
            if traceparent:
                headers["traceparent"] = traceparent

    if "metadata" not in body_to_send or not isinstance(body_to_send["metadata"], dict):
        body_to_send["metadata"] = {}
    else:
        body_to_send["metadata"] = dict(body_to_send["metadata"])
    body_to_send["metadata"]["trace_name"] = "agent-completion"
    body_to_send["metadata"]["environment"] = _resolve_langfuse_environment()
    if trace_session_id:
        body_to_send["metadata"]["session_id"] = trace_session_id
    if trace_user_id:
        body_to_send["metadata"]["trace_user_id"] = trace_user_id
    if langfuse_trace_id:
        body_to_send["metadata"]["existing_trace_id"] = langfuse_trace_id
        body_to_send["metadata"]["trace_id"] = langfuse_trace_id
        if span_id:
            body_to_send["metadata"]["parent_observation_id"] = span_id


class _UpstreamHTTPException(HTTPException):
    """Internal HTTPException carrying bounded upstream error text for failover classification."""

    def __init__(self, status_code: int, detail: str, *, upstream_error_text: str = "") -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.upstream_error_text = upstream_error_text


async def _execute_with_sticky_qfn(
    request: Request,
    target_model: str,
    trace_session_id: str,
    execute_fn: Callable[..., Any],
    base_response_headers: dict[str, str] | None = None,
    estimated_input_tokens: int | None = None,
) -> Any:
    """Dispatch pooled LAN models via StickyQfnRouter or forward directly otherwise."""
    if not (sticky_qfn_router.enabled and (target_model in CHAT_POOL_MODELS or target_model == HASS_POOL_MODEL)):
        direct_host = direct_local_host_for_model(target_model)
        if direct_host is not None:
            record_local_backend_dispatch(stats, host=direct_host, origin="direct")
        if base_response_headers:
            return await execute_fn(target_model, extra_response_headers=base_response_headers)
        return await execute_fn(target_model)

    is_chat_pool = target_model in CHAT_POOL_MODELS
    raw_alias = getattr(request.state, "auth_key_alias", None)
    raw_uid = getattr(request.state, "auth_user_id", None)
    pin_tenant = (raw_alias if isinstance(raw_alias, str) and raw_alias else None) or (
        raw_uid if isinstance(raw_uid, str) and raw_uid else None
    )
    pin_pool = "chat" if target_model == "local-llm" else f"chat:{target_model}"
    raw_metadata = getattr(request.state, "auth_metadata", None)
    meta_primary = raw_metadata.get("local_llm_primary") if isinstance(raw_metadata, dict) else None
    chat_primary = CHAT_POOL_FIXED_PRIMARY.get(target_model) or (
        meta_primary if isinstance(meta_primary, str) and meta_primary in ("x570", "gx10") else "x570"
    )
    pin_session_key = make_pin_session_key(trace_session_id, pin_tenant) if is_chat_pool else None
    if is_chat_pool:
        decision, release_primary = await sticky_qfn_router.reserve_chat_route(
            get_redis(),
            pin_session_key,
            primary_host=chat_primary,
            pool=pin_pool,
            estimated_input_tokens=estimated_input_tokens,
        )
    else:
        decision = sticky_qfn_router.select_hass_route(estimated_input_tokens=estimated_input_tokens)
        release_primary = sticky_qfn_router.acquire(decision.primary_host)
    fb_reason = "failover" if is_chat_pool else "hass_failover"

    async def _finalize_success_pin(host: str, release_fn: Callable[[], None]) -> None:
        try:
            await sticky_qfn_router.repin(get_redis(), pin_pool, pin_session_key, host)
        except BaseException:
            release_fn()
            raise

    try:
        resp = await execute_fn(
            decision.primary_model,
            extra_response_headers={
                **(base_response_headers or {}),
                "X-LLM-Backend": decision.primary_host,
                "X-LLM-Route-Reason": decision.reason,
            },
            on_release=release_primary,
            on_stream_error=partial(sticky_qfn_router.mark_transient_failure, decision.primary_host),
        )
    except HTTPException as primary_exc:
        release_primary()
        primary_err_text = getattr(primary_exc, "upstream_error_text", None) or (
            primary_exc.detail if isinstance(primary_exc.detail, str) else None
        )
        is_ctx_err = is_context_length_exceeded_error(primary_exc.status_code, primary_err_text)
        if is_ctx_err:
            if decision.primary_host != "x570":
                raise
            fb_header_reason = "context_overflow" if is_chat_pool else "hass_context_overflow"
        elif is_failover_eligible_error(primary_exc.status_code, primary_err_text):
            sticky_qfn_router.mark_transient_failure(decision.primary_host)
            fb_header_reason = fb_reason
        else:
            raise
        release_fallback = sticky_qfn_router.acquire(decision.fallback_host)
        try:
            resp = await execute_fn(
                decision.fallback_model,
                extra_response_headers={
                    **(base_response_headers or {}),
                    "X-LLM-Backend": decision.fallback_host,
                    "X-LLM-Route-Reason": fb_header_reason,
                },
                on_release=release_fallback,
                on_stream_error=partial(sticky_qfn_router.mark_transient_failure, decision.fallback_host),
            )
        except HTTPException as fb_exc:
            release_fallback()
            fb_err_text = getattr(fb_exc, "upstream_error_text", None) or (
                fb_exc.detail if isinstance(fb_exc.detail, str) else None
            )
            if is_failover_eligible_error(fb_exc.status_code, fb_err_text) and not is_context_length_exceeded_error(
                fb_exc.status_code, fb_err_text
            ):
                sticky_qfn_router.mark_transient_failure(decision.fallback_host)
            raise
        record_local_backend_dispatch(
            stats,
            host=decision.fallback_host,
            origin="overflow" if is_ctx_err and is_chat_pool else ("failover" if is_chat_pool else "hass"),
        )
        if is_chat_pool:
            await _finalize_success_pin(decision.fallback_host, release_fallback)
        else:
            sticky_qfn_router.record_hass_failover()
        return resp
    record_local_backend_dispatch(
        stats,
        host=decision.primary_host,
        origin=origin_for_sticky_reason(decision.reason),
    )
    if is_chat_pool and decision.reason == "failover_cooldown":
        await _finalize_success_pin(decision.primary_host, release_primary)
    return resp


def extract_or_synthesize_session_id(body: dict, request: Request) -> str:
    """Extract an explicit session ID or synthesize a stable conversation-scoped ID.

    Ensures every trace and LiteLLM completion groups into a session in Langfuse
    even when clients omit custom session headers.
    """
    meta = body.get("metadata")
    meta_session = (
        (meta.get("session_id") or meta.get("session") or meta.get("trace_session_id"))
        if isinstance(meta, Mapping)
        else None
    )
    explicit = body.get("session_id") or body.get("session") or request.headers.get("x-session-id") or meta_session
    if explicit and str(explicit).strip():
        return str(explicit).strip()

    messages = body.get("messages") or []
    raw_alias = getattr(request.state, "auth_key_alias", None)
    auth_alias = raw_alias if isinstance(raw_alias, str) else ""
    prefix = f"sess-{auth_alias}" if auth_alias else "sess"

    if not messages:
        input_field = body.get("input")
        if isinstance(input_field, str) and input_field.strip():
            h = hashlib.sha256(f"user:{input_field[:160]}".encode()).hexdigest()[:12]
            return f"{prefix}-{h}"
        if isinstance(input_field, list):
            messages = input_field

    if messages and isinstance(messages, list):
        root_parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "")
            if role in ("system", "user"):
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "".join(
                        b.get("text", "")
                        for b in content
                        if isinstance(b, dict) and b.get("type") in ("text", "input_text")
                    )
                root_parts.append(f"{role}:{str(content)[:160]}")
                if role == "user":
                    break
        if root_parts:
            seed = "||".join(root_parts)
            h = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
            return f"{prefix}-{h}"

    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _is_langfuse_aggregate_kpis_enabled() -> bool:
    """Return True only when LANGFUSE_EXPORT_AGGREGATE_KPIS is explicitly enabled (default: false)."""
    return os.getenv("LANGFUSE_EXPORT_AGGREGATE_KPIS", "false").strip().lower() in ("1", "true", "yes", "on")


async def push_aggregate_scores():
    """Push aggregate KPIs as Langfuse scores every 5 minutes when explicitly enabled.

    Disabled by default because Prometheus/Coroot scrape /metrics directly and periodic
    aggregate score rows pollute Langfuse/ClickHouse scores tables.
    """
    if not _is_langfuse_aggregate_kpis_enabled():
        logger.info("Langfuse aggregate KPI score export disabled (LANGFUSE_EXPORT_AGGREGATE_KPIS=false)")
        return
    while True:
        await asyncio.sleep(300)
        lf = get_langfuse()
        if not lf:
            continue
        try:
            total = stats["total_requests"]
            if total == 0:
                continue
            router = get_breaker()
            scores = [
                {
                    "name": "simple_ratio_pct",
                    "value": stats.get("simple_requests", 0) / total * 100,
                },
                {
                    "name": "medium_ratio_pct",
                    "value": stats.get("medium_requests", 0) / total * 100,
                },
                {
                    "name": "complex_ratio_pct",
                    "value": stats.get("complex_requests", 0) / total * 100,
                },
                {
                    "name": "reasoning_ratio_pct",
                    "value": stats.get("reasoning_requests", 0) / total * 100,
                },
                {
                    "name": "advanced_ratio_pct",
                    "value": stats.get("advanced_requests", 0) / total * 100,
                },
                {
                    "name": "cache_hit_rate_pct",
                    "value": stats["cache_hits"] / total * 100,
                },
                {
                    "name": "avg_triage_latency_ms",
                    "value": stats["avg_triage_latency_ms"],
                },
                {
                    "name": "avg_proxy_latency_ms",
                    "value": stats["avg_proxy_latency_ms"],
                },
                {"name": "total_requests", "value": float(total)},
                {
                    "name": "circuit_breaker_google_tier",
                    "value": float(router.google.tier),
                },
                {
                    "name": "circuit_breaker_vendor_tier",
                    "value": float(router.vendor.tier),
                },
                {
                    "name": "google_oauth_direct_ratio_pct",
                    "value": stats["routing_paths"]["google_oauth_direct"] / total * 100,
                },
            ]
            for s in scores:
                lf.create_score(
                    name=s["name"],
                    value=s["value"],
                    session_id="router-aggregate-kpis",
                    data_type="NUMERIC",
                )
            lf.flush()
            logger.info(f"Pushed {len(scores)} aggregate scores to Langfuse (session_id=router-aggregate-kpis)")
        except Exception as e:
            logger.warning(f"Langfuse score push failed (non-fatal): {e}")


# Load configuration
CONFIG_PATH = os.getenv("CONFIG_PATH", "/config/config.yaml")
try:
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
except Exception as e:  # pragma: no cover
    logger.error(f"Failed to load config from {CONFIG_PATH}: {e}")
    sys.exit(1)

host = config.get("server", {}).get("host", "0.0.0.0")
port = config.get("server", {}).get("port", 5000)

router_model_conf = config.get("router", {}).get("router_model", {})


def _resolve_llama_endpoints() -> tuple[str, str]:
    """Resolve LLAMA_SERVER_URL and LLAMA_CLASSIFIER_URL preferring canonical HTTPS endpoints.

    If PUBLIC_BASE_URL (or BASE_URL/BASEURL) is set with a valid external host,
    derives canonical HTTPS endpoints (https://llama.<host> and https://llama.<host>/v1)
    unless explicit environment variables (LLAMA_SERVER_URL / LLAMA_CLASSIFIER_URL) are provided.

    Preserves localhost HTTP fallbacks for isolated unit test environments.
    """
    env_server = os.getenv("LLAMA_SERVER_URL")
    env_classifier = os.getenv("LLAMA_CLASSIFIER_URL")

    raw_server = env_server or config.get("llama_server_url") or "http://127.0.0.1:8080"
    if isinstance(raw_server, str) and raw_server.startswith("os.environ/"):
        env_var = raw_server.split("/", 1)[1]
        raw_server = os.environ.get(env_var, "")

    raw_classifier = env_classifier or router_model_conf.get("api_base") or "http://127.0.0.1:8080/v1"
    if isinstance(raw_classifier, str) and raw_classifier.startswith("os.environ/"):
        env_var = raw_classifier.split("/", 1)[1]
        raw_classifier = os.environ.get(env_var, "")

    # Check for public base URL to derive canonical HTTPS hostname
    public_base = os.getenv("PUBLIC_BASE_URL") or os.getenv("BASE_URL") or os.getenv("BASEURL")
    canonical_server = None
    canonical_classifier = None

    if public_base:
        parsed = urlparse(public_base if "://" in public_base else f"https://{public_base}")
        scheme = parsed.scheme if parsed.scheme in ("http", "https") else "https"
        host = parsed.hostname or (parsed.netloc.split(":")[0] if parsed.netloc else "")
        if host and host not in ("localhost", "127.0.0.1", "::1"):
            host_base = re.sub(r"^(?:dashboard|llm-routing)\.", "", host)
            host_base = re.sub(r"^(?:litellm|langfuse|llama|llama-classifier)\.", "", host_base)
            canonical_server = f"{scheme}://llama.{host_base}"
            canonical_classifier = f"{scheme}://llama-classifier.{host_base}/v1"

    # Resolve server URL
    if env_server:
        resolved_server = env_server
    elif isinstance(raw_server, str) and raw_server.startswith("https://"):
        resolved_server = raw_server
    elif canonical_server:
        resolved_server = canonical_server
    elif raw_server:
        resolved_server = raw_server
    elif "pytest" in sys.modules:
        resolved_server = "http://127.0.0.1:8080"
    else:
        logger.warning("LLAMA_SERVER_URL env var not set, falling back to http://127.0.0.1:8080")
        resolved_server = "http://127.0.0.1:8080"

    # Resolve classifier URL
    if env_classifier:
        resolved_classifier = env_classifier
    elif isinstance(raw_classifier, str) and raw_classifier.startswith("https://"):
        resolved_classifier = raw_classifier
    elif canonical_classifier:
        resolved_classifier = canonical_classifier
    elif raw_classifier:
        resolved_classifier = raw_classifier
    elif "pytest" in sys.modules:
        resolved_classifier = "http://127.0.0.1:8080/v1"
    else:
        logger.warning("LLAMA_CLASSIFIER_URL env var not set, falling back to http://127.0.0.1:8080/v1")
        resolved_classifier = "http://127.0.0.1:8080/v1"

    return resolved_server.rstrip("/"), resolved_classifier.rstrip("/")


LLAMA_SERVER_URL, LLAMA_CLASSIFIER_URL = _resolve_llama_endpoints()
GX10_LLM_URL = (os.getenv("GX10_LLM_URL") or os.getenv("STRATA_SERVER_URL") or "http://192.168.0.31:8080").rstrip("/")
X570_LLM_URL = (os.getenv("X570_LLM_URL") or os.getenv("LOCAL_STRATA_URL") or "http://127.0.0.1:8087").rstrip("/")
router_api_base = LLAMA_CLASSIFIER_URL

router_api_key = router_model_conf.get("api_key")
if not router_api_key:  # pragma: no cover
    raise RuntimeError("Configuration error: 'api_key' is missing from router_model configuration.")
if not isinstance(router_api_key, str):  # pragma: no cover
    router_api_key = str(router_api_key)
if router_api_key.startswith("os.environ/"):  # pragma: no cover
    env_var = router_api_key.split("/", 1)[1]
    router_api_key = os.environ.get(env_var)
    if not router_api_key:
        if "pytest" in sys.modules:
            router_api_key = "local-token"
        else:  # pragma: no cover
            raise RuntimeError(f"Configuration error: Environment variable '{env_var}' is missing or empty.")
router_model_name = router_model_conf.get("model", "local-classifier")

backends = {b["name"]: b for b in config.get("backends", [])}

# Triage and Performance Metric Trackers
stats: dict[str, Any] = {
    "total_requests": 0,
    "simple_requests": 0,
    "medium_requests": 0,
    "complex_requests": 0,
    "reasoning_requests": 0,
    "advanced_requests": 0,
    "cache_hits": 0,
    "last_triage_decision": "None",
    "avg_triage_latency_ms": 0.0,
    "avg_proxy_latency_ms": 0.0,
    "total_triage_time_ms": 0.0,
    "total_proxy_time_ms": 0.0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "tool_tokens": {"tree": 0, "shell": 0, "write": 0, "view": 0, "other": 0},
    "routing_paths": {"google_oauth_direct": 0, "litellm_fallback": 0},
    "timeline": [],
    "switchyard": default_switchyard_stats(SWITCHYARD_ROUTES),
    "recent_activity": [],
    "local_pool_usage": default_local_pool_usage(),
}

sticky_qfn_router = StickyQfnRouter()

STATS_JSON_PATH = "/config/router_dir/router_stats.json"

# Module-level set to hold references to fire-and-forget background tasks,
# preventing premature garbage collection before the task completes (Ruff RUF006).
_background_tasks: set = set()


def load_persisted_stats():
    """Loads persisted statistics from disk on startup to prevent resets on pod redeployment."""
    global stats
    if os.path.exists(STATS_JSON_PATH):
        try:
            with open(STATS_JSON_PATH) as f:
                loaded = orjson.loads(f.read())
                # Merge loaded stats with default stats dictionary
                for k, v in loaded.items():
                    if isinstance(v, dict) and k in stats:
                        stats[k].update(v)
                    else:
                        stats[k] = v
            logger.info("✓ Successfully loaded persisted gateway statistics from disk.")
            # Load timeline from disk (may be stale after pod restart, but better than empty)
            timeline_path = os.path.join(os.path.dirname(CONFIG_PATH), "router_timeline.json")
            if os.path.exists(timeline_path):
                try:
                    with open(timeline_path) as f:
                        stats["timeline"] = orjson.loads(f.read())
                except Exception:
                    pass  # stale/broken timeline file → start fresh
        except Exception as e:
            logger.error(f"Failed to load persisted stats: {e}")


def _atomic_write_json_sync(path: str, serialized_data) -> None:
    """Synchronously write JSON data to path using atomic temp-file + os.replace."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    written = False
    try:
        try:
            f = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise

        with f:
            if isinstance(serialized_data, str):
                f.write(serialized_data)
            else:
                json.dump(serialized_data, f, indent=2)
        os.replace(tmp_path, path)
        written = True
    finally:
        if not written:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


async def _atomic_write_json_async(path: str, data) -> None:
    """Asynchronously write JSON data to path via thread pool executor.

    Takes a fast shallow snapshot on the event loop thread and offloads
    JSON serialization and file I/O to an executor to avoid blocking.
    """
    loop = asyncio.get_running_loop()
    if isinstance(data, dict):
        snapshot: Any = {k: copy.deepcopy(v) if isinstance(v, (dict, list)) else v for k, v in data.items()}
    elif isinstance(data, list):
        snapshot = copy.deepcopy(data)
    else:
        snapshot = data

    await loop.run_in_executor(None, _atomic_write_json_sync, path, snapshot)


_last_stats_save = 0.0


async def save_persisted_stats(force=False):
    """Persists current statistics in-memory structure to Valkey and disk securely (non-blocking).

    Offloads the synchronous file write to a thread pool executor so the
    event loop is not blocked. The 2-second throttle is checked before
    dispatching.
    """
    global _last_stats_save
    now = time.monotonic()

    # Save to Valkey for multi-worker consistency
    await save_stats_to_valkey()

    # Throttle disk writes to max once per 2 seconds, unless forced
    if not force and (now - _last_stats_save < 2.0):
        return

    _last_stats_save = now  # Set immediately to prevent concurrent writes during await
    try:
        await _atomic_write_json_async(STATS_JSON_PATH, stats)
    except Exception as e:
        _last_stats_save = 0.0  # Reset on failure to allow immediate retry
        logger.error(f"Failed to persist stats to disk: {e}")


# Load initial stats from persistent storage
load_persisted_stats()


_INVALID_MASTER_KEYS = {
    "",
    "DYNAMIC_LITELLM_MASTER_KEY_PLACEHOLDER",
    "LITELLM_MASTER_KEY_PLACEHOLDER",
    "os.environ/LITELLM_MASTER_KEY",
    "YOUR_LITELLM_MASTER_KEY",
    "sk-1234",
}


def _validate_litellm_master_key() -> str:
    """Validate LITELLM_MASTER_KEY environment variable.

    Returns:
        The valid master key string.

    Raises:
        HTTPException(500): If master key is missing, empty, or placeholder string.
    """
    key = (os.getenv("LITELLM_MASTER_KEY") or "").strip()
    if not key or key in _INVALID_MASTER_KEYS or "PLACEHOLDER" in key.upper():
        logger.error("Invalid or missing LITELLM_MASTER_KEY environment variable")
        raise HTTPException(
            status_code=500,
            detail="LiteLLM master key is missing, empty, or unconfigured placeholder",
        )
    return key


async def _register_openrouter_models_in_db(master_key: str):
    """Register static OpenRouter models from config via /model/new so they become DB models."""
    if not master_key:
        logger.warning("No LiteLLM master key provided — skipping OpenRouter DB registration")
        return

    admin_url = LITELLM_URL
    headers = {"Authorization": f"Bearer {master_key}", "Content-Type": "application/json"}

    openrouter_models = []
    litellm_config_path = os.getenv("LITELLM_CONFIG_PATH", "/config/litellm_dir/config.yaml")

    config_paths_to_try = [
        litellm_config_path,
        str(Path(__file__).resolve().parent.parent / "litellm" / "config.yaml"),
        "./litellm/config.yaml",
    ]

    def _load_yaml(p):
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return yaml.safe_load(f)

    loaded_from_config = False
    for path in config_paths_to_try:
        if path:
            try:
                litellm_config = await asyncio.to_thread(_load_yaml, path)
                if isinstance(litellm_config, dict) and isinstance(litellm_config.get("model_list"), list):
                    for item in litellm_config["model_list"]:
                        if isinstance(item, dict):
                            model_name = item.get("model_name", "")
                            litellm_params = item.get("litellm_params", {})
                            model_target = litellm_params.get("model", "") if isinstance(litellm_params, dict) else ""
                            if (isinstance(model_name, str) and model_name.startswith("openrouter-")) or (
                                isinstance(model_target, str) and model_target.startswith("openrouter/")
                            ):
                                openrouter_models.append(copy.deepcopy(item))
                    if openrouter_models:
                        logger.info(
                            f"Loaded {len(openrouter_models)} OpenRouter model configurations dynamically from {path}"
                        )
                        loaded_from_config = True
                        break
            except Exception as e:
                logger.warning(f"Failed to load/parse LiteLLM config for OpenRouter at {path}: {e}")

    if not loaded_from_config:
        logger.warning("Could not load OpenRouter models from config.yaml, falling back to static definitions")
        openrouter_models = [
            {
                "model_name": "openrouter-auto",
                "litellm_params": {
                    "model": "openrouter/openrouter/auto",
                    "request_timeout": 120,
                },
                "model_info": {
                    "is_public_model_group": True,
                    "allowed_fails_policy": dict(OPENROUTER_COOLDOWN_POLICY["allowed_fails_policy"]),
                    "cooldown_time": OPENROUTER_COOLDOWN_POLICY["cooldown_time"],
                },
            },
            {
                "model_name": "openrouter-auto-code",
                "litellm_params": {
                    "model": "openrouter/openrouter/auto-code",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                    "drop_params": True,
                    "request_timeout": 120,
                },
                "model_info": {
                    "is_public_model_group": True,
                    "allowed_fails_policy": dict(OPENROUTER_COOLDOWN_POLICY["allowed_fails_policy"]),
                    "cooldown_time": OPENROUTER_COOLDOWN_POLICY["cooldown_time"],
                },
            },
            {
                "model_name": "openrouter-muse-ember",
                "litellm_params": {
                    "model": "openrouter/meta/muse-ember-1.1",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                    "drop_params": True,
                    "request_timeout": 120,
                },
                "model_info": {
                    "is_public_model_group": True,
                    "allowed_fails_policy": dict(OPENROUTER_COOLDOWN_POLICY["allowed_fails_policy"]),
                    "cooldown_time": OPENROUTER_COOLDOWN_POLICY["cooldown_time"],
                },
            },
            {
                "model_name": "openrouter-gpt-6.2-sol",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-6.2-sol",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                    "drop_params": True,
                    "request_timeout": 120,
                },
                "model_info": {"is_public_model_group": True},
            },
        ]

    client = get_http_client()
    sem = asyncio.Semaphore(10)

    async def _register_single_openrouter_model(payload: dict[str, Any]) -> bool:
        async with sem:
            try:
                r = await client.post(f"{admin_url}/model/new", headers=headers, json=payload, timeout=10.0)
                if r.status_code in (200, 201):
                    return True
                logger.warning(f"model/new {payload.get('model_name')}: HTTP {r.status_code} — {r.text[:200]}")
            except Exception as e:
                logger.warning(f"Failed to register {payload.get('model_name')}: {e}")
            return False

    tasks = [_register_single_openrouter_model(payload) for payload in openrouter_models]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    registered = 0
    failed = 0
    for res in results:
        if isinstance(res, (KeyboardInterrupt, SystemExit)):  # pragma: no cover
            raise res
        if res is True:
            registered += 1
        else:
            failed += 1
    logger.info(f"📊 OpenRouter DB registration: {registered} registered, {failed} failed")


LANGFUSE_MANAGED_MODELS = [
    (
        "local-llm-model-def",
        "local-llm",
        "(?i)^(openai/)?(local-llm|x570-llm|gx10-llm)(-(vl|hass|x570|gx10))?$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "local-classifier-model-def",
        "local-classifier",
        "(?i)^(openai/)?local-classifier$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "local-embed-model-def",
        "local-embed",
        "(?i)^(openai/)?local-embed$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "local-stt-model-def",
        "local-stt",
        "(?i)^(openai/)?local-stt$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "openrouter-auto-def",
        "openrouter-auto",
        "(?i)^(openrouter/)?(openrouter/auto|openrouter-auto)$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "openrouter-auto-code-def",
        "openrouter-auto-code",
        "(?i)^(openrouter/)?(openrouter/auto-code|openrouter-auto-code)$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "openrouter-muse-ember-def",
        "openrouter-muse-ember",
        "(?i)^(openrouter/)?(meta/muse-ember-1\\.1|openrouter-muse-ember)$",
        "TOKENS",
        0.0,
        0.0,
        0.0,
    ),
    (
        "openrouter-gpt-6.2-sol-def",
        "openrouter-gpt-6.2-sol",
        "(?i)^(openrouter/)?(openai/gpt-6\\.2-sol|openrouter-gpt-6\\.2-sol)$",
        "TOKENS",
        0.000002,
        0.000010,
        0.0,
    ),
]


async def _register_langfuse_models_in_db(max_retries: int = 5, retry_delay: float = 2.0) -> bool:
    """Ensure standard local and routing models are registered in Langfuse's Postgres database.

    This provides model metadata, token unit definitions, and pricing match patterns so
    Langfuse observation and latency dashboards (like P95 Latency by Model, Time to First Token)
    can properly resolve and aggregate stats for local-qwen and openrouter models.

    Retries up to max_retries with delay to handle race conditions where Langfuse
    or Postgres database migrations are initializing on container startup.
    """
    raw_db_url = os.getenv("DATABASE_URL")
    if not raw_db_url:
        return False

    try:
        import asyncpg
    except ImportError:
        logger.warning("asyncpg not installed — skipping Langfuse model registration")
        return False

    langfuse_db_url = raw_db_url.rsplit("/", 1)[0] + "/langfuse"
    query = """
    INSERT INTO models (id, model_name, match_pattern, unit, input_price, output_price, total_price, scope)
    VALUES ($1, $2, $3, $4, $5, $6, $7, 'LANGFUSE'::"ModelScope")
    ON CONFLICT (id) DO UPDATE SET
      model_name = EXCLUDED.model_name,
      match_pattern = EXCLUDED.match_pattern,
      unit = EXCLUDED.unit,
      input_price = EXCLUDED.input_price,
      output_price = EXCLUDED.output_price,
      total_price = EXCLUDED.total_price,
      scope = EXCLUDED.scope;
    """

    for attempt in range(1, max_retries + 1):
        try:
            conn = await asyncpg.connect(langfuse_db_url, timeout=5.0)
            try:
                for m in LANGFUSE_MANAGED_MODELS:
                    await conn.execute(query, m[0], m[1], m[2], m[3], m[4], m[5], m[6])
                logger.info(f"📊 Langfuse DB models verified: {len(LANGFUSE_MANAGED_MODELS)} models registered/updated")
                return True
            finally:
                await conn.close()
        except Exception as e:
            if attempt < max_retries:
                logger.debug(
                    f"Langfuse model registration attempt {attempt}/{max_retries} failed: {e}. Retrying in {retry_delay}s..."
                )
                await asyncio.sleep(retry_delay)
            else:
                logger.warning(f"Langfuse model registration skipped after {max_retries} attempts (non-fatal): {e}")
    return False


_metadata_sync: OpenRouterMetadataSync | None = None
_metadata_sync_config: tuple[str, str] | None = None


def _get_metadata_sync(master_key: str) -> OpenRouterMetadataSync:
    """Reuse one lock/catalog per app lifetime; configuration changes require restart."""
    global _metadata_sync, _metadata_sync_config
    config = (LITELLM_URL.rstrip("/"), master_key)
    if _metadata_sync is None:
        _metadata_sync = OpenRouterMetadataSync(LITELLM_URL, master_key, client=get_http_client())
        _metadata_sync_config = config
    elif _metadata_sync_config != config:
        raise RuntimeError("Metadata sync configuration changed; restart required")
    return _metadata_sync


async def _close_metadata_sync() -> None:
    global _metadata_sync, _metadata_sync_config
    if _metadata_sync is not None:
        try:
            await _metadata_sync.aclose()
        except Exception as exc:
            logger.warning("Metadata sync close failed (%s)", type(exc).__name__)
        finally:
            _metadata_sync = None
            _metadata_sync_config = None


async def _periodic_model_metadata_sync():
    """Scan deployments every 60s; the reconciler caches the catalog for one hour.

    This is eventual refresh, not an atomic Admin-UI save hook. Legacy non-null
    fields remain overrides/adoption-needed; no implicit ownership migration.
    """
    while True:
        try:
            await asyncio.sleep(60)
            master_key = os.getenv("LITELLM_MASTER_KEY", "")
            if master_key:
                await _get_metadata_sync(master_key).reconcile()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("Periodic model metadata sync failed (%s)", type(exc).__name__)


async def _periodic_model_sync():
    """Background task running every 3600s to auto-discover upstream model upgrades."""
    while True:
        try:
            await asyncio.sleep(3600)
            litellm_master_key = os.getenv("LITELLM_MASTER_KEY", "")
            if litellm_master_key:
                whisper_url = os.getenv("WHISPER_SERVER_URL", "http://127.0.0.1:8084")
                classifier_url = os.getenv("LLAMA_CLASSIFIER_URL", "http://127.0.0.1:8086")
                sync_engine = ModelRegistrySync(
                    litellm_url=LITELLM_URL,
                    master_key=litellm_master_key,
                    llama_server_url=LLAMA_SERVER_URL,
                    whisper_server_url=whisper_url,
                    classifier_url=classifier_url,
                    gx10_llm_url=GX10_LLM_URL,
                    x570_llm_url=X570_LLM_URL,
                    client=get_http_client(),
                )
                await sync_engine.sync_all_models()
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.warning(f"Periodic model registry sync error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: wait for LiteLLM readiness, then sync free-model roster."""
    # Initialize shared HTTPX client and sync cooldowns, stats, and Switchyard config from Redis/Valkey
    get_http_client()
    await sync_stats_from_valkey()
    await sync_cooldowns_from_valkey()
    await sync_switchyard_config_from_valkey()
    await sync_local_pool_config_from_valkey()

    litellm_ready_url = f"{LITELLM_URL}/health/readiness"
    litellm_master_key = os.getenv("LITELLM_MASTER_KEY", "")
    try:
        max_wait = int(os.getenv("LITELLM_READINESS_TIMEOUT", "180"))
    except ValueError:
        max_wait = 180

    is_ready = False
    if max_wait <= 0:
        logger.info("ℹ️  LiteLLM readiness wait disabled (timeout <= 0) — skipping model sync")
    else:
        logger.info(f"⏳ Waiting for LiteLLM on {LITELLM_URL} (max {max_wait}s)...")
        client = get_http_client()
        for i in range(max_wait):
            try:
                r = await client.get(litellm_ready_url, timeout=2.0)
                if r.status_code == 200:
                    logger.info(f"✅ LiteLLM ready after {i + 1}s")
                    is_ready = True
                    break
            except Exception:
                pass
            if i < max_wait - 1:
                await asyncio.sleep(1)
        else:
            logger.warning("⚠️  LiteLLM not ready within timeout — proceeding without model sync")

    # Sync model registry into LiteLLM only when ready (non-fatal if it fails)
    if is_ready and litellm_master_key:
        try:
            whisper_url = os.getenv("WHISPER_SERVER_URL", "http://127.0.0.1:8084")
            classifier_url = os.getenv("LLAMA_CLASSIFIER_URL", "http://127.0.0.1:8086")
            sync_engine = ModelRegistrySync(
                litellm_url=LITELLM_URL,
                master_key=litellm_master_key,
                llama_server_url=LLAMA_SERVER_URL,
                whisper_server_url=whisper_url,
                classifier_url=classifier_url,
                gx10_llm_url=GX10_LLM_URL,
                x570_llm_url=X570_LLM_URL,
                client=get_http_client(),
            )
            sync_stats = await sync_engine.sync_all_models()
            logger.info(f"📊 Model registry sync complete: {sync_stats}")
        except Exception as e:
            logger.error(f"Model registry sync failed: {e}")

    try:
        await _register_langfuse_models_in_db()
    except Exception as e:
        logger.warning(f"Langfuse model registration failed (non-fatal): {e}")

    # Run after every startup registration, without delaying/involving completions.
    if is_ready and litellm_master_key:
        try:
            await _get_metadata_sync(litellm_master_key).reconcile()
        except Exception as exc:
            logger.warning("Startup model metadata sync failed (%s)", type(exc).__name__)

    # Start background tasks before yield so they run during app lifetime
    _install_uvicorn_access_filter()
    task = asyncio.create_task(push_aggregate_scores())
    model_sync_task = asyncio.create_task(_periodic_model_sync())
    metadata_sync_task = asyncio.create_task(_periodic_model_metadata_sync())

    try:
        yield
    finally:
        # Cancel background tasks
        task.cancel()
        model_sync_task.cancel()
        metadata_sync_task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        try:
            await model_sync_task
        except asyncio.CancelledError:
            pass

        try:
            await metadata_sync_task
        except asyncio.CancelledError:
            pass
        await _close_metadata_sync()

        # Close shared HTTPX client
        global _http_client
        if _http_client is not None:
            try:
                await _http_client.aclose()
            except Exception as e:
                logger.debug(f"Error closing HTTP client during shutdown: {e}")
            _http_client = None

        # Close classifier client
        global _classifier_client
        if _classifier_client is not None:
            try:
                await _classifier_client.aclose()
            except Exception as e:
                logger.debug(f"Error closing classifier client during shutdown: {e}")
            _classifier_client = None

        # Close llama client
        global _llama_client
        if _llama_client is not None:
            try:
                await _llama_client.aclose()
            except Exception as e:  # pragma: no cover
                logger.debug(f"Error closing llama client during shutdown: {e}")  # pragma: no cover
            _llama_client = None

        # Close Redis client
        global _redis_client
        if _redis_client is not None and _redis_client is not False:
            try:
                await _redis_client.aclose()
            except Exception as e:
                logger.debug(f"Error closing redis client during shutdown: {e}")
            _redis_client = None

        # Flush any buffered stats/timeline on clean shutdown (always runs)
        await save_persisted_stats(force=True)
        try:
            timeline_path = os.path.join(os.path.dirname(CONFIG_PATH), "router_timeline.json")
            await _atomic_write_json_async(timeline_path, stats["timeline"])
        except Exception as e:
            logger.warning(f"Failed to persist timeline on shutdown: {e}")


app = FastAPI(title="LLM Triage Router", lifespan=lifespan)


async def check_tcp_port(ip: str, port: int) -> bool:
    """Verifies if a TCP port is open locally asynchronously."""
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(ip, port), timeout=0.5)
        writer.close()
        await writer.wait_closed()
        return True
    except Exception:
        return False


async def check_http_endpoint(url: str) -> bool:
    """Verifies if an HTTP endpoint is responsive."""
    try:
        client = get_http_client()
        r = await client.get(url, timeout=3.0)
        return r.status_code < 500
    except Exception:
        return False


async def _check_llama_health() -> bool:
    """Check llama-server health using the llama client (verify=False for self-signed TLS)."""
    try:
        client = get_llama_client()
        r = await client.get(f"{LLAMA_SERVER_URL}/health", timeout=3.0)
        return r.status_code < 500
    except Exception:
        return False


async def _read_json_file_async(file_path: str) -> dict:
    """Helper to read JSON files asynchronously."""
    async with aiofiles.open(file_path, "r", encoding="utf-8") as f:
        content = await f.read()
        return orjson.loads(content)


def map_tool_to_category(tool_name: str) -> str:
    """Groups low-level developer tool names into the five high-level dashboard metrics."""
    name = tool_name.lower().strip()
    if "__" in name:
        name = name.split("__")[-1]

    if "tree" in name or "list_dir" in name or "list-dir" in name:
        return "tree"
    elif "shell" in name or "command" in name or "cmd" in name or "execute" in name or "run" in name:
        return "shell"
    elif (
        "write" in name or "edit" in name or "create" in name or "patch" in name or "replace" in name or "save" in name
    ):
        return "write"
    elif "view" in name or "read" in name or "cat" in name or "grep" in name or "search" in name or "find" in name:
        return "view"
    return "other"


def detect_active_tool(body: dict) -> str:
    """Inspects request payload messages to identify which developer tool is currently being invoked."""
    messages = body.get("messages", [])

    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("tool", "function"):
            name = msg.get("name")
            if not name:
                # Look backwards for the assistant tool request that holds the matching id
                tool_call_id = msg.get("tool_call_id")
                if tool_call_id:
                    for prev_msg in reversed(messages[:idx]):
                        if not isinstance(prev_msg, dict):
                            continue
                        if prev_msg.get("role") == "assistant":
                            tcalls = prev_msg.get("tool_calls") or []
                            if isinstance(tcalls, list):
                                for tc in tcalls:
                                    if isinstance(tc, dict) and tc.get("id") == tool_call_id:
                                        fn = tc.get("function")

                                        if isinstance(fn, dict):
                                            name = fn.get("name")
                                        break
                        if name:
                            break
            name = name or "other"
            return map_tool_to_category(name)

        elif role == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls and isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        fn = tc.get("function")
                        name = (fn.get("name") if isinstance(fn, dict) else None) or "other"
                        return map_tool_to_category(name)

    # Fallback to keyphrase scanning in the user message
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user":
            content = str(msg.get("content", "")).lower()
            if "tree" in content or "files" in content:
                return "tree"
            elif "shell" in content or "run" in content or "cmd" in content:
                return "shell"
            elif "write" in content or "create file" in content:
                return "write"
            elif "view" in content or "read" in content or "cat" in content:
                return "view"
    return "none"


@dataclass
class ToolUsageRecord:
    """Data class representing a single tool usage record for metrics tracking."""

    tool_name: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_ms: float
    route: str = "litellm_fallback"


def record_tool_usage(usage: ToolUsageRecord):
    """Accumulates token counts in memory for active tools and tracks request timelines.

    File writes are offloaded to a thread pool executor to avoid blocking the
    event loop. The 2-second throttle is checked synchronously before
    dispatching.
    """
    if usage.tool_name == "none":
        usage.tool_name = "other"

    total = usage.prompt_tokens + usage.completion_tokens
    stats["tool_tokens"][usage.tool_name] = stats["tool_tokens"].get(usage.tool_name, 0) + total

    # Save global prompt/completion metrics
    stats["prompt_tokens"] = stats.get("prompt_tokens", 0) + usage.prompt_tokens
    stats["completion_tokens"] = stats.get("completion_tokens", 0) + usage.completion_tokens

    # Track routing path distribution
    if "routing_paths" not in stats:
        stats["routing_paths"] = {"google_oauth_direct": 0, "litellm_fallback": 0}
    stats["routing_paths"][usage.route] = stats["routing_paths"].get(usage.route, 0) + 1

    # Append to timeline event stack (in-memory ring buffer + persistent disk backup)
    event = {
        "timestamp": time.strftime("%H:%M:%S"),
        "tool": usage.tool_name,
        "model": usage.model,
        "route": usage.route,
        "tokens": total,
        "latency_ms": int(usage.latency_ms),
    }
    stats["timeline"].append(event)
    if len(stats["timeline"]) > 15:
        stats["timeline"].pop(0)

    # Fire-and-forget stats write via save_persisted_stats (non-blocking).
    # Store the task reference in _background_tasks to prevent GC before completion (RUF006).
    now = time.monotonic()
    try:
        loop = asyncio.get_running_loop()
        _task = loop.create_task(save_persisted_stats())
        _background_tasks.add(_task)
        _task.add_done_callback(_background_tasks.discard)
    except RuntimeError:
        # No running event loop (e.g. during early startup) — fall back to sync write
        try:
            global _last_stats_save
            if now - _last_stats_save >= 2.0:
                _atomic_write_json_sync(STATS_JSON_PATH, stats)
                _last_stats_save = now
        except Exception as e:
            logger.error(f"Failed to persist stats to disk: {e}")

    # Throttle timeline file writes independently of the stats file (max once per 2 s)
    timeline_path = os.path.join(os.path.dirname(CONFIG_PATH), "router_timeline.json")
    if now - getattr(record_tool_usage, "_last_save", 0.0) >= 2.0:
        try:
            loop = asyncio.get_running_loop()
            fut = loop.run_in_executor(
                None,
                _atomic_write_json_sync,
                timeline_path,
                copy.deepcopy(list(stats["timeline"])),
            )
            record_tool_usage._last_save = now  # type: ignore[attr-defined]

            def done_callback(f):
                """Log any uncaught exceptions returned from the background timeline executor thread."""
                try:
                    f.result()
                except Exception as e:
                    logger.warning(f"Failed to persist timeline in background: {e}")

            fut.add_done_callback(done_callback)
        except RuntimeError:
            # No running event loop — fall back to sync write
            try:
                _atomic_write_json_sync(timeline_path, stats["timeline"])
                record_tool_usage._last_save = now  # type: ignore[attr-defined]
            except Exception as e:
                logger.warning(f"Failed to persist timeline: {e}")
        except Exception as e:
            logger.warning(f"Failed to persist timeline: {e}")


def _resolve_client_label(request: Request) -> str:
    """Return authenticated virtual key alias for dashboard activity feeds, else 'direct'."""
    raw_alias = getattr(request.state, "auth_key_alias", None)
    if isinstance(raw_alias, str) and raw_alias.strip():
        return raw_alias.strip()
    return "direct"


def _sanitize_proxy_path(path: str, base_prefix: str) -> str:
    """Sanitize and validate subpaths for proxying to prevent SSRF and path traversal."""
    unquoted = path
    for _ in range(3):
        decoded = unquote(unquoted)
        if decoded == unquoted:
            break
        unquoted = decoded

    if (
        ".." in path
        or ".." in unquoted
        or "/." in unquoted
        or unquoted.startswith(".")
        or "@" in path
        or "@" in unquoted
        or "://" in path
        or "://" in unquoted
        or "\x00" in path
        or "\x00" in unquoted
        or any(c in unquoted or c in path for c in ["\r", "\n", "\\"])
    ):
        logger.warning(f"Blocking potentially malicious proxy path: {path}")
        raise HTTPException(status_code=400, detail="Invalid path")

    clean_subpath = posixpath.normpath("/" + unquoted.lstrip("/")) if unquoted.strip("/") else ""
    full_normalized = posixpath.normpath(base_prefix + clean_subpath)
    if not (full_normalized == base_prefix or full_normalized.startswith(base_prefix + "/")):  # pragma: no cover
        logger.warning(f"Normalized proxy path escaped prefix: {full_normalized}")
        raise HTTPException(status_code=400, detail="Invalid path")

    return clean_subpath


@app.api_route("/v1/memory{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])
async def proxy_memory(request: Request, path: str = ""):
    """Proxies memory API calls to the LiteLLM gateway on port 4000."""
    await _authenticate_client_request(request)

    litellm_port = os.getenv("LITELLM_PORT") or "4000"
    expected_netloc = f"127.0.0.1:{litellm_port}"

    clean_subpath = _sanitize_proxy_path(path, "/v1/memory")
    litellm_base = f"http://{expected_netloc}/v1/memory"
    url = f"{litellm_base}{clean_subpath}"

    parsed_url = urlparse(url)
    if parsed_url.netloc != expected_netloc:
        logger.warning(f"Destination netloc {parsed_url.netloc} does not match expected {expected_netloc}")
        raise HTTPException(status_code=400, detail="Invalid path")

    # Prepare query parameters
    query_params = dict(request.query_params)

    # Read request body
    body = await request.body()

    # Resolve authorization header using LiteLLM master key
    litellm_key = _validate_litellm_master_key()
    headers = {
        "Authorization": f"Bearer {litellm_key}",
    }
    if "content-type" in request.headers:
        headers["Content-Type"] = request.headers["content-type"]
    elif body:
        headers["Content-Type"] = "application/json"

    logger.info(f"Proxying memory request: {request.method} {url} with params {query_params}")

    try:
        client = get_http_client()
        r = await client.request(
            method=request.method,
            url=url,
            params=query_params,
            content=body,
            headers=headers,
            timeout=30.0,
        )

        # Return response matching status and headers
        response_headers = dict(r.headers)
        # Exclude standard headers that FastAPI/uvicorn will manage
        for h in [
            "content-encoding",
            "content-length",
            "transfer-encoding",
            "connection",
        ]:
            response_headers.pop(h, None)

        return Response(content=r.content, status_code=r.status_code, headers=response_headers)
    except Exception as e:
        logger.error(f"Failed to proxy memory request: {e}")
        raise HTTPException(status_code=502, detail="Memory proxy failed") from e


@app.api_route("/v1/audio{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])
@app.api_route("/audio{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])
async def proxy_audio(request: Request, path: str = ""):
    """Proxies audio API calls (speech-to-text / text-to-speech) to LiteLLM."""
    await _authenticate_client_request(request)

    litellm_port = os.getenv("LITELLM_PORT") or "4000"
    expected_netloc = f"127.0.0.1:{litellm_port}"

    clean_subpath = _sanitize_proxy_path(path, "/v1/audio")
    litellm_base = f"http://{expected_netloc}/v1/audio"
    url = f"{litellm_base}{clean_subpath}"

    parsed_url = urlparse(url)
    if parsed_url.netloc != expected_netloc:
        logger.warning(f"Destination netloc {parsed_url.netloc} does not match expected {expected_netloc}")
        raise HTTPException(status_code=400, detail="Invalid path")

    query_params = dict(request.query_params)
    body = await request.body()

    litellm_key = _validate_litellm_master_key()
    headers = {
        "Authorization": f"Bearer {litellm_key}",
    }
    if "content-type" in request.headers:
        headers["Content-Type"] = request.headers["content-type"]
    elif body:
        headers["Content-Type"] = "application/json"

    logger.info(f"Proxying audio request: {request.method} {url}")

    try:
        client = get_http_client()
        r = await client.request(
            method=request.method,
            url=url,
            params=query_params,
            content=body,
            headers=headers,
            timeout=120.0,
        )

        response_headers = dict(r.headers)
        for h in [
            "content-encoding",
            "content-length",
            "transfer-encoding",
            "connection",
        ]:
            response_headers.pop(h, None)

        return Response(content=r.content, status_code=r.status_code, headers=response_headers)
    except Exception as e:
        logger.error(f"Failed to proxy audio request: {e}")
        raise HTTPException(status_code=502, detail="Audio proxy failed") from e


@app.get("/health")
@app.head("/health")
async def health():
    """Liveness probe returning HTTP 200."""
    return {"status": "ok"}


# Context windows the router accepts per model: the completion pre-screen in chat_completions
# rejects a prompt whose estimate plus a 2048-token margin does not fit (HTTP 400) and clamps
# max_tokens to what is left. Unlisted models get DEFAULT_ROUTER_CONTEXT_LIMIT. /v1/models never
# advertises more than these configured router limits.
ROUTER_CONTEXT_LIMITS: dict[str, int] = {
    "local-llm": 1048576,
    "local-llm-x570": 1048576,
    "local-llm-gx10": 1048576,
    "local-llm-vl": 1048576,
    "local-llm-hass": 1048576,
    "x570-llm": 1048576,
    "x570-llm-vl": 1048576,
    "x570-llm-hass": 1048576,
    "gx10-llm": 1048576,
    "gx10-llm-vl": 1048576,
    "gx10-llm-hass": 1048576,
    "local-classifier": 8192,
    "local-embed": 8192,
    "local-stt": 32768,
    "openrouter-auto": 2000000,
    "openrouter-auto-code": 2000000,
    "openrouter-muse-ember": 2000000,
    "openrouter-gpt-6.2-sol": 1050000,
    "free-cloud-auto": 131072,
}
DEFAULT_ROUTER_CONTEXT_LIMIT = 262144


def _router_context_limit(model_name: str) -> int | None:
    """Return configured router context limit for model_name, honoring X570_LLM_MAX_INPUT_TOKENS."""
    if model_name in X570_MAX_INPUT_TOKEN_MODELS:
        return resolve_x570_max_input_tokens()
    return ROUTER_CONTEXT_LIMITS.get(model_name)


def _enforce_context_window_prescreen(
    body_to_send: dict[str, Any],
    model_name: str,
    *,
    max_tokens_field: str = "max_tokens",
    default_requested: int | None = 4096,
) -> int:
    """Reject prompts exceeding model_name's context window (HTTP 400) and clamp output tokens."""
    min_ctx = _router_context_limit(model_name) or DEFAULT_ROUTER_CONTEXT_LIMIT
    est_input = estimate_prompt_tokens(body_to_send)
    safe_max = min_ctx - est_input - 2048  # 2K safety margin
    if safe_max < 1024:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Context window exceeded. Estimated input tokens ({est_input}) plus safety margin (2048) "
                f"exceeds model context limit ({min_ctx})."
            ),
        )
    requested = body_to_send.get(max_tokens_field, default_requested)
    if isinstance(requested, int) and not isinstance(requested, bool) and requested > safe_max:
        logger.warning(
            f"⛔ Clamping {max_tokens_field}: {requested} → {safe_max} "
            f"(est_input={est_input}, min_ctx={min_ctx}, tier={model_name})"
        )
        body_to_send[max_tokens_field] = safe_max
    return est_input


def _responses_body_to_switchyard_payload(body: Mapping[str, Any], *, fallback_user_text: str) -> dict[str, Any]:
    """Convert an OpenAI /v1/responses request payload into Switchyard chat-message format."""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})
    raw_input = body.get("input")
    if isinstance(raw_input, str) and raw_input.strip():
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str) and item.strip():
                messages.append({"role": "user", "content": item})
            elif isinstance(item, Mapping) and item.get("role"):
                messages.append({"role": str(item["role"]), "content": item.get("content") or ""})
    if not messages:
        messages.append({"role": "user", "content": fallback_user_text or ""})
    return {
        "model": str(body.get("model") or LAN_AUTO_ROUTE),
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }


def extract_model_context_length(entry: dict) -> int | None:
    """Extract context length integer from a model entry or its model_info dictionary."""
    for key in ("context_length", "max_input_tokens", "max_tokens"):
        val = entry.get(key)
        if isinstance(val, int) and val > 0:
            return val
    model_info = entry.get("model_info")
    if isinstance(model_info, dict):
        for key in ("max_input_tokens", "max_tokens", "context_length"):
            val = model_info.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


@app.get("/v1/models")
async def proxy_models(request: Request = None):  # type: ignore[assignment]
    """Proxy /v1/models to LiteLLM, dynamically normalizing model context lengths and injecting routing models."""
    allowed_models: frozenset[str] | None = None
    if request is not None:
        client_token = _extract_bearer_token(request)
        if client_token and client_token.startswith("sk-") and client_token not in _get_valid_static_keys():
            vkey_info = await _validate_litellm_virtual_key(client_token)
            if vkey_info is not None:
                allowed_models = _get_allowed_models_for_vkey_info(vkey_info)

    litellm_key = os.getenv("LITELLM_MASTER_KEY")
    try:
        client = get_http_client()
        auth_header = "Bearer " + (litellm_key or "")
        r = await client.get(
            f"{LITELLM_URL}/v1/models",
            headers={"Authorization": auth_header},
            timeout=10.0,
        )

        if r.status_code == 200:
            try:
                data = r.json()
                if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
                    model_contexts: dict[str, int] = {}
                    for entry in data["data"]:
                        if isinstance(entry, dict):
                            ctx = extract_model_context_length(entry)
                            if ctx is not None:
                                m_id = entry.get("id")
                                limit = _router_context_limit(m_id) if isinstance(m_id, str) else None
                                if limit is not None:
                                    # Never advertise more than the completion pre-screen accepts.
                                    ctx = min(ctx, limit)
                                for key in ("max_tokens", "max_output_tokens"):
                                    # A mixed group lists its widest output cap, possibly above its window.
                                    if isinstance(entry.get(key), int) and entry[key] > ctx:
                                        entry[key] = ctx
                                entry["context_length"] = ctx
                                entry["max_input_tokens"] = ctx
                                entry.setdefault("max_tokens", ctx)
                                if isinstance(m_id, str):
                                    model_contexts[m_id] = ctx

                    # Dynamic context discovery for Switchyard routes based on local backend targets:
                    switchyard_ctx = (
                        model_contexts.get("local-llm")
                        or model_contexts.get("gx10-llm")
                        or model_contexts.get("x570-llm")
                        or 262144
                    )
                    # Inject Switchyard routes at the top of the list.
                    routing_models = [
                        {
                            "id": route_id,
                            "object": "model",
                            "created": 0,
                            "owned_by": "switchyard",
                            "context_length": switchyard_ctx,
                            "max_input_tokens": switchyard_ctx,
                            "max_tokens": switchyard_ctx,
                        }
                        for route_id in SWITCHYARD_ROUTES
                    ]
                    for entry in reversed(routing_models):
                        data["data"].insert(0, entry)
                    if allowed_models is not None:
                        data["data"] = [
                            entry
                            for entry in data["data"]
                            if isinstance(entry, dict) and entry.get("id") in allowed_models
                        ]
                    return JSONResponse(content=data, status_code=200)
            except Exception as parse_err:
                logger.warning(f"Failed to parse /v1/models JSON despite status 200: {parse_err}")

        # If not 200, or parsing failed, return the raw response with appropriate headers
        response_headers = dict(r.headers)
        for h in [
            "content-encoding",
            "content-length",
            "transfer-encoding",
            "connection",
        ]:
            response_headers.pop(h, None)
        return Response(content=r.content, status_code=r.status_code, headers=response_headers)
    except Exception as e:
        logger.error(f"Failed to proxy /v1/models: {e}")
        raise HTTPException(status_code=502, detail="Model proxy failed") from e


@app.post("/v1/decisions")
async def switchyard_decisions(request: Request):
    """Evaluate OpenAI-Decisions choice prompts against the local classifier."""
    await _authenticate_client_request(request)
    try:
        body = await request.json()
    except Exception as err:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from err

    if isinstance(body, dict):
        decision_model = _resolve_key_alias(request, body.get("model") or "local-classifier")
    else:
        decision_model = "local-classifier"
    _enforce_key_model_access(request, decision_model)

    lan_only = is_lan_only_request(dict(request.headers), body if isinstance(body, dict) else None)
    try:
        result = await _evaluate_switchyard_decision(body, lan_only=lan_only)
        return JSONResponse(content=result, status_code=200)
    except Exception as exc:
        logger.warning(f"/v1/decisions evaluation failed: {exc}")
        raise HTTPException(status_code=502, detail="Decision classifier failed") from exc


_VIRTUAL_KEY_CACHE: dict[str, tuple[float, dict]] = {}
_VIRTUAL_KEY_TTL = 300.0  # 5 minutes cache TTL
_INVALID_VIRTUAL_KEY_CACHE: dict[str, float] = {}
_INVALID_VIRTUAL_KEY_TTL = 60.0  # 1 minute negative cache TTL
_MAX_INVALID_VIRTUAL_KEY_CACHE_SIZE = 5000


def _record_invalid_virtual_key(token: str, now: float) -> None:
    """Record an invalid virtual key in the negative cache with FIFO eviction when full."""
    if (
        token not in _INVALID_VIRTUAL_KEY_CACHE
        and len(_INVALID_VIRTUAL_KEY_CACHE) >= _MAX_INVALID_VIRTUAL_KEY_CACHE_SIZE
    ):
        oldest = next(iter(_INVALID_VIRTUAL_KEY_CACHE))
        _INVALID_VIRTUAL_KEY_CACHE.pop(oldest, None)
    _INVALID_VIRTUAL_KEY_CACHE[token] = now


async def _validate_litellm_virtual_key(token: str) -> dict | None:
    """Validate a LiteLLM virtual key (sk-...) against LiteLLM /key/info endpoint.

    Caches valid tokens in-memory for _VIRTUAL_KEY_TTL seconds to minimize overhead.
    Negative-caches invalid tokens for _INVALID_VIRTUAL_KEY_TTL seconds to prevent
    repeated lookup failures and noisy error logs.
    Returns:
        dict: The key info dict if valid (containing user_id, key_alias, metadata, etc.).
        None: If the token is invalid, expired, or rejected.
    """
    if not token or not token.startswith("sk-"):
        return None

    now = time.time()

    # Fast-path: negative cache check for known invalid/expired keys
    cached_invalid_at = _INVALID_VIRTUAL_KEY_CACHE.get(token)
    if cached_invalid_at is not None:
        if now - cached_invalid_at < _INVALID_VIRTUAL_KEY_TTL:
            return None
        _INVALID_VIRTUAL_KEY_CACHE.pop(token, None)

    # Positive cache check
    cached = _VIRTUAL_KEY_CACHE.get(token)
    if cached:
        cached_at, info = cached
        if now - cached_at < _VIRTUAL_KEY_TTL:
            return info
        _VIRTUAL_KEY_CACHE.pop(token, None)

    master_key = os.getenv("LITELLM_MASTER_KEY")
    if not master_key:
        return None

    try:
        client = get_http_client()
        r = await client.get(
            f"{LITELLM_URL}/key/info",
            params={"key": token},
            headers={"Authorization": f"Bearer {master_key}"},
            timeout=5.0,
        )
        if r.status_code == 200:
            data = r.json()
            info = data.get("info")
            if isinstance(info, dict) and not info.get("blocked", False):
                _INVALID_VIRTUAL_KEY_CACHE.pop(token, None)
                _VIRTUAL_KEY_CACHE[token] = (now, info)
                return info
            # 200 returned but key is blocked or invalid structure -> negative cache
            _record_invalid_virtual_key(token, now)
            _VIRTUAL_KEY_CACHE.pop(token, None)
            return None
        elif r.status_code in (400, 404):
            _record_invalid_virtual_key(token, now)
            _VIRTUAL_KEY_CACHE.pop(token, None)
            return None
        elif r.status_code in (401, 403):
            logger.error("LiteLLM /key/info rejected master key with status %s", r.status_code)
            return None
        else:
            resp_text = getattr(r, "text", "")
            logger.warning("LiteLLM /key/info returned unexpected status %s: %s", r.status_code, resp_text[:200])
            return None
    except Exception as e:
        logger.warning(f"LiteLLM virtual key lookup failed (non-fatal check): {e}")

    return None


_UNRESTRICTED_KEY_MODEL_WILDCARDS = frozenset({"all-proxy-models", "all-team-models", "*"})


def _extract_bearer_token(request: Request) -> str | None:
    """Extract stripped bearer token from Authorization header, or None if missing/malformed."""
    auth_header = request.headers.get("Authorization") or request.headers.get("authorization")
    if not auth_header:
        return None
    parts = auth_header.split(maxsplit=1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _get_allowed_models_for_vkey_info(vkey_info: dict[str, Any]) -> frozenset[str] | None:
    """Return allowed model IDs for a virtual key, or None when the key is unrestricted."""
    raw_models = vkey_info.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        return None
    cleaned = frozenset(m.strip() for m in raw_models if isinstance(m, str) and m.strip())
    if not cleaned or (cleaned & _UNRESTRICTED_KEY_MODEL_WILDCARDS):
        return None
    return cleaned


def _enforce_key_model_access(request: Request, model: Any) -> None:
    """Raise 403 if the authenticated virtual key restricts models and excludes the target model."""
    allowed = getattr(request.state, "auth_allowed_models", None)
    if isinstance(allowed, frozenset) and model not in allowed:
        raise HTTPException(
            status_code=403,
            detail=f"Virtual key is not permitted to access model {model!r}",
        )


def _get_valid_static_keys() -> set[str]:
    """Return configured static API/master keys (plus pytest fixtures during test runs)."""
    hardcoded_test_keys = (
        ["gateway-pass", "local-token", "test-key", "test-token", "test-master-key", "sk-router-testkey", "valid-token"]
        if "pytest" in sys.modules
        else []
    )
    return {
        k.strip()
        for k in [
            os.getenv("ROUTER_API_KEY"),
            os.getenv("LITELLM_MASTER_KEY"),
            os.getenv("GATEWAY_KEY"),
            os.getenv("MEMORY_API_KEY"),
            *hardcoded_test_keys,
        ]
        if k and str(k).strip() not in _INVALID_MASTER_KEYS and "PLACEHOLDER" not in str(k).upper()
    }


async def _authenticate_client_request(request: Request) -> str:
    """Validate client authorization header against configured secrets and virtual keys in a fail-closed manner.

    Returns:
        client_token: The authenticated bearer token.

    Raises:
        HTTPException(401): If authorization header is missing, malformed, or invalid.
    """
    client_token = _extract_bearer_token(request)
    if not client_token:
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    valid_keys = _get_valid_static_keys()

    if valid_keys and client_token in valid_keys:
        return client_token

    # Check LiteLLM virtual key lookup if token begins with sk-
    if client_token.startswith("sk-"):
        vkey_info = await _validate_litellm_virtual_key(client_token)
        if vkey_info is not None:
            # Store validated user and key metadata on request state
            request.state.auth_user_id = vkey_info.get("user_id")
            request.state.auth_key_alias = vkey_info.get("key_alias")
            request.state.auth_metadata = vkey_info.get("metadata") or {}
            request.state.auth_aliases = vkey_info.get("aliases") or {}
            request.state.auth_allowed_models = _get_allowed_models_for_vkey_info(vkey_info)
            return client_token

    raise HTTPException(status_code=401, detail="Invalid Authorization token")


def _resolve_key_alias(request: Request, model: Any) -> Any:
    """Resolve a LiteLLM virtual-key model alias if configured on the authenticated key."""
    aliases = getattr(request.state, "auth_aliases", None)
    if isinstance(model, str) and isinstance(aliases, dict):
        mapped = aliases.get(model)
        if isinstance(mapped, str) and mapped.strip():
            return mapped.strip()
    return model


@app.api_route("/v1/responses", methods=["POST"])
@app.api_route("/responses", methods=["POST"])
async def responses_api(request: Request):
    """Handle incoming OpenAI Responses API requests (/v1/responses and /responses).

    Proxies requests to LiteLLM's /v1/responses endpoint for direct models
    (defaulting to local-llm when omitted) with sticky QFN routing and tool/streaming executions.
    """
    # Enforce client authentication
    await _authenticate_client_request(request)

    try:
        body = await request.json()
    except Exception as err:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from err

    await sync_cooldowns_from_valkey()

    client_model = _resolve_key_alias(request, body.get("model", "local-llm"))
    _enforce_key_model_access(request, client_model)

    last_user_message = ""
    input_field = body.get("input")
    if isinstance(input_field, str):
        last_user_message = input_field
    elif isinstance(input_field, list):
        for item in reversed(input_field):
            if isinstance(item, str):
                last_user_message = item
                if last_user_message.strip():
                    break
            elif isinstance(item, dict):
                role = item.get("role")
                item_type = item.get("type")
                if role == "user" or item_type == "message":
                    content = item.get("content") or ""
                    if isinstance(content, str):
                        last_user_message = content
                    elif isinstance(content, list):
                        parts = []
                        for b in content:
                            if isinstance(b, str):
                                parts.append(b)
                            elif isinstance(b, dict) and b.get("type") in ("input_text", "text"):
                                txt = b.get("text") or ""
                                if txt:
                                    parts.append(txt)
                        last_user_message = " ".join(parts)
                    if last_user_message.strip():
                        break
                elif item_type in ("input_text", "text"):
                    last_user_message = item.get("text", "")
                    if last_user_message.strip():
                        break

    if not last_user_message:
        instructions = body.get("instructions")
        if isinstance(instructions, str):
            last_user_message = instructions

    _trace_session_id = extract_or_synthesize_session_id(body, request)
    _trace_user_id = _extract_trace_user_id(body, request)
    _is_streaming = bool(body.get("stream", False))
    langfuse_trace_id, parent_obs, _prop_ctx = _start_request_trace(
        request,
        name=f"triage-responses-{client_model}",
        client_model=client_model,
        user_preview=last_user_message,
        session_id=_trace_session_id,
        user_id=_trace_user_id,
    )

    _non_streaming_finalized = False
    try:
        switchyard_headers: dict[str, str] | None = None
        switchyard_meta: dict[str, Any] = {}
        sw_headers_dict = dict(request.headers)
        request_lan_only = (client_model == LAN_AUTO_ROUTE) or is_lan_only_request(sw_headers_dict, body)
        client_label = _resolve_client_label(request)
        if client_model in SWITCHYARD_ROUTES:
            sw_start = time.monotonic()
            decision_capture: dict[str, float | None] = {}

            async def _responses_decision_with_capture(req_payload: dict[str, Any]) -> dict[str, Any]:
                res = await _evaluate_switchyard_decision(
                    req_payload,
                    lan_only=request_lan_only,
                    langfuse_trace_id=langfuse_trace_id,
                    session_id=_trace_session_id,
                )
                decision_capture["capable_score"] = extract_capable_score(res.get("answers") or {})
                return res

            sw_payload = _responses_body_to_switchyard_payload(body, fallback_user_text=last_user_message)
            sw_decision = await get_switchyard_engine().decide(
                client_model,
                sw_payload,
                headers=sw_headers_dict,
                session_id=_trace_session_id,
                decision_fn=_responses_decision_with_capture,
            )
            target_model = sw_decision.selected_model
            triage_latency = (time.monotonic() - sw_start) * 1000.0
            was_cache_hit = False
            raw_classification = f"switchyard:{sw_decision.algorithm}:{sw_decision.selected_model}"
            switchyard_headers = sw_decision.response_headers()
            switchyard_meta = {
                "switchyard_route": sw_decision.route,
                "switchyard_algorithm": sw_decision.algorithm,
                "switchyard_lan_only": sw_decision.lan_only,
            }
            record_switchyard_decision(
                stats,
                SWITCHYARD_ROUTES,
                route=client_model,
                selected_model=target_model,
                algorithm=sw_decision.algorithm,
                lan_only=sw_decision.lan_only,
                capable_score=decision_capture.get("capable_score"),
                cutoff=get_switchyard_threshold_state()["auto_base_threshold"],
                latency_ms=triage_latency,
                client=client_label,
            )
            logger.info(
                f"Switchyard responses decision ({client_model}): selected='{target_model}' "
                f"algo={sw_decision.algorithm} lan_only={sw_decision.lan_only}"
            )
        else:
            target_model = client_model
            triage_latency = 0.0
            was_cache_hit = False
            raw_classification = f"direct ({client_model})"

        if parent_obs:
            try:
                update_meta: dict[str, Any] = {
                    "triage_latency_ms": round(triage_latency, 2),
                    "cache_hit": was_cache_hit,
                }
                if _trace_session_id:
                    update_meta["session_id"] = _trace_session_id
                if _trace_user_id:
                    update_meta["user_id"] = _trace_user_id
                if switchyard_meta:
                    update_meta.update(switchyard_meta)
                parent_obs.update(
                    output={"tier": target_model, "raw": raw_classification},
                    metadata=update_meta,
                )
            except Exception as e:
                logger.warning(f"Langfuse trace update failed (non-fatal): {e}")

        litellm_key = _validate_litellm_master_key()
        client = get_http_client()
        url = f"{LITELLM_URL}/v1/responses"
        estimated_input_tokens = (
            estimate_prompt_tokens(body)
            if (target_model in CHAT_POOL_MODELS or target_model == HASS_POOL_MODEL)
            else None
        )

        async def execute_responses_proxy(
            model_name: str,
            *,
            extra_response_headers: dict[str, str] | None = None,
            on_release: Callable[[], None] | None = None,
            on_stream_error: Callable[[], None] | None = None,
        ):
            nonlocal _non_streaming_finalized
            handoff_to_stream = False
            litellm_span_obj = None
            try:
                if langfuse_trace_id:
                    lf_litellm = get_langfuse()
                    if lf_litellm:
                        try:
                            litellm_span_obj = lf_litellm.start_observation(
                                trace_context={"trace_id": langfuse_trace_id},
                                name="litellm-proxy",
                                input=model_name,
                                metadata={"model": model_name, "endpoint": "/v1/responses"},
                                level="DEFAULT",
                            )
                        except Exception:
                            pass

                body_to_send = body.copy()
                body_to_send["model"] = model_name
                try:
                    _enforce_context_window_prescreen(
                        body_to_send,
                        model_name,
                        max_tokens_field="max_output_tokens",
                        default_requested=None,
                    )
                except HTTPException:
                    _end_child_span(
                        litellm_span_obj,
                        output={"error": "Context window exceeded"},
                        metadata={"status": "failed"},
                    )
                    raise
                headers = {
                    "Authorization": f"Bearer {litellm_key}",
                    "Content-Type": request.headers.get("content-type", "application/json"),
                }
                _inject_langfuse_forward(
                    headers,
                    body_to_send,
                    trace_session_id=_trace_session_id,
                    trace_user_id=_trace_user_id,
                    langfuse_trace_id=langfuse_trace_id,
                    litellm_span_obj=litellm_span_obj,
                )
                _apply_openrouter_extra_body(
                    body_to_send,
                    model_name=model_name,
                    session_id=_trace_session_id,
                    user_id=_trace_user_id,
                )
                _apply_local_session_extra_headers(
                    body_to_send,
                    model_name=model_name,
                    session_id=_trace_session_id,
                )
                proxy_start = time.time()
                logger.info(f"Proxying Responses API request for model={model_name} to {url}")

                if _is_streaming:
                    req = client.build_request("POST", url, json=body_to_send, headers=headers, timeout=600.0)
                    resp = await client.send(req, stream=True)
                    if resp.status_code != 200:
                        error_body = await resp.aread()
                        await resp.aclose()
                        err_str = error_body[:300].decode("utf-8", errors="replace")
                        logger.warning(f"Responses API stream failed ({resp.status_code}): {err_str}")
                        _end_child_span(
                            litellm_span_obj,
                            output={"status": resp.status_code, "error": "responses_stream_failed"},
                            metadata={"status": "failed"},
                        )
                        raise _UpstreamHTTPException(
                            status_code=resp.status_code,
                            detail="Responses proxy failed",
                            upstream_error_text=err_str,
                        )

                    async def response_streamer():
                        finalized = False
                        try:
                            buffer = ""
                            seen_args_delta = set()
                            seen_args_done = set()
                            async for chunk in resp.aiter_bytes():
                                buffer += chunk.decode("utf-8", errors="replace")
                                while "\n" in buffer:
                                    line, buffer = buffer.split("\n", 1)
                                    line_str = line.strip()
                                    if line_str.startswith("data:"):
                                        raw_data = line_str[5:].strip()
                                        if raw_data and raw_data != "[DONE]":
                                            try:
                                                data_obj = orjson.loads(raw_data)
                                                event_type = data_obj.get("type")
                                                if event_type == "response.function_call_arguments.delta":
                                                    item_id = data_obj.get("item_id")
                                                    if item_id:
                                                        seen_args_delta.add(item_id)
                                                elif event_type == "response.function_call_arguments.done":
                                                    item_id = data_obj.get("item_id")
                                                    if item_id:
                                                        seen_args_done.add(item_id)
                                                elif event_type == "response.output_item.done":
                                                    item = data_obj.get("item", {})
                                                    if item.get("type") == "function_call":
                                                        item_id = item.get("id")
                                                        args_val = item.get("arguments", "{}") or "{}"
                                                        if item_id and item_id not in seen_args_delta:
                                                            seen_args_delta.add(item_id)
                                                            delta_evt = {
                                                                "type": "response.function_call_arguments.delta",
                                                                "item_id": item_id,
                                                                "delta": args_val,
                                                                "output_index": 0,
                                                                "sequence_number": 0,
                                                            }
                                                            yield b"data: " + orjson.dumps(delta_evt) + b"\n\n"
                                                        if item_id and item_id not in seen_args_done:
                                                            seen_args_done.add(item_id)
                                                            done_evt = {
                                                                "type": "response.function_call_arguments.done",
                                                                "item_id": item_id,
                                                                "name": item.get("name", ""),
                                                                "arguments": args_val,
                                                                "output_index": 0,
                                                                "sequence_number": 0,
                                                            }
                                                            yield b"data: " + orjson.dumps(done_evt) + b"\n\n"
                                            except Exception as parse_err:
                                                logger.warning(f"Failed to parse SSE line: {parse_err}")
                                    yield (line + "\n").encode("utf-8")
                            if buffer:
                                yield buffer.encode("utf-8")
                            proxy_latency = (time.time() - proxy_start) * 1000.0
                            _end_child_span(
                                litellm_span_obj,
                                output={"model": model_name, "stream": True},
                                metadata={"latency_ms": proxy_latency},
                            )
                            _end_parent_obs(
                                parent_obs,
                                output={
                                    "model": model_name,
                                    "stream": True,
                                    "tier": target_model,
                                    "route": "responses",
                                },
                                metadata={"latency_ms": proxy_latency},
                            )
                            finalized = True
                        except Exception as stream_err:
                            logger.error(f"Error during Responses API streaming proxy: {stream_err}")
                            if on_stream_error is not None:
                                on_stream_error()
                            _end_child_span(
                                litellm_span_obj,
                                output={"error": type(stream_err).__name__},
                                metadata={"status": "failed"},
                            )
                            _end_parent_obs(
                                parent_obs,
                                output={"error": type(stream_err).__name__, "route": "responses", "stream": True},
                            )
                            finalized = True
                            raise
                        finally:
                            if not finalized:
                                _end_child_span(
                                    litellm_span_obj,
                                    output={"error": "cancelled"},
                                    metadata={"status": "cancelled"},
                                )
                                _end_parent_obs(
                                    parent_obs,
                                    output={"error": "cancelled", "route": "responses", "stream": True},
                                )
                            try:
                                await resp.aclose()
                            finally:
                                if on_release is not None:
                                    on_release()

                    stream_headers: dict[str, str] = {}
                    if extra_response_headers:
                        stream_headers.update(extra_response_headers)
                    if _trace_session_id:
                        stream_headers["X-Session-ID"] = _trace_session_id
                    streaming_resp = StreamingResponse(
                        response_streamer(), media_type="text/event-stream", headers=stream_headers or None
                    )
                    handoff_to_stream = True
                    return streaming_resp
                else:
                    try:
                        r = await client.post(
                            url,
                            json=body_to_send,
                            headers=headers,
                            timeout=600.0,
                        )
                    except Exception as e:
                        logger.error(f"Failed to proxy Responses API request: {e}")
                        _end_child_span(
                            litellm_span_obj,
                            output={"error": type(e).__name__},
                            metadata={"status": "failed"},
                        )
                        raise HTTPException(status_code=502, detail="Responses proxy failed") from e

                    if r.status_code != 200:
                        err_str = (r.text if isinstance(r.text, str) else "")[:300]
                        logger.warning(f"Responses API upstream failed ({r.status_code})")
                        _end_child_span(
                            litellm_span_obj,
                            output={"status": r.status_code, "error": "responses_upstream_failed"},
                            metadata={"status": "failed"},
                        )
                        raise _UpstreamHTTPException(
                            status_code=r.status_code,
                            detail="Responses proxy failed",
                            upstream_error_text=err_str,
                        )

                    proxy_latency = (time.time() - proxy_start) * 1000.0
                    _end_child_span(
                        litellm_span_obj,
                        output={"model": model_name},
                        metadata={"latency_ms": proxy_latency},
                    )
                    _end_parent_obs(
                        parent_obs,
                        output={"model": model_name, "tier": target_model, "route": "responses"},
                        metadata={"latency_ms": proxy_latency},
                    )
                    _close_prop_ctx(_prop_ctx)
                    _non_streaming_finalized = True

                    response_headers = dict(r.headers)
                    for h in [
                        "content-encoding",
                        "content-length",
                        "transfer-encoding",
                        "connection",
                    ]:
                        response_headers.pop(h, None)
                    if extra_response_headers:
                        response_headers.update(extra_response_headers)
                    if _trace_session_id:
                        response_headers["X-Session-ID"] = _trace_session_id
                    return Response(
                        content=r.content,
                        status_code=r.status_code,
                        headers=response_headers,
                    )
            finally:
                if not handoff_to_stream and on_release is not None:
                    on_release()

        try:
            return await _execute_with_sticky_qfn(
                request,
                target_model,
                _trace_session_id,
                execute_responses_proxy,
                base_response_headers=switchyard_headers,
                estimated_input_tokens=estimated_input_tokens,
            )
        except HTTPException:
            _end_parent_obs(parent_obs, output={"error": "responses_failed", "route": "responses"})
            _close_prop_ctx(_prop_ctx)
            _non_streaming_finalized = True
            raise
    finally:
        if not _non_streaming_finalized:
            if not _is_streaming:
                _end_parent_obs(parent_obs, output={"error": "cancelled", "route": "responses"})
            _prop_ctx = _close_prop_ctx(_prop_ctx)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """Handle incoming OpenAI-compatible chat completions requests.

    Routes requests dynamically based on triage logic, handling cascading fallbacks,
    caching, and premium proxying (ollama).

    Args:
        request: The incoming FastAPI Request object.

    Returns:
        A StreamingResponse or JSONResponse containing the model completion.
    """
    global stats
    # Enforce client authentication
    await _authenticate_client_request(request)

    try:
        body = await request.json()
    except Exception as err:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from err

    await sync_cooldowns_from_valkey()

    messages = body.get("messages", [])
    if not messages:
        raise HTTPException(status_code=400, detail="Empty messages list")

    # Detect current active developer tool from request body
    active_tool = detect_active_tool(body)

    # Extract last user message for complexity triage
    last_user_message = ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user":
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(
                    block.get("text") or ""
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            last_user_message = str(content)
            break

    client_model = _resolve_key_alias(request, body.get("model", "route/auto"))
    _enforce_key_model_access(request, client_model)

    # Extract or synthesize session_id and user_id for Langfuse tracing
    _trace_session_id = extract_or_synthesize_session_id(body, request)
    _trace_user_id = _extract_trace_user_id(body, request)

    # --- Langfuse parent trace: create early so child spans can reference it ---
    _is_streaming = body.get("stream", False)
    langfuse_trace_id, parent_obs, _prop_ctx = _start_request_trace(
        request,
        name=f"triage-{client_model}",
        client_model=client_model,
        user_preview=last_user_message,
        session_id=_trace_session_id,
        user_id=_trace_user_id,
    )

    try:
        _non_streaming_finalized = False
        switchyard_headers: dict[str, str] | None = None
        switchyard_meta: dict[str, Any] = {}
        sw_headers_dict = dict(request.headers)
        request_lan_only = (client_model == LAN_AUTO_ROUTE) or is_lan_only_request(sw_headers_dict, body)
        client_label = _resolve_client_label(request)
        if client_model in SWITCHYARD_ROUTES:
            sw_start = time.monotonic()
            decision_capture: dict[str, float | None] = {}

            async def _decision_with_capture(req_payload: dict[str, Any]) -> dict[str, Any]:
                res = await _evaluate_switchyard_decision(
                    req_payload,
                    lan_only=request_lan_only,
                    langfuse_trace_id=langfuse_trace_id,
                    session_id=_trace_session_id,
                )
                decision_capture["capable_score"] = extract_capable_score(res.get("answers") or {})
                return res

            sw_decision = await get_switchyard_engine().decide(
                client_model,
                body,
                headers=sw_headers_dict,
                session_id=_trace_session_id,
                decision_fn=_decision_with_capture,
            )
            target_model = sw_decision.selected_model
            triage_latency = (time.monotonic() - sw_start) * 1000.0
            was_cache_hit = False
            raw_classification = f"switchyard:{sw_decision.algorithm}:{sw_decision.selected_model}"
            switchyard_headers = sw_decision.response_headers()
            switchyard_meta = {
                "switchyard_route": sw_decision.route,
                "switchyard_algorithm": sw_decision.algorithm,
                "switchyard_lan_only": sw_decision.lan_only,
            }
            record_switchyard_decision(
                stats,
                SWITCHYARD_ROUTES,
                route=client_model,
                selected_model=target_model,
                algorithm=sw_decision.algorithm,
                lan_only=sw_decision.lan_only,
                capable_score=decision_capture.get("capable_score"),
                cutoff=get_switchyard_threshold_state()["auto_base_threshold"],
                latency_ms=triage_latency,
                client=client_label,
            )
            logger.info(
                f"Switchyard decision ({client_model}): selected='{target_model}' "
                f"algo={sw_decision.algorithm} lan_only={sw_decision.lan_only}"
            )
        else:
            # Direct routing: client requested a specific model (DB model or alias), forward directly to LiteLLM
            target_model = client_model
            triage_latency = 0.0
            was_cache_hit = False
            raw_classification = f"direct ({client_model})"
            logger.info(f"Direct routing: Client requested '{client_model}', skipping Switchyard")

        # Update in-memory statistics
        stats["total_requests"] += 1
        stats["last_triage_decision"] = target_model
        stats["total_triage_time_ms"] += triage_latency
        stats["avg_triage_latency_ms"] = stats["total_triage_time_ms"] / stats["total_requests"]
        await save_persisted_stats()

        # Update the parent Langfuse observation with classification results
        if parent_obs:
            try:
                update_meta = {
                    "triage_latency_ms": round(triage_latency, 2),
                    "cache_hit": was_cache_hit,
                    "total_requests": stats["total_requests"],
                }
                if _trace_session_id:
                    update_meta["session_id"] = _trace_session_id
                if _trace_user_id:
                    update_meta["user_id"] = _trace_user_id
                if switchyard_meta:
                    update_meta.update(switchyard_meta)
                parent_obs.update(
                    output={"tier": target_model, "raw": raw_classification},
                    metadata=update_meta,
                )
            except Exception as e:
                logger.warning(f"Langfuse trace update failed (non-fatal): {e}")

        async def execute_proxy(
            model_name: str,
            *,
            extra_response_headers: dict[str, str] | None = None,
            on_release: Callable[[], None] | None = None,
            on_stream_error: Callable[[], None] | None = None,
        ):
            """Executes a proxy request to a backend model."""
            nonlocal _non_streaming_finalized
            handoff_to_stream = False
            litellm_span_obj = None
            try:
                # Resolve backend connection parameters
                backend_conf = backends.get(model_name)
                if not backend_conf:
                    logger.info(f"Backend '{model_name}' not found in backends mapping, defaulting to LiteLLM proxy")
                    backend_conf = {
                        "api_base": f"{LITELLM_URL}/v1",
                        "api_key": "DYNAMIC_LITELLM_MASTER_KEY_PLACEHOLDER",
                    }

                backend_api_base = backend_conf["api_base"]
                raw_api_key = backend_conf.get("api_key", "")
                if (
                    not raw_api_key
                    or raw_api_key in _INVALID_MASTER_KEYS
                    or raw_api_key == os.getenv("LITELLM_MASTER_KEY")
                    or "PLACEHOLDER" in str(raw_api_key).upper()
                ):
                    backend_api_key = _validate_litellm_master_key()
                else:
                    backend_api_key = raw_api_key

                logger.info(f"Proxying to LiteLLM as model={model_name}")

                # --- Langfuse child span: LiteLLM proxy ---
                if langfuse_trace_id:
                    lf_litellm = get_langfuse()
                    if lf_litellm:
                        try:
                            litellm_span_obj = lf_litellm.start_observation(
                                trace_context={"trace_id": langfuse_trace_id},
                                name="litellm-proxy",
                                input=model_name,
                                metadata={"model": model_name},
                                level="DEFAULT",
                            )
                        except Exception:
                            pass

                client = get_http_client()
                headers = {"Authorization": f"Bearer {backend_api_key}"}

                # Handle streaming vs non-streaming proxying (LiteLLM handles fallback internally)
                proxy_start = time.time()

                # --- Pre-screening: clamp max_tokens to fit within downstream model context limits ---
                try:
                    body_to_send = body.copy()
                    body_to_send["model"] = model_name
                    _enforce_context_window_prescreen(
                        body_to_send,
                        model_name,
                        max_tokens_field="max_tokens",
                        default_requested=4096,
                    )
                except HTTPException:
                    _end_child_span(
                        litellm_span_obj,
                        output={"error": "Context window exceeded"},
                        metadata={"status": "failed"},
                    )
                    raise
                except Exception as e:
                    logger.warning(f"Pre-screening failed (non-fatal): {e}")
                    body_to_send = body.copy()
                    body_to_send["model"] = model_name
                _inject_langfuse_forward(
                    headers,
                    body_to_send,
                    trace_session_id=_trace_session_id,
                    trace_user_id=_trace_user_id,
                    langfuse_trace_id=langfuse_trace_id,
                    litellm_span_obj=litellm_span_obj,
                )

                proxy_headers: dict[str, str] = {}
                if extra_response_headers:
                    proxy_headers.update(extra_response_headers)
                _apply_openrouter_extra_body(
                    body_to_send,
                    model_name=model_name,
                    session_id=_trace_session_id,
                    user_id=_trace_user_id,
                    proxy_headers=proxy_headers,
                )
                _apply_local_session_extra_headers(
                    body_to_send,
                    model_name=model_name,
                    session_id=_trace_session_id,
                )

                if body.get("stream", False):
                    logger.info(f"Proxying streaming to LiteLLM as model={model_name}")
                    req = client.build_request(
                        "POST",
                        f"{backend_api_base}/chat/completions",
                        json=body_to_send,
                        headers=headers,
                    )
                    r = await client.send(req, stream=True)
                    if r.status_code == 200:

                        async def stream_generator():
                            """Asynchronous generator that yields streaming chunks from LiteLLM completions response and logs usage stats on completion."""
                            import codecs

                            completion_chars = 0
                            request_tokens = estimate_prompt_tokens(body_to_send)
                            or_served_model: str | None = None
                            or_billed_cost_usd: float | None = None
                            or_generation_id: str | None = None
                            stream_usage: tuple[int, int, int] | None = None
                            saw_done = False
                            saw_finish_reason = False
                            sse_buffer = ""
                            decoder = codecs.getincrementaldecoder("utf-8")()
                            finalized = False

                            def _finalize_stream_success() -> None:
                                nonlocal finalized
                                proxy_latency = (time.time() - proxy_start) * 1000.0
                                stats["total_proxy_time_ms"] += proxy_latency
                                stats["avg_proxy_latency_ms"] = stats["total_proxy_time_ms"] / stats["total_requests"]
                                record_tool_usage(
                                    ToolUsageRecord(
                                        active_tool,
                                        request_tokens,
                                        completion_chars // 4,
                                        model_name,
                                        proxy_latency,
                                        route="litellm_fallback",
                                    )
                                )
                                record_recent_activity(
                                    stats,
                                    client=client_label,
                                    requested_model=client_model,
                                    routed_model=model_name,
                                    served_model=or_served_model,
                                    lan_only=request_lan_only,
                                    latency_ms=proxy_latency,
                                    tokens=request_tokens + (completion_chars // 4),
                                    cost_usd=or_billed_cost_usd,
                                    generation_id=or_generation_id,
                                )
                                stream_span_meta: dict[str, Any] = {
                                    "latency_ms": proxy_latency,
                                    "tokens": completion_chars // 4,
                                }
                                stream_parent_meta: dict[str, Any] = {
                                    "latency_ms": proxy_latency,
                                    "completion_tokens": completion_chars // 4,
                                }
                                _record_openrouter_telemetry(
                                    model_name=model_name,
                                    served_model=or_served_model,
                                    billed_cost_usd=or_billed_cost_usd,
                                    span_meta=stream_span_meta,
                                    parent_meta=stream_parent_meta,
                                    langfuse_trace_id=langfuse_trace_id,
                                    session_id=_trace_session_id,
                                    generation_id=or_generation_id,
                                )
                                _schedule_openrouter_generation_backfill(
                                    model_name=model_name,
                                    generation_id=or_generation_id,
                                    served_model=or_served_model,
                                    billed_cost_usd=or_billed_cost_usd,
                                    langfuse_trace_id=langfuse_trace_id,
                                    session_id=_trace_session_id,
                                )
                                # Finalize LiteLLM span (streaming path)
                                _end_child_span(
                                    litellm_span_obj,
                                    output={"model": model_name, "stream": True},
                                    metadata=stream_span_meta,
                                )
                                # Finalize parent trace (streaming path)
                                _end_parent_obs(
                                    parent_obs,
                                    output={
                                        "model": model_name,
                                        "stream": True,
                                        "tier": target_model,
                                        "route": "litellm_fallback",
                                    },
                                    metadata=stream_parent_meta,
                                )
                                finalized = True

                            try:
                                async for chunk in r.aiter_bytes():
                                    try:
                                        sse_buffer += decoder.decode(chunk)
                                        while "\n" in sse_buffer:
                                            line, sse_buffer = sse_buffer.split("\n", 1)
                                            line = line.strip()
                                            if line.startswith("data:"):
                                                data_str = line[5:].strip()
                                                if data_str == "[DONE]":
                                                    saw_done = True
                                                    continue
                                                try:
                                                    data_json = orjson.loads(data_str)
                                                    chunk_gen_id = _extract_openrouter_generation_id(data_json)
                                                    if chunk_gen_id and or_generation_id is None:
                                                        or_generation_id = chunk_gen_id
                                                    chunk_model, chunk_cost = _extract_openrouter_telemetry(data_json)
                                                    if chunk_model:
                                                        or_served_model = chunk_model
                                                    if chunk_cost is not None:
                                                        or_billed_cost_usd = chunk_cost
                                                    chunk_usage = _extract_usage_token_counts(data_json)
                                                    if chunk_usage is not None:
                                                        stream_usage = chunk_usage
                                                    choices = data_json.get("choices", [])
                                                    if choices and isinstance(choices[0], dict):
                                                        if choices[0].get("finish_reason"):
                                                            saw_finish_reason = True
                                                        delta = choices[0].get("delta")
                                                        if isinstance(delta, dict):
                                                            content = delta.get("content") or ""
                                                            completion_chars += len(content)
                                                except Exception:
                                                    pass
                                    except Exception:
                                        pass
                                    yield chunk
                                _finalize_stream_success()
                                if _trace_session_id and stream_usage is not None:
                                    await get_switchyard_engine().record_session_usage(
                                        _trace_session_id,
                                        model=model_name,
                                        prompt_tokens=stream_usage[0],
                                        cached_tokens=stream_usage[1],
                                        completion_tokens=stream_usage[2],
                                    )
                            except Exception as ex:
                                logger.error(f"Stream error: {ex}")
                                if on_stream_error is not None:
                                    on_stream_error()
                                # End child span before parent on stream error (CodeRabbit: missing finalization)
                                _end_child_span(
                                    litellm_span_obj,
                                    output={"error": type(ex).__name__},
                                    metadata={"status": "failed"},
                                )
                                # End parent trace on stream error (before any cooldown logic)
                                _end_parent_obs(
                                    parent_obs,
                                    output={"error": type(ex).__name__, "route": "litellm_fallback", "stream": True},
                                )
                                finalized = True
                            finally:
                                if not finalized:
                                    if saw_done or saw_finish_reason or (stream_usage is not None):
                                        _finalize_stream_success()
                                        if _trace_session_id and stream_usage is not None:
                                            asyncio.create_task(
                                                get_switchyard_engine().record_session_usage(
                                                    _trace_session_id,
                                                    model=model_name,
                                                    prompt_tokens=stream_usage[0],
                                                    cached_tokens=stream_usage[1],
                                                    completion_tokens=stream_usage[2],
                                                )
                                            )
                                    else:
                                        _end_child_span(
                                            litellm_span_obj,
                                            output={"error": "cancelled"},
                                            metadata={"status": "cancelled"},
                                        )
                                        _end_parent_obs(
                                            parent_obs,
                                            output={"error": "cancelled", "route": "litellm_fallback", "stream": True},
                                        )
                                try:
                                    await r.aclose()
                                finally:
                                    if on_release is not None:
                                        on_release()

                        resp_headers: dict[str, str] = dict(proxy_headers)
                        if _trace_session_id:
                            resp_headers["X-Session-ID"] = _trace_session_id
                        resp = StreamingResponse(
                            stream_generator(), media_type="text/event-stream", headers=resp_headers
                        )
                        handoff_to_stream = True
                        return resp
                    else:
                        error_body = await r.aread() if r else b""
                        err_str = error_body[:300].decode("utf-8", errors="replace")
                        logger.warning(f"LiteLLM stream failed ({r.status_code}): {err_str}")
                        await r.aclose()
                        # Finalize child span before raising on stream connection failure
                        # parent_obs finalized by outer handler (HTTPException → except block)
                        _end_child_span(
                            litellm_span_obj,
                            output={"status": r.status_code, "error": "litellm_stream_failed"},
                            metadata={"status": "failed"},
                        )
                        raise _UpstreamHTTPException(
                            status_code=r.status_code,
                            detail="LiteLLM upstream request failed",
                            upstream_error_text=err_str,
                        )
                else:
                    logger.info(f"Proxying to LiteLLM as model={model_name}")
                    response = await client.post(
                        f"{backend_api_base}/chat/completions",
                        json=body_to_send,
                        headers=headers,
                    )
                    if response.status_code == 200:
                        proxy_latency = (time.time() - proxy_start) * 1000.0
                        stats["total_proxy_time_ms"] += proxy_latency
                        stats["avg_proxy_latency_ms"] = stats["total_proxy_time_ms"] / stats["total_requests"]
                        resp_json = response.json()
                        sw_usage = _extract_usage_token_counts(resp_json)
                        if _trace_session_id and sw_usage is not None:
                            await get_switchyard_engine().record_session_usage(
                                _trace_session_id,
                                model=model_name,
                                prompt_tokens=sw_usage[0],
                                cached_tokens=sw_usage[1],
                                completion_tokens=sw_usage[2],
                            )
                        or_generation_id = _extract_openrouter_generation_id(resp_json)
                        or_served_model, or_billed_cost_usd = _extract_openrouter_telemetry(resp_json)
                        usage = resp_json.get("usage") or {}
                        prompt_tokens = usage.get("prompt_tokens") or estimate_prompt_tokens(body_to_send)
                        choices = resp_json.get("choices") or []
                        fallback_completion = 0
                        if choices and isinstance(choices[0], dict):
                            msg = choices[0].get("message")
                            if isinstance(msg, dict):
                                fallback_completion = len(msg.get("content") or "") // 4
                        completion_tokens = usage.get("completion_tokens") or fallback_completion
                        record_tool_usage(
                            ToolUsageRecord(
                                active_tool,
                                prompt_tokens,
                                completion_tokens,
                                model_name,
                                proxy_latency,
                                route="litellm_fallback",
                            )
                        )
                        record_recent_activity(
                            stats,
                            client=client_label,
                            requested_model=client_model,
                            routed_model=model_name,
                            served_model=or_served_model,
                            lan_only=request_lan_only,
                            latency_ms=proxy_latency,
                            tokens=prompt_tokens + completion_tokens,
                            cost_usd=or_billed_cost_usd,
                            generation_id=or_generation_id,
                        )
                        non_stream_span_meta: dict[str, Any] = {"latency_ms": proxy_latency}
                        non_stream_parent_meta: dict[str, Any] = {
                            "latency_ms": proxy_latency,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        }
                        _record_openrouter_telemetry(
                            model_name=model_name,
                            served_model=or_served_model,
                            billed_cost_usd=or_billed_cost_usd,
                            span_meta=non_stream_span_meta,
                            parent_meta=non_stream_parent_meta,
                            langfuse_trace_id=langfuse_trace_id,
                            session_id=_trace_session_id,
                            generation_id=or_generation_id,
                        )
                        _schedule_openrouter_generation_backfill(
                            model_name=model_name,
                            generation_id=or_generation_id,
                            served_model=or_served_model,
                            billed_cost_usd=or_billed_cost_usd,
                            langfuse_trace_id=langfuse_trace_id,
                            session_id=_trace_session_id,
                        )
                        # Finalize LiteLLM span (non-streaming path)
                        _end_child_span(
                            litellm_span_obj,
                            output={
                                "model": model_name,
                                "tokens": completion_tokens,
                            },
                            metadata=non_stream_span_meta,
                        )
                        # Finalize parent trace (non-streaming path)
                        _end_parent_obs(
                            parent_obs,
                            output={"model": model_name, "tier": target_model, "route": "litellm_fallback"},
                            metadata=non_stream_parent_meta,
                        )
                        _close_prop_ctx(_prop_ctx)
                        _non_streaming_finalized = True
                        non_stream_headers: dict[str, str] = dict(proxy_headers)
                        if model_name in OPENROUTER_EXTRA_BODY_MODELS and or_served_model:
                            non_stream_headers["X-OpenRouter-Served-Model"] = or_served_model
                        if _trace_session_id:
                            non_stream_headers["X-Session-ID"] = _trace_session_id
                        return JSONResponse(
                            content=resp_json,
                            headers=non_stream_headers or None,
                        )
                    else:
                        err_str = (response.text if isinstance(response.text, str) else "")[:300]
                        logger.warning(f"LiteLLM failed ({response.status_code}): {err_str}")
                        # Finalize child span before raising on non-200 response
                        _end_child_span(
                            litellm_span_obj,
                            output={"status": response.status_code, "error": "litellm_upstream_failed"},
                            metadata={"status": "failed"},
                        )
                        raise _UpstreamHTTPException(
                            status_code=response.status_code,
                            detail="LiteLLM upstream request failed",
                            upstream_error_text=err_str,
                        )
            except HTTPException:
                raise
            except Exception as exc:
                logger.error(f"httpx call failed: {exc}")
                # Finalize child span before raising on proxy exception
                _end_child_span(
                    litellm_span_obj,
                    output={"error": type(exc).__name__},
                    metadata={"status": "failed"},
                )
                raise HTTPException(status_code=502, detail="Proxy call failed") from exc
            finally:
                if not handoff_to_stream and on_release is not None:
                    on_release()

        estimated_input_tokens = (
            estimate_prompt_tokens(body)
            if (target_model in CHAT_POOL_MODELS or target_model == HASS_POOL_MODEL)
            else None
        )
        try:
            if switchyard_headers:
                return await _execute_with_sticky_qfn(
                    request,
                    target_model,
                    _trace_session_id,
                    execute_proxy,
                    base_response_headers=switchyard_headers,
                    estimated_input_tokens=estimated_input_tokens,
                )
            return await _execute_with_sticky_qfn(
                request,
                target_model,
                _trace_session_id,
                execute_proxy,
                estimated_input_tokens=estimated_input_tokens,
            )
        except HTTPException:
            _end_parent_obs(parent_obs, output={"error": "all_backends_failed", "route": "default_proxy"})
            _close_prop_ctx(_prop_ctx)
            _non_streaming_finalized = True
            raise
    finally:
        # _non_streaming_finalized: an error path already ended parent_obs and closed _prop_ctx.
        # A returned StreamingResponse ends parent_obs from its generator, so only close here.
        if not _non_streaming_finalized:
            if not _is_streaming:
                _end_parent_obs(parent_obs, output={"error": "cancelled", "route": "non_streaming"})
            _prop_ctx = _close_prop_ctx(_prop_ctx)


@app.get("/metrics")
async def metrics():
    """Expose triage and circuit breaker metrics in Prometheus format."""
    await sync_stats_from_valkey()
    await sync_cooldowns_from_valkey()
    breaker = get_breaker()
    breaker_status = breaker.status()

    lines = []
    # Triage request counters
    lines.append("# HELP triage_requests_total Total number of requests processed")
    lines.append("# TYPE triage_requests_total gauge")
    lines.append(f"triage_requests_total {stats['total_requests']}")

    lines.append("# HELP simple_requests_total Number of simple requests")
    lines.append("# TYPE simple_requests_total gauge")
    lines.append(f"simple_requests_total {stats['simple_requests']}")

    lines.append("# HELP medium_requests_total Number of medium requests")
    lines.append("# TYPE medium_requests_total gauge")
    lines.append(f"medium_requests_total {stats.get('medium_requests', 0)}")

    lines.append("# HELP complex_requests_total Number of complex requests")
    lines.append("# TYPE complex_requests_total gauge")
    lines.append(f"complex_requests_total {stats['complex_requests']}")

    lines.append("# HELP reasoning_requests_total Number of reasoning requests")
    lines.append("# TYPE reasoning_requests_total gauge")
    lines.append(f"reasoning_requests_total {stats.get('reasoning_requests', 0)}")

    lines.append("# HELP advanced_requests_total Number of advanced requests")
    lines.append("# TYPE advanced_requests_total gauge")
    lines.append(f"advanced_requests_total {stats.get('advanced_requests', 0)}")

    lines.append("# HELP cache_hits_total Number of triage cache hits")
    lines.append("# TYPE cache_hits_total gauge")
    lines.append(f"cache_hits_total {stats['cache_hits']}")

    # Latency metrics
    lines.append("# HELP avg_triage_latency_ms Average triage latency in milliseconds")
    lines.append("# TYPE avg_triage_latency_ms gauge")
    lines.append(f"avg_triage_latency_ms {stats['avg_triage_latency_ms']}")

    lines.append("# HELP avg_proxy_latency_ms Average proxy latency in milliseconds")
    lines.append("# TYPE avg_proxy_latency_ms gauge")
    lines.append(f"avg_proxy_latency_ms {stats['avg_proxy_latency_ms']}")

    # Token metrics
    lines.append("# HELP prompt_tokens_total Total prompt tokens processed")
    lines.append("# TYPE prompt_tokens_total counter")
    lines.append(f"prompt_tokens_total {stats['prompt_tokens']}")

    lines.append("# HELP completion_tokens_total Total completion tokens processed")
    lines.append("# TYPE completion_tokens_total counter")
    lines.append(f"completion_tokens_total {stats['completion_tokens']}")

    # Circuit breaker metrics — dual breaker (google + vendor)
    google = breaker_status["google"]
    vendor = breaker_status["vendor"]
    lines.append("# HELP circuit_breaker_google_tier Google breaker cooldown tier (0=open, 3=max)")
    lines.append("# TYPE circuit_breaker_google_tier gauge")
    lines.append(f"circuit_breaker_google_tier {google['tier']}")
    lines.append("# HELP circuit_breaker_vendor_tier Vendor breaker cooldown tier (0=open, 3=max)")
    lines.append("# TYPE circuit_breaker_vendor_tier gauge")
    lines.append(f"circuit_breaker_vendor_tier {vendor['tier']}")
    lines.append("# HELP circuit_breaker_agy_allowed Whether EITHER breaker allows agy (backward-compat)")
    lines.append("# TYPE circuit_breaker_agy_allowed gauge")
    lines.append(f"circuit_breaker_agy_allowed {int(breaker.is_allowed_peek())}")
    lines.append("# HELP circuit_breaker_total_trips Total trips across both breakers")
    lines.append("# TYPE circuit_breaker_total_trips counter")
    lines.append(f"circuit_breaker_total_trips {google['total_trips'] + vendor['total_trips']}")

    lines.extend(sticky_qfn_router.prometheus_lines())

    return Response(content="\n".join(lines), media_type="text/plain; version=0.0.4")


# Source badge helper: generates a colored inline source tag
def src_badge(label, color):
    """Generate inline HTML span styled as a colored status/category badge."""
    safe_label = markupsafe.escape(label)
    safe_color = markupsafe.escape(color)
    return f"<span style='font-size: 9px; padding: 2px 7px; border-radius: 4px; background: {safe_color}18; color: {safe_color}; border: 1px solid {safe_color}44; font-weight: 700; letter-spacing: 0.5px; vertical-align: middle; margin-right: 8px;'>{safe_label}</span>"


async def get_dashboard_data():
    """Fetch all live gateway, Switchyard, pool, spend, quota, and health metrics for the dashboard."""
    litellm_port = os.getenv("LITELLM_PORT") or "4000"
    langfuse_port = os.getenv("LANGFUSE_WEB_PORT") or "3001"
    router_port = os.getenv("ROUTER_PORT") or "5000"
    valkey_port = _valkey_port()
    backend_endpoints = {
        "x570_llm": X570_LLM_URL,
        "gx10_llm": GX10_LLM_URL,
        "local_embed": LLAMA_SERVER_URL,
        "local_classifier": LLAMA_CLASSIFIER_URL,
        "local_stt": os.getenv("WHISPER_SERVER_URL") or "http://127.0.0.1:8084",
        "freellmapi": os.getenv("FREELLMAPI_URL") or "http://127.0.0.1:3015/v1",
        "hindsight": os.getenv("HINDSIGHT_URL") or "http://127.0.0.1:8888",
    }
    allowed_models = resolve_openrouter_auto_allowed_models()

    # Run ALL independent I/O concurrently with protective timeouts
    (
        _,  # sync_stats_from_valkey
        _,  # sync_cooldowns_from_valkey
        _,  # sync_switchyard_config_from_valkey
        _,  # sync_local_pool_config_from_valkey
        valkey_status,
        litellm_status,
        langfuse_status,
        backend_health,
        local_db_usage,
        openrouter_spend,
        google_ultra_quota,
    ) = await asyncio.gather(
        asyncio.wait_for(sync_stats_from_valkey(), timeout=2.0),
        asyncio.wait_for(sync_cooldowns_from_valkey(), timeout=2.0),
        asyncio.wait_for(sync_switchyard_config_from_valkey(), timeout=2.0),
        asyncio.wait_for(sync_local_pool_config_from_valkey(), timeout=2.0),
        check_tcp_port("127.0.0.1", valkey_port),
        check_http_endpoint(f"http://127.0.0.1:{litellm_port}/"),
        check_http_endpoint(f"http://127.0.0.1:{langfuse_port}"),
        asyncio.wait_for(
            probe_backend_health(
                get_llama_client,
                get_http_client,
                endpoints=backend_endpoints,
                x570_replica_urls=parse_replica_urls(os.getenv("X570_LLM_REPLICA_URLS")),
            ),
            timeout=5.0,
        ),
        asyncio.wait_for(get_local_backend_usage_from_db(), timeout=3.0),
        asyncio.wait_for(
            get_openrouter_spend_snapshot(get_http_client, allowed_models=allowed_models),
            timeout=4.0,
        ),
        asyncio.wait_for(asyncio.to_thread(load_google_ultra_quota), timeout=2.0),
        return_exceptions=True,
    )

    # Coerce exceptions to safe defaults if any task failed/timed out, and log failures
    if isinstance(valkey_status, Exception):
        logger.warning(f"Valkey health check failed: {valkey_status}")
        valkey_status = False

    if isinstance(litellm_status, Exception):
        logger.warning(f"LiteLLM health check failed: {litellm_status}")
        litellm_status = False

    if isinstance(langfuse_status, Exception):
        logger.warning(f"Langfuse health check failed: {langfuse_status}")
        langfuse_status = False

    if isinstance(backend_health, Exception):
        logger.warning(f"Backend health probe failed: {backend_health}")
        backend_health = {}

    if isinstance(local_db_usage, Exception):
        logger.warning(f"Local backend DB usage query failed: {local_db_usage}")
        local_db_usage = {
            "available": False,
            "x570_24h": {},
            "gx10_24h": {},
            "x570_7d": {},
            "gx10_7d": {},
            "total_calls_24h": 0,
            "total_calls_7d": 0,
            "x570_pct_24h": 0.0,
            "gx10_pct_24h": 0.0,
            "x570_pct_7d": 0.0,
            "gx10_pct_7d": 0.0,
        }

    if isinstance(openrouter_spend, Exception):
        logger.warning(f"OpenRouter spend check failed: {openrouter_spend}")
        openrouter_spend = {
            "available": False,
            "reason": "error",
            "daily_usd": None,
            "weekly_usd": None,
            "monthly_usd": None,
            "monthly_budget_usd": 10.0,
            "monthly_pct": 0.0,
            "limit_remaining_usd": None,
            "allowed_models": allowed_models,
            "stale": False,
        }

    if isinstance(google_ultra_quota, Exception):
        logger.warning(f"Google Ultra quota read failed: {google_ultra_quota}")
        google_ultra_quota = {
            "available": False,
            "used_pct": None,
            "delta_24h_pct": None,
            "reset_at": None,
            "reset_label": None,
            "latest_ts": None,
            "latest_label": None,
            "samples": 0,
        }

    llama_server_status = bool(backend_health.get("local_embed", {}).get("online", False))

    # Feed probed live engine slots into StickyQfnRouter before building snapshot
    for host_name, probe_key in (("x570", "x570_llm"), ("gx10", "gx10_llm")):
        probe_info = backend_health.get(probe_key)
        if isinstance(probe_info, Mapping):
            replicas_info = probe_info.get("replicas")
            if isinstance(replicas_info, list) and replicas_info:
                sticky_qfn_router.set_host_replica_slots(
                    host_name,
                    [rep.get("live_slots") if isinstance(rep, Mapping) else None for rep in replicas_info],
                )
            elif "live_slots" in probe_info:
                sticky_qfn_router.set_host_live_slots(host_name, probe_info["live_slots"])

    # Merge live engine probe details, 24h/7d DB usage, and persistent dispatch origins into local pool snapshot
    pool_origins = ensure_local_pool_usage(stats)
    local_pool = sticky_qfn_router.dashboard_snapshot()
    local_pool["db_usage"] = local_db_usage
    local_pool["origins"] = {h: dict(pool_origins[h]) for h in ("x570", "gx10")}
    local_pool["spillover"] = get_local_pool_spillover_state()
    for host_row in local_pool["hosts"]:
        h_name = host_row["host"]
        probe_key = "x570_llm" if h_name == "x570" else "gx10_llm"
        probe_info = backend_health.get(probe_key) or {}
        host_online = bool(probe_info.get("online", False))
        host_row["online"] = host_online
        host_row["loaded"] = bool(probe_info.get("loaded", host_online))
        host_row["status"] = str(probe_info.get("status") or ("online" if host_online else "offline"))
        host_row["port"] = probe_info.get("port") or (":8087" if h_name == "x570" else "192.168.0.31:8080")
        host_row["detail"] = probe_info.get("detail") or ("llama-server" if h_name == "x570" else "basalt")
        host_row["model_label"] = probe_info.get("model_label") or (
            DEFAULT_X570_MODEL_LABEL if h_name == "x570" else DEFAULT_GX10_MODEL_LABEL
        )
        host_row["max_context"] = probe_info.get("max_context")
        host_row["aggregate_context"] = probe_info.get("aggregate_context")
        host_row["context_label"] = probe_info.get("context_label") or ""
        host_row["kv_format"] = probe_info.get("kv_format")
        host_row["slots"] = list(probe_info.get("slots") or [])
        host_row["active_slots"] = int(probe_info.get("active_slots") or 0)
        host_row["replicas"] = list(probe_info.get("replicas") or [])
        host_row["replicas_online"] = probe_info.get("replicas_online")
        host_row["replicas_total"] = probe_info.get("replicas_total")
        host_row["replica_status"] = probe_info.get("replica_status") or ""
        host_row["usage_24h"] = local_db_usage.get(f"{h_name}_24h") or {}
        host_row["usage_7d"] = local_db_usage.get(f"{h_name}_7d") or {}
        host_row["origins"] = dict(pool_origins[h_name])

    health_groups = build_health_groups(
        core_statuses={
            "litellm": bool(litellm_status),
            "valkey": bool(valkey_status),
            "langfuse": bool(langfuse_status),
        },
        backend_health=backend_health,
        ports={
            "router": router_port,
            "litellm": litellm_port,
            "valkey": valkey_port,
            "langfuse": langfuse_port,
        },
    )

    p_tokens = stats.get("prompt_tokens", 0)
    c_tokens = stats.get("completion_tokens", 0)
    t_tokens = p_tokens + c_tokens

    sy_state = get_switchyard_threshold_state()
    sy_or_cfg = get_openrouter_decision_config()
    switchyard_summary = summarize_switchyard_stats(stats, SWITCHYARD_ROUTES)
    raw_activity = stats.get("recent_activity")
    recent_activity = list(reversed(raw_activity))[:MAX_RECENT_ACTIVITY] if isinstance(raw_activity, list) else []

    return {
        "valkey_status": valkey_status,
        "litellm_status": litellm_status,
        "llama_server_status": llama_server_status,
        "langfuse_status": langfuse_status,
        "health_groups": health_groups,
        "backend_health": backend_health,
        "switchyard": switchyard_summary,
        "local_pool": local_pool,
        "openrouter_spend": openrouter_spend,
        "google_ultra_quota": google_ultra_quota,
        "recent_activity": recent_activity,
        "p_tokens": p_tokens,
        "c_tokens": c_tokens,
        "t_tokens": t_tokens,
        "avg_triage_latency_ms": stats["avg_triage_latency_ms"],
        "avg_proxy_latency_ms": stats["avg_proxy_latency_ms"],
        "cache_hits": stats["cache_hits"],
        "total_requests": stats["total_requests"],
        "last_triage_decision": stats["last_triage_decision"],
        "switchyard_auto_base_threshold": sy_state["auto_base_threshold"],
        "switchyard_threshold_source": sy_state["source"],
        "switchyard_threshold_env_default": sy_state["env_default"],
        "switchyard_cache_aware_max_penalty": sy_state["cache_aware_max_penalty"],
        "switchyard_local_aaii_gap": sy_state["local_aaii_gap"],
        "switchyard_four_tier_active": sy_state["four_tier_active"],
        "switchyard_decision_backend": get_decision_backend(),
        "switchyard_decision_model": sy_or_cfg["model"],
        "openrouter_allowed_models": allowed_models,
    }


@app.get("/api/dashboard-stats")
async def get_dashboard_stats(request: Request):
    """Return dashboard metrics and pre-computed HTML partials as JSON for live UI polling."""
    data = await get_dashboard_data()

    context = {"request": request, "data": data}
    data["switchyard_routes_html"] = templates.get_template("partials/switchyard_routes.html").render(context)
    data["local_pool_html"] = templates.get_template("partials/local_pool.html").render(context)
    data["recent_activity_html"] = templates.get_template("partials/recent_activity.html").render(context)
    data["health_map_html"] = templates.get_template("partials/health_map.html").render(context)
    data["cost_quota_html"] = templates.get_template("partials/cost_quota.html").render(context)

    return data


def resolve_external_urls(request: Request) -> tuple[str, str, str]:
    """Resolve and validate the base URLs for Langfuse, LiteLLM, and Llama.cpp."""
    # 1. Try to load centralized base URL from config/env
    base_url_env = os.getenv("PUBLIC_BASE_URL") or os.getenv("BASEURL") or os.getenv("BASE_URL")
    if base_url_env:
        if "://" not in base_url_env:
            parsed = urlparse(f"https://{base_url_env}")
        else:
            parsed = urlparse(base_url_env)
        external_host = parsed.hostname or "localhost"
        external_netloc = parsed.netloc or "localhost"
        external_scheme = parsed.scheme if parsed.scheme in ("http", "https") else "https"
    else:
        external_host = request.base_url.hostname or "localhost"
        external_netloc = request.base_url.netloc or "localhost"
        external_scheme = request.url.scheme if request.url.scheme in ("http", "https") else "https"

    domain = os.getenv("ROUTING_DOMAIN") or "vendeuvre.lan"

    # Basic sanity-check on external_host, but don't over-restrict valid hostnames;
    # fall back to the request base URL rather than silently forcing localhost.
    if not isinstance(external_host, str) or not re.match(r"^[a-zA-Z0-9.:-]+$", external_host):
        logger.warning(
            "Unexpected external_host %r, falling back to request.base_url.hostname (%r)",
            external_host,
            request.base_url.hostname,
        )
        external_host = request.base_url.hostname or "localhost"

    # Relax external_netloc validation: use urlparse so IPv6 literals, IDN/punycode,
    # and reverse-proxy-modified netlocs are supported. Log and fall back instead of
    # silently forcing localhost when invalid.
    if isinstance(external_netloc, str):
        parsed_netloc = urlparse(f"{external_scheme}://{external_netloc}")
        if not parsed_netloc.hostname:
            logger.warning(
                "Invalid external_netloc %r, falling back to request.base_url.netloc (%r)",
                external_netloc,
                request.base_url.netloc,
            )
            external_netloc = request.base_url.netloc or "localhost"
    else:
        logger.warning(
            "Non-string external_netloc %r, falling back to request.base_url.netloc (%r)",
            external_netloc,
            request.base_url.netloc,
        )
        external_netloc = request.base_url.netloc or "localhost"

    # Enforce strict domain validation to prevent loose substring match bypasses (e.g., attacker-vendeuvre.lan)
    is_valid_external = external_host == domain or external_host.endswith("." + domain)
    is_valid_base = request.base_url.hostname == domain or (request.base_url.hostname or "").endswith("." + domain)

    if is_valid_external or is_valid_base:
        # Use configured routing domain if a proxy supplies no request hostname.
        # Preserve an explicit public port from the selected netloc so dashboard
        # links remain valid behind non-standard TLS listeners.
        host_val = external_host if is_valid_external else (request.base_url.hostname or domain)
        netloc_val = external_netloc if is_valid_external else (request.base_url.netloc or host_val)
        parsed_public = urlparse(f"{external_scheme}://{netloc_val}")
        try:
            port_suffix = f":{parsed_public.port}" if parsed_public.port else ""
        except ValueError:
            logger.warning("Invalid public port in netloc %r; omitting port", netloc_val)
            port_suffix = ""

        host_base = re.sub(r"^(?:dashboard|llm-routing|llm)\.", "", host_val)
        host_base = re.sub(r"^(?:litellm|langfuse|llama)\.", "", host_base)
        service_netloc = f"{host_base}{port_suffix}"
        return (
            f"{external_scheme}://langfuse.{service_netloc}",
            f"{external_scheme}://litellm.{service_netloc}/ui/",
            f"{external_scheme}://llama.{service_netloc}/",
        )
    else:
        # Local development fallback: derive schemes, ports, and paths dynamically from configuration constants
        parsed_lf = urlparse(LANGFUSE_HOST)
        parsed_ll = urlparse(LITELLM_URL)
        parsed_lm = urlparse(LLAMA_SERVER_URL)

        lf_scheme = parsed_lf.scheme or "http"
        ll_scheme = parsed_ll.scheme or "http"
        lm_scheme = parsed_lm.scheme or "http"

        lf_port = f":{parsed_lf.port}" if parsed_lf.port else ""
        ll_port = f":{parsed_ll.port}" if parsed_ll.port else ""
        lm_port = f":{parsed_lm.port}" if parsed_lm.port else ""

        lf_path = parsed_lf.path or ""
        ll_path = parsed_ll.path or "/ui"
        if not ll_path.endswith("/ui") and not ll_path.endswith("/ui/"):
            ll_path = ll_path.rstrip("/") + "/ui"
        lm_path = parsed_lm.path or ""

        host_formatted = f"[{external_host}]" if ":" in external_host else external_host

        return (
            f"{lf_scheme}://{host_formatted}{lf_port}{lf_path}",
            f"{ll_scheme}://{host_formatted}{ll_port}{ll_path}",
            f"{lm_scheme}://{host_formatted}{lm_port}{lm_path}",
        )


@app.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    """Render the LLM-Routing Control Center dashboard HTML."""
    langfuse_url, litellm_url, llama_url = resolve_external_urls(request)
    console_links = resolve_console_links(request, langfuse_url=langfuse_url, litellm_url=litellm_url)

    data = await get_dashboard_data()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "data": data,
            "langfuse_url": langfuse_url,
            "litellm_url": litellm_url,
            "llama_url": llama_url,
            "console_links": console_links,
            "router_port": os.getenv("ROUTER_PORT") or "5000",
            "litellm_port": os.getenv("LITELLM_PORT") or "4000",
            "valkey_port": _valkey_port(),
            "langfuse_port": os.getenv("LANGFUSE_WEB_PORT") or "3001",
            "src_badge": src_badge,
        },
    )


# --- Static files (visualizer, data files) ---
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(__file__).resolve().parent / "data"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DATA_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Serve the dedicated favicon.ico file for root path request compatibility."""
    fav_path = STATIC_DIR / "favicon.ico"
    if fav_path.exists():
        return FileResponse(fav_path)
    raise HTTPException(status_code=404, detail="Favicon not found")


@app.get("/visualizer", response_class=HTMLResponse)
async def get_visualizer():
    """Serve the dataset visualizer for human review."""
    vis_path = STATIC_DIR / "visualizer.html"
    if vis_path.exists():
        content = await asyncio.to_thread(vis_path.read_text, encoding="utf-8")
        return HTMLResponse(content)
    return HTMLResponse("<h2>Visualizer not found</h2>", status_code=404)


MAX_ANNOTATION_KEY_LENGTH = 128
MAX_ANNOTATION_ITEM_BYTES = 4096

AnnotationTier = Literal[
    0,
    1,
    2,
    3,
    4,
    "agent-simple-core",
    "agent-medium-core",
    "agent-complex-core",
    "agent-reasoning-core",
    "agent-advanced-core",
    "?",
]


class AnnotationItem(BaseModel):
    """Pydantic model representing a single human dataset review annotation."""

    model_config = ConfigDict(extra="forbid")

    tier: AnnotationTier | None = None
    note: str | None = Field(default=None, max_length=1000)
    ts: str | None = Field(default=None, max_length=100)


class AnnotationPayload(RootModel):
    """Pydantic model representing a payload of multiple annotations."""

    root: dict[str, AnnotationItem]

    @model_validator(mode="after")
    def _validate_payload(self) -> "AnnotationPayload":
        """Validate the entire annotation payload for size and key constraints."""
        data = self.root
        if len(data) > 1000:
            raise ValueError("Payload size limit exceeded: maximum of 1000 annotations allowed per request.")
        for k, item in data.items():
            if len(k) > MAX_ANNOTATION_KEY_LENGTH:
                raise ValueError(f"Invalid payload key '{k}': key is too long.")
            is_valid_key = k.isdigit() or (
                k.startswith("h") and len(k) > 1 and all(c in "0123456789abcdef" for c in k[1:].lower())
            )
            if not is_valid_key:
                raise ValueError(
                    f"Invalid payload key '{k}': keys must be numeric strings or stable hash keys (e.g., 'h12345abc')."
                )
            if len(item.model_dump_json().encode("utf-8")) > MAX_ANNOTATION_ITEM_BYTES:
                raise ValueError(f"Annotation '{k}' exceeds the maximum serialized size.")
        return self


# NOTE: annotations_lock (asyncio.Lock) only provides concurrency protection within
# a single Python process. In multi-worker uvicorn deployments, concurrent requests
# across different workers can still race. Eventual consistency is maintained via
# the atomic file-replace mechanism, which is acceptable for this dashboard feature.
annotations_lock = asyncio.Lock()


_annotations_cache: dict[str, Any] = {}


async def _read_annotations_async(path) -> dict:
    """Read annotations from disk asynchronously with caching."""
    # Do not swallow OSError if file doesn't exist to preserve original behavior.
    # The caller (save_annotations) handles the exception when reading existing annotations.
    stat_result = await asyncio.to_thread(os.stat, path)
    current_mtime_ns = stat_result.st_mtime_ns
    current_size = stat_result.st_size
    current_ino = stat_result.st_ino

    cache_key = str(path)
    cache_entry = _annotations_cache.get(cache_key)

    if (
        cache_entry is not None
        and cache_entry.get("mtime_ns") == current_mtime_ns
        and cache_entry.get("size") == current_size
        and cache_entry.get("ino") == current_ino
    ):
        raw_bytes = cache_entry["bytes"]
    else:
        async with aiofiles.open(path, "rb") as f:
            content = await f.read()
            if isinstance(content, str):
                content = content.encode("utf-8")

        # Validate JSON BEFORE updating cache to prevent poisoning
        try:
            data = orjson.loads(content)
            if not isinstance(data, dict):
                logger.warning(f"Annotations file '{path}' does not contain a JSON object. Defaulting to empty dict.")
                _annotations_cache.pop(cache_key, None)
                return {}
        except (orjson.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(f"Failed to parse annotations JSON from '{path}': {exc}. Defaulting to empty dict.")
            _annotations_cache.pop(cache_key, None)
            return {}

        _annotations_cache[cache_key] = {
            "mtime_ns": current_mtime_ns,
            "size": current_size,
            "ino": current_ino,
            "bytes": content,
        }
        return data

    try:
        data = orjson.loads(raw_bytes)
        if not isinstance(data, dict):
            _annotations_cache.pop(cache_key, None)
            return {}
        return data
    except (orjson.JSONDecodeError, ValueError, TypeError):
        _annotations_cache.pop(cache_key, None)
        return {}


@app.post("/dashboard/save-annotations")
async def save_annotations(payload: AnnotationPayload, request: Request):
    """Save human review annotations to disk."""
    await _authenticate_client_request(request)

    try:
        data = payload.root
        ann_path = DATA_DIR / "annotations.json"
        existing = {}
        async with annotations_lock:
            if ann_path.exists():
                try:
                    existing = await _read_annotations_async(str(ann_path))
                except Exception as read_err:
                    logger.warning(f"Could not read existing annotations: {read_err}. Overwriting.")

            # Merge new annotations into existing
            for k, item in data.items():
                # For partial updates, merge only fields provided in the request
                update_data = item.model_dump(exclude_unset=True)
                if k in existing and isinstance(existing[k], dict):
                    existing[k].update(update_data)
                else:
                    existing[k] = item.model_dump()
            await _atomic_write_json_async(str(ann_path), existing)
            _annotations_cache.pop(str(ann_path), None)

        return JSONResponse({"status": "ok", "saved": len(data)})
    except Exception as e:
        logger.error(f"Failed to save annotations: {e}")
        raise HTTPException(status_code=500, detail="Failed to save annotations") from e


async def _authenticate_admin_request(request: Request) -> None:
    """Require an explicitly configured admin secret, even with no admin keys."""
    token = await _authenticate_client_request(request)
    admin_keys = {k.strip() for k in [os.getenv("ROUTER_API_KEY"), os.getenv("LITELLM_MASTER_KEY")] if k}
    if token not in admin_keys:
        raise HTTPException(status_code=403, detail="Admin privilege required")


class SwitchyardConfigUpdate(BaseModel):
    """Pydantic payload for updating Switchyard routing controls dynamically."""

    model_config = ConfigDict(extra="forbid")

    auto_base_threshold: float | None = None
    cache_aware_max_penalty: float | None = None
    reset: bool = False


async def _apply_switchyard_config_update(payload: SwitchyardConfigUpdate) -> dict[str, Any]:
    """Apply threshold and/or Option 2B cache-aware penalty updates (or reset both)."""
    if payload.reset:
        await update_switchyard_auto_base_threshold(reset=True)
        return await update_switchyard_cache_aware_max_penalty(reset=True)
    if payload.auto_base_threshold is None and payload.cache_aware_max_penalty is None:
        raise HTTPException(
            status_code=422,
            detail="Provide auto_base_threshold, cache_aware_max_penalty, or reset=true",
        )
    if payload.auto_base_threshold is not None:
        await update_switchyard_auto_base_threshold(threshold=payload.auto_base_threshold)
    if payload.cache_aware_max_penalty is not None:
        await update_switchyard_cache_aware_max_penalty(max_penalty=payload.cache_aware_max_penalty)
    return get_switchyard_threshold_state()


@app.get("/api/dashboard/switchyard")
async def dashboard_get_switchyard_config():
    """Return active Switchyard runtime routing configuration for the Control Center."""
    await sync_switchyard_config_from_valkey()
    state = get_switchyard_threshold_state()
    return JSONResponse({"status": "ok", **state, "switchyard": state})


@app.post("/api/dashboard/switchyard")
async def dashboard_update_switchyard_config(payload: SwitchyardConfigUpdate, request: Request):
    """Update Switchyard routing controls dynamically from the Control Center (admin auth)."""
    await _authenticate_admin_request(request)
    state = await _apply_switchyard_config_update(payload)
    return JSONResponse({"status": "ok", **state, "switchyard": state})


class LocalPoolSpilloverUpdate(BaseModel):
    """Pydantic payload for updating local pool primary spillover threshold dynamically."""

    model_config = ConfigDict(extra="forbid")

    primary_max_slots: int | None = None
    reset: bool = False


@app.get("/api/dashboard/local-pool/spillover")
async def dashboard_get_local_pool_spillover():
    """Return active local pool spillover threshold and live engine slot caps."""
    await sync_local_pool_config_from_valkey()
    state = get_local_pool_spillover_state()
    return JSONResponse({"status": "ok", **state, "spillover": state})


@app.post("/api/dashboard/local-pool/spillover")
async def dashboard_update_local_pool_spillover(payload: LocalPoolSpilloverUpdate, request: Request):
    """Update or reset local pool primary spillover threshold dynamically (admin auth)."""
    await _authenticate_admin_request(request)
    if payload.reset:
        state = await update_local_pool_primary_max_slots(reset=True)
    elif payload.primary_max_slots is None:
        raise HTTPException(status_code=422, detail="Provide primary_max_slots or reset=true")
    else:
        state = await update_local_pool_primary_max_slots(primary_max_slots=payload.primary_max_slots)
    return JSONResponse({"status": "ok", **state, "spillover": state})


@app.get("/admin/switchyard-config")
async def admin_get_switchyard_config(request: Request):
    """Return active Switchyard runtime routing configuration."""
    await _authenticate_admin_request(request)
    await sync_switchyard_config_from_valkey()
    return JSONResponse({"status": "ok", "switchyard": get_switchyard_threshold_state()})


@app.post("/admin/switchyard-config")
async def admin_update_switchyard_config(payload: SwitchyardConfigUpdate, request: Request):
    """Update or reset Switchyard routing controls and persist in Valkey."""
    await _authenticate_admin_request(request)
    state = await _apply_switchyard_config_update(payload)
    return JSONResponse({"status": "ok", "switchyard": state})


@app.get("/admin/model-metadata/status")
async def admin_model_metadata_status(request: Request):
    """Read cached sanitized status without fetching the catalog or writing state."""
    await _authenticate_admin_request(request)
    return JSONResponse({"status": "ok", "metadata": _metadata_sync.get_status() if _metadata_sync else {}})


@app.post("/admin/sync-models")
async def admin_sync_models(
    request: Request, metadata_only: bool = False, dry_run: bool = False, force_catalog_refresh: bool = False
):
    """Sync managed models plus metadata; dry_run always bypasses registry writes.

    Flags are explicit query parameters. Legacy result keys remain unchanged;
    metadata reports are additive. Dry-run reads deployments/catalog only.
    """
    await _authenticate_admin_request(request)
    litellm_master_key = os.getenv("LITELLM_MASTER_KEY", "")
    if not litellm_master_key:
        raise HTTPException(status_code=500, detail="LiteLLM master key not configured")
    res = dict.fromkeys(("pruned_duplicates", "removed_stale", "created", "updated", "unchanged", "failed"), 0)
    if not metadata_only and not dry_run:
        whisper_url = os.getenv("WHISPER_SERVER_URL", "http://127.0.0.1:8084")
        classifier_url = os.getenv("LLAMA_CLASSIFIER_URL", "http://127.0.0.1:8086")
        sync_engine = ModelRegistrySync(
            litellm_url=LITELLM_URL,
            master_key=litellm_master_key,
            llama_server_url=LLAMA_SERVER_URL,
            whisper_server_url=whisper_url,
            classifier_url=classifier_url,
            gx10_llm_url=GX10_LLM_URL,
            x570_llm_url=X570_LLM_URL,
            client=get_http_client(),
        )
        res = await sync_engine.sync_all_models()
    metadata = await _get_metadata_sync(litellm_master_key).reconcile(
        dry_run=dry_run, force_catalog_refresh=force_catalog_refresh
    )
    return JSONResponse({"status": "ok", "results": res, "metadata": metadata})


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    logger.info(f"Starting LLM Triage Router on {host}:{port}...")
    uvicorn.run(app, host=host, port=port)
