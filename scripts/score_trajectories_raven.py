#!/usr/bin/env python3
"""Langfuse Agent Trajectory Evaluator & Daily Feedback Digest via OpenRouter langchain/raven-1.

Reads recent agent sessions/traces from local Langfuse, reconstructs chronological
OpenAI-format trajectories with routing/cost/cache metadata, evaluates each session in
a single bundled ``POST https://openrouter.ai/api/v1/decisions`` call across 5 rubrics,
writes scores + evidence comments back to Langfuse, and optionally emails a daily digest
report via the host ``alert_smtp`` helper.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import importlib.util
import json
import math
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any

try:
    from efficiency_scorecard import DEFAULT_QUOTA_LOG, load_quota_summary
    from langfuse_read_auth import load_env_file
except ImportError:  # pragma: no cover - invoked as `python -m scripts.score_trajectories_raven`
    from scripts.efficiency_scorecard import DEFAULT_QUOTA_LOG, load_quota_summary
    from scripts.langfuse_read_auth import load_env_file

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
RAVEN_FREE_MODEL = "langchain/raven-1:free"
RAVEN_PAID_MODEL = "langchain/raven-1"
RAVEN_PAID_SWITCH_UTC = datetime(2027, 1, 1, tzinfo=UTC)
DEFAULT_SAMPLE_RATE = 0.20
DEFAULT_HINDSIGHT_MODEL = "google/gemini-decision-2"
DEFAULT_HINDSIGHT_SHORT_TRACE_TOKEN_LIMIT = 7600
DEFAULT_FETCH_RECENT_MAX_PAGES = 500
DEFAULT_FETCH_SCORED_MAX_PAGES = 100
DEFAULT_FREE_MIN_INTERVAL_S = 1.0
DEFAULT_RAVEN_MAX_RETRIES = 3
DEFAULT_RAVEN_BACKOFF_BASE_S = 2.0
MAX_RAVEN_RETRY_DELAY_S = 30.0
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})

DEFAULT_ENV_FILE = Path("/mnt/DATA/boy/prod/LLM-Routing/.env")
DEFAULT_STATE_FILE = Path.home() / ".local" / "state" / "raven-trajectory-score" / "state.json"
DEFAULT_ALERT_SMTP_PATH = Path("/mnt/DATA/boy/prod/infra-scripts/current/bin/lib/alert_smtp.py")
DEFAULT_ALERT_EMAIL_TO = "sheepyboy.x570@gmail.com"
DEFAULT_ALERT_EMAIL_FROM = "Raven Trajectory Eval <sheepyboy@free.fr>"
DEFAULT_HINDSIGHT_URL = "http://127.0.0.1:8888"
DEFAULT_HINDSIGHT_BANK = "hermes"
HINDSIGHT_METRIC_NAMES: tuple[str, ...] = (
    "hindsight_llm_calls_total",
    "hindsight_llm_tokens_input_tokens_total",
    "hindsight_llm_tokens_cached_input_tokens_total",
    "hindsight_llm_tokens_output_tokens_total",
    "hindsight_llm_tokens_thoughts_tokens_total",
    "hindsight_retain_documents_total",
    "hindsight_recall_phase_duration_seconds_count",
)
HINDSIGHT_CONSOLIDATION_OPTIONS: tuple[str, ...] = (
    "accurate",
    "partial",
    "degraded",
    "not_applicable",
)
HINDSIGHT_SCORE_NAMES: tuple[str, ...] = (
    "hindsight_extraction_precision",
    "hindsight_consolidation_quality",
    "hindsight_llm_efficiency",
)
HINDSIGHT_TRUNCATION_NOTE = (
    " Note: Hindsight's trace-inspection API may wrap long input/output fields as "
    '{"_truncated": true, "preview": "..."} for display only; this is API-level preview truncation, '
    "NOT an LLM failure or truncated model output — when status=success, do NOT penalize the preview wrapper."
)
HINDSIGHT_RAVEN_QUESTIONS: dict[str, dict[str, Any]] = {
    "hindsight_extraction_precision": {
        "type": "score",
        "instructions": (
            "Rate memory extraction/fact precision on a 5-level rubric from worst (level 1) to best (level 5): "
            "did the memory LLM extract accurate, durable, non-hallucinated facts from the source input "
            "without trivial noise or missed critical details?" + HINDSIGHT_TRUNCATION_NOTE
        ),
        "criteria": [
            "Severe hallucinations, fabricated facts, or completely broken/empty extraction",
            "Noticeable factual errors, heavy trivial noise, or major missed details",
            "Acceptable extraction with minor noise or minor omissions",
            "Accurate, clean extraction capturing key durable facts with minimal noise",
            "Highly precise, grounded extraction with zero hallucinations and ideal signal-to-noise",
        ],
    },
    "hindsight_consolidation_quality": {
        "type": "choice",
        "instructions": (
            "For memory consolidation or reflection calls, evaluate whether existing observations and new facts "
            "were deduplicated and contradictions resolved accurately. Choose not_applicable for pure extraction calls."
            + HINDSIGHT_TRUNCATION_NOTE
        ),
        "criteria": {
            "accurate": "Duplicates merged cleanly and contradictions or updates resolved accurately.",
            "partial": "Mostly reasonable consolidation but missed a merge, nuance, or minor contradiction.",
            "degraded": "Kept contradictory/stale facts, corrupted valid observations, or produced invalid merges.",
            "not_applicable": "Pure extraction or non-consolidation call with no existing memories to reconcile.",
        },
    },
    "hindsight_llm_efficiency": {
        "type": "score",
        "instructions": (
            "Rate memory LLM execution efficiency on a 5-level rubric from worst (level 1) to best (level 5): "
            "was the structured output valid, concise, and free of real model truncation, repetition, or excessive reasoning waste?"
            + HINDSIGHT_TRUNCATION_NOTE
        ),
        "criteria": [
            "Failed call, invalid/truncated JSON from the model itself, or severe repetitive looping",
            "Bloated output or excessive reasoning/latency relative to payload size",
            "Adequate valid output with some unnecessary verbosity",
            "Clean, valid structured output with reasonable token and reasoning efficiency",
            "Concise, valid structured output with minimal wasted reasoning or latency",
        ],
    },
}

PRIMARY_SCORE_NAME = "raven_task_completed"
SCORE_NAMES: tuple[str, ...] = (
    "raven_task_completed",
    "raven_routing_regret",
    "raven_delegation_quality",
    "raven_tool_efficiency",
    "raven_memory_helpfulness",
)
ROUTING_REGRET_OPTIONS: tuple[str, ...] = (
    "appropriate",
    "under_routed_should_escalate",
    "over_routed_local_suffices",
)
MEMORY_HELPFULNESS_OPTIONS: tuple[str, ...] = (
    "helpful",
    "neutral",
    "noisy",
    "not_applicable",
)
GATEWAY_GENERATION_NAMES = frozenset({"litellm_request", "litellm-acompletion"})
SKIP_OBSERVATION_NAMES = frozenset({"raw_gen_ai_request"})
VALID_OPENAI_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
PROBE_NAME_MARKERS: tuple[str, ...] = ("litellm-/v1/models", "/v1/models")
PROBE_USER_IDS: frozenset[str] = frozenset({"verify-script"})
PROBE_SESSION_PREFIXES: tuple[str, ...] = ("e2e-verify-", "verify-script")
BENCHMARK_MARKERS: tuple[str, ...] = ("benchmark", "tb41", "spill-", "prod-dp2-stick-")
GENERIC_USER_IDS: frozenset[str] = frozenset({"", "unknown", "default_user_id", "anonymous"})
AGENT_METADATA_KEYS: frozenset[str] = frozenset(
    {"agent", "agent_name", "hermes", "profile", "tool_call_count", "cron_job", "platform"}
)

RAVEN_QUESTIONS: dict[str, dict[str, Any]] = {
    "raven_task_completed": {
        "type": "noul",
        "instructions": (
            "Did the agent successfully complete the user's requested task without leaving "
            "unresolved errors or unfulfilled requirements?"
        ),
    },
    "raven_routing_regret": {
        "type": "choice",
        "instructions": (
            "Using the session metadata (models, routes, cost, errors) and agent behavior, "
            "evaluate whether the LLM routing tier was appropriate for this session."
        ),
        "criteria": {
            "appropriate": (
                "The selected model tier matched task complexity cleanly without avoidable failures or wasted spend."
            ),
            "under_routed_should_escalate": (
                "A weaker or local model struggled, looped, made avoidable mistakes, or failed and should have "
                "escalated to a stronger model."
            ),
            "over_routed_local_suffices": (
                "An expensive cloud or frontier model was used for routine or simple work where a local or cheaper "
                "model would have sufficed."
            ),
        },
    },
    "raven_delegation_quality": {
        "type": "score",
        "instructions": (
            "Rate delegation quality on a 5-level rubric from worst (level 1) to best (level 5): "
            "did the orchestrator delegate work appropriately without wasting expensive planner quota?"
        ),
        "criteria": [
            "Severe delegation failure or heavy waste of expensive planner quota on trivial work",
            "Suboptimal delegation with unnecessary planner turns or broken handoffs",
            "Acceptable delegation with minor inefficiencies",
            "Good delegation matching work complexity to worker tier",
            "Optimal delegation with zero wasted planner quota and clean execution",
        ],
    },
    "raven_tool_efficiency": {
        "type": "score",
        "instructions": (
            "Rate tool usage efficiency on a 5-level rubric from worst (level 1) to best (level 5): "
            "clean, purposeful tool usage versus redundant loops, retries, or avoidable tool errors."
        ),
        "criteria": [
            "Repeated failing tool loops, thrashing, or unrecovered tool errors",
            "Multiple redundant tool calls or avoidable retries",
            "Adequate tool usage with some unnecessary calls",
            "Clean tool usage with minimal redundancy",
            "Minimal, accurate tool calls with zero wasted retries or errors",
        ],
    },
    "raven_memory_helpfulness": {
        "type": "choice",
        "instructions": (
            "Evaluate whether recalled memory or injected historical context was helpful, neutral, "
            "noisy, or not applicable in this session."
        ),
        "criteria": {
            "helpful": "Recalled memory directly improved accuracy, avoided rediscovery, or answered the user.",
            "neutral": "Recalled memory was present but had neither positive nor negative effect.",
            "noisy": "Recalled memory was irrelevant, stale, distracting, or caused confusion/bloat.",
            "not_applicable": "No memory recall was used or relevant in this session.",
        },
    },
}


@dataclass(frozen=True)
class HindsightTraceEvalResult:
    """Bundled Raven-1 evaluation result for one internal Hindsight LLM trace."""

    trace_id: str
    operation: str
    scope: str
    llm_model: str
    status: str
    duration_ms: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    thoughts_tokens: int
    started_at: str
    evaluator_model: str
    rubrics: dict[str, RavenRubricScore]
    raven_input_tokens: int
    raven_cost_usd: float
    severity: float
    tuning_hints: tuple[str, ...]
    scores_written: int = 0


@dataclass(frozen=True)
class SessionTelemetry:
    """Aggregated routing, token, cache, error, and cost telemetry for one Langfuse session."""

    session_id: str
    representative_trace_id: str
    user_id: str
    trace_count: int
    models: tuple[str, ...]
    routes: tuple[str, ...]
    error_count: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cache_hit_pct: float
    total_cost_usd: float
    started_at: str
    ended_at: str


@dataclass(frozen=True)
class RavenRubricScore:
    """Normalized evaluation answer for one Raven-1 rubric."""

    name: str
    data_type: str
    value: float | str
    confidence: float | None
    probabilities: dict[str, float]
    evidence_quotes: tuple[str, ...]


@dataclass(frozen=True)
class SessionEvalResult:
    """Complete evaluation outcome for one session."""

    telemetry: SessionTelemetry
    model: str
    rubrics: dict[str, RavenRubricScore]
    input_tokens: int
    cost_usd: float
    severity: float
    tuning_hints: tuple[str, ...]
    scores_written: int = 0


def resolve_raven_model(model: str = "auto", *, now_utc: datetime | None = None) -> str:
    """Resolve `--model auto` to free tier through 2026-12-31 UTC and paid starting 2027-01-01 UTC."""
    cleaned = model.strip()
    if cleaned.lower() != "auto":
        return cleaned
    dt = now_utc or datetime.now(UTC)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return RAVEN_PAID_MODEL if dt >= RAVEN_PAID_SWITCH_UTC else RAVEN_FREE_MODEL


def _env_get(env_vars: Mapping[str, str], name: str) -> str | None:
    raw = os.environ.get(name) or env_vars.get(name)
    return raw.strip() if raw and raw.strip() else None


def _encode_basic(public_key: str, secret_key: str) -> str:
    return base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()


def _resolve_pair(env_vars: Mapping[str, str], candidates: Sequence[tuple[str, str]]) -> str | None:
    for pub_name, sec_name in candidates:
        pub = _env_get(env_vars, pub_name)
        sec = _env_get(env_vars, sec_name)
        if pub and sec:
            return _encode_basic(pub, sec)
    return None


def resolve_langfuse_auth(
    env_vars: Mapping[str, str],
    *,
    dry_run: bool = False,
) -> tuple[str, str | None]:
    """Return ``(read_auth_b64, write_auth_b64)`` for Langfuse API calls.

    Reads prefer ``LANGFUSE_READ_*`` (since the stack's ingestion key lacks ``traces:read``),
    falling back to ``LANGFUSE_INIT_PROJECT_*`` then ``LANGFUSE_*``.
    Writes prefer ``LANGFUSE_INIT_PROJECT_*`` then ``LANGFUSE_*``; in ``--dry-run`` mode
    missing write credentials are permitted (returns ``None`` for write auth).
    """
    read_auth = _resolve_pair(
        env_vars,
        (
            ("LANGFUSE_READ_PUBLIC_KEY", "LANGFUSE_READ_SECRET_KEY"),
            ("LANGFUSE_INIT_PROJECT_PUBLIC_KEY", "LANGFUSE_INIT_PROJECT_SECRET_KEY"),
            ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"),
        ),
    )
    if read_auth is None:
        raise ValueError(
            "Langfuse read credentials missing: set LANGFUSE_READ_PUBLIC_KEY/LANGFUSE_READ_SECRET_KEY, "
            "LANGFUSE_INIT_PROJECT_PUBLIC_KEY/LANGFUSE_INIT_PROJECT_SECRET_KEY, or "
            "LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY."
        )
    write_auth = _resolve_pair(
        env_vars,
        (
            ("LANGFUSE_INIT_PROJECT_PUBLIC_KEY", "LANGFUSE_INIT_PROJECT_SECRET_KEY"),
            ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"),
        ),
    )
    if write_auth is None and not dry_run:
        raise ValueError(
            "Langfuse write credentials missing for score posting: set "
            "LANGFUSE_INIT_PROJECT_PUBLIC_KEY/LANGFUSE_INIT_PROJECT_SECRET_KEY or "
            "LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY (or pass --dry-run)."
        )
    return read_auth, write_auth


def resolve_langfuse_base_url(env_vars: Mapping[str, str], explicit: str | None = None) -> str:
    """Resolve local Langfuse HTTP base URL from CLI flag, environment, or .env."""
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    host = _env_get(env_vars, "LANGFUSE_HOST")
    if host:
        return host.rstrip("/")
    port = _env_get(env_vars, "LANGFUSE_WEB_PORT") or "3001"
    return f"http://127.0.0.1:{port}"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    payload: Mapping[str, Any] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute a JSON HTTP request and return the decoded JSON object."""
    req_headers = {"Accept": "application/json", "User-Agent": "LLM-Routing-Raven-Eval/1.0"}
    if headers:
        req_headers.update(headers)
    data_bytes: bytes | None = None
    if payload is not None:
        data_bytes = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data_bytes, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        decoded = json.loads(resp.read().decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError(f"Expected JSON object from {url}")
    return decoded


def _extract_score_trace_id(item: Mapping[str, Any]) -> str:
    """Return the trace ID for a v3 score item (``subject`` shape, flat fallback)."""
    subject = item.get("subject")
    if isinstance(subject, Mapping):
        candidate = subject.get("id") if subject.get("kind") == "trace" else subject.get("traceId")
        if candidate:
            return str(candidate)
    flat = item.get("traceId")
    return str(flat) if flat else ""


def _maybe_parse_json_io(raw: Any) -> Any:
    """Parse a raw JSON object/array string into Python data; pass anything else through.

    Langfuse v2 observations return ``input``/``output`` as raw (often
    JSON-encoded) strings rather than parsed structures.
    """
    if not isinstance(raw, str):
        return raw
    stripped = raw.strip()
    if not stripped or stripped[0] not in "{[":
        return raw
    try:
        return json.loads(stripped)
    except ValueError:
        return raw


def _cursor_from_payload(payload: Mapping[str, Any]) -> str | None:
    """Return ``meta.cursor`` from a cursor-paginated Langfuse payload, else None."""
    meta = payload.get("meta")
    if isinstance(meta, Mapping):
        cursor = meta.get("cursor")
        return str(cursor) if cursor else None
    return None


def _extract_item_tags(item: Mapping[str, Any]) -> list[str]:
    """Extract normalized non-empty string tags from an observation/trace dict."""
    tags: list[str] = []
    for key in ("tags", "traceTags"):
        raw = item.get(key)
        if isinstance(raw, list):
            for tag in raw:
                if isinstance(tag, str) and tag.strip() and tag.strip() not in tags:
                    tags.append(tag.strip())
    meta = item.get("metadata")
    if isinstance(meta, Mapping) and isinstance(meta.get("tags"), list):
        for tag in meta["tags"]:
            if isinstance(tag, str) and tag.strip() and tag.strip() not in tags:
                tags.append(tag.strip())
    return tags


def _has_benchmark_marker(values: Iterable[str]) -> bool:
    for val in values:
        low = val.lower()
        if any(marker in low for marker in BENCHMARK_MARKERS):
            return True
    return False


def probe_skip_reason_from_summary(
    session_id: str,
    session_traces: Sequence[Mapping[str, Any]],
) -> str | None:
    """Return a skip reason if session/trace summaries identify a non-agentic or benchmark probe."""
    sid_low = session_id.strip().lower()
    if any(sid_low.startswith(p) for p in PROBE_SESSION_PREFIXES) or "verify-script" in sid_low:
        return "verify_script_probe"
    if any(marker in sid_low for marker in PROBE_NAME_MARKERS):
        return "models_probe"
    if _has_benchmark_marker((sid_low,)):
        return "benchmark_tag"
    for trace in session_traces:
        uid = str(trace.get("userId") or "").strip().lower()
        name = str(trace.get("name") or "").strip().lower()
        tags = _extract_item_tags(trace)
        if uid in PROBE_USER_IDS:
            return "verify_script_probe"
        if any(marker in name for marker in PROBE_NAME_MARKERS):
            return "models_probe"
        if _has_benchmark_marker((uid, name, *tags)):
            return "benchmark_tag"
    return None


def probe_skip_reason(
    session_id: str,
    trace_details: Sequence[Mapping[str, Any]],
    trajectory: Sequence[Mapping[str, Any]],
) -> str | None:
    """Return a skip reason for non-agentic probes before calling paid langchain/raven-1."""
    summary_reason = probe_skip_reason_from_summary(session_id, trace_details)
    if summary_reason is not None:
        return summary_reason

    has_agent_meta = bool(session_id) and not session_id.startswith(("trace:", "sess-"))
    for trace in trace_details:
        uid = str(trace.get("userId") or "").strip().lower()
        if uid not in GENERIC_USER_IDS:
            has_agent_meta = True
        if _extract_item_tags(trace):
            has_agent_meta = True
        for obs in trace.get("observations") or []:
            if not isinstance(obs, Mapping):
                continue
            obs_name = str(obs.get("name") or "").strip().lower()
            if any(marker in obs_name for marker in PROBE_NAME_MARKERS):
                return "models_probe"
            obs_tags = _extract_item_tags(obs)
            if _has_benchmark_marker((obs_name, *obs_tags)):
                return "benchmark_tag"
            if obs_tags:
                has_agent_meta = True
            meta = obs.get("metadata")
            if isinstance(meta, Mapping):
                if any(str(k).lower() in AGENT_METADATA_KEYS for k in meta):
                    has_agent_meta = True
                if _has_benchmark_marker(
                    str(v) for k, v in meta.items() if str(k).lower() in {"benchmark", "suite", "run_tag", "tag"}
                ):
                    return "benchmark_tag"

    if len(trace_details) == 1 and not has_agent_meta:
        has_tools = any(m.get("role") == "tool" or bool(m.get("tool_calls")) for m in trajectory)
        user_turns = sum(1 for m in trajectory if m.get("role") == "user")
        asst_turns = sum(1 for m in trajectory if m.get("role") == "assistant")
        if not has_tools and user_turns <= 1 and asst_turns <= 1:
            return "single_turn_non_agentic_probe"
    return None


def fetch_recent_traces(
    base_url: str,
    read_auth_b64: str,
    *,
    from_timestamp: str,
    limit_per_page: int = 100,
    max_pages: int = DEFAULT_FETCH_RECENT_MAX_PAGES,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch trace summaries from ``GET /api/public/v2/observations`` (cursor-paginated).

    Observation rows are grouped by ``traceId``; each summary carries ``id``,
    ``sessionId``, ``userId``, earliest ``startTime`` as ``timestamp``, and
    ``name`` from ``traceName`` (falling back to the root observation name).
    """
    bounded = max(1, min(1000, limit_per_page))
    headers = {"Authorization": f"Basic {read_auth_b64}"}
    by_trace: dict[str, dict[str, Any]] = {}
    cursor: str | None = None
    for _page in range(max_pages):
        params: dict[str, str] = {
            "fromStartTime": from_timestamp,
            "fields": "core,basic,trace_context",
            "limit": str(bounded),
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{base_url.rstrip('/')}/api/public/v2/observations?{urllib.parse.urlencode(params)}"
        payload = _http_json(url, headers=headers, timeout_s=timeout_s)
        items = payload.get("data")
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                trace_id = item.get("traceId")
                if not isinstance(trace_id, str) or not trace_id:
                    continue
                name = item.get("traceName") or (item.get("name") if item.get("isRootObservation") else None)
                item_tags = _extract_item_tags(item)
                summary = by_trace.get(trace_id)
                if summary is None:
                    by_trace[trace_id] = {
                        "id": trace_id,
                        "sessionId": item.get("sessionId"),
                        "userId": item.get("userId"),
                        "timestamp": item.get("startTime") or "",
                        "name": name,
                        "tags": list(item_tags),
                    }
                    continue
                start_time = item.get("startTime")
                if (
                    isinstance(start_time, str)
                    and start_time
                    and (not summary["timestamp"] or start_time < summary["timestamp"])
                ):
                    summary["timestamp"] = start_time
                if not summary.get("sessionId") and item.get("sessionId"):
                    summary["sessionId"] = item["sessionId"]
                if not summary.get("userId") and item.get("userId"):
                    summary["userId"] = item["userId"]
                if not summary.get("name") and name:
                    summary["name"] = name
                for tag in item_tags:
                    if tag not in summary["tags"]:
                        summary["tags"].append(tag)
        cursor = _cursor_from_payload(payload)
        if not cursor:
            break
    return list(by_trace.values())


def fetch_scored_trace_ids(
    base_url: str,
    read_auth_b64: str,
    *,
    from_timestamp: str,
    score_name: str = PRIMARY_SCORE_NAME,
    max_pages: int = DEFAULT_FETCH_SCORED_MAX_PAGES,
    timeout_s: float = 20.0,
) -> set[str]:
    """Return trace IDs that already carry ``score_name`` (``GET /api/public/v3/scores``)."""
    scored: set[str] = set()
    headers = {"Authorization": f"Basic {read_auth_b64}"}
    cursor: str | None = None
    for _page in range(max_pages):
        params: dict[str, str] = {
            "name": score_name,
            "fromTimestamp": from_timestamp,
            "fields": "subject",
            "limit": "100",
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{base_url.rstrip('/')}/api/public/v3/scores?{urllib.parse.urlencode(params)}"
        payload = _http_json(url, headers=headers, timeout_s=timeout_s)
        items = payload.get("data")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    trace_id = _extract_score_trace_id(item)
                    if trace_id:
                        scored.add(trace_id)
        cursor = _cursor_from_payload(payload)
        if not cursor:
            break
    return scored


def fetch_trace_detail(
    base_url: str,
    read_auth_b64: str,
    trace_id: str,
    *,
    timeout_s: float = 20.0,
    max_pages: int = 20,
    scores_max_pages: int = 5,
) -> dict[str, Any]:
    """Fetch full trace detail via v2 observations + v3 scores, rebuilt to the legacy shape."""
    headers = {"Authorization": f"Basic {read_auth_b64}"}
    observations: list[dict[str, Any]] = []
    cursor: str | None = None
    for _page in range(max_pages):
        params: dict[str, str] = {
            "traceId": trace_id,
            "fields": "core,basic,io,usage,metadata,model,trace_context",
            "limit": "100",
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{base_url.rstrip('/')}/api/public/v2/observations?{urllib.parse.urlencode(params)}"
        payload = _http_json(url, headers=headers, timeout_s=timeout_s)
        items = payload.get("data")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    obs = dict(item)
                    obs["input"] = _maybe_parse_json_io(obs.get("input"))
                    obs["output"] = _maybe_parse_json_io(obs.get("output"))
                    observations.append(obs)
        cursor = _cursor_from_payload(payload)
        if not cursor:
            break

    scores: list[dict[str, Any]] = []
    cursor = None
    for _page in range(scores_max_pages):
        params = {
            "traceId": trace_id,
            "fields": "details,subject",
            "limit": "100",
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{base_url.rstrip('/')}/api/public/v3/scores?{urllib.parse.urlencode(params)}"
        payload = _http_json(url, headers=headers, timeout_s=timeout_s)
        items = payload.get("data")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    scores.append(dict(item))
        cursor = _cursor_from_payload(payload)
        if not cursor:
            break

    root = next(
        (o for o in observations if o.get("parentObservationId") is None or o.get("isRootObservation") is True),
        None,
    )
    starts = [o["startTime"] for o in observations if isinstance(o.get("startTime"), str) and o.get("startTime")]
    total_cost = 0.0
    trace_tags: list[str] = []
    for obs in observations:
        for tag in _extract_item_tags(obs):
            if tag not in trace_tags:
                trace_tags.append(tag)
        cost = _as_float(obs.get("totalCost"))
        if cost is not None and cost > 0.0:
            total_cost += cost
    return {
        "id": trace_id,
        "sessionId": next((o.get("sessionId") for o in observations if o.get("sessionId")), None),
        "userId": next((o.get("userId") for o in observations if o.get("userId")), None),
        "timestamp": min(starts) if starts else "",
        "name": next((o.get("traceName") for o in observations if o.get("traceName")), None)
        or (root.get("name") if root else None),
        "tags": trace_tags,
        "totalCost": total_cost,
        "input": root.get("input") if root else None,
        "output": root.get("output") if root else None,
        "observations": observations,
        "scores": scores,
    }


def group_traces_by_session(
    traces: Sequence[Mapping[str, Any]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group traces by ``sessionId`` (or standalone ``trace:<id>``), newest session first."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for trace in traces:
        tid = str(trace.get("id") or "").strip()
        if not tid:
            continue
        raw_sid = trace.get("sessionId")
        sid = str(raw_sid).strip() if isinstance(raw_sid, str) and raw_sid.strip() else f"trace:{tid}"
        buckets.setdefault(sid, []).append(dict(trace))

    grouped: list[tuple[str, list[dict[str, Any]]]] = []
    for sid, items in buckets.items():
        items.sort(key=lambda t: (str(t.get("timestamp") or ""), str(t.get("id") or "")))
        grouped.append((sid, items))
    grouped.sort(key=lambda pair: (str(pair[1][-1].get("timestamp") or ""), pair[0]), reverse=True)
    return grouped


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _stringify_content(content: Any) -> str:
    """Convert string, content-block list, or structured object to clean text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _normalize_tool_calls(raw_calls: Any, call_counter: list[int]) -> list[dict[str, Any]]:
    """Normalize OpenAI/Langfuse tool_calls into valid OpenAI Chat Completions tool_calls."""
    if not isinstance(raw_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, Mapping):
            continue
        raw_func = item.get("function")
        func: Mapping[str, Any] = raw_func if isinstance(raw_func, Mapping) else {}
        name = str(func.get("name") or item.get("name") or "tool")
        raw_args = func.get("arguments") if "arguments" in func else item.get("arguments", {})
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
        call_id = str(item.get("id") or item.get("call_id") or "").strip()
        if not call_id:
            call_counter[0] += 1
            call_id = f"call_{call_counter[0]}"
        normalized.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return normalized


def _normalize_single_message(
    raw: Mapping[str, Any],
    call_counter: list[int],
    pending_tool_ids: list[str],
) -> dict[str, Any] | None:
    """Normalize one message dict into a strict OpenAI Chat Completions message."""
    if raw.get("type") == "function_call":
        calls = _normalize_tool_calls([raw], call_counter)
        pending_tool_ids.extend(c["id"] for c in calls)
        return {"role": "assistant", "content": "", "tool_calls": calls}

    role_raw = str(raw.get("role") or "user").strip().lower()
    role_map = {"human": "user", "ai": "assistant", "function": "tool"}
    role = role_map.get(role_raw, role_raw)
    if role not in VALID_OPENAI_ROLES:
        role = "user"

    content = _stringify_content(raw.get("content"))
    if role == "assistant":
        calls = _normalize_tool_calls(raw.get("tool_calls"), call_counter)
        if calls:
            pending_tool_ids.extend(c["id"] for c in calls)
            return {"role": "assistant", "content": content, "tool_calls": calls}
        return {"role": "assistant", "content": content} if content else None

    if role == "tool":
        call_id = str(raw.get("tool_call_id") or raw.get("call_id") or "").strip()
        if not call_id:
            if pending_tool_ids:
                call_id = pending_tool_ids.pop(0)
            else:
                call_counter[0] += 1
                call_id = f"call_{call_counter[0]}"
        elif call_id in pending_tool_ids:
            pending_tool_ids.remove(call_id)
        return {"role": "tool", "tool_call_id": call_id, "content": content or "(empty)"}

    return {"role": role, "content": content} if content else None


def _normalize_messages(raw: Any, call_counter: list[int], pending_tool_ids: list[str]) -> list[dict[str, Any]]:
    """Normalize a Langfuse input/output payload into OpenAI Chat Completions messages."""
    if raw is None:
        return []
    if isinstance(raw, list):
        if raw and all(isinstance(x, Mapping) and x.get("type") == "function_call" for x in raw):
            calls = _normalize_tool_calls(raw, call_counter)
            pending_tool_ids.extend(c["id"] for c in calls)
            return [{"role": "assistant", "content": "", "tool_calls": calls}]
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, Mapping):
                msg = _normalize_single_message(item, call_counter, pending_tool_ids)
                if msg is not None:
                    out.append(msg)
        return out
    if isinstance(raw, Mapping):
        if isinstance(raw.get("messages"), list):
            return _normalize_messages(raw["messages"], call_counter, pending_tool_ids)
        if "role" in raw or raw.get("type") == "function_call":
            msg = _normalize_single_message(raw, call_counter, pending_tool_ids)
            return [msg] if msg is not None else []
        text = _stringify_content(raw)
        return [{"role": "user", "content": text}] if text else []
    text = str(raw).strip()
    return [{"role": "user", "content": text}] if text else []


def _extract_output_messages(raw: Any, call_counter: list[int], pending_tool_ids: list[str]) -> list[dict[str, Any]]:
    """Normalize a generation/trace output payload, defaulting plain outputs to assistant role."""
    if raw is None:
        return []
    if isinstance(raw, list) or (isinstance(raw, Mapping) and ("role" in raw or raw.get("type") == "function_call")):
        return _normalize_messages(raw, call_counter, pending_tool_ids)
    text = _stringify_content(raw).strip()
    return [{"role": "assistant", "content": text}] if text else []


def _first_user_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str | None:
    for msg in messages:
        if msg.get("role") == "user":
            return str(msg.get("content") or "")[:200]
    return None


def _clip_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(32, (limit - 40) // 2)
    omitted = len(text) - 2 * keep
    return f"{text[:keep]}\n... [truncated {omitted} chars] ...\n{text[-keep:]}"


def _serialized_len(messages: Sequence[Mapping[str, Any]]) -> int:
    return len(json.dumps(list(messages), ensure_ascii=False))


def truncate_trajectory_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = 120_000,
) -> list[dict[str, Any]]:
    """Truncate OpenAI trajectory messages safely to fit ``max_chars`` while keeping context intact."""
    budget = max(2000, max_chars)
    clipped: list[dict[str, Any]] = [dict(m) for m in messages]
    if _serialized_len(clipped) <= budget:
        return clipped

    # Pass 1: cap overly large individual messages / tool arguments (preserve head + tail).
    per_msg_cap = max(800, min(8000, budget // max(4, len(clipped))))
    for idx, msg in enumerate(clipped):
        if idx == 0 and msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str) and len(content) > per_msg_cap:
            msg["content"] = _clip_middle(content, per_msg_cap)
        if isinstance(msg.get("tool_calls"), list):
            new_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args_str = str(fn.get("arguments") or "")
                if len(args_str) > per_msg_cap:
                    fn["arguments"] = _clip_middle(args_str, per_msg_cap)
                tc_copy["function"] = fn
                new_calls.append(tc_copy)
            msg["tool_calls"] = new_calls

    if _serialized_len(clipped) <= budget:
        return clipped

    # Pass 2: preserve leading metadata system message + initial user message + newest tail turns.
    head: list[dict[str, Any]] = [clipped[0]]
    rest = clipped[1:]
    first_user_idx = next((i for i, m in enumerate(rest) if m.get("role") == "user"), None)
    if first_user_idx is not None:
        head.append(rest[first_user_idx])
        remaining = rest[first_user_idx + 1 :]
    else:
        remaining = rest

    marker = {"role": "system", "content": "... [earlier middle turns omitted for max_chars budget] ..."}
    tail: list[dict[str, Any]] = []
    for msg in reversed(remaining):
        candidate = [*head, marker, msg, *tail]
        if _serialized_len(candidate) <= budget:
            tail.insert(0, msg)
        else:
            break
    result = [*head, marker, *tail] if len(tail) < len(remaining) else [*head, *tail]
    # Ensure tool messages never dangle without valid IDs or oversized first turn
    if _serialized_len(result) > budget:
        for msg in result:
            content = msg.get("content")
            if isinstance(content, str) and len(content) > 600:
                msg["content"] = _clip_middle(content, 600)
    return result


def trace_has_score(trace_detail: Mapping[str, Any], score_name: str = PRIMARY_SCORE_NAME) -> bool:
    """Return True if a detailed Langfuse trace already contains a score named ``score_name``."""
    scores = trace_detail.get("scores")
    if not isinstance(scores, list):
        return False
    return any(isinstance(s, Mapping) and s.get("name") == score_name for s in scores)


def reconstruct_session_trajectory(
    session_id: str,
    trace_details: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = 120_000,
) -> tuple[SessionTelemetry, list[dict[str, Any]]]:
    """Reconstruct telemetry + chronological OpenAI trajectory messages for a Langfuse session."""
    ordered = sorted(trace_details, key=lambda t: (str(t.get("timestamp") or ""), str(t.get("id") or "")))
    representative_trace_id = str(ordered[-1].get("id") or "")
    user_id = next((str(t.get("userId")) for t in ordered if t.get("userId")), "unknown")
    started_at = str(ordered[0].get("timestamp") or "")
    ended_at = str(ordered[-1].get("timestamp") or "")

    models_seen: list[str] = []
    routes_seen: list[str] = []
    error_count = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    total_cost_usd = 0.0

    call_counter = [0]
    pending_tool_ids: list[str] = []
    conversation: list[dict[str, Any]] = []

    def _add_unique(target: list[str], value: str) -> None:
        cleaned = value.strip()
        if cleaned and cleaned not in target:
            target.append(cleaned)

    for trace in ordered:
        trace_cost = _as_float(trace.get("totalCost")) or 0.0
        billed_score_cost = 0.0
        for score in trace.get("scores") or []:
            if isinstance(score, Mapping) and score.get("name") == "openrouter_billed_cost_usd":
                val = _as_float(score.get("value"))
                if val is not None and val > 0.0:
                    billed_score_cost += val

        observations = [o for o in (trace.get("observations") or []) if isinstance(o, Mapping)]
        observations.sort(key=lambda o: (str(o.get("startTime") or ""), str(o.get("id") or "")))

        obs_cost = 0.0
        generations: list[Mapping[str, Any]] = []
        for obs in observations:
            obs_name = str(obs.get("name") or "").strip()
            if obs_name.lower() in SKIP_OBSERVATION_NAMES:
                continue
            if str(obs.get("level") or "").upper() == "ERROR":
                error_count += 1
            if obs_name.lower().startswith("triage-"):
                _add_unique(routes_seen, obs_name)
                obs_out = _maybe_parse_json_io(obs.get("output"))
                if isinstance(obs_out, Mapping):
                    route_val = obs_out.get("route") or obs_out.get("tier")
                    if isinstance(route_val, str):
                        _add_unique(routes_seen, route_val)
                    served_model = obs_out.get("model")
                    if isinstance(served_model, str):
                        _add_unique(models_seen, served_model)
            if str(obs.get("type") or "").upper() == "GENERATION":
                generations.append(obs)
                model = obs.get("model")
                if isinstance(model, str):
                    _add_unique(models_seen, model)
                raw_usage = obs.get("usageDetails")
                usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
                cached = _as_int(
                    usage.get("input_cached_tokens")
                    or usage.get("cache_read_input_tokens")
                    or usage.get("input_cache_read")
                    or usage.get("cached_tokens")
                )
                raw_in = _as_int(usage.get("input") if "input" in usage else obs.get("inputUsage"))
                raw_out = _as_int(usage.get("output") if "output" in usage else obs.get("outputUsage"))
                raw_total = _as_int(usage.get("total") if "total" in usage else obs.get("totalUsage"))
                if raw_total > 0 and raw_in + raw_out == raw_total and cached <= raw_in:
                    prompt_tokens += raw_in
                else:
                    prompt_tokens += raw_in + cached
                cached_tokens += cached
                completion_tokens += raw_out
                for ckey in ("calculatedTotalCost", "totalCost"):
                    cval = _as_float(obs.get(ckey))
                    if cval is not None and cval > 0.0:
                        obs_cost += cval
                        break

        total_cost_usd += max(trace_cost, obs_cost, billed_score_cost)

        # Prefer gateway GENERATION observations if present to avoid duplicating nested agent spans.
        gateway_gens = [g for g in generations if str(g.get("name") or "").strip().lower() in GATEWAY_GENERATION_NAMES]
        chosen_gens = gateway_gens or generations

        trace_added = False
        for gen in chosen_gens:
            gen_in = _normalize_messages(_maybe_parse_json_io(gen.get("input")), call_counter, pending_tool_ids)
            gen_out = _extract_output_messages(_maybe_parse_json_io(gen.get("output")), call_counter, pending_tool_ids)
            if not gen_in and not gen_out:
                continue
            trace_added = True
            if (
                conversation
                and gen_in
                and _first_user_fingerprint(gen_in) is not None
                and _first_user_fingerprint(gen_in) == _first_user_fingerprint(conversation)
                and len(gen_in) >= len(conversation) - 1
            ):
                conversation = [*gen_in, *gen_out]
            else:
                conversation.extend(gen_in)
                conversation.extend(gen_out)

        if not trace_added:
            fallback_in = _normalize_messages(_maybe_parse_json_io(trace.get("input")), call_counter, pending_tool_ids)
            fallback_out = _extract_output_messages(
                _maybe_parse_json_io(trace.get("output")), call_counter, pending_tool_ids
            )
            conversation.extend(fallback_in)
            conversation.extend(fallback_out)

    cache_hit_pct = round((cached_tokens / prompt_tokens) * 100.0, 2) if prompt_tokens > 0 else 0.0
    telemetry = SessionTelemetry(
        session_id=session_id,
        representative_trace_id=representative_trace_id,
        user_id=user_id,
        trace_count=len(ordered),
        models=tuple(models_seen),
        routes=tuple(routes_seen),
        error_count=error_count,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        cache_hit_pct=cache_hit_pct,
        total_cost_usd=round(total_cost_usd, 6),
        started_at=started_at,
        ended_at=ended_at,
    )

    meta_header = (
        f"Session telemetry summary: session_id={telemetry.session_id}, user_id={telemetry.user_id}, "
        f"traces={telemetry.trace_count}, models={list(telemetry.models)}, routes={list(telemetry.routes)}, "
        f"errors={telemetry.error_count}, prompt_tokens={telemetry.prompt_tokens}, "
        f"cached_tokens={telemetry.cached_tokens} (cache_hit={telemetry.cache_hit_pct}%), "
        f"completion_tokens={telemetry.completion_tokens}, total_cost_usd=${telemetry.total_cost_usd:.6f}."
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": meta_header}, *conversation]
    if not any(m.get("role") != "system" for m in messages):
        messages.append({"role": "user", "content": f"Empty trajectory trace for session {session_id}."})
    return telemetry, truncate_trajectory_messages(messages, max_chars=max_chars)


def _parse_retry_after(headers: Any) -> float | None:
    """Parse numeric ``Retry-After`` seconds from an HTTP error header mapping, else None."""
    if headers is None:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    val = _as_float(str(raw).strip())
    if val is None or val < 0.0:
        return None
    return min(val, MAX_RAVEN_RETRY_DELAY_S)


def resolve_min_interval_s(model: str, explicit: float | None = None) -> float:
    """Return inter-request pacing delay in seconds (1.0s for ``:free`` models by default)."""
    if explicit is not None:
        return max(0.0, float(explicit))
    return DEFAULT_FREE_MIN_INTERVAL_S if model.strip().endswith(":free") else 0.0


def should_sample_session(
    telemetry: SessionTelemetry,
    *,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
) -> tuple[bool, str]:
    """Stratified daily sampling: 100% of error & cloud-spend sessions, deterministic sample_rate for routine local."""
    if telemetry.error_count > 0:
        return True, "error"
    if telemetry.total_cost_usd > 0.0:
        return True, "cloud_spend"
    if sample_rate >= 1.0:
        return True, "routine_full"
    if sample_rate <= 0.0:
        return False, "routine_sampled_out"
    bucket = int(hashlib.sha256(telemetry.session_id.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
    if bucket < sample_rate:
        return True, "routine_sampled"
    return False, "routine_sampled_out"


def select_hindsight_evaluator_model(
    messages: Sequence[Mapping[str, Any]],
    *,
    hindsight_model: str = DEFAULT_HINDSIGHT_MODEL,
    raven_model: str = RAVEN_PAID_MODEL,
    short_trace_token_limit: int = DEFAULT_HINDSIGHT_SHORT_TRACE_TOKEN_LIMIT,
) -> tuple[str, bool]:
    """Select (model, zdr) for a Hindsight trace: ZDR hindsight_model under 7.6K est tokens, else raven_model."""
    cleaned = hindsight_model.strip()
    if not cleaned or cleaned.lower() == "auto":
        return raven_model, False
    est_tokens = max(1, _serialized_len(messages) // 4)
    if est_tokens < short_trace_token_limit:
        use_zdr = not cleaned.startswith("langchain/raven")
        return cleaned, use_zdr
    return raven_model, False


def _has_hindsight_api_truncation(value: Any) -> bool:
    """Return True if a Hindsight trace payload carries the API-level _truncated preview wrapper."""
    if isinstance(value, Mapping):
        if value.get("_truncated") is True:
            return True
        return any(_has_hindsight_api_truncation(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_hindsight_api_truncation(item) for item in value)
    return False


def evaluate_trajectory_raven(
    messages: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    model: str,
    questions: Mapping[str, Any] = RAVEN_QUESTIONS,
    decisions_url: str = OPENROUTER_DECISIONS_URL,
    zdr: bool = False,
    timeout_s: float = 60.0,
    max_retries: int = DEFAULT_RAVEN_MAX_RETRIES,
    backoff_base_s: float = DEFAULT_RAVEN_BACKOFF_BASE_S,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> dict[str, Any]:
    """Run a single bundled OpenRouter ``/api/v1/decisions`` call with 429/5xx exponential backoff."""
    payload: dict[str, Any] = {
        "model": model,
        "state": list(messages),
        "questions": dict(questions),
    }
    if zdr:
        payload["provider"] = {"zdr": True}
    attempts = max(1, max_retries + 1)
    for attempt in range(attempts):
        try:
            return _http_json(
                decisions_url,
                method="POST",
                headers={"Authorization": f"Bearer {api_key}"},
                payload=payload,
                timeout_s=timeout_s,
            )
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_STATUSES or attempt >= attempts - 1:
                raise
            retry_after = _parse_retry_after(exc.headers)
            delay = (
                retry_after if retry_after is not None else min(MAX_RAVEN_RETRY_DELAY_S, backoff_base_s * (2**attempt))
            )
            if delay > 0.0:
                sleep_fn(delay)
    raise RuntimeError("evaluate_trajectory_raven exhausted retries")  # pragma: no cover


def _extract_evidence_quotes(answer: Mapping[str, Any], *, max_quotes: int = 2, max_len: int = 220) -> tuple[str, ...]:
    raw_ev = answer.get("evidence")
    if not isinstance(raw_ev, list):
        return ()
    ranked = sorted(
        (item for item in raw_ev if isinstance(item, Mapping) and str(item.get("text") or "").strip()),
        key=lambda item: float(_as_float(item.get("score")) or 0.0),
        reverse=True,
    )
    quotes: list[str] = []
    for item in ranked:
        text = " ".join(str(item["text"]).split())
        if len(text) > max_len:
            text = text[: max_len - 3] + "..."
        if text not in quotes:
            quotes.append(text)
        if len(quotes) >= max_quotes:
            break
    return tuple(quotes)


def _extract_probabilities(answer: Mapping[str, Any]) -> dict[str, float]:
    raw = answer.get("probabilities")
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for key, val in raw.items():
        num = _as_float(val)
        if num is not None:
            out[str(key)] = round(num, 4)
    return out


def compute_severity_and_hints(
    rubrics: Mapping[str, RavenRubricScore],
    telemetry: SessionTelemetry,
) -> tuple[float, tuple[str, ...]]:
    """Compute severity ranking (higher = worse) and actionable tuning hints for a session."""
    severity = 0.0
    hints: list[str] = []

    completed = rubrics["raven_task_completed"].value
    completed_p = float(completed) if isinstance(completed, (int, float)) else 0.5
    if completed_p < 0.5:
        severity += (1.0 - completed_p) * 4.0
        hints.append(
            f"Low task completion ({completed_p:.2f}): inspect final error/termination and add guardrails or recovery."
        )

    regret = str(rubrics["raven_routing_regret"].value)
    if regret == "under_routed_should_escalate":
        severity += 3.5
        hints.append(
            f"Under-routed ({', '.join(telemetry.models) or 'unknown'}): lower escalation threshold or route to stronger coder."
        )
    elif regret == "over_routed_local_suffices":
        severity += 2.5
        hints.append(
            f"Over-routed (${telemetry.total_cost_usd:.4f}): offload routine turns to local-llm / cheaper Pareto tier."
        )

    deleg = float(rubrics["raven_delegation_quality"].value)
    if deleg <= 3.0:
        severity += (5.0 - deleg) * 0.8
        hints.append(f"Delegation quality {deleg:.2f}/5: tighten planner-vs-worker handoff to conserve planner quota.")

    tool_eff = float(rubrics["raven_tool_efficiency"].value)
    if tool_eff <= 3.0:
        severity += (5.0 - tool_eff) * 0.8
        hints.append(
            f"Tool efficiency {tool_eff:.2f}/5: eliminate redundant tool loops, retries, or noisy shell probes."
        )

    mem = str(rubrics["raven_memory_helpfulness"].value)
    if mem == "noisy":
        severity += 1.5
        hints.append("Noisy memory recall: tighten memory retrieval threshold or prune stale recalled entries.")

    if not hints:
        hints.append("Healthy trajectory — keep current routing and delegation settings.")
    return round(severity, 3), tuple(hints)


def parse_raven_response(
    response: Mapping[str, Any],
    telemetry: SessionTelemetry,
    *,
    model: str,
) -> SessionEvalResult:
    """Parse OpenRouter ``/api/v1/decisions`` response into typed 5-rubric scores."""
    answers = response.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError("OpenRouter /api/v1/decisions response missing 'answers' object")

    rubrics: dict[str, RavenRubricScore] = {}

    # 1. raven_task_completed (noul -> 0..1 probability)
    comp_ans = answers.get("raven_task_completed")
    if not isinstance(comp_ans, Mapping) or _as_float(comp_ans.get("noul")) is None:
        raise ValueError("Missing numeric 'noul' for raven_task_completed")
    comp_val = round(min(1.0, max(0.0, float(comp_ans["noul"]))), 4)
    rubrics["raven_task_completed"] = RavenRubricScore(
        name="raven_task_completed",
        data_type="NUMERIC",
        value=comp_val,
        confidence=_as_float(comp_ans.get("confidence")),
        probabilities={"yes": comp_val, "no": round(1.0 - comp_val, 4)},
        evidence_quotes=_extract_evidence_quotes(comp_ans),
    )

    # 2 & 5. Categorical choices
    for name, valid_opts in (
        ("raven_routing_regret", ROUTING_REGRET_OPTIONS),
        ("raven_memory_helpfulness", MEMORY_HELPFULNESS_OPTIONS),
    ):
        ans = answers.get(name)
        if not isinstance(ans, Mapping) or not isinstance(ans.get("choice"), str):
            raise ValueError(f"Missing 'choice' for {name}")
        choice = ans["choice"].strip()
        if choice not in valid_opts:
            raise ValueError(f"Unexpected choice {choice!r} for {name}")
        rubrics[name] = RavenRubricScore(
            name=name,
            data_type="CATEGORICAL",
            value=choice,
            confidence=_as_float(ans.get("confidence")),
            probabilities=_extract_probabilities(ans),
            evidence_quotes=_extract_evidence_quotes(ans),
        )

    # 3 & 4. 5-level score rubrics: Raven-1 returns 0..4 expected value; map to 1.0..5.0 scale.
    for name in ("raven_delegation_quality", "raven_tool_efficiency"):
        ans = answers.get(name)
        if not isinstance(ans, Mapping) or _as_float(ans.get("score")) is None:
            raise ValueError(f"Missing numeric 'score' for {name}")
        raw_score = float(ans["score"])
        scaled = round(min(5.0, max(1.0, raw_score + 1.0)), 4)
        rubrics[name] = RavenRubricScore(
            name=name,
            data_type="NUMERIC",
            value=scaled,
            confidence=_as_float(ans.get("confidence")),
            probabilities=_extract_probabilities(ans),
            evidence_quotes=_extract_evidence_quotes(ans),
        )

    raw_usage = response.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    input_tokens = _as_int(usage.get("input_tokens"))
    cost_usd = round(max(0.0, _as_float(usage.get("cost")) or 0.0), 6)
    served_model = str(response.get("model") or model)
    severity, hints = compute_severity_and_hints(rubrics, telemetry)
    return SessionEvalResult(
        telemetry=telemetry,
        model=served_model,
        rubrics=rubrics,
        input_tokens=input_tokens,
        cost_usd=cost_usd,
        severity=severity,
        tuning_hints=hints,
    )


def _deterministic_score_id(trace_id: str, score_name: str) -> str:
    digest = hashlib.sha256(f"{trace_id}:{score_name}".encode()).hexdigest()[:16]
    return f"raven-{digest}"


def _format_score_comment(rubric: RavenRubricScore, model: str) -> str:
    parts = [f"model={model}"]
    if rubric.confidence is not None:
        parts.append(f"conf={rubric.confidence:.2f}")
    if rubric.evidence_quotes:
        parts.append(f'evidence="{rubric.evidence_quotes[0]}"')
    comment = " | ".join(parts)
    return comment[:500]


def post_langfuse_scores(
    base_url: str,
    write_auth_b64: str,
    result: SessionEvalResult,
    *,
    timeout_s: float = 15.0,
) -> int:
    """Write all 5 Raven-1 rubric scores back to Langfuse ``POST /api/public/scores``."""
    url = f"{base_url.rstrip('/')}/api/public/scores"
    headers = {"Authorization": f"Basic {write_auth_b64}"}
    written = 0
    for name in SCORE_NAMES:
        rubric = result.rubrics[name]
        body: dict[str, Any] = {
            "id": _deterministic_score_id(result.telemetry.representative_trace_id, name),
            "traceId": result.telemetry.representative_trace_id,
            "name": name,
            "value": rubric.value,
            "dataType": rubric.data_type,
            "comment": _format_score_comment(rubric, result.model),
            "metadata": {
                "session_id": result.telemetry.session_id,
                "evaluator_model": result.model,
                "confidence": rubric.confidence,
                "probabilities": rubric.probabilities,
            },
        }
        _http_json(url, method="POST", headers=headers, payload=body, timeout_s=timeout_s)
        written += 1
    return written


def load_scorer_state(state_file: Path) -> dict[str, Any]:
    """Load persisted scored-session state JSON from disk."""
    if not state_file.exists():
        return {"scored_sessions": {}}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"scored_sessions": {}}
    if not isinstance(data, dict) or not isinstance(data.get("scored_sessions"), dict):
        return {"scored_sessions": {}}
    return data


def save_scorer_state(state_file: Path, state: Mapping[str, Any]) -> None:
    """Persist scored-session state JSON to disk."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(dict(state), indent=2) + "\n", encoding="utf-8")


def summarize_eval_results(results: Sequence[SessionEvalResult]) -> dict[str, Any]:
    """Aggregate KPI distributions across evaluated sessions."""
    n = len(results)
    if n == 0:
        return {
            "sessions_scored": 0,
            "completion_rate_pct": 0.0,
            "mean_completion_prob": 0.0,
            "mean_delegation_quality": 0.0,
            "mean_tool_efficiency": 0.0,
            "routing_regret_counts": {k: 0 for k in ROUTING_REGRET_OPTIONS},
            "memory_helpfulness_counts": {k: 0 for k in MEMORY_HELPFULNESS_OPTIONS},
            "total_raven_input_tokens": 0,
            "total_raven_cost_usd": 0.0,
        }
    comp_probs = [float(r.rubrics["raven_task_completed"].value) for r in results]
    completed_count = sum(1 for p in comp_probs if p >= 0.5)
    deleg_vals = [float(r.rubrics["raven_delegation_quality"].value) for r in results]
    tool_vals = [float(r.rubrics["raven_tool_efficiency"].value) for r in results]
    regret_ctr = Counter(str(r.rubrics["raven_routing_regret"].value) for r in results)
    mem_ctr = Counter(str(r.rubrics["raven_memory_helpfulness"].value) for r in results)
    return {
        "sessions_scored": n,
        "completion_rate_pct": round((completed_count / n) * 100.0, 1),
        "mean_completion_prob": round(sum(comp_probs) / n, 3),
        "mean_delegation_quality": round(sum(deleg_vals) / n, 2),
        "mean_tool_efficiency": round(sum(tool_vals) / n, 2),
        "routing_regret_counts": {k: regret_ctr.get(k, 0) for k in ROUTING_REGRET_OPTIONS},
        "memory_helpfulness_counts": {k: mem_ctr.get(k, 0) for k in MEMORY_HELPFULNESS_OPTIONS},
        "total_raven_input_tokens": sum(r.input_tokens for r in results),
        "total_raven_cost_usd": round(sum(r.cost_usd for r in results), 6),
    }


def parse_prometheus_counter_totals(metrics_text: str, metric_names: Sequence[str]) -> dict[str, float]:
    """Sum Prometheus exposition counter samples for each metric in ``metric_names``."""
    targets = set(metric_names)
    totals: dict[str, float] = {name: 0.0 for name in metric_names}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_key = parts[0].split("{", 1)[0]
        if metric_key not in targets:
            continue
        try:
            totals[metric_key] += float(parts[1])
        except ValueError:
            continue
    return totals


def fetch_hindsight_summary(
    base_url: str = DEFAULT_HINDSIGHT_URL,
    *,
    bank: str = DEFAULT_HINDSIGHT_BANK,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """Query local Hindsight bank stats and Prometheus counters (fail-open)."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return None
    bank_encoded = urllib.parse.quote(bank, safe="")
    stats_url = f"{cleaned}/v1/default/banks/{bank_encoded}/stats"
    try:
        with urllib.request.urlopen(stats_url, timeout=timeout) as resp:
            stats = json.loads(resp.read().decode("utf-8"))
        if not isinstance(stats, Mapping):
            raise ValueError("Hindsight stats response is not a JSON object")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"available": False, "bank_id": bank, "error": str(exc)}

    counters: dict[str, float] = {name: 0.0 for name in HINDSIGHT_METRIC_NAMES}
    metrics_url = f"{cleaned}/metrics"
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout) as resp:
            metrics_text = resp.read().decode("utf-8", errors="replace")
        counters = parse_prometheus_counter_totals(metrics_text, HINDSIGHT_METRIC_NAMES)
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    return {
        "available": True,
        "bank_id": str(stats.get("bank_id") or bank),
        "total_documents": int(stats.get("total_documents") or 0),
        "total_nodes": int(stats.get("total_nodes") or 0),
        "total_observations": int(stats.get("total_observations") or 0),
        "total_links": int(stats.get("total_links") or 0),
        "pending_operations": int(stats.get("pending_operations") or 0),
        "failed_operations": int(stats.get("failed_operations") or 0),
        "pending_consolidation": int(stats.get("pending_consolidation") or 0),
        "failed_consolidation": int(stats.get("failed_consolidation") or 0),
        "last_consolidated_at": stats.get("last_consolidated_at"),
        "llm_calls_total": int(counters["hindsight_llm_calls_total"]),
        "llm_input_tokens": int(counters["hindsight_llm_tokens_input_tokens_total"]),
        "llm_cached_tokens": int(counters["hindsight_llm_tokens_cached_input_tokens_total"]),
        "llm_output_tokens": int(counters["hindsight_llm_tokens_output_tokens_total"]),
        "llm_thoughts_tokens": int(counters["hindsight_llm_tokens_thoughts_tokens_total"]),
        "retain_documents_total": int(counters["hindsight_retain_documents_total"]),
        "recall_calls_total": int(counters["hindsight_recall_phase_duration_seconds_count"]),
    }


def _format_hindsight_header_line(hindsight_summary: Mapping[str, Any]) -> str:
    """Format a compact 1-line Hindsight memory health bullet for the digest header."""
    bank = str(hindsight_summary.get("bank_id") or DEFAULT_HINDSIGHT_BANK)
    if not hindsight_summary.get("available"):
        err = str(hindsight_summary.get("error") or "unreachable")
        return f"- **Hindsight Memory (`{bank}`):** unavailable ({err})"
    return (
        f"- **Hindsight Memory (`{bank}`):** "
        f"docs={int(hindsight_summary.get('total_documents') or 0)}, "
        f"nodes={int(hindsight_summary.get('total_nodes') or 0)} "
        f"(obs={int(hindsight_summary.get('total_observations') or 0)}), "
        f"links={int(hindsight_summary.get('total_links') or 0)} | "
        f"pending={int(hindsight_summary.get('pending_operations') or 0)}/"
        f"{int(hindsight_summary.get('pending_consolidation') or 0)}, "
        f"failed={int(hindsight_summary.get('failed_operations') or 0)}/"
        f"{int(hindsight_summary.get('failed_consolidation') or 0)} | "
        f"LLM calls={int(hindsight_summary.get('llm_calls_total') or 0)} "
        f"(in={int(hindsight_summary.get('llm_input_tokens') or 0)}, "
        f"cached={int(hindsight_summary.get('llm_cached_tokens') or 0)}, "
        f"out={int(hindsight_summary.get('llm_output_tokens') or 0)}, "
        f"thoughts={int(hindsight_summary.get('llm_thoughts_tokens') or 0)})"
    )


def _parse_iso_dt(value: Any) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def fetch_hindsight_llm_traces(
    base_url: str = DEFAULT_HINDSIGHT_URL,
    *,
    bank: str = DEFAULT_HINDSIGHT_BANK,
    limit: int = 20,
    from_dt: datetime | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch recent native ``call_type=llm`` traces from Hindsight's HTTP API (fail-open)."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned or limit <= 0:
        return []
    bank_encoded = urllib.parse.quote(bank, safe="")
    url = f"{cleaned}/v1/default/banks/{bank_encoded}/llm-requests?call_type=llm&limit={int(limit)}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list):
            return []
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []

    filtered: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if not str(item.get("id") or "").strip():
            continue
        if from_dt is not None:
            started = _parse_iso_dt(item.get("started_at"))
            if started is not None and started < from_dt:
                continue
        filtered.append(dict(item))
    return filtered


def build_hindsight_trace_messages(
    item: Mapping[str, Any],
    *,
    max_chars: int = 120_000,
) -> list[dict[str, Any]]:
    """Convert one Hindsight native LLM trace into an OpenAI-format trajectory for Raven-1."""
    trace_id = str(item.get("id") or "unknown")
    operation = str(item.get("operation") or "unknown")
    scope = str(item.get("scope") or "unknown")
    llm_model = str(item.get("model") or "unknown")
    status = str(item.get("status") or "unknown")
    error_text = str(item.get("error") or "").strip()
    duration_ms = _as_int(item.get("duration_ms"))
    in_tok = _as_int(item.get("input_tokens"))
    cached_tok = _as_int(item.get("cached_tokens"))
    out_tok = _as_int(item.get("output_tokens"))
    thoughts_tok = _as_int(item.get("thoughts_tokens"))

    header = (
        f"Hindsight internal LLM trace metadata: id={trace_id}, operation={operation}, scope={scope}, "
        f"model={llm_model}, status={status}, duration_ms={duration_ms}, input_tokens={in_tok}, "
        f"cached_tokens={cached_tok}, output_tokens={out_tok}, thoughts_tokens={thoughts_tok}."
    )
    if error_text:
        header += f" error={error_text}"
    if _has_hindsight_api_truncation(item.get("input")) or _has_hindsight_api_truncation(item.get("output")):
        header += HINDSIGHT_TRUNCATION_NOTE

    messages: list[dict[str, Any]] = [{"role": "system", "content": header}]
    raw_input = item.get("input")
    if isinstance(raw_input, list):
        for entry in raw_input:
            if not isinstance(entry, Mapping):
                continue
            role = str(entry.get("role") or "user").strip().lower()
            if role not in VALID_OPENAI_ROLES:
                role = "user"
            content = entry.get("content")
            content_str = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            if content_str.strip():
                messages.append({"role": role, "content": content_str})

    raw_output = item.get("output")
    if isinstance(raw_output, str) and raw_output.strip():
        output_str = raw_output
    elif raw_output is not None and not isinstance(raw_output, str):
        output_str = json.dumps(raw_output, ensure_ascii=False)
    else:
        output_str = f"[no assistant output; status={status}; error={error_text or 'none'}]"
    messages.append({"role": "assistant", "content": output_str})

    if not any(m.get("role") == "user" for m in messages):
        messages.insert(1, {"role": "user", "content": f"Hindsight {operation}/{scope} request {trace_id}."})
    return truncate_trajectory_messages(messages, max_chars=max_chars)


def parse_hindsight_raven_response(
    response: Mapping[str, Any],
    item: Mapping[str, Any],
    *,
    model: str,
) -> HindsightTraceEvalResult:
    """Parse OpenRouter ``/api/v1/decisions`` response for one Hindsight internal LLM trace."""
    answers = response.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError("OpenRouter /api/v1/decisions response missing 'answers' object")

    rubrics: dict[str, RavenRubricScore] = {}
    for name in ("hindsight_extraction_precision", "hindsight_llm_efficiency"):
        ans = answers.get(name)
        if not isinstance(ans, Mapping) or _as_float(ans.get("score")) is None:
            raise ValueError(f"Missing numeric 'score' for {name}")
        scaled = round(min(5.0, max(1.0, float(ans["score"]) + 1.0)), 4)
        rubrics[name] = RavenRubricScore(
            name=name,
            data_type="NUMERIC",
            value=scaled,
            confidence=_as_float(ans.get("confidence")),
            probabilities=_extract_probabilities(ans),
            evidence_quotes=_extract_evidence_quotes(ans),
        )

    cons_ans = answers.get("hindsight_consolidation_quality")
    if not isinstance(cons_ans, Mapping) or not isinstance(cons_ans.get("choice"), str):
        raise ValueError("Missing 'choice' for hindsight_consolidation_quality")
    cons_choice = cons_ans["choice"].strip()
    if cons_choice not in HINDSIGHT_CONSOLIDATION_OPTIONS:
        raise ValueError(f"Unexpected choice {cons_choice!r} for hindsight_consolidation_quality")
    rubrics["hindsight_consolidation_quality"] = RavenRubricScore(
        name="hindsight_consolidation_quality",
        data_type="CATEGORICAL",
        value=cons_choice,
        confidence=_as_float(cons_ans.get("confidence")),
        probabilities=_extract_probabilities(cons_ans),
        evidence_quotes=_extract_evidence_quotes(cons_ans),
    )

    precision = float(rubrics["hindsight_extraction_precision"].value)
    efficiency = float(rubrics["hindsight_llm_efficiency"].value)
    status = str(item.get("status") or "unknown")
    thoughts_tok = _as_int(item.get("thoughts_tokens"))
    out_tok = _as_int(item.get("output_tokens"))

    severity = (5.0 - precision) * 1.5 + (5.0 - efficiency)
    hints: list[str] = []
    if status != "success":
        severity += 2.0
        hints.append(f"Hindsight LLM call status={status}: check gx10-llm availability or JSON schema failures.")
    if precision < 3.5:
        hints.append("Low extraction precision: review bank mission / extraction prompt or gx10-llm output quality.")
    if cons_choice == "degraded":
        severity += 2.5
        hints.append(
            "Degraded consolidation: inspect contradiction handling and observation merges in Control Plane UI."
        )
    elif cons_choice == "partial":
        severity += 1.0
        hints.append("Partial consolidation: check if overlapping facts were left unmerged.")
    if efficiency < 3.5 or (out_tok > 0 and thoughts_tok > out_tok * 2):
        hints.append(
            "High reasoning/output ratio or low efficiency: consider tuning HINDSIGHT_API_LLM_EXTRA_BODY reasoning_effort."
        )
    if not hints:
        hints.append("Memory extraction/consolidation trace looks clean.")

    raw_usage = response.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    return HindsightTraceEvalResult(
        trace_id=str(item.get("id") or "unknown"),
        operation=str(item.get("operation") or "unknown"),
        scope=str(item.get("scope") or "unknown"),
        llm_model=str(item.get("model") or "unknown"),
        status=status,
        duration_ms=_as_int(item.get("duration_ms")),
        input_tokens=_as_int(item.get("input_tokens")),
        cached_tokens=_as_int(item.get("cached_tokens")),
        output_tokens=out_tok,
        thoughts_tokens=thoughts_tok,
        started_at=str(item.get("started_at") or ""),
        evaluator_model=str(response.get("model") or model),
        rubrics=rubrics,
        raven_input_tokens=_as_int(usage.get("input_tokens")),
        raven_cost_usd=round(max(0.0, _as_float(usage.get("cost")) or 0.0), 6),
        severity=round(severity, 3),
        tuning_hints=tuple(hints),
    )


def summarize_hindsight_eval_results(results: Sequence[HindsightTraceEvalResult]) -> dict[str, Any]:
    """Compute aggregate KPIs across evaluated internal Hindsight LLM traces."""
    n = len(results)
    if n == 0:
        return {
            "traces_scored": 0,
            "mean_extraction_precision": 0.0,
            "mean_llm_efficiency": 0.0,
            "consolidation_quality_counts": {k: 0 for k in HINDSIGHT_CONSOLIDATION_OPTIONS},
            "total_raven_input_tokens": 0,
            "total_raven_cost_usd": 0.0,
        }
    prec_vals = [float(r.rubrics["hindsight_extraction_precision"].value) for r in results]
    eff_vals = [float(r.rubrics["hindsight_llm_efficiency"].value) for r in results]
    cons_ctr = Counter(str(r.rubrics["hindsight_consolidation_quality"].value) for r in results)
    return {
        "traces_scored": n,
        "mean_extraction_precision": round(sum(prec_vals) / n, 2),
        "mean_llm_efficiency": round(sum(eff_vals) / n, 2),
        "consolidation_quality_counts": {k: cons_ctr.get(k, 0) for k in HINDSIGHT_CONSOLIDATION_OPTIONS},
        "total_raven_input_tokens": sum(r.raven_input_tokens for r in results),
        "total_raven_cost_usd": round(sum(r.raven_cost_usd for r in results), 6),
    }


def post_hindsight_langfuse_scores(
    base_url: str,
    write_auth_b64: str,
    result: HindsightTraceEvalResult,
    *,
    bank: str = DEFAULT_HINDSIGHT_BANK,
    timeout_s: float = 15.0,
) -> int:
    """Write all 3 Hindsight audit rubric scores to Langfuse ``POST /api/public/scores``.

    Uses session-level scoring (``sessionId="hindsight-<bank>"`` without ``traceId``,
    which Langfuse v4 ``events_only`` stores directly in ClickHouse ``scores`` and
    exposes to ``GET /api/public/v3/scores`` and ``benchmark-ui``) with deterministic
    per-trace IDs for idempotency.
    """
    url = f"{base_url.rstrip('/')}/api/public/scores"
    headers = {"Authorization": f"Basic {write_auth_b64}"}
    session_id = f"hindsight-{bank.strip() or DEFAULT_HINDSIGHT_BANK}"
    written = 0
    for name in HINDSIGHT_SCORE_NAMES:
        rubric = result.rubrics[name]
        body: dict[str, Any] = {
            "id": _deterministic_score_id(f"hindsight:{result.trace_id}", name),
            "sessionId": session_id,
            "name": name,
            "value": rubric.value,
            "dataType": rubric.data_type,
            "comment": _format_score_comment(rubric, result.evaluator_model),
            "metadata": {
                "hindsight_trace_id": result.trace_id,
                "hindsight_bank": bank,
                "operation": result.operation,
                "scope": result.scope,
                "llm_model": result.llm_model,
                "status": result.status,
                "evaluator_model": result.evaluator_model,
                "confidence": rubric.confidence,
                "probabilities": rubric.probabilities,
            },
        }
        _http_json(url, method="POST", headers=headers, payload=body, timeout_s=timeout_s)
        written += 1
    return written


def _hindsight_result_to_dict(res: HindsightTraceEvalResult) -> dict[str, Any]:
    return {
        "trace_id": res.trace_id,
        "operation": res.operation,
        "scope": res.scope,
        "llm_model": res.llm_model,
        "status": res.status,
        "duration_ms": res.duration_ms,
        "input_tokens": res.input_tokens,
        "cached_tokens": res.cached_tokens,
        "output_tokens": res.output_tokens,
        "thoughts_tokens": res.thoughts_tokens,
        "started_at": res.started_at,
        "evaluator_model": res.evaluator_model,
        "raven_input_tokens": res.raven_input_tokens,
        "raven_cost_usd": res.raven_cost_usd,
        "severity": res.severity,
        "tuning_hints": list(res.tuning_hints),
        "scores_written": res.scores_written,
        "rubrics": {
            name: {
                "value": rub.value,
                "data_type": rub.data_type,
                "confidence": rub.confidence,
                "probabilities": rub.probabilities,
                "evidence_quotes": list(rub.evidence_quotes),
            }
            for name, rub in res.rubrics.items()
        },
    }


def _render_hindsight_audit_section(
    results: Sequence[HindsightTraceEvalResult],
    *,
    skipped_count: int,
    failed_count: int,
) -> list[str]:
    hs_summary = summarize_hindsight_eval_results(results)
    cons = hs_summary["consolidation_quality_counts"]
    section = [
        "",
        "## Hindsight Internal LLM Trace Audit",
        "",
        (
            f"- **Traces:** scored={hs_summary['traces_scored']}, "
            f"skipped={skipped_count}, failed={failed_count} | "
            f"eval_tokens={hs_summary['total_raven_input_tokens']}, "
            f"eval_cost=${hs_summary['total_raven_cost_usd']:.6f}"
        ),
        f"- **Extraction Precision (1-5):** mean **{hs_summary['mean_extraction_precision']:.2f}**",
        f"- **LLM Efficiency (1-5):** mean **{hs_summary['mean_llm_efficiency']:.2f}**",
        (
            "- **Consolidation Quality:** "
            f"accurate={cons['accurate']}, partial={cons['partial']}, "
            f"degraded={cons['degraded']}, not_applicable={cons['not_applicable']}"
        ),
    ]
    if not results:
        section.extend(["", "_No new unscored Hindsight LLM traces found in this window._"])
        return section

    top_hs = sorted(
        results,
        key=lambda r: (-r.severity, float(r.rubrics["hindsight_extraction_precision"].value), r.trace_id),
    )[:5]
    section.extend(["", "### Top Lowest-Scoring Hindsight Traces", ""])
    for idx, res in enumerate(top_hs, start=1):
        prec = float(res.rubrics["hindsight_extraction_precision"].value)
        eff = float(res.rubrics["hindsight_llm_efficiency"].value)
        cons_val = str(res.rubrics["hindsight_consolidation_quality"].value)
        section.append(
            f"#### {idx}. `{res.trace_id[:12]}` ({res.operation}/{res.scope}, model=`{res.llm_model}`, severity={res.severity:.2f})"
        )
        section.append(
            f"- **Telemetry:** status=`{res.status}` | duration=`{res.duration_ms}ms` | "
            f"in={res.input_tokens} (cached={res.cached_tokens}), out={res.output_tokens}, thoughts={res.thoughts_tokens}"
        )
        section.append(
            f"- **Scores:** precision=`{prec:.2f}/5` | consolidation=`{cons_val}` | efficiency=`{eff:.2f}/5`"
        )
        ev_quotes: list[str] = []
        for sname in HINDSIGHT_SCORE_NAMES:
            for quote in res.rubrics[sname].evidence_quotes:
                ev_quotes.append(f"[{sname}] {quote}")
                if len(ev_quotes) >= 3:
                    break
            if len(ev_quotes) >= 3:
                break
        if ev_quotes:
            section.append("- **Evidence Excerpts:**")
            for q in ev_quotes:
                section.append(f"  - {q}")
        section.append("- **Tuning Hints:**")
        for hint in res.tuning_hints:
            section.append(f"  - {hint}")
        section.append("")
    return section


def _format_quota_header_line(quota_summary: Mapping[str, Any]) -> str:
    """Format a compact 1-line Google AI Ultra Quota status bullet for the daily digest header."""
    used = float(quota_summary["current_used_pct"])
    delta = quota_summary.get("delta_pct")
    window_h = float(quota_summary.get("window_hours") or 24.0)
    delta_str = "n/a" if delta is None else f"{float(delta):+.2f}%"
    reset_raw = str(quota_summary.get("reset_at") or "").strip()
    reset_date = reset_raw[:10] if reset_raw else "unknown"
    samples = int(quota_summary.get("samples") or 0)
    return (
        f"- **Google AI Ultra Quota:** `{used:.2f}%` used "
        f"(`{delta_str}` over {window_h:g}h, samples={samples}) | resets `{reset_date}`"
    )


def render_digest_markdown(
    results: Sequence[SessionEvalResult],
    *,
    model: str,
    hours: float,
    skipped_count: int,
    failed_count: int,
    dry_run: bool,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    sampled_out_count: int = 0,
    quota_summary: Mapping[str, Any] | None = None,
    hindsight_summary: Mapping[str, Any] | None = None,
    hindsight_trace_results: Sequence[HindsightTraceEvalResult] = (),
    hindsight_traces_skipped: int = 0,
    hindsight_traces_failed: int = 0,
) -> str:
    """Render a daily Markdown digest with KPI summary and top 5 actionable sessions."""
    summary = summarize_eval_results(results)
    regret = summary["routing_regret_counts"]
    mem = summary["memory_helpfulness_counts"]
    lines = [
        f"# Raven-1 Trajectory Evaluation Digest (last {hours:g}h)",
        "",
        f"- **Evaluator Model:** `{model}` | **Mode:** {'DRY-RUN (no Langfuse writes)' if dry_run else 'LIVE (scored to Langfuse)'} | **Routine Sample Rate:** `{sample_rate:.0%}`",
        f"- **Sessions:** scored={summary['sessions_scored']}, skipped={skipped_count}, sampled_out={sampled_out_count}, failed={failed_count}",
        f"- **Eval Usage:** input_tokens={summary['total_raven_input_tokens']}, cost=${summary['total_raven_cost_usd']:.6f}",
    ]
    if quota_summary is not None:
        lines.append(_format_quota_header_line(quota_summary))
    if hindsight_summary is not None:
        lines.append(_format_hindsight_header_line(hindsight_summary))
    lines.extend(
        [
            "",
            "## Aggregate Quality Metrics",
            "",
            f"- **Task Completion Rate (`>=0.5`):** {summary['completion_rate_pct']:.1f}% (mean prob: {summary['mean_completion_prob']:.3f})",
            f"- **Delegation Quality (1-5):** mean **{summary['mean_delegation_quality']:.2f}**",
            f"- **Tool Efficiency (1-5):** mean **{summary['mean_tool_efficiency']:.2f}**",
            (
                "- **Routing Regret:** "
                f"appropriate={regret['appropriate']}, "
                f"under_routed={regret['under_routed_should_escalate']}, "
                f"over_routed={regret['over_routed_local_suffices']}"
            ),
            (
                "- **Memory Helpfulness:** "
                f"helpful={mem['helpful']}, neutral={mem['neutral']}, "
                f"noisy={mem['noisy']}, not_applicable={mem['not_applicable']}"
            ),
        ]
    )
    if not results:
        lines.extend(["", "_No new unscored sessions found in this window._"])
    else:
        top_issues = sorted(
            results,
            key=lambda r: (
                -r.severity,
                float(r.rubrics["raven_task_completed"].value),
                r.telemetry.session_id,
            ),
        )[:5]

        lines.extend(["", "## Top 5 Lowest-Scoring / Highest-Regret Sessions", ""])
        for idx, res in enumerate(top_issues, start=1):
            t = res.telemetry
            comp = float(res.rubrics["raven_task_completed"].value)
            reg = str(res.rubrics["raven_routing_regret"].value)
            deleg = float(res.rubrics["raven_delegation_quality"].value)
            tool = float(res.rubrics["raven_tool_efficiency"].value)
            mhelp = str(res.rubrics["raven_memory_helpfulness"].value)
            lines.append(
                f"### {idx}. `{t.session_id}` (user=`{t.user_id}`, severity={res.severity:.2f}, traces={t.trace_count})"
            )
            lines.append(
                f"- **Routing:** models=`{list(t.models)}` | cost=`${t.total_cost_usd:.5f}` | cache_hit=`{t.cache_hit_pct:.1f}%` | errors=`{t.error_count}`"
            )
            lines.append(
                f"- **Scores:** completed=`{comp:.2f}` | regret=`{reg}` | delegation=`{deleg:.2f}/5` | "
                f"tool_eff=`{tool:.2f}/5` | memory=`{mhelp}`"
            )
            ev_quotes: list[str] = []
            for sname in SCORE_NAMES:
                for quote in res.rubrics[sname].evidence_quotes:
                    ev_quotes.append(f"[{sname}] {quote}")
                    if len(ev_quotes) >= 3:
                        break
                if len(ev_quotes) >= 3:
                    break
            if ev_quotes:
                lines.append("- **Evidence Excerpts:**")
                for q in ev_quotes:
                    lines.append(f"  - {q}")
            lines.append("- **Tuning Hints:**")
            for hint in res.tuning_hints:
                lines.append(f"  - {hint}")
            lines.append("")

    if hindsight_trace_results or hindsight_traces_skipped or hindsight_traces_failed:
        lines.extend(
            _render_hindsight_audit_section(
                hindsight_trace_results,
                skipped_count=hindsight_traces_skipped,
                failed_count=hindsight_traces_failed,
            )
        )

    return "\n".join(lines).rstrip()


def _load_alert_smtp_module(helper_path: Path = DEFAULT_ALERT_SMTP_PATH) -> Any:
    if not helper_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("alert_smtp", helper_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive importlib check
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_digest_email(
    *,
    subject: str,
    text_body: str,
    to_addr: str = DEFAULT_ALERT_EMAIL_TO,
    from_addr: str = DEFAULT_ALERT_EMAIL_FROM,
) -> EmailMessage:
    """Build a plain-text + escaped-HTML digest EmailMessage."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg.set_content(text_body)
    escaped = html.escape(text_body)
    msg.add_alternative(f"<html><body><pre>{escaped}</pre></body></html>", subtype="html")
    return msg


def send_digest_email(
    *,
    subject: str,
    text_body: str,
    to_addr: str = DEFAULT_ALERT_EMAIL_TO,
    from_addr: str = DEFAULT_ALERT_EMAIL_FROM,
    helper_path: Path = DEFAULT_ALERT_SMTP_PATH,
) -> str:
    """Send the daily trajectory digest email via host ``alert_smtp`` helper."""
    helper = _load_alert_smtp_module(helper_path)
    if helper is None:
        raise RuntimeError(f"alert_smtp helper not found at {helper_path}")
    msg = build_digest_email(subject=subject, text_body=text_body, to_addr=to_addr, from_addr=from_addr)
    smtp_host = os.environ.get("SMTP_HOST", "smtp.free.fr")
    smtp_port = int(os.environ.get("SMTP_PORT", "25"))
    return str(helper.send_alert(msg, smtp_host, smtp_port, 30))


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate recent Langfuse agent trajectories with OpenRouter langchain/raven-1."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate trajectories and print digest without writing scores to Langfuse, updating state, or sending email.",
    )
    parser.add_argument("--hours", type=float, default=24.0, help="Lookback window in hours (default: 24).")
    parser.add_argument("--limit", type=int, default=50, help="Maximum unscored sessions to evaluate (default: 50).")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=120_000,
        help="Maximum serialized trajectory characters per Raven-1 request (default: 120000).",
    )
    parser.add_argument(
        "--model",
        default="auto",
        help="OpenRouter decision model (default: auto -> langchain/raven-1:free through 2026-12-31, then langchain/raven-1).",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=DEFAULT_SAMPLE_RATE,
        help=(
            f"Stratified sampling rate for routine local sessions in [0.0, 1.0] (default: {DEFAULT_SAMPLE_RATE:.2f}); "
            "error sessions and cloud-spend sessions are always evaluated at 1.0; pass 1.0 for full on-demand sweeps."
        ),
    )
    parser.add_argument(
        "--hindsight-model",
        default=DEFAULT_HINDSIGHT_MODEL,
        help=(
            f"ZDR evaluator model for <{DEFAULT_HINDSIGHT_SHORT_TRACE_TOKEN_LIMIT}-token Hindsight traces "
            f"(default: {DEFAULT_HINDSIGHT_MODEL}; pass 'auto' to always use --model)."
        ),
    )
    parser.add_argument(
        "--notify-email",
        action="store_true",
        help="Email the daily digest via host alert_smtp (skipped in --dry-run).",
    )
    parser.add_argument(
        "--alert-to",
        default=DEFAULT_ALERT_EMAIL_TO,
        help=f"Recipient email for --notify-email (default: {DEFAULT_ALERT_EMAIL_TO}).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report instead of Markdown.")
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help=f"Path to scored-session state JSON (default: {DEFAULT_STATE_FILE}).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help=f"Path to .env file with Langfuse and OpenRouter keys (default: {DEFAULT_ENV_FILE}).",
    )
    parser.add_argument("--base-url", default=None, help="Langfuse base URL override (default: from .env / port 3001).")
    parser.add_argument(
        "--quota-log",
        type=Path,
        default=DEFAULT_QUOTA_LOG,
        help=f"Optional Google AI Ultra quota JSONL log (default: {DEFAULT_QUOTA_LOG}).",
    )
    parser.add_argument(
        "--hindsight-url",
        default=DEFAULT_HINDSIGHT_URL,
        help=f"Optional Hindsight API base URL for bank health summary; pass '' to disable (default: {DEFAULT_HINDSIGHT_URL}).",
    )
    parser.add_argument(
        "--hindsight-bank",
        default=DEFAULT_HINDSIGHT_BANK,
        help=f"Hindsight memory bank ID to inspect (default: {DEFAULT_HINDSIGHT_BANK}).",
    )
    parser.add_argument(
        "--no-hindsight-trace-eval",
        action="store_true",
        help="Disable Raven-1 evaluation of native Hindsight internal LLM traces.",
    )
    parser.add_argument(
        "--hindsight-trace-limit",
        type=int,
        default=20,
        help="Maximum unscored native Hindsight LLM traces to evaluate per run (default: 20).",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=None,
        help="Minimum seconds between OpenRouter Raven-1 requests (default: 1.0s for :free models, 0.0s for paid).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional file path to also write the rendered report."
    )
    return parser


def _result_to_dict(res: SessionEvalResult) -> dict[str, Any]:
    return {
        "session_id": res.telemetry.session_id,
        "representative_trace_id": res.telemetry.representative_trace_id,
        "user_id": res.telemetry.user_id,
        "trace_count": res.telemetry.trace_count,
        "models": list(res.telemetry.models),
        "routes": list(res.telemetry.routes),
        "error_count": res.telemetry.error_count,
        "prompt_tokens": res.telemetry.prompt_tokens,
        "cached_tokens": res.telemetry.cached_tokens,
        "completion_tokens": res.telemetry.completion_tokens,
        "cache_hit_pct": res.telemetry.cache_hit_pct,
        "total_cost_usd": res.telemetry.total_cost_usd,
        "evaluator_model": res.model,
        "raven_input_tokens": res.input_tokens,
        "raven_cost_usd": res.cost_usd,
        "severity": res.severity,
        "tuning_hints": list(res.tuning_hints),
        "scores_written": res.scores_written,
        "rubrics": {
            name: {
                "value": rub.value,
                "data_type": rub.data_type,
                "confidence": rub.confidence,
                "probabilities": rub.probabilities,
                "evidence_quotes": list(rub.evidence_quotes),
            }
            for name, rub in res.rubrics.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.hours <= 0:
        parser.error("--hours must be positive")
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if not (0.0 <= args.sample_rate <= 1.0):
        parser.error("--sample-rate must be between 0.0 and 1.0")

    env_vars = load_env_file(args.env_file) if args.env_file.exists() else {}
    openrouter_key = _env_get(env_vars, "OPENROUTER_API_KEY")
    if not openrouter_key:
        print("Error: OPENROUTER_API_KEY is required in environment or --env-file.", file=sys.stderr)
        return 2

    try:
        read_auth, write_auth = resolve_langfuse_auth(env_vars, dry_run=args.dry_run)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    base_url = resolve_langfuse_base_url(env_vars, args.base_url)
    model = resolve_raven_model(args.model)
    min_interval_s = resolve_min_interval_s(model, args.min_interval)
    last_raven_call_mono: float | None = None

    def _pace_raven_call() -> None:
        nonlocal last_raven_call_mono
        now_mono = time.monotonic()
        if min_interval_s > 0.0 and last_raven_call_mono is not None:
            wait_s = min_interval_s - (now_mono - last_raven_call_mono)
            if wait_s > 0.0:
                time.sleep(wait_s)
        last_raven_call_mono = time.monotonic()

    from_dt = datetime.now(UTC) - timedelta(hours=args.hours)
    from_timestamp = from_dt.isoformat().replace("+00:00", "Z")

    state = load_scorer_state(args.state_file)
    scored_sessions: dict[str, Any] = dict(state.get("scored_sessions", {}))
    scored_hindsight_traces: dict[str, Any] = dict(state.get("scored_hindsight_traces", {}))

    traces = fetch_recent_traces(base_url, read_auth, from_timestamp=from_timestamp)
    already_scored_traces = fetch_scored_trace_ids(base_url, read_auth, from_timestamp=from_timestamp)
    sessions = group_traces_by_session(traces)

    results: list[SessionEvalResult] = []
    skipped_count = 0
    sampled_out_count = 0
    failed_count = 0

    for session_id, session_traces in sessions:
        if len(results) >= args.limit:
            break
        if (
            session_id in scored_sessions
            or any(str(t.get("id") or "") in already_scored_traces for t in session_traces)
            or probe_skip_reason_from_summary(session_id, session_traces) is not None
        ):
            skipped_count += 1
            continue

        try:
            details = [fetch_trace_detail(base_url, read_auth, str(t["id"])) for t in session_traces]
            if any(trace_has_score(d, PRIMARY_SCORE_NAME) for d in details):
                skipped_count += 1
                continue
            telemetry, trajectory = reconstruct_session_trajectory(session_id, details, max_chars=args.max_chars)
            if probe_skip_reason(session_id, details, trajectory) is not None:
                skipped_count += 1
                continue
            include_session, _sample_reason = should_sample_session(telemetry, sample_rate=args.sample_rate)
            if not include_session:
                sampled_out_count += 1
                continue
            _pace_raven_call()
            raw_resp = evaluate_trajectory_raven(trajectory, api_key=openrouter_key, model=model)
            eval_res = parse_raven_response(raw_resp, telemetry, model=model)
            written = 0
            if not args.dry_run and write_auth is not None:
                written = post_langfuse_scores(base_url, write_auth, eval_res)
                scored_sessions[session_id] = {
                    "trace_id": telemetry.representative_trace_id,
                    "model": eval_res.model,
                    "scored_at": datetime.now(UTC).isoformat(),
                }
            results.append(
                SessionEvalResult(
                    telemetry=eval_res.telemetry,
                    model=eval_res.model,
                    rubrics=eval_res.rubrics,
                    input_tokens=eval_res.input_tokens,
                    cost_usd=eval_res.cost_usd,
                    severity=eval_res.severity,
                    tuning_hints=eval_res.tuning_hints,
                    scores_written=written,
                )
            )
        except Exception as exc:
            failed_count += 1
            print(f"Warning: failed to evaluate session {session_id}: {type(exc).__name__}: {exc}", file=sys.stderr)

    hindsight_trace_results: list[HindsightTraceEvalResult] = []
    hindsight_traces_skipped = 0
    hindsight_traces_failed = 0
    if not args.no_hindsight_trace_eval and args.hindsight_url.strip():
        hs_items = fetch_hindsight_llm_traces(
            args.hindsight_url,
            bank=args.hindsight_bank,
            limit=max(args.hindsight_trace_limit * 2, 20),
            from_dt=from_dt,
        )
        for item in hs_items:
            if len(hindsight_trace_results) >= args.hindsight_trace_limit:
                break
            trace_id = str(item["id"])
            if trace_id in scored_hindsight_traces:
                hindsight_traces_skipped += 1
                continue
            try:
                hs_msgs = build_hindsight_trace_messages(item, max_chars=args.max_chars)
                hs_eval_model, hs_use_zdr = select_hindsight_evaluator_model(
                    hs_msgs,
                    hindsight_model=args.hindsight_model,
                    raven_model=model,
                )
                _pace_raven_call()
                raw_hs = evaluate_trajectory_raven(
                    hs_msgs,
                    api_key=openrouter_key,
                    model=hs_eval_model,
                    questions=HINDSIGHT_RAVEN_QUESTIONS,
                    zdr=hs_use_zdr,
                )
                hs_res = parse_hindsight_raven_response(raw_hs, item, model=hs_eval_model)
                hs_written = 0
                if not args.dry_run and write_auth is not None:
                    hs_written = post_hindsight_langfuse_scores(
                        base_url,
                        write_auth,
                        hs_res,
                        bank=args.hindsight_bank,
                    )
                    scored_hindsight_traces[trace_id] = {
                        "operation": hs_res.operation,
                        "scope": hs_res.scope,
                        "model": hs_res.evaluator_model,
                        "scored_at": datetime.now(UTC).isoformat(),
                    }
                hindsight_trace_results.append(replace(hs_res, scores_written=hs_written))
            except Exception as exc:
                hindsight_traces_failed += 1
                print(
                    f"Warning: failed to evaluate Hindsight trace {trace_id}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )

    if not args.dry_run and (results or hindsight_trace_results):
        save_scorer_state(
            args.state_file,
            {
                "updated_at": datetime.now(UTC).isoformat(),
                "scored_sessions": scored_sessions,
                "scored_hindsight_traces": scored_hindsight_traces,
            },
        )

    quota_summary = load_quota_summary(args.quota_log, hours=args.hours)
    hindsight_summary = fetch_hindsight_summary(args.hindsight_url, bank=args.hindsight_bank)
    markdown_report = render_digest_markdown(
        results,
        model=model,
        hours=args.hours,
        skipped_count=skipped_count,
        failed_count=failed_count,
        dry_run=args.dry_run,
        sample_rate=args.sample_rate,
        sampled_out_count=sampled_out_count,
        quota_summary=quota_summary,
        hindsight_summary=hindsight_summary,
        hindsight_trace_results=hindsight_trace_results,
        hindsight_traces_skipped=hindsight_traces_skipped,
        hindsight_traces_failed=hindsight_traces_failed,
    )

    emailed = False
    if args.notify_email and not args.dry_run:
        summary = summarize_eval_results(results)
        host = socket.gethostname()
        regret = summary["routing_regret_counts"]
        subject = (
            f"[{host}] Raven-1 Trajectory Digest: {summary['sessions_scored']} scored | "
            f"complete {summary['completion_rate_pct']:.0f}% | "
            f"regret under={regret['under_routed_should_escalate']} over={regret['over_routed_local_suffices']}"
        )
        send_digest_email(subject=subject, text_body=markdown_report, to_addr=args.alert_to)
        emailed = True

    if args.as_json:
        json_payload: dict[str, Any] = {
            "model": model,
            "hindsight_model": args.hindsight_model,
            "sample_rate": args.sample_rate,
            "hours": args.hours,
            "dry_run": args.dry_run,
            "skipped_count": skipped_count,
            "sampled_out_count": sampled_out_count,
            "failed_count": failed_count,
            "emailed": emailed,
            "summary": summarize_eval_results(results),
            "sessions": [_result_to_dict(r) for r in results],
        }
        if quota_summary is not None:
            json_payload["google_ultra_quota"] = quota_summary
        if hindsight_summary is not None:
            json_payload["hindsight_memory"] = hindsight_summary
        if hindsight_trace_results or hindsight_traces_skipped or hindsight_traces_failed:
            json_payload["hindsight_trace_audit"] = {
                "skipped_count": hindsight_traces_skipped,
                "failed_count": hindsight_traces_failed,
                "summary": summarize_hindsight_eval_results(hindsight_trace_results),
                "traces": [_hindsight_result_to_dict(r) for r in hindsight_trace_results],
            }
        output_text = json.dumps(json_payload, indent=2)
    else:
        output_text = markdown_report

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text + "\n", encoding="utf-8")

    print(output_text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
