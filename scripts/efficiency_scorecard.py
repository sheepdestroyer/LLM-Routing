#!/usr/bin/env python3
"""Read-only Langfuse efficiency scorecard CLI for LLM-Routing.

Queries ``GET /api/public/v2/observations`` using ``LANGFUSE_READ_PUBLIC_KEY`` /
``LANGFUSE_READ_SECRET_KEY`` (via ``scripts/langfuse_read_auth.py``) and reports
core reliability, prompt-cache, LAN-offload, cost, and latency KPIs grouped by
``session_id``, ``user_id``, and ``model``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

try:
    from langfuse_read_auth import load_env_file, trace_reader_auth
except ImportError:  # pragma: no cover - invoked as `python -m scripts.efficiency_scorecard`
    from scripts.langfuse_read_auth import load_env_file, trace_reader_auth

LOCAL_MODEL_PREFIXES = ("local-", "x570-", "gx10-")
GATEWAY_OBSERVATION_NAMES = frozenset({"litellm_request", "litellm-acompletion"})
LITELLM_INTERNAL_OBSERVATION_NAMES = frozenset({"raw_gen_ai_request"})
SUBSCRIPTION_INCLUDED_PROVIDERS = frozenset({"google-ai-ultra", "antigravity"})
VALID_SOURCES: tuple[str, ...] = ("gateway", "agent", "all")
DEFAULT_QUOTA_LOG = Path.home() / ".local" / "state" / "google-ultra-quota" / "quota.jsonl"


def resolve_env_path(explicit: Path | None = None) -> Path:
    """Resolve the .env file holding Langfuse credentials without touching secrets."""
    if explicit is not None:
        return explicit
    repo_env = Path(__file__).resolve().parent.parent / ".env"
    if repo_env.exists():
        return repo_env
    return Path.home() / "prod" / "LLM-Routing" / ".env"


def resolve_base_url(env_path: Path, explicit: str | None = None) -> str:
    """Resolve the Langfuse HTTP base URL from CLI flag, environment, or .env."""
    if explicit:
        return explicit.rstrip("/")
    env_vars = load_env_file(env_path) if env_path.exists() else {}
    host = os.environ.get("LANGFUSE_HOST") or env_vars.get("LANGFUSE_HOST")
    if host:
        return host.rstrip("/")
    port = os.environ.get("LANGFUSE_WEB_PORT") or env_vars.get("LANGFUSE_WEB_PORT") or "3001"
    return f"http://127.0.0.1:{port}"


def is_local_model(model_name: str | None) -> bool:
    """Return True when a model name belongs to a LAN-hosted inference endpoint."""
    if not model_name:
        return False
    bare = model_name.strip().lower()
    if bare.startswith("openai/"):
        bare = bare[len("openai/") :]
    return bare.startswith(LOCAL_MODEL_PREFIXES)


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


def _parse_iso_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def extract_latency_ms(obs: Mapping[str, Any]) -> float | None:
    """Return observation latency in milliseconds from `latency` (seconds) or timestamps."""
    latency_s = _as_float(obs.get("latency"))
    if latency_s is not None and latency_s >= 0.0:
        return latency_s * 1000.0
    start_dt = _parse_iso_dt(obs.get("startTime"))
    end_dt = _parse_iso_dt(obs.get("endTime"))
    if start_dt is not None and end_dt is not None:
        return max(0.0, (end_dt - start_dt).total_seconds() * 1000.0)
    return None


def classify_observation_source(obs: Mapping[str, Any]) -> str:
    """Classify an observation as 'gateway', 'litellm_internal', or 'agent'."""
    name = str(obs.get("name") or "").strip().lower()
    if name in GATEWAY_OBSERVATION_NAMES:
        return "gateway"
    if name in LITELLM_INTERNAL_OBSERVATION_NAMES or name.startswith(("litellm_", "litellm-")):
        return "litellm_internal"
    return "agent"


def split_observations_by_source(
    observations: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], int]:
    """Partition observations into (gateway, agent, excluded_internal_count)."""
    gateway_obs: list[Mapping[str, Any]] = []
    agent_obs: list[Mapping[str, Any]] = []
    excluded_internal = 0
    for obs in observations:
        src = classify_observation_source(obs)
        if src == "gateway":
            gateway_obs.append(obs)
        elif src == "agent":
            agent_obs.append(obs)
        else:
            excluded_internal += 1
    return gateway_obs, agent_obs, excluded_internal


def extract_reasoning_tokens(obs: Mapping[str, Any]) -> int:
    """Return reasoning/thinking output tokens reported in usageDetails."""
    usage = obs.get("usageDetails")
    usage_map: Mapping[str, Any] = usage if isinstance(usage, Mapping) else {}
    return _as_int(usage_map.get("output_reasoning_tokens") or usage_map.get("reasoning_tokens"))


def extract_token_counts(obs: Mapping[str, Any]) -> tuple[int, int, int]:
    """Return (prompt_tokens, cached_tokens, completion_tokens) for an observation."""
    usage = obs.get("usageDetails")
    usage_map: Mapping[str, Any] = usage if isinstance(usage, Mapping) else {}

    cached = _as_int(
        usage_map.get("cache_read_input_tokens")
        or usage_map.get("input_cached_tokens")
        or usage_map.get("input_cache_read")
        or usage_map.get("cached_tokens")
    )
    cache_create = _as_int(usage_map.get("cache_creation_input_tokens") or usage_map.get("input_cache_creation"))
    raw_input = _as_int(usage_map.get("input") if "input" in usage_map else obs.get("inputUsage"))
    raw_output = _as_int(usage_map.get("output") if "output" in usage_map else obs.get("outputUsage"))
    reasoning_out = extract_reasoning_tokens(obs)
    raw_total = _as_int(usage_map.get("total") if "total" in usage_map else obs.get("totalUsage"))

    if raw_total > 0 and raw_input + raw_output == raw_total and cached <= raw_input:
        prompt_tokens = raw_input
        completion_tokens = raw_output
    else:
        prompt_tokens = raw_input + cached + cache_create
        completion_tokens = raw_output + reasoning_out
    return prompt_tokens, cached, completion_tokens


def extract_cost_usd(obs: Mapping[str, Any]) -> float:
    """Return total USD cost for an observation."""
    for key in ("totalCost", "calculatedTotalCost"):
        val = _as_float(obs.get(key))
        if val is not None:
            return max(0.0, val)
    cost_details = obs.get("costDetails")
    if isinstance(cost_details, Mapping):
        val = _as_float(cost_details.get("total"))
        if val is not None:
            return max(0.0, val)
    return 0.0


def is_subscription_included(obs: Mapping[str, Any]) -> bool:
    """Return True when an observation is covered by a flat subscription (e.g. Google AI Ultra).

    Real metered OpenRouter calls (such as ``google/gemini-4-*`` or any call carrying
    ``openrouter_billed_cost_usd`` or an explicit non-subscription provider) return False.
    """
    raw_md = obs.get("metadata")
    md: Mapping[str, Any] = raw_md if isinstance(raw_md, Mapping) else {}
    raw_mp = obs.get("modelParameters")
    mp: Mapping[str, Any] = raw_mp if isinstance(raw_mp, Mapping) else {}

    provider = str(md.get("provider") or mp.get("provider") or "").strip().lower()
    if provider in SUBSCRIPTION_INCLUDED_PROVIDERS:
        return True
    if provider:
        return False

    if _as_float(md.get("openrouter_billed_cost_usd")) is not None:
        return False

    if classify_observation_source(obs) != "agent":
        return False

    env = str(obs.get("environment") or "").strip().lower()
    if env != "production":
        return False

    model_name = str(obs.get("providedModelName") or obs.get("model") or "").strip().lower()
    return model_name.startswith("gemini-4-") and "/" not in model_name


def extract_cost_breakdown(obs: Mapping[str, Any]) -> tuple[float, float]:
    """Return ``(billed_cost_usd, synthetic_cost_usd)`` separating metered vs subscription estimates."""
    reported = extract_cost_usd(obs)
    if is_subscription_included(obs):
        return 0.0, reported
    return reported, 0.0


def load_quota_summary(
    quota_log: Path,
    *,
    hours: float,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Summarize Google AI Ultra quota snapshots from a JSONL log over the last ``hours``."""
    if not quota_log.exists():
        return None

    snapshots: list[tuple[datetime, float, str | None, str | None]] = []
    for raw_line in quota_log.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, Mapping) or item.get("ok") is False:
            continue
        ts_dt = _parse_iso_dt(item.get("ts"))
        used = _as_float(item.get("used_pct"))
        if ts_dt is None or used is None:
            continue
        reset_raw = item.get("reset_at")
        reset_at = reset_raw.strip() if isinstance(reset_raw, str) and reset_raw.strip() else None
        plan_raw = item.get("plan")
        plan = plan_raw.strip() if isinstance(plan_raw, str) and plan_raw.strip() else None
        snapshots.append((ts_dt, round(used, 2), reset_at, plan))

    if not snapshots:
        return None

    snapshots.sort(key=lambda row: row[0])
    latest = snapshots[-1]
    cutoff = (now_utc or datetime.now(UTC)) - timedelta(hours=hours)
    in_window = [row for row in snapshots if row[0] >= cutoff]
    before_window = [row for row in snapshots if row[0] < cutoff]

    if in_window:
        baseline = before_window[-1] if before_window else in_window[0]
        delta_pct: float | None = round(in_window[-1][1] - baseline[1], 2)
    else:
        delta_pct = None

    return {
        "current_used_pct": latest[1],
        "delta_pct": delta_pct,
        "reset_at": latest[2],
        "plan": latest[3],
        "samples": len(in_window),
        "latest_ts": latest[0].isoformat(),
        "window_hours": hours,
    }


def percentile_ms(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on sorted latency values (ms)."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_values[lo], 2)
    frac = rank - lo
    interp = sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac
    return round(interp, 2)


def compute_kpis(observations: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate the core reliability, cache, reasoning, local-share, cost, and latency KPIs."""
    total_calls = 0
    error_calls = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    local_tokens = 0
    billed_cost_usd = 0.0
    synthetic_cost_usd = 0.0
    latencies: list[float] = []

    for obs in observations:
        total_calls += 1
        if str(obs.get("level") or "").upper() == "ERROR":
            error_calls += 1
        p_tok, c_tok, out_tok = extract_token_counts(obs)
        prompt_tokens += p_tok
        cached_tokens += c_tok
        completion_tokens += out_tok
        reasoning_tokens += extract_reasoning_tokens(obs)
        if is_local_model(obs.get("model")):
            local_tokens += p_tok + out_tok
        billed, synthetic = extract_cost_breakdown(obs)
        billed_cost_usd += billed
        synthetic_cost_usd += synthetic
        lat_ms = extract_latency_ms(obs)
        if lat_ms is not None:
            latencies.append(lat_ms)

    latencies.sort()
    total_tokens = prompt_tokens + completion_tokens
    rounded_billed = round(billed_cost_usd, 6)
    return {
        "total_calls": total_calls,
        "error_calls": error_calls,
        "error_rate": round(error_calls / total_calls, 4) if total_calls > 0 else 0.0,
        "error_rate_pct": round(error_calls / total_calls * 100.0, 2) if total_calls > 0 else 0.0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_ratio_pct": round(cached_tokens / prompt_tokens * 100.0, 2) if prompt_tokens > 0 else 0.0,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_share_pct": round(reasoning_tokens / completion_tokens * 100.0, 2) if completion_tokens > 0 else 0.0,
        "local_tokens": local_tokens,
        "local_token_share_pct": round(local_tokens / total_tokens * 100.0, 2) if total_tokens > 0 else 0.0,
        "billed_cost_usd": rounded_billed,
        "synthetic_cost_usd": round(synthetic_cost_usd, 6),
        "total_cost_usd": rounded_billed,
        "latency_p50_ms": percentile_ms(latencies, 50.0),
        "latency_p95_ms": percentile_ms(latencies, 95.0),
    }


def _group_kpis(observations: Sequence[Mapping[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[Mapping[str, Any]]] = {}
    for obs in observations:
        raw_key = obs.get(field)
        key = str(raw_key).strip() if raw_key else "unknown"
        buckets.setdefault(key, []).append(obs)
    return {k: compute_kpis(v) for k, v in sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0]))}


def _build_single_scorecard(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build KPIs grouped by session_id, user_id, and model for one observation scope."""
    return {
        "summary": compute_kpis(observations),
        "by_session_id": _group_kpis(observations, "sessionId"),
        "by_user_id": _group_kpis(observations, "userId"),
        "by_model": _group_kpis(observations, "model"),
    }


def build_scorecard(observations: Sequence[Mapping[str, Any]], *, source: str = "gateway") -> dict[str, Any]:
    """Build the efficiency scorecard scoped to gateway, agent, or separate all-source breakdown."""
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source {source!r}; expected one of {VALID_SOURCES}")
    gateway_obs, agent_obs, excluded_internal = split_observations_by_source(observations)
    source_counts = {
        "fetched": len(observations),
        "gateway": len(gateway_obs),
        "agent": len(agent_obs),
        "excluded_internal": excluded_internal,
    }
    if source == "all":
        return {
            "source": "all",
            "source_counts": source_counts,
            "by_source": {
                "gateway": _build_single_scorecard(gateway_obs),
                "agent": _build_single_scorecard(agent_obs),
            },
        }
    selected = gateway_obs if source == "gateway" else agent_obs
    return {
        "source": source,
        "source_counts": {**source_counts, "included": len(selected)},
        **_build_single_scorecard(selected),
    }


def fetch_openrouter_billed_costs(
    *,
    base_url: str,
    auth_b64: str,
    from_timestamp: str,
    limit: int = 200,
    max_pages: int = 20,
) -> dict[str, tuple[float, str | None]]:
    """Fetch ``openrouter_billed_cost_usd`` Langfuse scores keyed by ``traceId`` (fail-open).

    Returns ``{trace_id: (billed_cost_usd, served_model_or_none)}`` so zero-cost LiteLLM
    observations on OpenRouter auto/streaming routes reflect exact billed OpenRouter spend.
    """
    cost_by_trace: dict[str, tuple[float, str | None]] = {}
    bounded_limit = max(1, min(100, limit))
    cursor: str | None = None
    try:
        for _page in range(max_pages):
            params: dict[str, str] = {
                "name": "openrouter_billed_cost_usd",
                "fromTimestamp": from_timestamp,
                "fields": "details,subject",
                "limit": str(bounded_limit),
            }
            if cursor:
                params["cursor"] = cursor
            url = f"{base_url.rstrip('/')}/api/public/v3/scores?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth_b64}"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            items = payload.get("data") or []
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                subject = item.get("subject")
                trace_id = ""
                if isinstance(subject, Mapping):
                    candidate = subject.get("id") if subject.get("kind") == "trace" else subject.get("traceId")
                    if candidate:
                        trace_id = str(candidate)
                if not trace_id:
                    trace_id = str(item.get("traceId") or "").strip()
                val = _as_float(item.get("value"))
                if not trace_id or val is None or val <= 0.0:
                    continue
                md = item.get("metadata")
                served: str | None = None
                if isinstance(md, Mapping):
                    raw_served = md.get("openrouter_served_model")
                    if isinstance(raw_served, str) and raw_served.strip():
                        served = raw_served.strip()
                prev_cost, prev_served = cost_by_trace.get(trace_id, (0.0, None))
                cost_by_trace[trace_id] = (max(prev_cost, val), served or prev_served)
            meta = payload.get("meta") or {}
            next_cursor = meta.get("cursor") if isinstance(meta, Mapping) else None
            if not next_cursor:
                break
            cursor = str(next_cursor)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return cost_by_trace
    return cost_by_trace


def enrich_observations_with_openrouter_costs(
    observations: Sequence[Mapping[str, Any]],
    cost_by_trace: Mapping[str, tuple[float, str | None]],
) -> list[dict[str, Any]]:
    """Attach exact ``openrouter_billed_cost_usd`` trace scores onto matching zero-cost observations."""
    if not cost_by_trace:
        return [dict(obs) for obs in observations]
    attributed: set[tuple[str, str]] = set()
    enriched: list[dict[str, Any]] = []
    for raw_obs in observations:
        obs = dict(raw_obs)
        trace_id = str(obs.get("traceId") or "").strip()
        if trace_id and trace_id in cost_by_trace and extract_cost_usd(obs) <= 0.0:
            src_bucket = classify_observation_source(obs)
            bucket_key = (trace_id, src_bucket)
            if bucket_key not in attributed:
                cost_usd, served_model = cost_by_trace[trace_id]
                obs["totalCost"] = cost_usd
                md = dict(obs.get("metadata") or {}) if isinstance(obs.get("metadata"), Mapping) else {}
                md["openrouter_billed_cost_usd"] = cost_usd
                if served_model:
                    md.setdefault("openrouter_served_model", served_model)
                obs["metadata"] = md
                attributed.add(bucket_key)
        enriched.append(obs)
    return enriched


def fetch_observations(
    *,
    base_url: str,
    auth_b64: str,
    from_start_time: str,
    user_id: str | None = None,
    session_id: str | None = None,
    limit: int = 200,
    max_pages: int = 20,
) -> list[dict[str, Any]]:
    """Fetch paginated GENERATION observations from Langfuse /api/public/v2/observations."""
    collected: list[dict[str, Any]] = []
    cursor: str | None = None
    bounded_limit = max(1, min(1000, limit))

    for _ in range(max_pages):
        params: dict[str, str] = {
            "fields": "core,basic,model,usage,metadata",
            "type": "GENERATION",
            "fromStartTime": from_start_time,
            "limit": str(bounded_limit),
        }
        if user_id:
            params["userId"] = user_id
        if session_id:
            params["sessionId"] = session_id
        if cursor:
            params["cursor"] = cursor

        url = f"{base_url.rstrip('/')}/api/public/v2/observations?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth_b64}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        page_items = payload.get("data") or []
        for item in page_items:
            if isinstance(item, dict):
                collected.append(item)

        meta = payload.get("meta") or {}
        cursor = meta.get("cursor") if isinstance(meta, dict) else None
        if not cursor or not page_items:
            break
    return collected


def _format_usd(amount: float) -> str:
    return "$0.00" if amount == 0.0 else f"${amount:.4f}"


def format_quota_summary_lines(quota: Mapping[str, Any]) -> list[str]:
    """Render a compact Google AI Ultra Quota block for Markdown/text reports."""
    delta = quota.get("delta_pct")
    delta_str = "n/a" if delta is None else f"{float(delta):+.2f}%"
    window_h = float(quota.get("window_hours") or 0.0)
    reset_at = quota.get("reset_at") or "unknown"
    return [
        "\nGoogle AI Ultra Quota:",
        (
            f"  Used: {float(quota['current_used_pct']):.2f}% "
            f"(delta={delta_str} over {window_h:g}h, samples={int(quota.get('samples') or 0)}) | "
            f"Resets: {reset_at}"
        ),
    ]


def _format_scorecard_section(scorecard: Mapping[str, Any]) -> list[str]:
    """Render KPI lines and grouped Markdown tables for a single source scorecard."""
    s = scorecard["summary"]
    billed = float(s.get("billed_cost_usd", s.get("total_cost_usd", 0.0)))
    synthetic = float(s.get("synthetic_cost_usd", 0.0))
    lines = [
        f"  Calls: {s['total_calls']} (errors={s['error_calls']}, error_rate={s['error_rate_pct']}%)",
        (
            f"  Tokens: prompt={s['prompt_tokens']} cached={s['cached_tokens']} "
            f"(cache_hit={s['cache_hit_ratio_pct']}%) completion={s['completion_tokens']} "
            f"reasoning={s['reasoning_tokens']} (reasoning_share={s['reasoning_share_pct']}%)"
        ),
        (
            f"  Local share: {s['local_token_share_pct']}% ({s['local_tokens']} tokens) | "
            f"Billed USD: {_format_usd(billed)} | Est. API Val: {_format_usd(synthetic)}"
        ),
        f"  Latency: p50={s['latency_p50_ms']}ms p95={s['latency_p95_ms']}ms",
    ]
    for section, title, col_name in (
        ("by_model", "By Model", "Model"),
        ("by_user_id", "By User", "User"),
        ("by_session_id", "By Session", "Session"),
    ):
        groups = scorecard.get(section) or {}
        if groups:
            lines.append(f"\n{title}:")
            lines.append(
                f"| {col_name} | Calls | Err% | Cache% | Reasoning | Local% | Billed USD | Est. API Val | p50 | p95 |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for key, kpis in groups.items():
                k_billed = float(kpis.get("billed_cost_usd", kpis.get("total_cost_usd", 0.0)))
                k_synth = float(kpis.get("synthetic_cost_usd", 0.0))
                lines.append(
                    f"| {key} | {kpis['total_calls']} | {kpis['error_rate_pct']}% | "
                    f"{kpis['cache_hit_ratio_pct']}% | "
                    f"{kpis['reasoning_tokens']} ({kpis['reasoning_share_pct']}%) | "
                    f"{kpis['local_token_share_pct']}% | "
                    f"{_format_usd(k_billed)} | {_format_usd(k_synth)} | "
                    f"{kpis['latency_p50_ms']}ms | {kpis['latency_p95_ms']}ms |"
                )
    return lines


def format_text_report(scorecard: Mapping[str, Any], *, hours: float) -> str:
    """Render a compact human-readable scorecard summary with explicit source scoping."""
    source = str(scorecard.get("source") or "gateway")
    counts = scorecard.get("source_counts") or {}
    if source == "all":
        lines = [
            f"LLM-Routing Efficiency Scorecard (last {hours:g}h | source=all, "
            f"gateway={counts.get('gateway', 0)} / agent={counts.get('agent', 0)}, separate breakdown)"
        ]
        by_source = scorecard.get("by_source") or {}
        for src_key in ("gateway", "agent"):
            if src_key in by_source:
                lines.append(f"\n[Source: {src_key}]")
                lines.extend(_format_scorecard_section(by_source[src_key]))
    else:
        included = counts.get("included", scorecard["summary"]["total_calls"])
        fetched = counts.get("fetched", included)
        lines = [f"LLM-Routing Efficiency Scorecard (last {hours:g}h | source={source}, included={included}/{fetched})"]
        lines.extend(_format_scorecard_section(scorecard))

    quota = scorecard.get("google_ultra_quota")
    if isinstance(quota, Mapping):
        lines.extend(format_quota_summary_lines(quota))
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for efficiency_scorecard.py."""
    parser = argparse.ArgumentParser(description="Compute Langfuse efficiency scorecard KPIs.")
    parser.add_argument("--hours", type=float, default=24.0, help="Lookback window in hours (default: 24)")
    parser.add_argument("--user-id", default=None, help="Filter observations by userId")
    parser.add_argument("--session-id", default=None, help="Filter observations by sessionId")
    parser.add_argument(
        "--source",
        choices=VALID_SOURCES,
        default="gateway",
        help="Observation source scope: gateway (default, litellm_request/litellm-acompletion), agent, or all",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Path to .env file with Langfuse credentials")
    parser.add_argument("--base-url", default=None, help="Langfuse base URL (default: from .env/LANGFUSE_WEB_PORT)")
    parser.add_argument("--limit", type=int, default=200, help="Page size for v2 observations API (1..1000)")
    parser.add_argument(
        "--quota-log",
        type=Path,
        default=DEFAULT_QUOTA_LOG,
        help=f"Optional Google AI Ultra quota JSONL log (default: {DEFAULT_QUOTA_LOG})",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON scorecard")
    args = parser.parse_args(argv)
    if args.hours <= 0:
        parser.error("--hours must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    env_path = resolve_env_path(args.env_file)
    auth_b64 = trace_reader_auth(env_path)
    base_url = resolve_base_url(env_path, args.base_url)
    from_dt = datetime.now(UTC) - timedelta(hours=args.hours)
    from_start_time = from_dt.isoformat().replace("+00:00", "Z")

    observations = fetch_observations(
        base_url=base_url,
        auth_b64=auth_b64,
        from_start_time=from_start_time,
        user_id=args.user_id,
        session_id=args.session_id,
        limit=args.limit,
    )
    or_costs = fetch_openrouter_billed_costs(
        base_url=base_url,
        auth_b64=auth_b64,
        from_timestamp=from_start_time,
    )
    observations = enrich_observations_with_openrouter_costs(observations, or_costs)
    scorecard: dict[str, Any] = {
        "window_hours": args.hours,
        "from_start_time": from_start_time,
        "filters": {"user_id": args.user_id, "session_id": args.session_id, "source": args.source},
        **build_scorecard(observations, source=args.source),
    }
    quota_summary = load_quota_summary(args.quota_log, hours=args.hours)
    if quota_summary is not None:
        scorecard["google_ultra_quota"] = quota_summary

    if args.json:
        print(json.dumps(scorecard, indent=2))
    else:
        print(format_text_report(scorecard, hours=args.hours))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
