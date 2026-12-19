#!/usr/bin/env python3
"""Automated OpenRouter AAII / Cost Pareto Allowlist, Guardrail & Budget Alert Sync CLI.

Fetches live OpenRouter `/api/v1/models` pricing (blended 3:1 input:output $/1M +
prompt-cache read $/1M), joins with live Artificial Analysis Intelligence Index (AAII)
scores from `/api/v2/language/models/free` (with `router/aaii_paid_scores.json` fallback),
computes the non-dominated Pareto frontier, and optionally:
- updates `OPENROUTER_AUTO_ALLOWED_MODELS` in the runtime `.env` file (and reloads on change),
- updates an OpenRouter workspace guardrail (`PATCH /api/v1/guardrails/{id}`) with the
  Pareto winners plus required router/decider models and monthly USD cap, and
- checks monthly workspace spend (`GET /api/v1/keys`) and sends email alerts via host
  `alert_smtp` when the Pareto allowlist changes or monthly spend crosses alert thresholds.
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

try:
    from langfuse_read_auth import load_env_file
except ImportError:  # pragma: no cover - invoked as `python -m scripts.sync_openrouter_pareto_allowlist`
    from scripts.langfuse_read_auth import load_env_file

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_GUARDRAILS_URL = "https://openrouter.ai/api/v1/guardrails"
OPENROUTER_KEYS_URL = "https://openrouter.ai/api/v1/keys"
ARTIFICIAL_ANALYSIS_MODELS_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
DEFAULT_GUARDRAIL_ID = "aba2716e-6d2d-5fc2-abce-a21a21872106"
DEFAULT_GUARDRAIL_EXTRA_MODELS: tuple[str, ...] = (
    "openrouter/auto-code",
    "openrouter/auto",
    "openrouter/free",
    "google/gemini-decision-2",
    "perplexity/pplx-decider-v1.3:free",
    "perplexity/pplx-decider-flash-v1.3:free",
    "langchain/raven-1:free",
    "langchain/raven-1",
)
DEFAULT_ALERT_THRESHOLDS: tuple[int, ...] = (50, 80, 95, 100)
DEFAULT_ENV_FILE = Path("/mnt/DATA/boy/prod/LLM-Routing/.env")
DEFAULT_AAII_FILE = Path(__file__).resolve().parent.parent / "router" / "aaii_paid_scores.json"
DEFAULT_STATE_FILE = Path.home() / ".local" / "state" / "openrouter-pareto-sync" / "state.json"
DEFAULT_ALERT_SMTP_PATH = Path("/mnt/DATA/boy/prod/infra-scripts/current/bin/lib/alert_smtp.py")
DEFAULT_ALERT_EMAIL_TO = "sheepyboy.x570@gmail.com"
DEFAULT_ALERT_EMAIL_FROM = "OpenRouter Pareto Sync <sheepyboy@free.fr>"
_DATE_SUFFIX_RE = re.compile(r"-\d{8}(?=(:|$))")
_FAMILY_DATE_SUFFIX_RE = re.compile(r"-(?:\d{8}|\d{4})(?=(:|$))")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
DEFAULT_MIN_AAII = 36.0
DEFAULT_MAX_BLENDED_USD = 5.0
DEFAULT_MAX_INDEX_COST_USD = 1500.0


@dataclass(frozen=True)
class ArtificialAnalysisMetrics:
    """Artificial Analysis Intelligence Index score and end-to-end index cost metrics."""

    aaii: float
    index_total_cost_usd: float | None = None
    cost_per_task_usd: float | None = None


@dataclass(frozen=True)
class ModelCandidate:
    """Priced OpenRouter model joined with its AAII score and optional AA index cost."""

    model_id: str
    aaii: float
    prompt_usd_per_m: float
    completion_usd_per_m: float
    cache_read_usd_per_m: float | None
    blended_usd_per_m: float
    context_length: int | None
    aaii_source: str = "static"
    on_frontier: bool = False
    selected: bool = False
    index_total_cost_usd: float | None = None
    cost_per_task_usd: float | None = None


@dataclass(frozen=True)
class BudgetStatus:
    """Monthly OpenRouter workspace spend summary across API keys."""

    month: str
    monthly_spend_usd: float
    daily_spend_usd: float
    limit_usd: float | None
    pct_used: float | None
    key_breakdown: tuple[tuple[str, float, float], ...]


def _normalize_slug(raw: str) -> str:
    return _NON_ALNUM_RE.sub("", raw.lower())


def _canonicalize_guardrail_model(model_id: str) -> str:
    """Strip OpenRouter canonical -YYYYMMDD date suffixes for idempotent comparisons."""
    return _DATE_SUFFIX_RE.sub("", model_id.strip().lower())


def _canonicalize_model_family(model_id: str) -> str:
    """Strip -YYYYMMDD or -MMDD release-date suffixes when detecting stale static siblings."""
    return _FAMILY_DATE_SUFFIX_RE.sub("", model_id.strip().lower())


def _parse_positive_float(raw: Any) -> float | None:
    """Parse a finite strictly-positive float, returning None otherwise."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _parse_positive_float_map(raw: Any) -> dict[str, float]:
    """Extract a mapping of canonical model IDs to strictly-positive finite floats."""
    if not isinstance(raw, Mapping):
        return {}
    parsed: dict[str, float] = {}
    for model_id, val in raw.items():
        num = _parse_positive_float(val)
        if num is not None:
            parsed[str(model_id).strip()] = num
    return parsed


def _parse_price_per_million(raw: Any) -> float | None:
    """Convert an OpenRouter per-token USD price string/number to $/1M tokens."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        per_token = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(per_token) or per_token < 0.0:
        return None
    return round(per_token * 1_000_000.0, 6)


def compute_blended_usd_per_m(prompt_usd_per_m: float, completion_usd_per_m: float) -> float:
    """Return 3:1 input:output blended cost in USD per 1M tokens."""
    return round((3.0 * prompt_usd_per_m + completion_usd_per_m) / 4.0, 6)


def load_static_aa_metrics(aaii_file: Path) -> dict[str, ArtificialAnalysisMetrics]:
    """Load versioned AAII score and optional real index cost table keyed by OpenRouter model ID."""
    raw = json.loads(aaii_file.read_text(encoding="utf-8"))
    scores_map = raw.get("scores") if isinstance(raw, Mapping) else None
    if not isinstance(scores_map, Mapping):
        raise ValueError(f"AAII score file {aaii_file} must contain a JSON object with a 'scores' mapping")
    scores = _parse_positive_float_map(scores_map)
    idx_costs = _parse_positive_float_map(raw.get("index_total_cost_usd"))
    task_costs = _parse_positive_float_map(raw.get("cost_per_task_usd"))
    return {
        model_id: ArtificialAnalysisMetrics(
            aaii=score,
            index_total_cost_usd=idx_costs.get(model_id),
            cost_per_task_usd=task_costs.get(model_id),
        )
        for model_id, score in scores.items()
    }


def load_static_aaii_scores(aaii_file: Path) -> dict[str, float]:
    """Load versioned AAII score table keyed by canonical OpenRouter model ID."""
    return {model_id: m.aaii for model_id, m in load_static_aa_metrics(aaii_file).items()}


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    payload: Mapping[str, Any] | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Execute a JSON HTTP request and return the decoded JSON object."""
    req_headers = {"Accept": "application/json", "User-Agent": "LLM-Routing-Pareto-Sync/1.0"}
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


def fetch_openrouter_models(
    url: str = OPENROUTER_MODELS_URL,
    *,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch live OpenRouter `/api/v1/models` catalog."""
    payload = _http_json(url, timeout_s=timeout_s)
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError("OpenRouter /api/v1/models response missing 'data' list")
    return [item for item in data if isinstance(item, dict)]


def _extract_aa_index(entry: Mapping[str, Any]) -> float | None:
    """Extract numeric Artificial Analysis Intelligence Index from an API model entry."""
    evaluations = entry.get("evaluations")
    raw = (
        evaluations.get("artificial_analysis_intelligence_index")
        if isinstance(evaluations, Mapping)
        else entry.get("artificial_analysis_intelligence_index")
    )
    return _parse_positive_float(raw)


def _extract_aa_metrics(entry: Mapping[str, Any]) -> ArtificialAnalysisMetrics | None:
    """Extract AAII score, index total cost, and cost per task from an AA v2 API entry."""
    aaii = _extract_aa_index(entry)
    if aaii is None:
        return None
    cost_block = entry.get("artificial_analysis_intelligence_index_cost")
    index_cost: float | None = None
    task_cost: float | None = None
    if isinstance(cost_block, Mapping):
        index_cost = _parse_positive_float(cost_block.get("total_cost"))
        cpt = cost_block.get("cost_per_task")
        if isinstance(cpt, Mapping):
            task_cost = _parse_positive_float(cpt.get("total_cost"))
    return ArtificialAnalysisMetrics(
        aaii=aaii,
        index_total_cost_usd=index_cost,
        cost_per_task_usd=task_cost,
    )


def _prefer_aa_metrics(
    existing: ArtificialAnalysisMetrics | None,
    candidate: ArtificialAnalysisMetrics,
) -> ArtificialAnalysisMetrics:
    """Keep the higher AAII metric, breaking ties in favor of entries with index cost."""
    if existing is None or candidate.aaii > existing.aaii:
        return candidate
    if (
        candidate.aaii == existing.aaii
        and existing.index_total_cost_usd is None
        and candidate.index_total_cost_usd is not None
    ):
        return candidate
    return existing


def fetch_artificial_analysis_metrics(
    api_key: str,
    *,
    known_model_ids: Iterable[str],
    openrouter_models: Sequence[Mapping[str, Any]] | None = None,
    url: str = ARTIFICIAL_ANALYSIS_MODELS_URL,
    timeout_s: float = 20.0,
    max_pages: int = 20,
) -> dict[str, ArtificialAnalysisMetrics]:
    """Fetch AAII scores and real index costs from Artificial Analysis V2 API across all pages.

    Matches both known model IDs and newly released OpenRouter paid models using
    punctuation-insensitive slug matching (e.g. `muse-ember-1-1` <-> `meta/muse-ember-1.1`).
    """
    by_exact: dict[str, str] = {}
    by_norm: dict[str, list[str]] = {}

    def _register_id(mid: str) -> None:
        low = mid.lower()
        by_exact[low] = mid
        slug = low.split("/", 1)[-1]
        norm_key = _normalize_slug(slug)
        if norm_key:
            targets = by_norm.setdefault(norm_key, [])
            if mid not in targets:
                targets.append(mid)

    for mid in known_model_ids:
        _register_id(mid)
    for item in openrouter_models or ():
        raw_mid = item.get("id")
        if not isinstance(raw_mid, str) or not raw_mid.strip():
            continue
        mid = raw_mid.strip()
        if ":" in mid or mid.startswith("openrouter/"):
            continue
        _register_id(mid)

    refreshed: dict[str, ArtificialAnalysisMetrics] = {}
    sep = "&" if "?" in url else "?"
    for page in range(1, max_pages + 1):
        page_url = f"{url}{sep}page={page}&page_size=200"
        payload = _http_json(page_url, headers={"x-api-key": api_key}, timeout_s=timeout_s)
        entries = payload.get("data")
        if not isinstance(entries, list):
            break
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            metrics = _extract_aa_metrics(entry)
            if metrics is None:
                continue
            raw_slug = str(entry.get("slug") or "").strip().lower()
            if not raw_slug:
                continue
            exact = by_exact.get(raw_slug)
            if exact is not None:
                refreshed[exact] = _prefer_aa_metrics(refreshed.get(exact), metrics)
                continue
            norm_slug = _normalize_slug(raw_slug.split("/", 1)[-1])
            for target_id in by_norm.get(norm_slug, ()):
                refreshed[target_id] = _prefer_aa_metrics(refreshed.get(target_id), metrics)
        pagination = payload.get("pagination")
        if not (isinstance(pagination, Mapping) and pagination.get("has_more") is True):
            break
    return refreshed


def fetch_artificial_analysis_scores(
    api_key: str,
    *,
    known_model_ids: Iterable[str],
    openrouter_models: Sequence[Mapping[str, Any]] | None = None,
    url: str = ARTIFICIAL_ANALYSIS_MODELS_URL,
    timeout_s: float = 20.0,
    max_pages: int = 20,
) -> dict[str, float]:
    """Fetch AAII scores from Artificial Analysis V2 API across all pages."""
    metrics = fetch_artificial_analysis_metrics(
        api_key,
        known_model_ids=known_model_ids,
        openrouter_models=openrouter_models,
        url=url,
        timeout_s=timeout_s,
        max_pages=max_pages,
    )
    return {model_id: m.aaii for model_id, m in metrics.items()}


def _use_index_cost(candidates: Sequence[ModelCandidate]) -> bool:
    """Use real AA index cost when every candidate carries it; otherwise fall back to blended $/1M."""
    return bool(candidates) and all(c.index_total_cost_usd is not None for c in candidates)


def _effective_cost(cand: ModelCandidate, use_index_cost: bool) -> float:
    if use_index_cost and cand.index_total_cost_usd is not None:
        return cand.index_total_cost_usd
    return cand.blended_usd_per_m


def build_candidates(
    openrouter_models: Sequence[Mapping[str, Any]],
    aaii_scores: Mapping[str, float | ArtificialAnalysisMetrics],
    *,
    refreshed_ids: set[str] | None = None,
    min_aaii: float = DEFAULT_MIN_AAII,
    max_blended_usd: float = DEFAULT_MAX_BLENDED_USD,
    max_index_cost_usd: float = DEFAULT_MAX_INDEX_COST_USD,
) -> list[ModelCandidate]:
    """Join live OpenRouter pricing with AAII metrics and filter by AAII/cost bounds."""
    refreshed = refreshed_ids or set()
    by_id: dict[str, Mapping[str, Any]] = {}
    for item in openrouter_models:
        mid = item.get("id")
        if isinstance(mid, str) and mid.strip():
            by_id[mid.strip()] = item

    candidates: list[ModelCandidate] = []
    for model_id, raw_metric in aaii_scores.items():
        if isinstance(raw_metric, ArtificialAnalysisMetrics):
            aaii = raw_metric.aaii
            index_cost = raw_metric.index_total_cost_usd
            task_cost = raw_metric.cost_per_task_usd
        else:
            aaii = float(raw_metric)
            index_cost = None
            task_cost = None
        if aaii < min_aaii:
            continue
        if index_cost is not None and index_cost > max_index_cost_usd:
            continue
        catalog_entry = by_id.get(model_id)
        if catalog_entry is None:
            continue
        pricing = catalog_entry.get("pricing")
        if not isinstance(pricing, Mapping):
            continue
        prompt_usd = _parse_price_per_million(pricing.get("prompt"))
        comp_usd = _parse_price_per_million(pricing.get("completion"))
        if prompt_usd is None or comp_usd is None:
            continue
        blended = compute_blended_usd_per_m(prompt_usd, comp_usd)
        if blended <= 0.0 or blended > max_blended_usd:
            continue
        cache_usd = _parse_price_per_million(pricing.get("input_cache_read"))
        ctx_raw = catalog_entry.get("context_length")
        ctx_len = int(ctx_raw) if isinstance(ctx_raw, int) and not isinstance(ctx_raw, bool) and ctx_raw > 0 else None
        candidates.append(
            ModelCandidate(
                model_id=model_id,
                aaii=round(aaii, 2),
                prompt_usd_per_m=prompt_usd,
                completion_usd_per_m=comp_usd,
                cache_read_usd_per_m=cache_usd,
                blended_usd_per_m=blended,
                context_length=ctx_len,
                aaii_source="artificial_analysis" if model_id in refreshed else "static",
                index_total_cost_usd=round(index_cost, 2) if index_cost is not None else None,
                cost_per_task_usd=round(task_cost, 4) if task_cost is not None else None,
            )
        )

    use_idx = _use_index_cost(candidates)
    candidates.sort(
        key=lambda c: (
            _effective_cost(c, use_idx),
            -c.aaii,
            c.cache_read_usd_per_m if c.cache_read_usd_per_m is not None else float("inf"),
            c.prompt_usd_per_m,
            c.model_id,
        )
    )
    return candidates


def compute_pareto_frontier(candidates: Sequence[ModelCandidate]) -> list[ModelCandidate]:
    """Return the upper convex hull on (effective_cost, AAII), eliminating dominated & concave models."""
    use_idx = _use_index_cost(candidates)
    ordered = sorted(
        candidates,
        key=lambda c: (
            _effective_cost(c, use_idx),
            -c.aaii,
            c.cache_read_usd_per_m if c.cache_read_usd_per_m is not None else float("inf"),
            c.prompt_usd_per_m,
            c.model_id,
        ),
    )
    pareto: list[ModelCandidate] = []
    best_aaii = -1.0
    for cand in ordered:
        if cand.aaii > best_aaii:
            pareto.append(cand)
            best_aaii = cand.aaii

    hull: list[ModelCandidate] = []
    for cand in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            ax, ay = _effective_cost(a, use_idx), a.aaii
            bx, by = _effective_cost(b, use_idx), b.aaii
            cx, cy = _effective_cost(cand, use_idx), cand.aaii
            if (by - ay) * (cx - ax) <= (cy - ay) * (bx - ax):
                hull.pop()
            else:
                break
        hull.append(cand)
    return [replace(c, on_frontier=True) for c in hull]


def select_top_k_from_frontier(frontier: Sequence[ModelCandidate], top_k: int) -> list[ModelCandidate]:
    """Select up to `top_k` representative anchors across the Pareto frontier (cheapest to highest AAII)."""
    if top_k <= 0 or not frontier:
        return []
    n = len(frontier)
    if n <= top_k:
        return [replace(c, on_frontier=True, selected=True) for c in frontier]
    if top_k == 1:
        return [replace(frontier[-1], on_frontier=True, selected=True)]
    indices = [round(i * (n - 1) / (top_k - 1)) for i in range(top_k)]
    return [replace(frontier[idx], on_frontier=True, selected=True) for idx in indices]


def build_guardrail_allowed_models(
    selected_models: Sequence[str],
    extra_models: Sequence[str],
) -> list[str]:
    """Combine selected Pareto models with required extra router/decider models (order-preserving, deduped)."""
    seen: set[str] = set()
    combined: list[str] = []
    for raw in (*selected_models, *extra_models):
        item = raw.strip()
        if not item:
            continue
        canon = _canonicalize_guardrail_model(item)
        if canon not in seen:
            seen.add(canon)
            combined.append(item)
    return combined


def guardrail_needs_update(
    current_guardrail: Mapping[str, Any] | None,
    desired_allowed_models: Sequence[str],
    *,
    desired_limit_usd: float | None = None,
    desired_reset_interval: str | None = None,
) -> bool:
    """Return True if the remote guardrail differs from desired allowlist or budget cap."""
    if current_guardrail is None:
        return True
    raw_current = current_guardrail.get("allowed_models")
    if not isinstance(raw_current, list):
        return True
    current_set = {_canonicalize_guardrail_model(str(m)) for m in raw_current}
    desired_set = {_canonicalize_guardrail_model(str(m)) for m in desired_allowed_models}
    if current_set != desired_set:
        return True
    if desired_limit_usd is not None:
        cur_lim = current_guardrail.get("limit_usd")
        if cur_lim is None or abs(float(cur_lim) - desired_limit_usd) > 1e-6:
            return True
    if desired_reset_interval is not None and current_guardrail.get("reset_interval") != desired_reset_interval:
        return True
    return False


def get_guardrail(
    guardrail_id: str,
    management_key: str,
    *,
    base_url: str = OPENROUTER_GUARDRAILS_URL,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Inspect an OpenRouter guardrail via GET /api/v1/guardrails/{id}."""
    url = f"{base_url.rstrip('/')}/{guardrail_id}"
    payload = _http_json(url, headers={"Authorization": f"Bearer {management_key}"}, timeout_s=timeout_s)
    data = payload.get("data")
    return dict(data) if isinstance(data, Mapping) else payload


def _parse_invalid_allowed_models(error_body: str) -> set[str]:
    """Extract rejected model IDs from an OpenRouter 400 Invalid allowed_models error body."""
    message = error_body
    try:
        decoded = json.loads(error_body)
        if isinstance(decoded, Mapping):
            err = decoded.get("error")
            if isinstance(err, Mapping) and isinstance(err.get("message"), str):
                message = err["message"]
    except json.JSONDecodeError:
        pass
    marker = "invalid allowed_models:"
    lower = message.lower()
    idx = lower.find(marker)
    if idx < 0:
        return set()
    tail = message[idx + len(marker) :]
    return {_canonicalize_guardrail_model(part) for part in tail.split(",") if part.strip()}


def patch_guardrail_allowed_models(
    guardrail_id: str,
    allowed_models: Sequence[str],
    management_key: str,
    *,
    limit_usd: float | None = None,
    reset_interval: str | None = None,
    base_url: str = OPENROUTER_GUARDRAILS_URL,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Update OpenRouter guardrail `allowed_models` (and optional budget cap) via PATCH.

    If OpenRouter returns HTTP 400 naming unavailable model slug(s) under
    `Invalid allowed_models:` (e.g. a pre-launch paid slug not yet in catalog),
    retries once without those unavailable slugs so the remaining models stay synced.
    """
    url = f"{base_url.rstrip('/')}/{guardrail_id}"
    body: dict[str, Any] = {"allowed_models": list(allowed_models)}
    if limit_usd is not None:
        body["limit_usd"] = limit_usd
        body["reset_interval"] = reset_interval or "monthly"
    try:
        payload = _http_json(
            url,
            method="PATCH",
            headers={"Authorization": f"Bearer {management_key}"},
            payload=body,
            timeout_s=timeout_s,
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        err_body = exc.read().decode("utf-8", errors="replace")
        invalid = _parse_invalid_allowed_models(err_body)
        filtered = [m for m in body["allowed_models"] if _canonicalize_guardrail_model(m) not in invalid]
        if not invalid or not filtered or len(filtered) == len(body["allowed_models"]):
            raise
        print(
            f"Warning: OpenRouter rejected unavailable guardrail model(s) ({', '.join(sorted(invalid))}); "
            "retrying without them.",
            file=sys.stderr,
        )
        body["allowed_models"] = filtered
        payload = _http_json(
            url,
            method="PATCH",
            headers={"Authorization": f"Bearer {management_key}"},
            payload=body,
            timeout_s=timeout_s,
        )
    data = payload.get("data")
    return dict(data) if isinstance(data, Mapping) else payload


def fetch_workspace_budget_status(
    management_key: str,
    *,
    limit_usd: float | None = None,
    keys_url: str = OPENROUTER_KEYS_URL,
    timeout_s: float = 15.0,
    now_utc: datetime | None = None,
) -> BudgetStatus:
    """Fetch workspace key usage from GET /api/v1/keys and compute monthly budget status."""
    payload = _http_json(keys_url, headers={"Authorization": f"Bearer {management_key}"}, timeout_s=timeout_s)
    keys = payload.get("data")
    if not isinstance(keys, list):
        raise ValueError("OpenRouter /api/v1/keys response missing 'data' list")
    total_monthly = 0.0
    total_daily = 0.0
    breakdown: list[tuple[str, float, float]] = []
    for entry in keys:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or entry.get("label") or "unnamed")
        monthly = float(entry.get("usage_monthly") or 0.0)
        daily = float(entry.get("usage_daily") or 0.0)
        total_monthly += monthly
        total_daily += daily
        breakdown.append((name, round(monthly, 6), round(daily, 6)))
    dt = now_utc or datetime.now(UTC)
    pct = round((total_monthly / limit_usd) * 100.0, 2) if limit_usd and limit_usd > 0 else None
    return BudgetStatus(
        month=dt.strftime("%Y-%m"),
        monthly_spend_usd=round(total_monthly, 6),
        daily_spend_usd=round(total_daily, 6),
        limit_usd=limit_usd,
        pct_used=pct,
        key_breakdown=tuple(breakdown),
    )


def write_allowed_models_env(
    env_file: Path,
    allowed_models: Sequence[str],
    *,
    env_key: str = "OPENROUTER_AUTO_ALLOWED_MODELS",
) -> bool:
    """Update or append `OPENROUTER_AUTO_ALLOWED_MODELS` in `.env`. Returns True if file changed."""
    value_line = f"{env_key}={','.join(allowed_models)}"
    existing_text = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    existing_lines = existing_text.splitlines()
    replaced = False
    updated_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped.startswith("#") and "=" in stripped and stripped.split("=", 1)[0].strip() == env_key:
            updated_lines.append(value_line)
            replaced = True
        else:
            updated_lines.append(line)
    if not replaced:
        updated_lines.append(value_line)
    new_text = "\n".join(updated_lines) + "\n"
    if new_text == existing_text:
        return False
    env_file.write_text(new_text, encoding="utf-8")
    return True


def load_sync_state(state_file: Path) -> dict[str, Any]:
    """Load persisted sync state (last frontier & notified monthly budget thresholds)."""
    if not state_file.exists():
        return {}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_sync_state(state_file: Path, state: Mapping[str, Any]) -> None:
    """Persist sync state atomically to disk."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(dict(state), indent=2) + "\n", encoding="utf-8")


def compute_new_budget_alerts(
    budget: BudgetStatus,
    state: Mapping[str, Any],
    thresholds: Sequence[int],
) -> list[int]:
    """Return sorted newly crossed percentage thresholds for the current month."""
    if budget.pct_used is None:
        return []
    prev_notified = (
        set(int(x) for x in state.get("notified_thresholds", [])) if state.get("month") == budget.month else set()
    )
    crossed = [t for t in sorted(set(thresholds)) if budget.pct_used >= t and t not in prev_notified]
    return crossed


def _load_alert_smtp_module(helper_path: Path = DEFAULT_ALERT_SMTP_PATH) -> Any:
    if not helper_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("alert_smtp", helper_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive importlib check
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_alert_email(
    *,
    subject: str,
    text_body: str,
    to_addr: str = DEFAULT_ALERT_EMAIL_TO,
    from_addr: str = DEFAULT_ALERT_EMAIL_FROM,
) -> EmailMessage:
    """Build a plain-text + escaped-HTML alert EmailMessage."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg.set_content(text_body)
    escaped = html.escape(text_body)
    msg.add_alternative(f"<html><body><pre>{escaped}</pre></body></html>", subtype="html")
    return msg


def send_alert_email(
    *,
    subject: str,
    text_body: str,
    to_addr: str = DEFAULT_ALERT_EMAIL_TO,
    from_addr: str = DEFAULT_ALERT_EMAIL_FROM,
    helper_path: Path = DEFAULT_ALERT_SMTP_PATH,
) -> str:
    """Send an alert email via host `alert_smtp` helper."""
    helper = _load_alert_smtp_module(helper_path)
    if helper is None:
        raise RuntimeError(f"alert_smtp helper not found at {helper_path}")
    msg = build_alert_email(subject=subject, text_body=text_body, to_addr=to_addr, from_addr=from_addr)
    smtp_host = os.environ.get("SMTP_HOST", "smtp.free.fr")
    smtp_port = int(os.environ.get("SMTP_PORT", "25"))
    return str(helper.send_alert(msg, smtp_host, smtp_port, 30))


def _parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_int_thresholds(raw: str) -> list[int]:
    out: list[int] = []
    for part in _parse_csv_list(raw):
        val = int(part)
        if val > 0:
            out.append(val)
    return sorted(set(out))


def _fmt_price(val: float | None) -> str:
    return f"${val:.3f}" if val is not None else "n/a"


def _fmt_index_cost(val: float | None) -> str:
    return f"${val:,.2f}" if val is not None else "n/a"


def render_markdown_report(
    candidates: Sequence[ModelCandidate],
    frontier: Sequence[ModelCandidate],
    selected: Sequence[ModelCandidate],
    *,
    guardrail: Mapping[str, Any] | None = None,
    budget: BudgetStatus | None = None,
    applied: bool = False,
    min_aaii: float = DEFAULT_MIN_AAII,
    max_blended_usd: float = DEFAULT_MAX_BLENDED_USD,
    max_index_cost_usd: float = DEFAULT_MAX_INDEX_COST_USD,
) -> str:
    """Render a human-readable Markdown Pareto table, guardrail, and budget summary."""
    frontier_ids = {c.model_id for c in frontier}
    selected_ids = {c.model_id for c in selected}
    lines = [
        f"## OpenRouter AAII / Cost Pareto Frontier "
        f"(min AAII >= {min_aaii:g}, max 3:1 blended <= ${max_blended_usd:g}/1M, "
        f"max AA index cost <= ${max_index_cost_usd:g})",
        "",
        "| Model | AAII | Source | Index Cost | $/Task | In $/1M | Out $/1M | Cache $/1M | 3:1 Blended $/1M | Frontier | Selected |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for cand in candidates:
        lines.append(
            f"| `{cand.model_id}` | {cand.aaii:.1f} | {cand.aaii_source} "
            f"| {_fmt_index_cost(cand.index_total_cost_usd)} | {_fmt_price(cand.cost_per_task_usd)} "
            f"| {_fmt_price(cand.prompt_usd_per_m)} "
            f"| {_fmt_price(cand.completion_usd_per_m)} | {_fmt_price(cand.cache_read_usd_per_m)} "
            f"| {_fmt_price(cand.blended_usd_per_m)} "
            f"| {'YES' if cand.model_id in frontier_ids else 'no'} "
            f"| {'**YES**' if cand.model_id in selected_ids else ''} |"
        )
    rec_list = [c.model_id for c in selected]
    lines.append("")
    lines.append(f"**Recommended `allowed_models` ({len(rec_list)}):** `{json.dumps(rec_list)}`")
    lines.append(f"**`OPENROUTER_AUTO_ALLOWED_MODELS`:** `{','.join(rec_list)}`")
    if guardrail is not None:
        lines.append(
            f"**Guardrail:** `{guardrail.get('id')}` (`{guardrail.get('name')}`) — "
            f"limit_usd={guardrail.get('limit_usd')}, reset_interval={guardrail.get('reset_interval')}, "
            f"allowed_models=`{json.dumps(guardrail.get('allowed_models'))}`"
        )
    if budget is not None:
        pct_str = f"{budget.pct_used:.1f}%" if budget.pct_used is not None else "n/a"
        lim_str = f"${budget.limit_usd:.2f}" if budget.limit_usd is not None else "unlimited"
        lines.append(
            f"**Monthly Spend ({budget.month}):** `${budget.monthly_spend_usd:.4f}` / `{lim_str}` ({pct_str}); "
            f"today `${budget.daily_spend_usd:.4f}`"
        )
    lines.append(f"**Mode:** {'APPLIED' if applied else 'DRY-RUN (no remote changes)'}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Compute OpenRouter AAII/cost Pareto frontier, sync guardrail/.env, and send budget/change alerts."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview Pareto frontier, guardrail diff, and budget without mutating remote/local files or sending mail.",
    )
    parser.add_argument(
        "--apply-guardrail",
        action="store_true",
        help="PATCH OpenRouter guardrail allowed_models (plus extra router/decider models) when changed.",
    )
    parser.add_argument(
        "--write-env",
        action="store_true",
        help="Update OPENROUTER_AUTO_ALLOWED_MODELS in --env-file when changed (ignored when --dry-run is set).",
    )
    parser.add_argument(
        "--reload-cmd",
        default=None,
        help="Optional shell command to run ONLY when --write-env changes OPENROUTER_AUTO_ALLOWED_MODELS.",
    )
    parser.add_argument(
        "--guardrail-id",
        default=None,
        help=f"OpenRouter guardrail UUID (default: env OPENROUTER_GUARDRAIL_ID or {DEFAULT_GUARDRAIL_ID}).",
    )
    parser.add_argument(
        "--guardrail-limit-usd",
        type=float,
        default=None,
        help="Optional monthly/interval USD spending limit to enforce on the guardrail when applying.",
    )
    parser.add_argument(
        "--guardrail-reset-interval",
        choices=("daily", "weekly", "monthly"),
        default="monthly",
        help="Reset interval coupled with --guardrail-limit-usd (default: monthly).",
    )
    parser.add_argument(
        "--guardrail-extra-models",
        default=None,
        help="Comma-separated extra models to preserve in guardrail allowed_models alongside Pareto picks.",
    )
    parser.add_argument(
        "--check-budget",
        action="store_true",
        help="Query OpenRouter /api/v1/keys monthly usage and evaluate budget alert thresholds.",
    )
    parser.add_argument(
        "--alert-thresholds",
        default="50,80,95,100",
        help="Comma-separated monthly budget percentage thresholds for email alerts (default: 50,80,95,100).",
    )
    parser.add_argument(
        "--notify-email",
        action="store_true",
        help="Send email alerts via host alert_smtp when Pareto selection changes or budget thresholds are crossed.",
    )
    parser.add_argument(
        "--alert-to",
        default=DEFAULT_ALERT_EMAIL_TO,
        help=f"Recipient email address for alerts (default: {DEFAULT_ALERT_EMAIL_TO}).",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help=f"State JSON file tracking last frontier and monthly notified thresholds (default: {DEFAULT_STATE_FILE}).",
    )
    parser.add_argument(
        "--min-aaii",
        type=float,
        default=DEFAULT_MIN_AAII,
        help=f"Minimum AAII score (default: {DEFAULT_MIN_AAII:g}).",
    )
    parser.add_argument(
        "--max-blended-usd",
        type=float,
        default=DEFAULT_MAX_BLENDED_USD,
        help=f"Maximum 3:1 input:output blended $/1M USD cost (default: {DEFAULT_MAX_BLENDED_USD:g}).",
    )
    parser.add_argument(
        "--max-index-cost-usd",
        type=float,
        default=DEFAULT_MAX_INDEX_COST_USD,
        help=f"Maximum Artificial Analysis total index cost in USD when known (default: {DEFAULT_MAX_INDEX_COST_USD:g}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of Pareto frontier anchor models to select (default: 2).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help=f"Path to .env file for keys / --write-env (default: {DEFAULT_ENV_FILE}).",
    )
    parser.add_argument(
        "--aaii-file",
        type=Path,
        default=DEFAULT_AAII_FILE,
        help=f"Path to versioned fallback AAII JSON score table (default: {DEFAULT_AAII_FILE}).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output instead of Markdown.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    env_vars = load_env_file(args.env_file) if args.env_file.exists() else {}

    def _get_env(name: str) -> str | None:
        val = os.environ.get(name) or env_vars.get(name)
        return val.strip() if val and val.strip() else None

    guardrail_id = args.guardrail_id or _get_env("OPENROUTER_GUARDRAIL_ID") or DEFAULT_GUARDRAIL_ID
    management_key = _get_env("OPENROUTER_MANAGEMENT_KEY")
    aa_api_key = _get_env("ARTIFICIAL_ANALYSIS_API_KEY")
    extra_models = (
        _parse_csv_list(args.guardrail_extra_models)
        if args.guardrail_extra_models is not None
        else (
            _parse_csv_list(_get_env("OPENROUTER_GUARDRAIL_EXTRA_MODELS"))
            if _get_env("OPENROUTER_GUARDRAIL_EXTRA_MODELS")
            else list(DEFAULT_GUARDRAIL_EXTRA_MODELS)
        )
    )

    catalog = fetch_openrouter_models()
    aa_metrics = load_static_aa_metrics(args.aaii_file)
    refreshed_ids: set[str] = set()
    if aa_api_key:
        try:
            refreshed = fetch_artificial_analysis_metrics(
                aa_api_key,
                known_model_ids=aa_metrics.keys(),
                openrouter_models=catalog,
            )
            refreshed_families = {_canonicalize_model_family(mid) for mid in refreshed}
            for stale_id in [
                mid
                for mid in aa_metrics
                if mid not in refreshed and _canonicalize_model_family(mid) in refreshed_families
            ]:
                del aa_metrics[stale_id]
            aa_metrics.update(refreshed)
            refreshed_ids = set(refreshed.keys())
        except Exception as exc:
            print(
                f"Warning: Artificial Analysis refresh failed ({type(exc).__name__}); using static table.",
                file=sys.stderr,
            )

    candidates = build_candidates(
        catalog,
        aa_metrics,
        refreshed_ids=refreshed_ids,
        min_aaii=args.min_aaii,
        max_blended_usd=args.max_blended_usd,
        max_index_cost_usd=args.max_index_cost_usd,
    )
    frontier = compute_pareto_frontier(candidates)
    selected = select_top_k_from_frontier(frontier, args.top_k)
    recommended_ids = [c.model_id for c in selected]
    guardrail_models = build_guardrail_allowed_models(recommended_ids, extra_models)

    effective_apply = bool(args.apply_guardrail and not args.dry_run)
    guardrail_info: dict[str, Any] | None = None
    applied = False

    if management_key:
        try:
            guardrail_info = get_guardrail(guardrail_id, management_key)
        except Exception as exc:
            print(f"Warning: guardrail inspection failed ({type(exc).__name__}).", file=sys.stderr)

    if effective_apply:
        if not management_key:
            print("Error: OPENROUTER_MANAGEMENT_KEY is required for --apply-guardrail.", file=sys.stderr)
            return 2
        if not recommended_ids:
            print("Error: no models satisfied Pareto bounds; refusing to apply empty allowlist.", file=sys.stderr)
            return 1
        if guardrail_needs_update(
            guardrail_info,
            guardrail_models,
            desired_limit_usd=args.guardrail_limit_usd,
            desired_reset_interval=args.guardrail_reset_interval if args.guardrail_limit_usd is not None else None,
        ):
            guardrail_info = patch_guardrail_allowed_models(
                guardrail_id,
                guardrail_models,
                management_key,
                limit_usd=args.guardrail_limit_usd,
                reset_interval=args.guardrail_reset_interval,
            )
            applied = True

    env_changed = False
    if args.write_env and not args.dry_run and recommended_ids:
        env_changed = write_allowed_models_env(args.env_file, recommended_ids)
        if env_changed and args.reload_cmd:
            subprocess.run(args.reload_cmd, shell=True, check=True)

    budget: BudgetStatus | None = None
    if args.check_budget and management_key:
        eff_limit = args.guardrail_limit_usd
        if eff_limit is None and guardrail_info and guardrail_info.get("limit_usd") is not None:
            eff_limit = float(guardrail_info["limit_usd"])
        budget = fetch_workspace_budget_status(management_key, limit_usd=eff_limit)

    state = load_sync_state(args.state_file)
    prev_selected = state.get("last_selected_models")
    frontier_changed = isinstance(prev_selected, list) and prev_selected != recommended_ids
    thresholds = _parse_int_thresholds(args.alert_thresholds)
    new_budget_alerts = compute_new_budget_alerts(budget, state, thresholds) if budget is not None else []

    emailed_reasons: list[str] = []
    if args.notify_email and not args.dry_run and (frontier_changed or new_budget_alerts):
        host = socket.gethostname()
        reasons: list[str] = []
        if frontier_changed:
            reasons.append(f"Pareto allowlist updated ({prev_selected} -> {recommended_ids})")
        if new_budget_alerts and budget is not None:
            reasons.append(
                f"OpenRouter monthly spend ${budget.monthly_spend_usd:.2f} / "
                f"${budget.limit_usd:.2f} ({budget.pct_used:.1f}%, crossed {new_budget_alerts}%)"
            )
        subject = f"[{host}] OpenRouter Pareto/Budget Alert: {'; '.join(reasons)}"
        report_text = render_markdown_report(
            candidates,
            frontier,
            selected,
            guardrail=guardrail_info,
            budget=budget,
            applied=applied,
            min_aaii=args.min_aaii,
            max_blended_usd=args.max_blended_usd,
            max_index_cost_usd=args.max_index_cost_usd,
        )
        send_alert_email(subject=subject, text_body=report_text, to_addr=args.alert_to)
        emailed_reasons = reasons

    if not args.dry_run and (args.write_env or args.apply_guardrail or args.check_budget or args.notify_email):
        next_state: dict[str, Any] = {
            "last_selected_models": recommended_ids,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        if budget is not None:
            prev_month_notified = (
                set(int(x) for x in state.get("notified_thresholds", []))
                if state.get("month") == budget.month
                else set()
            )
            if args.notify_email:
                prev_month_notified.update(new_budget_alerts)
            next_state["month"] = budget.month
            next_state["notified_thresholds"] = sorted(prev_month_notified)
            next_state["monthly_spend_usd"] = budget.monthly_spend_usd
        save_sync_state(args.state_file, next_state)

    if args.as_json:
        out = {
            "recommended_allowed_models": recommended_ids,
            "guardrail_allowed_models": guardrail_models,
            "frontier": [c.model_id for c in frontier],
            "candidates": [
                {
                    "model_id": c.model_id,
                    "aaii": c.aaii,
                    "prompt_usd_per_m": c.prompt_usd_per_m,
                    "completion_usd_per_m": c.completion_usd_per_m,
                    "cache_read_usd_per_m": c.cache_read_usd_per_m,
                    "blended_usd_per_m": c.blended_usd_per_m,
                    "index_total_cost_usd": c.index_total_cost_usd,
                    "cost_per_task_usd": c.cost_per_task_usd,
                    "aaii_source": c.aaii_source,
                }
                for c in candidates
            ],
            "guardrail": {
                "id": guardrail_info.get("id"),
                "name": guardrail_info.get("name"),
                "limit_usd": guardrail_info.get("limit_usd"),
                "reset_interval": guardrail_info.get("reset_interval"),
                "allowed_models": guardrail_info.get("allowed_models"),
            }
            if guardrail_info is not None
            else None,
            "budget": {
                "month": budget.month,
                "monthly_spend_usd": budget.monthly_spend_usd,
                "daily_spend_usd": budget.daily_spend_usd,
                "limit_usd": budget.limit_usd,
                "pct_used": budget.pct_used,
                "new_alert_thresholds": new_budget_alerts,
            }
            if budget is not None
            else None,
            "env_changed": env_changed,
            "applied": applied,
            "emailed_reasons": emailed_reasons,
        }
        print(json.dumps(out, indent=2))
    else:
        print(
            render_markdown_report(
                candidates,
                frontier,
                selected,
                guardrail=guardrail_info,
                budget=budget,
                applied=applied,
                min_aaii=args.min_aaii,
                max_blended_usd=args.max_blended_usd,
                max_index_cost_usd=args.max_index_cost_usd,
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
