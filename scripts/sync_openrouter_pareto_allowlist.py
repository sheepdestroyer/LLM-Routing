#!/usr/bin/env python3
"""Automated OpenRouter AAII / Cost Pareto Allowlist & Guardrail Sync CLI.

Fetches live OpenRouter `/api/v1/models` pricing (blended 3:1 input:output $/1M +
prompt-cache read $/1M), joins with Artificial Analysis Intelligence Index (AAII)
scores (`router/aaii_paid_scores.json`, optionally refreshed via
`ARTIFICIAL_ANALYSIS_API_KEY`), computes the non-dominated Pareto frontier, and
optionally updates an OpenRouter workspace guardrail (`PATCH /api/v1/guardrails/{id}`)
and/or `OPENROUTER_AUTO_ALLOWED_MODELS` in the runtime `.env` file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

try:
    from langfuse_read_auth import load_env_file
except ImportError:  # pragma: no cover - invoked as `python -m scripts.sync_openrouter_pareto_allowlist`
    from scripts.langfuse_read_auth import load_env_file

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_GUARDRAILS_URL = "https://openrouter.ai/api/v1/guardrails"
ARTIFICIAL_ANALYSIS_MODELS_URL = "https://artificialanalysis.ai/api/v2/data/llms/models"
DEFAULT_GUARDRAIL_ID = "aba2716e-6d2d-5fc2-abce-a21a21872106"
DEFAULT_ENV_FILE = Path("/mnt/DATA/boy/prod/LLM-Routing/.env")
DEFAULT_AAII_FILE = Path(__file__).resolve().parent.parent / "router" / "aaii_paid_scores.json"


@dataclass(frozen=True)
class ModelCandidate:
    """Priced OpenRouter model joined with its AAII score."""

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


def load_static_aaii_scores(aaii_file: Path) -> dict[str, float]:
    """Load versioned AAII score table keyed by canonical OpenRouter model ID."""
    raw = json.loads(aaii_file.read_text(encoding="utf-8"))
    scores_map = raw.get("scores") if isinstance(raw, Mapping) else None
    if not isinstance(scores_map, Mapping):
        raise ValueError(f"AAII score file {aaii_file} must contain a JSON object with a 'scores' mapping")
    parsed: dict[str, float] = {}
    for model_id, score in scores_map.items():
        if isinstance(score, bool):
            continue
        try:
            score_f = float(score)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score_f) and score_f > 0.0:
            parsed[str(model_id).strip()] = score_f
    return parsed


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    payload: Mapping[str, Any] | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Execute a JSON HTTP request and return the decoded JSON object."""
    req_headers = {"Accept": "application/json"}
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
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def fetch_artificial_analysis_scores(
    api_key: str,
    *,
    known_model_ids: Iterable[str],
    url: str = ARTIFICIAL_ANALYSIS_MODELS_URL,
    timeout_s: float = 15.0,
) -> dict[str, float]:
    """Refresh AAII scores from Artificial Analysis API for known OpenRouter model IDs."""
    payload = _http_json(url, headers={"x-api-key": api_key}, timeout_s=timeout_s)
    entries = payload.get("data")
    if not isinstance(entries, list):
        return {}
    by_exact: dict[str, str] = {}
    by_slug: dict[str, str] = {}
    for mid in known_model_ids:
        low = mid.lower()
        by_exact[low] = mid
        slug = low.split("/", 1)[-1]
        by_slug[slug] = mid

    refreshed: dict[str, float] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        score = _extract_aa_index(entry)
        if score is None:
            continue
        raw_slug = str(entry.get("slug") or "").strip().lower()
        if not raw_slug:
            continue
        matched = by_exact.get(raw_slug) or by_slug.get(raw_slug)
        if matched is not None:
            refreshed[matched] = score
    return refreshed


def build_candidates(
    openrouter_models: Sequence[Mapping[str, Any]],
    aaii_scores: Mapping[str, float],
    *,
    refreshed_ids: set[str] | None = None,
    min_aaii: float = 40.0,
    max_blended_usd: float = 5.0,
) -> list[ModelCandidate]:
    """Join live OpenRouter pricing with AAII scores and filter by AAII/cost bounds."""
    refreshed = refreshed_ids or set()
    by_id: dict[str, Mapping[str, Any]] = {}
    for item in openrouter_models:
        mid = item.get("id")
        if isinstance(mid, str) and mid.strip():
            by_id[mid.strip()] = item

    candidates: list[ModelCandidate] = []
    for model_id, aaii in aaii_scores.items():
        if aaii < min_aaii:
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
            )
        )

    candidates.sort(
        key=lambda c: (
            c.blended_usd_per_m,
            -c.aaii,
            c.cache_read_usd_per_m if c.cache_read_usd_per_m is not None else float("inf"),
            c.prompt_usd_per_m,
            c.model_id,
        )
    )
    return candidates


def compute_pareto_frontier(candidates: Sequence[ModelCandidate]) -> list[ModelCandidate]:
    """Return non-dominated models maximizing AAII while minimizing blended $/1M cost."""
    ordered = sorted(
        candidates,
        key=lambda c: (
            c.blended_usd_per_m,
            -c.aaii,
            c.cache_read_usd_per_m if c.cache_read_usd_per_m is not None else float("inf"),
            c.prompt_usd_per_m,
            c.model_id,
        ),
    )
    frontier: list[ModelCandidate] = []
    best_aaii = -1.0
    for cand in ordered:
        if cand.aaii > best_aaii:
            frontier.append(replace(cand, on_frontier=True))
            best_aaii = cand.aaii
    return frontier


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


def patch_guardrail_allowed_models(
    guardrail_id: str,
    allowed_models: Sequence[str],
    management_key: str,
    *,
    base_url: str = OPENROUTER_GUARDRAILS_URL,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Update OpenRouter guardrail `allowed_models` via PATCH /api/v1/guardrails/{id}."""
    url = f"{base_url.rstrip('/')}/{guardrail_id}"
    payload = _http_json(
        url,
        method="PATCH",
        headers={"Authorization": f"Bearer {management_key}"},
        payload={"allowed_models": list(allowed_models)},
        timeout_s=timeout_s,
    )
    data = payload.get("data")
    return dict(data) if isinstance(data, Mapping) else payload


def write_allowed_models_env(
    env_file: Path,
    allowed_models: Sequence[str],
    *,
    env_key: str = "OPENROUTER_AUTO_ALLOWED_MODELS",
) -> None:
    """Update or append `OPENROUTER_AUTO_ALLOWED_MODELS` in an env file without disturbing other entries."""
    value_line = f"{env_key}={','.join(allowed_models)}"
    existing_lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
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
    env_file.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")


def _fmt_price(val: float | None) -> str:
    return f"${val:.3f}" if val is not None else "n/a"


def render_markdown_report(
    candidates: Sequence[ModelCandidate],
    frontier: Sequence[ModelCandidate],
    selected: Sequence[ModelCandidate],
    *,
    guardrail: Mapping[str, Any] | None = None,
    applied: bool = False,
    min_aaii: float = 40.0,
    max_blended_usd: float = 5.0,
) -> str:
    """Render a human-readable Markdown Pareto table and recommended `allowed_models` summary."""
    frontier_ids = {c.model_id for c in frontier}
    selected_ids = {c.model_id for c in selected}
    lines = [
        f"## OpenRouter AAII / Cost Pareto Frontier (min AAII >= {min_aaii:g}, max 3:1 blended <= ${max_blended_usd:g}/1M)",
        "",
        "| Model | AAII | In $/1M | Out $/1M | Cache $/1M | 3:1 Blended $/1M | Frontier | Selected |",
        "|---|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for cand in candidates:
        lines.append(
            f"| `{cand.model_id}` | {cand.aaii:.1f} | {_fmt_price(cand.prompt_usd_per_m)} "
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
            f"current allowed_models=`{json.dumps(guardrail.get('allowed_models'))}`"
        )
    lines.append(f"**Mode:** {'APPLIED' if applied else 'DRY-RUN (no remote changes)'}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Compute OpenRouter AAII/cost Pareto frontier and optionally sync guardrail allowed_models."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview Pareto frontier and guardrail diff without applying changes (default behavior).",
    )
    parser.add_argument(
        "--apply-guardrail",
        action="store_true",
        help="PATCH OpenRouter guardrail allowed_models via OPENROUTER_MANAGEMENT_KEY.",
    )
    parser.add_argument(
        "--write-env",
        action="store_true",
        help="Update OPENROUTER_AUTO_ALLOWED_MODELS in --env-file (ignored when --dry-run is set).",
    )
    parser.add_argument(
        "--guardrail-id",
        default=None,
        help=f"OpenRouter guardrail UUID (default: env OPENROUTER_GUARDRAIL_ID or {DEFAULT_GUARDRAIL_ID}).",
    )
    parser.add_argument("--min-aaii", type=float, default=40.0, help="Minimum AAII score (default: 40.0).")
    parser.add_argument(
        "--max-blended-usd",
        type=float,
        default=5.0,
        help="Maximum 3:1 input:output blended $/1M USD cost (default: 5.0).",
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
        help=f"Path to versioned AAII JSON score table (default: {DEFAULT_AAII_FILE}).",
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

    aaii_scores = load_static_aaii_scores(args.aaii_file)
    refreshed_ids: set[str] = set()
    if aa_api_key:
        try:
            refreshed = fetch_artificial_analysis_scores(aa_api_key, known_model_ids=aaii_scores.keys())
            aaii_scores.update(refreshed)
            refreshed_ids = set(refreshed.keys())
        except Exception as exc:
            print(
                f"Warning: Artificial Analysis refresh failed ({type(exc).__name__}); using static table.",
                file=sys.stderr,
            )

    catalog = fetch_openrouter_models()
    candidates = build_candidates(
        catalog,
        aaii_scores,
        refreshed_ids=refreshed_ids,
        min_aaii=args.min_aaii,
        max_blended_usd=args.max_blended_usd,
    )
    frontier = compute_pareto_frontier(candidates)
    selected = select_top_k_from_frontier(frontier, args.top_k)
    recommended_ids = [c.model_id for c in selected]

    effective_apply = bool(args.apply_guardrail and not args.dry_run)
    guardrail_info: dict[str, Any] | None = None
    applied = False

    if effective_apply:
        if not management_key:
            print("Error: OPENROUTER_MANAGEMENT_KEY is required for --apply-guardrail.", file=sys.stderr)
            return 2
        if not recommended_ids:
            print("Error: no models satisfied Pareto bounds; refusing to apply empty allowlist.", file=sys.stderr)
            return 1
        guardrail_info = patch_guardrail_allowed_models(guardrail_id, recommended_ids, management_key)
        applied = True
    elif management_key:
        try:
            guardrail_info = get_guardrail(guardrail_id, management_key)
        except Exception as exc:
            print(f"Warning: guardrail inspection failed ({type(exc).__name__}).", file=sys.stderr)

    if args.write_env and not args.dry_run and recommended_ids:
        write_allowed_models_env(args.env_file, recommended_ids)

    if args.as_json:
        out = {
            "recommended_allowed_models": recommended_ids,
            "frontier": [c.model_id for c in frontier],
            "candidates": [
                {
                    "model_id": c.model_id,
                    "aaii": c.aaii,
                    "prompt_usd_per_m": c.prompt_usd_per_m,
                    "completion_usd_per_m": c.completion_usd_per_m,
                    "cache_read_usd_per_m": c.cache_read_usd_per_m,
                    "blended_usd_per_m": c.blended_usd_per_m,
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
            "applied": applied,
        }
        print(json.dumps(out, indent=2))
    else:
        print(
            render_markdown_report(
                candidates,
                frontier,
                selected,
                guardrail=guardrail_info,
                applied=applied,
                min_aaii=args.min_aaii,
                max_blended_usd=args.max_blended_usd,
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
