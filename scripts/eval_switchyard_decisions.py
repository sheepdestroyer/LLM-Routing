#!/usr/bin/env python3
"""Offline Switchyard decision replay & calibration benchmark harness.

Replays identical Switchyard decision prompts (Set A: Turn-1 routing `efficient` vs
`capable`; Set B: multi-turn escalation trajectories) against local SystemOne (`:8086`)
and OpenRouter decision models (`google/gemini-decision-2`, `perplexity/pplx-decider-*`)
with fail-closed privacy filtering so confidential workloads never leave the LAN.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from efficiency_scorecard import is_local_model, percentile_ms, resolve_base_url, resolve_env_path
    from langfuse_read_auth import load_env_file, trace_reader_auth
except ImportError:  # pragma: no cover - invoked as `python -m scripts.eval_switchyard_decisions`
    from scripts.efficiency_scorecard import is_local_model, percentile_ms, resolve_base_url, resolve_env_path
    from scripts.langfuse_read_auth import load_env_file, trace_reader_auth

from router.switchyard_engine import (  # noqa: E402
    attach_openrouter_decision_fields,
    build_system_one_request,
    extract_primary_choice,
    parse_system_one_response,
)

CONFIDENTIAL_SUBSTRINGS: tuple[str, ...] = (
    "divorce-ia",
    "divorce",
    "sec-digest",
    "sec_digest",
    "lan_only",
)
_TRUTHY_STRINGS: frozenset[str] = frozenset({"1", "true", "yes"})

DEFAULT_SET_A_INSTRUCTIONS = (
    "Choose 'capable' if this turn-1 coding request requires multi-file architecture, "
    "complex debugging, or frontier reasoning; choose 'efficient' for routine or local-capable tasks."
)
DEFAULT_SET_B_INSTRUCTIONS = (
    "Review this multi-turn trajectory. Choose 'capable' if the assistant is stalling, "
    "repeating failures, or needs frontier escalation; choose 'efficient' if progress is healthy."
)
DEFAULT_OPTIONS: tuple[dict[str, str], ...] = (
    {"id": "efficient", "description": "Fast local model"},
    {"id": "capable", "description": "Capable cloud model"},
)

BACKEND_SPECS: dict[str, dict[str, Any]] = {
    "local": {
        "kind": "local",
        "url": "http://127.0.0.1:8086/v1/systemone",
        "model": "local-classifier",
        "default_cost_per_1k_usd": 0.0,
    },
    "gemini-decision-2": {
        "kind": "openrouter",
        "url": "https://openrouter.ai/api/v1/decisions",
        "model": "google/gemini-decision-2",
        "default_cost_per_1k_usd": 0.10,
    },
    "pplx-decider": {
        "kind": "openrouter",
        "url": "https://openrouter.ai/api/v1/decisions",
        "model": "perplexity/pplx-decider-v1.3:free",
        "default_cost_per_1k_usd": 0.0,
    },
    "pplx-decider-flash": {
        "kind": "openrouter",
        "url": "https://openrouter.ai/api/v1/decisions",
        "model": "perplexity/pplx-decider-flash-v1.3:free",
        "default_cost_per_1k_usd": 0.0,
    },
}


@dataclass(frozen=True)
class DecisionCase:
    """Normalized Switchyard decision benchmark example."""

    case_id: str
    dataset_set: str
    messages: tuple[dict[str, Any], ...]
    expected: str
    instructions: str
    options: tuple[dict[str, str], ...] = DEFAULT_OPTIONS
    question_name: str = "route"


@dataclass(frozen=True)
class ReplayOutcome:
    """Single replay prediction and telemetry record."""

    case_id: str
    dataset_set: str
    expected: str
    predicted: str | None
    capable_prob: float | None
    latency_ms: float | None
    cost_usd: float | None = None
    error: str | None = None


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False


def _contains_confidential_marker(value: Any) -> bool:
    """Recursively detect confidential identifiers or lan_only flags."""
    if isinstance(value, str):
        low = value.lower()
        return any(marker in low for marker in CONFIDENTIAL_SUBSTRINGS)
    if isinstance(value, Mapping):
        if _is_truthy(value.get("lan_only")):
            return True
        return any(_contains_confidential_marker(k) or _contains_confidential_marker(v) for k, v in value.items())
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return any(_contains_confidential_marker(item) for item in value)
    return False


def is_confidential_record(record: Mapping[str, Any]) -> bool:
    """Fail-closed privacy filter excluding confidential sessions, users, tags, metadata, or content."""
    if _is_truthy(record.get("lan_only")):
        return True
    for field in (
        "sessionId",
        "session_id",
        "userId",
        "user_id",
        "tags",
        "metadata",
        "name",
        "model",
        "input",
        "messages",
    ):
        if field in record and _contains_confidential_marker(record[field]):
            return True
    return False


def _extract_messages(raw_input: Any) -> list[dict[str, Any]]:
    """Extract normalized chat messages from a Langfuse observation input or JSONL record."""
    if isinstance(raw_input, Mapping):
        raw_input = raw_input.get("messages")
    if isinstance(raw_input, str) and raw_input.strip():
        return [{"role": "user", "content": raw_input.strip()}]
    if isinstance(raw_input, Sequence) and not isinstance(raw_input, (str, bytes, bytearray)):
        msgs: list[dict[str, Any]] = []
        for item in raw_input:
            if isinstance(item, Mapping):
                role = str(item.get("role") or "user")
                content = item.get("content", "")
                if content not in ("", None):
                    msgs.append({"role": role, "content": content})
            elif isinstance(item, str) and item.strip():
                msgs.append({"role": "user", "content": item.strip()})
        return msgs
    return []


def _normalize_expected(raw: Any) -> str | None:
    """Normalize a binary ground-truth decision label to 'efficient' or 'capable'."""
    if isinstance(raw, bool):
        return "capable" if raw else "efficient"
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if norm in ("capable", "escalate", "cloud", "1", "true"):
        return "capable"
    if norm in ("efficient", "local", "keep", "0", "false"):
        return "efficient"
    return None


def _normalize_dataset_set(raw: Any, messages: Sequence[Mapping[str, Any]]) -> str:
    if isinstance(raw, str) and raw.strip().upper() in ("A", "B"):
        return raw.strip().upper()
    return "B" if len(messages) >= 3 else "A"


def _normalize_options(raw_options: Any) -> tuple[dict[str, str], ...]:
    if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes, bytearray)):
        parsed = [
            {"id": str(opt["id"]), "description": str(opt.get("description") or opt["id"])}
            for opt in raw_options
            if isinstance(opt, Mapping) and opt.get("id")
        ]
        if parsed:
            return tuple(parsed)
    return DEFAULT_OPTIONS


def load_jsonl_dataset(path: Path, *, set_filter: str = "all") -> tuple[list[DecisionCase], int]:
    """Load non-confidential decision cases from a local JSONL benchmark file."""
    cases: list[DecisionCase] = []
    filtered_confidential = 0
    with open(path, encoding="utf-8") as handle:
        for idx, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, Mapping):
                continue
            if is_confidential_record(record):
                filtered_confidential += 1
                continue
            messages = _extract_messages(record.get("messages") if "messages" in record else record.get("input"))
            expected = _normalize_expected(record.get("expected") if "expected" in record else record.get("label"))
            if not messages or expected is None:
                continue
            dataset_set = _normalize_dataset_set(record.get("set") or record.get("dataset_set"), messages)
            if set_filter != "all" and dataset_set != set_filter:
                continue
            default_inst = DEFAULT_SET_B_INSTRUCTIONS if dataset_set == "B" else DEFAULT_SET_A_INSTRUCTIONS
            instructions = str(record.get("instructions") or default_inst).strip()
            case_id = str(record.get("id") or f"jsonl-{idx}")
            cases.append(
                DecisionCase(
                    case_id=case_id,
                    dataset_set=dataset_set,
                    messages=tuple(messages),
                    expected=expected,
                    instructions=instructions,
                    options=_normalize_options(record.get("options")),
                    question_name=str(record.get("question_name") or "route"),
                )
            )
    return cases, filtered_confidential


def fetch_langfuse_observations(
    *,
    base_url: str,
    auth_b64: str,
    from_start_time: str,
    limit: int = 200,
    max_pages: int = 10,
) -> list[dict[str, Any]]:
    """Fetch paginated GENERATION observations with I/O and metadata from Langfuse."""
    collected: list[dict[str, Any]] = []
    cursor: str | None = None
    bounded_limit = max(1, min(1000, limit))

    for _ in range(max_pages):
        params: dict[str, str] = {
            "fields": "core,basic,io,metadata,model",
            "type": "GENERATION",
            "fromStartTime": from_start_time,
            "limit": str(bounded_limit),
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{base_url.rstrip('/')}/api/public/v2/observations?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth_b64}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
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


def cases_from_langfuse_observations(
    observations: Sequence[Mapping[str, Any]],
    *,
    set_filter: str = "all",
) -> tuple[list[DecisionCase], int]:
    """Convert non-confidential Langfuse observations into Switchyard replay cases."""
    cases: list[DecisionCase] = []
    filtered_confidential = 0
    for idx, obs in enumerate(observations, start=1):
        if is_confidential_record(obs):
            filtered_confidential += 1
            continue
        messages = _extract_messages(obs.get("input"))
        if not messages:
            continue
        metadata = obs.get("metadata")
        meta_map = metadata if isinstance(metadata, Mapping) else {}
        expected = _normalize_expected(meta_map.get("expected_choice"))
        if expected is None:
            expected = "efficient" if is_local_model(obs.get("model")) else "capable"
        dataset_set = _normalize_dataset_set(meta_map.get("dataset_set"), messages)
        if set_filter != "all" and dataset_set != set_filter:
            continue
        default_inst = DEFAULT_SET_B_INSTRUCTIONS if dataset_set == "B" else DEFAULT_SET_A_INSTRUCTIONS
        cases.append(
            DecisionCase(
                case_id=str(obs.get("id") or f"lf-{idx}"),
                dataset_set=dataset_set,
                messages=tuple(messages),
                expected=expected,
                instructions=default_inst,
            )
        )
    return cases, filtered_confidential


def build_case_questions(case: DecisionCase) -> dict[str, Any]:
    """Build Switchyard CallDecision questions dict for a DecisionCase."""
    return {
        case.question_name: {
            "instructions": case.instructions,
            "kind": {
                "type": "choice",
                "data": {"options": [dict(opt) for opt in case.options]},
            },
        }
    }


def build_case_payload(
    case: DecisionCase,
    *,
    backend: str,
    max_chars: int,
    zdr: bool = True,
) -> dict[str, Any]:
    """Build the exact SystemOne or OpenRouter /api/v1/decisions request payload."""
    spec = BACKEND_SPECS[backend]
    questions = build_case_questions(case)
    base = build_system_one_request(questions, case.messages, max_chars=max_chars)
    if spec["kind"] == "openrouter":
        return attach_openrouter_decision_fields(base, model=spec["model"], zdr=zdr)
    return base


def _extract_response_cost(resp_json: Mapping[str, Any]) -> float | None:
    usage = resp_json.get("usage")
    if isinstance(usage, Mapping):
        raw_cost = usage.get("cost")
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) and math.isfinite(float(raw_cost)):
            return max(0.0, float(raw_cost))
    return None


def _resolve_backend_bearer(backend_kind: str, env_path: Path | None) -> str | None:
    """Resolve the HTTP bearer token for a decision backend from env or .env without propagating it."""
    var_name = "OPENROUTER_API_KEY" if backend_kind == "openrouter" else "ROUTER_API_KEY"
    env_val = os.environ.get(var_name)
    if env_val:
        return env_val
    if env_path is not None and env_path.exists():
        return load_env_file(env_path).get(var_name)
    return None


def _post_decision_request(
    url: str,
    payload: Mapping[str, Any],
    *,
    backend_kind: str,
    env_path: Path | None,
    timeout_s: float,
) -> Mapping[str, Any]:
    """POST a Switchyard decision payload with backend auth resolved locally inside the transport layer."""
    headers = {"Content-Type": "application/json"}
    bearer = _resolve_backend_bearer(backend_kind, env_path)
    if backend_kind == "openrouter":
        if not bearer:
            raise PermissionError("OPENROUTER_API_KEY not configured")
        headers["Authorization"] = f"Bearer {bearer}"
    elif bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("answers"), Mapping):
        raise ValueError("Missing answers map in decision response")
    return data


def replay_case(
    case: DecisionCase,
    *,
    backend: str,
    max_chars: int,
    timeout_s: float = 5.0,
    zdr: bool = True,
    env_path: Path | None = None,
    local_url: str | None = None,
) -> ReplayOutcome:
    """Execute one Switchyard decision case against a single backend and return telemetry."""
    spec = BACKEND_SPECS[backend]
    url = local_url if spec["kind"] == "local" and local_url else str(spec["url"])
    payload = build_case_payload(case, backend=backend, max_chars=max_chars, zdr=zdr)
    questions = build_case_questions(case)
    start = time.monotonic()
    try:
        resp_json = _post_decision_request(
            url,
            payload,
            backend_kind=str(spec["kind"]),
            env_path=env_path,
            timeout_s=timeout_s,
        )
        latency_ms = round((time.monotonic() - start) * 1000.0, 2)
        parsed = parse_system_one_response(resp_json, questions)
        raw_selected, _ = extract_primary_choice(parsed)
        predicted = "capable" if raw_selected == "capable" else ("efficient" if raw_selected == "efficient" else None)
        q_data = parsed[case.question_name]["value"]["data"]
        probs = q_data.get("probabilities") or {}
        capable_prob = float(probs.get("capable", 1.0 if predicted == "capable" else 0.0))
        return ReplayOutcome(
            case_id=case.case_id,
            dataset_set=case.dataset_set,
            expected=case.expected,
            predicted=predicted,
            capable_prob=capable_prob,
            latency_ms=latency_ms,
            cost_usd=_extract_response_cost(resp_json),
        )
    except Exception as exc:
        return ReplayOutcome(
            case_id=case.case_id,
            dataset_set=case.dataset_set,
            expected=case.expected,
            predicted=None,
            capable_prob=None,
            latency_ms=round((time.monotonic() - start) * 1000.0, 2),
            error=type(exc).__name__,
        )


def _safe_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def compute_ece_10bin(prob_label_pairs: Sequence[tuple[float, float]]) -> float:
    """Compute 10-bin Expected Calibration Error for binary escalation probability P(capable)."""
    total = len(prob_label_pairs)
    if total == 0:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(10)]
    for prob, label in prob_label_pairs:
        clamped = max(0.0, min(1.0, prob))
        idx = min(9, int(clamped * 10))
        bins[idx].append((clamped, label))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_prob = sum(p for p, _ in bucket) / len(bucket)
        avg_label = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_prob - avg_label)
    return round(ece, 4)


def compute_decision_metrics(
    outcomes: Sequence[ReplayOutcome],
    *,
    default_cost_per_1k_usd: float = 0.0,
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Brier, ECE(10-bin), FNR, FPR, p50/p95 latency, and $/1k decisions."""
    tp = fp = tn = fn = errors = 0
    brier_terms: list[float] = []
    cal_pairs: list[tuple[float, float]] = []
    latencies: list[float] = []
    observed_costs: list[float] = []

    for out in outcomes:
        if out.error is not None or out.predicted is None:
            errors += 1
            continue
        y = 1.0 if out.expected == "capable" else 0.0
        pred_pos = out.predicted == "capable"
        if out.expected == "capable":
            if pred_pos:
                tp += 1
            else:
                fn += 1
        elif pred_pos:
            fp += 1
        else:
            tn += 1
        prob = out.capable_prob if out.capable_prob is not None else (1.0 if pred_pos else 0.0)
        brier_terms.append((prob - y) ** 2)
        cal_pairs.append((prob, y))
        if out.latency_ms is not None:
            latencies.append(out.latency_ms)
        if out.cost_usd is not None:
            observed_costs.append(out.cost_usd)

    evaluated = tp + fp + tn + fn
    latencies.sort()
    accuracy = round((tp + tn) / evaluated, 4) if evaluated > 0 else 0.0
    f1_pos = _safe_f1(tp, fp, fn)
    f1_neg = _safe_f1(tn, fn, fp)
    macro_f1 = round((f1_pos + f1_neg) / 2.0, 4) if evaluated > 0 else 0.0
    brier = round(sum(brier_terms) / evaluated, 4) if evaluated > 0 else 0.0
    ece = compute_ece_10bin(cal_pairs)
    fnr = round(fn / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
    est_cost_1k = (
        round((sum(observed_costs) / len(observed_costs)) * 1000.0, 4)
        if observed_costs
        else round(default_cost_per_1k_usd, 4)
    )
    return {
        "total": len(outcomes),
        "evaluated": evaluated,
        "errors": errors,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "brier_score": brier,
        "ece_10bin": ece,
        "fnr_escalation": fnr,
        "fpr_escalation": fpr,
        "latency_p50_ms": percentile_ms(latencies, 50.0),
        "latency_p95_ms": percentile_ms(latencies, 95.0),
        "est_cost_per_1k_usd": est_cost_1k,
    }


def evaluate_matrix(
    cases: Sequence[DecisionCase],
    *,
    backends: Sequence[str],
    max_chars_list: Sequence[int],
    timeout_s: float = 5.0,
    zdr: bool = True,
    env_path: Path | None = None,
    local_url: str | None = None,
) -> list[dict[str, Any]]:
    """Run all cases across every (backend, max_chars) combination and summarize per set."""
    rows: list[dict[str, Any]] = []
    for backend in backends:
        spec = BACKEND_SPECS[backend]
        for max_chars in max_chars_list:
            outcomes = [
                replay_case(
                    case,
                    backend=backend,
                    max_chars=max_chars,
                    timeout_s=timeout_s,
                    zdr=zdr,
                    env_path=env_path,
                    local_url=local_url,
                )
                for case in cases
            ]
            metrics = compute_decision_metrics(
                outcomes,
                default_cost_per_1k_usd=float(spec["default_cost_per_1k_usd"]),
            )
            by_set = {
                ds: compute_decision_metrics(
                    [o for o in outcomes if o.dataset_set == ds],
                    default_cost_per_1k_usd=float(spec["default_cost_per_1k_usd"]),
                )
                for ds in ("A", "B")
                if any(o.dataset_set == ds for o in outcomes)
            }
            rows.append(
                {
                    "backend": backend,
                    "model": spec["model"],
                    "max_chars": max_chars,
                    "metrics": metrics,
                    "by_set": by_set,
                }
            )
    return rows


def format_markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render benchmark results as a Markdown comparison table."""
    header = (
        "| Backend | Model | MaxChars | N | Err | Accuracy | Macro-F1 | Brier | ECE(10) | "
        "FNR(Esc) | FPR(Esc) | p50(ms) | p95(ms) | $/1k |"
    )
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for row in rows:
        m = row["metrics"]
        lines.append(
            f"| {row['backend']} | `{row['model']}` | {row['max_chars']} | {m['evaluated']}/{m['total']} | "
            f"{m['errors']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['brier_score']:.4f} | "
            f"{m['ece_10bin']:.4f} | {m['fnr_escalation']:.4f} | {m['fpr_escalation']:.4f} | "
            f"{m['latency_p50_ms']:.2f} | {m['latency_p95_ms']:.2f} | ${m['est_cost_per_1k_usd']:.4f} |"
        )
    return "\n".join(lines)


def _parse_csv_backends(raw: str) -> list[str]:
    selected = [item.strip() for item in raw.split(",") if item.strip()]
    if not selected:
        raise ValueError("At least one backend must be specified")
    unknown = [b for b in selected if b not in BACKEND_SPECS]
    if unknown:
        raise ValueError(f"Unknown backend(s): {', '.join(unknown)}; valid: {', '.join(sorted(BACKEND_SPECS))}")
    return selected


def _parse_csv_max_chars(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        num = int(text)
        if num <= 0:
            raise ValueError("--max-chars values must be positive integers")
        values.append(num)
    if not values:
        raise ValueError("At least one --max-chars integer is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for eval_switchyard_decisions.py."""
    parser = argparse.ArgumentParser(description="Offline Switchyard decision replay benchmark harness.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", type=Path, help="Path to local JSONL benchmark dataset")
    src.add_argument("--from-langfuse", action="store_true", help="Fetch non-confidential observations from Langfuse")
    parser.add_argument("--hours", type=float, default=24.0, help="Langfuse lookback window in hours (default: 24)")
    parser.add_argument("--limit", type=int, default=200, help="Langfuse page size (default: 200)")
    parser.add_argument("--env-file", type=Path, default=None, help="Path to .env file for Langfuse/OpenRouter keys")
    parser.add_argument("--base-url", default=None, help="Langfuse base URL override")
    parser.add_argument(
        "--set", dest="dataset_set", choices=("all", "A", "B"), default="all", help="Dataset set filter"
    )
    parser.add_argument(
        "--backends",
        default="local",
        help=f"Comma-separated backends ({','.join(BACKEND_SPECS)})",
    )
    parser.add_argument(
        "--max-chars",
        default="2000",
        help="Comma-separated transcript truncation lengths (e.g. '2000' or '2000,16000')",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-decision HTTP timeout in seconds")
    parser.add_argument("--no-zdr", action="store_true", help="Disable OpenRouter provider.zdr=true")
    parser.add_argument("--local-url", default=None, help="Override local /v1/systemone endpoint URL")
    parser.add_argument("--format", choices=("both", "markdown", "json"), default="both", help="Stdout format")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write full JSON report")
    args = parser.parse_args(argv)
    if args.hours <= 0:
        parser.error("--hours must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        args.parsed_backends = _parse_csv_backends(args.backends)
        args.parsed_max_chars = _parse_csv_max_chars(args.max_chars)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    env_path = resolve_env_path(args.env_file)

    if args.dataset is not None:
        cases, filtered_confidential = load_jsonl_dataset(args.dataset, set_filter=args.dataset_set)
        source_desc = f"jsonl:{args.dataset.name}"
    else:
        auth_b64 = trace_reader_auth(env_path)
        base_url = resolve_base_url(env_path, args.base_url)
        from_start_time = (datetime.now(UTC) - timedelta(hours=args.hours)).isoformat().replace("+00:00", "Z")
        observations = fetch_langfuse_observations(
            base_url=base_url,
            auth_b64=auth_b64,
            from_start_time=from_start_time,
            limit=args.limit,
        )
        cases, filtered_confidential = cases_from_langfuse_observations(observations, set_filter=args.dataset_set)
        parsed_netloc = urllib.parse.urlparse(base_url).netloc or "local"
        source_desc = f"langfuse:{parsed_netloc}"

    rows = evaluate_matrix(
        cases,
        backends=args.parsed_backends,
        max_chars_list=args.parsed_max_chars,
        timeout_s=args.timeout,
        zdr=not args.no_zdr,
        env_path=env_path,
        local_url=args.local_url,
    )
    report = {
        "source": source_desc,
        "dataset_set": args.dataset_set,
        "cases_loaded": len(cases),
        "filtered_confidential": filtered_confidential,
        "zdr": not args.no_zdr,
        "results": rows,
    }
    if args.output_json is not None:
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = format_markdown_table(rows)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(md)
    else:
        print(md)
        print()
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
