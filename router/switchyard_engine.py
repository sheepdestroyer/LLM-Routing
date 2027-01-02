"""Switchyard v0.5.0 policy routing, 3-tier pool, monotonic ratchet & cache-aware guard."""

from __future__ import annotations

import logging
import math
import os
import time
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from switchyard.libsy import AlgorithmFactory, Step
from switchyard.translation import TranslationEngine, WireFormat

logger = logging.getLogger("llm-routing-switchyard")

LAN_AUTO_ROUTE = "route/lan-auto"
SWITCHYARD_ROUTES: tuple[str, ...] = (
    "route/stage-coding",
    "route/plan-execute",
    "route/auto",
    LAN_AUTO_ROUTE,
    "route/free-overflow",
)
LAN_RATCHET_ROUTE_PREFIX = "lan:"
PLAN_EXECUTE_STEPPED_DOWN_PREFIX = "stepped_down:"
PLAN_EXECUTE_REESCALATED_PREFIX = "re_escalated:"

DEFAULT_X570_LLM_AAII_SCORE = 31.0
DEFAULT_GX10_LLM_AAII_SCORE = 33.0
DEFAULT_SWITCHYARD_LOCAL_TIER_MIN_AAII_GAP = 5.0
_FOUR_TIER_LOCAL_BAND_WIDTH = 0.20

_TRUTHY_STRINGS = frozenset({"1", "true", "yes"})
_FALSY_STRINGS = frozenset({"0", "false", "no", "off"})

DEFAULT_LOCAL_LLM_CODING_SCORE = 0.33
PARETO_HIGH_TIER_MIN = 0.66
PARETO_MEDIUM_TIER_MIN = 0.40
DEFAULT_SWITCHYARD_CAPABLE_TARGET = "openrouter-auto-code"
DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET = "openrouter-auto"
DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD = 0.75
MIN_SWITCHYARD_AUTO_BASE_THRESHOLD = 0.05
MAX_SWITCHYARD_AUTO_BASE_THRESHOLD = 0.99
DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS = 3600
DEFAULT_SWITCHYARD_RATCHET_MAX_ENTRIES = 4096
DEFAULT_SWITCHYARD_CACHE_AWARE_MAX_PENALTY = 0.0
MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY = 1.0
MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY = 50.0
DEFAULT_SWITCHYARD_POOL_POSITIONS: tuple[float, float, float] = (0.0, 0.70, 1.0)
_LOCAL_TARGET_PREFIXES: tuple[str, ...] = ("local-", "x570-", "gx10-")
TIER1_INPUT_USD_PER_M = 0.07
TIER1_CACHE_READ_USD_PER_M = 0.002
TIER1_OUTPUT_USD_PER_M = 0.35
TIER2_INPUT_USD_PER_M = 2.00
TIER2_CACHE_READ_USD_PER_M = 0.10
TIER2_OUTPUT_USD_PER_M = 10.00
HARD_ESCALATION_SOURCES: frozenset[str] = frozenset({"override", "wrong_signal", "error", "stall_override"})
SWITCHYARD_STAGE_NEW_TOOLS: tuple[str, ...] = (
    "mcp__victorialogs__query",
    "mcp__victorialogs__facets",
    "mcp__coroot__list_applications",
    "mcp__coroot__get_application_status",
    "mcp__coroot__list_incidents",
    "mcp__coroot__get_incident_details",
    "mcp__coroot__query_logs",
    "mcp__coroot__query_metrics",
    "mcp__coroot__list_nodes",
    "mcp__coroot__get_node_details",
    "mcp__coroot__traces_summary",
    "mcp__coroot__traces_errors",
    "mcp__coroot__traces_outliers",
    "mcp__secprobe__query",
    "mcp__secprobe__list",
)
DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS: tuple[str, ...] = (
    "meta/muse-ember-1.1",
    "openai/gpt-6.2-sol",
)
_PARETO_LOCAL_HEADROOM = 0.05

DECISION_BACKENDS: frozenset[str] = frozenset({"local_system_one", "openrouter_decisions", "shadow_compare"})
DEFAULT_DECISION_BACKEND = "local_system_one"
DEFAULT_OPENROUTER_DECISION_MODEL = "google/gemini-decision-2"
DEFAULT_OPENROUTER_DECISION_TIMEOUT_S = 1.5
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"


def _nfc_normalize(value: Any) -> Any:
    """Recursively normalize strings/keys to NFC for llama.cpp /v1/systemone tokenization."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc_normalize(item) for item in value]
    if isinstance(value, dict):
        return {_nfc_normalize(k): _nfc_normalize(v) for k, v in value.items()}
    return value


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def resolve_pareto_min_coding_score(
    *,
    local_coding_score: float | None = None,
    explicit_min_coding_score: float | None = None,
) -> float:
    """Resolve OpenRouter Pareto ``min_coding_score`` threshold cleanly above the local coder.

    OpenRouter Pareto-Code defines coding bands of ``medium`` (``>= 0.40``) and ``high``
    (``>= 0.66``). With the upgraded local LAN pool (Muse Glimmer 1.5 / Mistral 5 Nano) scoring
    ``0.33`` on AAII, routing capable escalations to the ``high`` band (``0.66``) guarantees cloud
    escalation is strictly stronger than local inference; if the local model is upgraded above
    ``0.61``, the floor rises automatically to ``min(0.99, local + 0.05)``.
    """
    if explicit_min_coding_score is not None:
        return round(_clamp_score(explicit_min_coding_score), 3)

    local = DEFAULT_LOCAL_LLM_CODING_SCORE if local_coding_score is None else _clamp_score(local_coding_score)
    tier_floor = PARETO_HIGH_TIER_MIN if local >= 0.20 else PARETO_MEDIUM_TIER_MIN
    return round(max(tier_floor, min(0.99, local + _PARETO_LOCAL_HEADROOM)), 3)


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = float(raw.strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def resolve_pareto_config_from_env() -> dict[str, float]:
    """Read local coder score and compute active Pareto config from environment variables."""
    local_parsed = _parse_optional_float(os.getenv("LOCAL_LLM_CODING_SCORE"))
    local_score = DEFAULT_LOCAL_LLM_CODING_SCORE if local_parsed is None else round(_clamp_score(local_parsed), 3)
    explicit_min = _parse_optional_float(os.getenv("PARETO_MIN_CODING_SCORE"))
    min_coding_score = resolve_pareto_min_coding_score(
        local_coding_score=local_score,
        explicit_min_coding_score=explicit_min,
    )
    return {
        "local_coding_score": local_score,
        "min_coding_score": min_coding_score,
    }


def resolve_local_capability_config() -> dict[str, Any]:
    """Resolve AAII capability scores for x570 vs gx10 and the Option 7A 4-tier activation gate."""
    x570_parsed = _parse_optional_float(os.getenv("X570_LLM_AAII_SCORE"))
    gx10_parsed = _parse_optional_float(os.getenv("GX10_LLM_AAII_SCORE"))
    gap_parsed = _parse_optional_float(os.getenv("SWITCHYARD_LOCAL_TIER_MIN_AAII_GAP"))
    x570_score = (
        round(x570_parsed, 2) if x570_parsed is not None and x570_parsed >= 0.0 else DEFAULT_X570_LLM_AAII_SCORE
    )
    gx10_score = (
        round(gx10_parsed, 2) if gx10_parsed is not None and gx10_parsed >= 0.0 else DEFAULT_GX10_LLM_AAII_SCORE
    )
    min_gap = (
        round(gap_parsed, 2)
        if gap_parsed is not None and gap_parsed > 0.0
        else DEFAULT_SWITCHYARD_LOCAL_TIER_MIN_AAII_GAP
    )
    local_gap = round(gx10_score - x570_score, 2)
    return {
        "x570_aaii_score": x570_score,
        "gx10_aaii_score": gx10_score,
        "min_aaii_gap": min_gap,
        "local_aaii_gap": local_gap,
        "four_tier_active": local_gap >= min_gap,
    }


def resolve_openrouter_auto_allowed_models(raw: str | None = None) -> list[str]:
    """Return ordered, deduplicated OpenRouter auto-router allowed_models from env or default."""
    source = os.getenv("OPENROUTER_AUTO_ALLOWED_MODELS") if raw is None else raw
    if not source or not source.strip():
        return list(DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS)
    parsed: list[str] = []
    seen: set[str] = set()
    for part in source.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            parsed.append(cleaned)
    return parsed if parsed else list(DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS)


def get_decision_backend() -> str:
    """Return active Switchyard decision backend ('local_system_one' | 'openrouter_decisions' | 'shadow_compare')."""
    raw = (os.getenv("DECISION_BACKEND") or DEFAULT_DECISION_BACKEND).strip().lower()
    if raw in DECISION_BACKENDS:
        return raw
    logger.warning("Unknown DECISION_BACKEND=%r; defaulting to %r", raw, DEFAULT_DECISION_BACKEND)
    return DEFAULT_DECISION_BACKEND


def get_openrouter_decision_config() -> dict[str, Any]:
    """Read OpenRouter /api/v1/decisions backend settings from environment variables."""
    model = (os.getenv("OPENROUTER_DECISION_MODEL") or DEFAULT_OPENROUTER_DECISION_MODEL).strip()
    if not model:
        model = DEFAULT_OPENROUTER_DECISION_MODEL
    parsed_timeout = _parse_optional_float(os.getenv("OPENROUTER_DECISION_TIMEOUT_S"))
    timeout_s = (
        parsed_timeout if parsed_timeout is not None and parsed_timeout > 0.0 else DEFAULT_OPENROUTER_DECISION_TIMEOUT_S
    )
    raw_zdr = (os.getenv("OPENROUTER_DECISION_ZDR") or "true").strip().lower()
    zdr = raw_zdr not in _FALSY_STRINGS
    url = (os.getenv("OPENROUTER_DECISIONS_URL") or OPENROUTER_DECISIONS_URL).strip() or OPENROUTER_DECISIONS_URL
    return {
        "model": model,
        "timeout_s": timeout_s,
        "zdr": zdr,
        "url": url,
    }


def attach_openrouter_decision_fields(
    s1_payload: Mapping[str, Any],
    *,
    model: str = DEFAULT_OPENROUTER_DECISION_MODEL,
    zdr: bool = True,
) -> dict[str, Any]:
    """Decorate a SystemOne request payload with OpenRouter /api/v1/decisions model and ZDR provider policy."""
    payload = dict(s1_payload)
    payload["model"] = model
    if zdr:
        payload["provider"] = {"zdr": True}
    return payload


def build_openrouter_decisions_request(
    questions: Mapping[str, Any],
    input_messages: Sequence[Any],
    *,
    model: str = DEFAULT_OPENROUTER_DECISION_MODEL,
    zdr: bool = True,
    max_chars: int = 2000,
) -> dict[str, Any]:
    """Build an OpenRouter /api/v1/decisions payload by extending build_system_one_request()."""
    base_payload = build_system_one_request(questions, input_messages, max_chars=max_chars)
    return attach_openrouter_decision_fields(base_payload, model=model, zdr=zdr)


def extract_primary_choice(answers: Mapping[str, Any]) -> tuple[str | None, float | None]:
    """Return (selected_id, selected_probability) for the first choice answer in Switchyard format."""
    for ans in answers.values():
        if not isinstance(ans, Mapping):
            continue
        val = ans.get("value")
        if not isinstance(val, Mapping) or val.get("type") != "choice":
            continue
        data = val.get("data")
        if not isinstance(data, Mapping):
            continue
        selected = data.get("selected")
        if not selected:
            continue
        sel_str = str(selected)
        probs = data.get("probabilities")
        prob_val: float | None = None
        if isinstance(probs, Mapping) and sel_str in probs:
            prob_val = _parse_optional_float(str(probs[sel_str]))
        return sel_str, prob_val
    return None, None


def extract_capable_score(answers: Mapping[str, Any]) -> float | None:
    """Return the 'capable' probability from Switchyard decision answers when present."""
    for ans in answers.values():
        if not isinstance(ans, Mapping):
            continue
        val = ans.get("value")
        if not isinstance(val, Mapping) or val.get("type") != "choice":
            continue
        data = val.get("data")
        if not isinstance(data, Mapping):
            continue
        probs = data.get("probabilities")
        if isinstance(probs, Mapping) and "capable" in probs:
            parsed = _parse_optional_float(str(probs["capable"]))
            if parsed is not None:
                return round(_clamp_score(parsed), 4)
    return None


@dataclass(frozen=True)
class SwitchyardDecision:
    """Resolved routing outcome from Switchyard (or LAN fail-closed privacy guard)."""

    route: str
    selected_model: str
    algorithm: str
    evidence: dict[str, Any]
    outcome_id: str = ""
    lan_only: bool = False
    fallback_models: tuple[str, ...] = ()

    def response_headers(self) -> dict[str, str]:
        """Return HTTP headers summarizing the Switchyard decision."""
        headers = {
            "X-Switchyard-Route": self.route,
            "X-Switchyard-Selected": self.selected_model,
            "X-Switchyard-Algorithm": self.algorithm,
        }
        if self.lan_only:
            headers["X-Switchyard-Lan-Only"] = "true"
        raw_penalty = self.evidence.get("cache_penalty")
        if (
            isinstance(raw_penalty, (int, float))
            and not isinstance(raw_penalty, bool)
            and math.isfinite(float(raw_penalty))
        ):
            headers["X-Switchyard-Cache-Penalty"] = f"{float(raw_penalty):.2f}"
        return headers


def is_lan_only_request(headers: Mapping[str, str] | None, body: Mapping[str, Any] | None) -> bool:
    """Return True when X-Lan-Only header or metadata.lan_only mandates LAN-only execution."""
    if headers:
        for key, value in headers.items():
            if key.lower() == "x-lan-only" and str(value).strip().lower() in _TRUTHY_STRINGS:
                return True

    if body:
        metadata = body.get("metadata")
        if isinstance(metadata, Mapping):
            lan_val = metadata.get("lan_only")
            if isinstance(lan_val, bool):
                return lan_val
            if isinstance(lan_val, (int, float)):
                return bool(lan_val)
            if isinstance(lan_val, str):
                return lan_val.strip().lower() in _TRUTHY_STRINGS

    return False


def parse_switchyard_auto_base_threshold(raw: Any) -> float | None:
    """Parse and validate a Switchyard route/auto decision cutoff in [0.05, 0.99], else None."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            val = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(val) or val < MIN_SWITCHYARD_AUTO_BASE_THRESHOLD or val > MAX_SWITCHYARD_AUTO_BASE_THRESHOLD:
        return None
    return round(val, 2)


def resolve_switchyard_auto_base_threshold(override: float | None = None) -> float:
    """Resolve active route/auto decision cutoff from override, SWITCHYARD_AUTO_BASE_THRESHOLD env, or 0.75."""
    if override is not None:
        parsed_override = parse_switchyard_auto_base_threshold(override)
        if parsed_override is not None:
            return parsed_override
    raw_env = os.getenv("SWITCHYARD_AUTO_BASE_THRESHOLD")
    parsed_env = parse_switchyard_auto_base_threshold(raw_env)
    if parsed_env is not None:
        return parsed_env
    if raw_env is not None and raw_env.strip():
        logger.warning(
            "Invalid SWITCHYARD_AUTO_BASE_THRESHOLD=%r; defaulting to %.2f",
            raw_env,
            DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD,
        )
    return DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD


def is_escalated_target(model: str) -> bool:
    """Return True when a resolved Switchyard target executes off-LAN (cloud escalation)."""
    cleaned = model.strip()
    return bool(cleaned) and not cleaned.startswith(_LOCAL_TARGET_PREFIXES)


def target_tier_rank(
    model: str,
    *,
    auto_capable_target: str = DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET,
    capable_target: str = DEFAULT_SWITCHYARD_CAPABLE_TARGET,
) -> int:
    """Return monotonic capability tier rank: 0=local, 1=mid-tier cloud, 2=frontier cloud."""
    cleaned = model.strip()
    if not cleaned or cleaned.startswith(_LOCAL_TARGET_PREFIXES):
        return 0
    if cleaned != capable_target and (cleaned == auto_capable_target or cleaned == "free-cloud-auto"):
        return 1
    return 2


def route_max_tier_rank(route: str) -> int:
    """Return maximum escalation tier rank reachable on the given Switchyard route."""
    if route == LAN_AUTO_ROUTE:
        return 0
    return 1 if route == "route/free-overflow" else 2


def parse_switchyard_cache_aware_max_penalty(raw: Any) -> float | None:
    """Parse Option 2B cache-aware max penalty: 0.0 (disabled / Option 2A) or [1.0, 50.0]."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            val = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(val):
        return None
    if val == 0.0:
        return 0.0
    if MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY <= val <= MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY:
        return round(val, 2)
    return None


def resolve_switchyard_cache_aware_max_penalty(override: float | None = None) -> float:
    """Resolve active Option 2B max penalty from override, SWITCHYARD_CACHE_AWARE_MAX_PENALTY, or 0.0."""
    if override is not None:
        parsed_override = parse_switchyard_cache_aware_max_penalty(override)
        if parsed_override is not None:
            return parsed_override
    raw_env = os.getenv("SWITCHYARD_CACHE_AWARE_MAX_PENALTY")
    parsed_env = parse_switchyard_cache_aware_max_penalty(raw_env)
    if parsed_env is not None:
        return parsed_env
    if raw_env is not None and raw_env.strip():
        logger.warning(
            "Invalid SWITCHYARD_CACHE_AWARE_MAX_PENALTY=%r; defaulting to %.1f",
            raw_env,
            DEFAULT_SWITCHYARD_CACHE_AWARE_MAX_PENALTY,
        )
    return DEFAULT_SWITCHYARD_CACHE_AWARE_MAX_PENALTY


@dataclass(frozen=True)
class SessionUsageSnapshot:
    """Last observed token usage for a routed session (Option 2B cache-aware guard)."""

    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int


def parse_session_usage_snapshot(raw: Mapping[str, Any] | None) -> SessionUsageSnapshot | None:
    """Validate and deserialize a persisted session usage mapping."""
    if not isinstance(raw, Mapping):
        return None
    model = str(raw.get("model") or "").strip()
    if not model:
        return None
    try:
        prompt_tokens = int(raw.get("prompt_tokens", 0))
        cached_tokens = int(raw.get("cached_tokens", 0))
        completion_tokens = int(raw.get("completion_tokens", 0))
    except (TypeError, ValueError):
        return None
    if prompt_tokens <= 0 or cached_tokens < 0 or completion_tokens < 0:
        return None
    return SessionUsageSnapshot(
        model=model,
        prompt_tokens=prompt_tokens,
        cached_tokens=min(cached_tokens, prompt_tokens),
        completion_tokens=completion_tokens,
    )


def is_hard_escalation(evidence: Mapping[str, Any]) -> bool:
    """Return True when Switchyard evidence marks a hard failure/stall/override escalation."""
    source = str(evidence.get("source") or "").strip().lower()
    return (
        source in HARD_ESCALATION_SOURCES or bool(evidence.get("wrong_signal")) or bool(evidence.get("override_reason"))
    )


def evaluate_cache_aware_upgrade(
    usage: SessionUsageSnapshot,
    *,
    max_penalty: float,
) -> dict[str, Any]:
    """Evaluate Option 2B cold-cache penalty for a soft Tier 1 -> Tier 2 upgrade."""
    if usage.prompt_tokens <= 0 or usage.cached_tokens <= 0:
        return {"block": False}
    cached_in = min(usage.cached_tokens, usage.prompt_tokens)
    fresh_in = usage.prompt_tokens - cached_in
    out = max(0, usage.completion_tokens)
    stay_cost = (
        fresh_in * TIER1_INPUT_USD_PER_M + cached_in * TIER1_CACHE_READ_USD_PER_M + out * TIER1_OUTPUT_USD_PER_M
    ) / 1_000_000.0
    same_usage_cost = (
        fresh_in * TIER2_INPUT_USD_PER_M + cached_in * TIER2_CACHE_READ_USD_PER_M + out * TIER2_OUTPUT_USD_PER_M
    ) / 1_000_000.0
    switch_cost = (usage.prompt_tokens * TIER2_INPUT_USD_PER_M + out * TIER2_OUTPUT_USD_PER_M) / 1_000_000.0
    cache_penalty = switch_cost / same_usage_cost
    return {
        "block": switch_cost > stay_cost and cache_penalty > max_penalty,
        "cache_penalty": round(cache_penalty, 4),
        "stay_cost": round(stay_cost, 6),
        "switch_cost": round(switch_cost, 6),
        "same_usage_cost": round(same_usage_cost, 6),
    }


def _resolve_target_names(
    capable_target: str | None = None,
    auto_capable_target: str | None = None,
) -> tuple[str, str]:
    resolved_capable = (
        capable_target or os.getenv("SWITCHYARD_CAPABLE_TARGET") or DEFAULT_SWITCHYARD_CAPABLE_TARGET
    ).strip() or DEFAULT_SWITCHYARD_CAPABLE_TARGET
    resolved_auto_capable = (
        auto_capable_target or os.getenv("SWITCHYARD_AUTO_CAPABLE_TARGET") or DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET
    ).strip() or DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET
    return resolved_capable, resolved_auto_capable


def _format_toml_string_array(items: Sequence[str]) -> str:
    return "[" + ", ".join(f'"{item}"' for item in items) + "]"


def resolve_switchyard_ratchet_ttl_seconds(override: int | None = None) -> int:
    """Resolve sliding TTL (seconds) for Switchyard session-sticky escalation pins (0 disables)."""
    if override is not None:
        return override if override >= 0 else DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    raw_env = os.getenv("SWITCHYARD_RATCHET_TTL_SECONDS")
    if raw_env is None or not raw_env.strip():
        return DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    try:
        parsed = int(raw_env.strip())
    except ValueError:
        logger.warning(
            "Invalid SWITCHYARD_RATCHET_TTL_SECONDS=%r; defaulting to %d",
            raw_env,
            DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS,
        )
        return DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    if parsed < 0:
        logger.warning(
            "Negative SWITCHYARD_RATCHET_TTL_SECONDS=%r; defaulting to %d",
            raw_env,
            DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS,
        )
        return DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    return parsed


def build_switchyard_toml(
    litellm_url: str,
    router_url: str,
    capable_target: str | None = None,
    auto_base_threshold: float | None = None,
    auto_capable_target: str | None = None,
) -> str:
    """Build the Switchyard v0.5.0 schema_version=1 TOML policy with 3-tier pools and tool_semantics."""
    litellm_base = f"{litellm_url.rstrip('/')}/v1"
    decisions_endpoint = f"{router_url.rstrip('/')}/v1/decisions"
    resolved_capable, resolved_auto_capable = _resolve_target_names(
        capable_target=capable_target,
        auto_capable_target=auto_capable_target,
    )
    resolved_threshold = resolve_switchyard_auto_base_threshold(auto_base_threshold)
    new_tools_toml = _format_toml_string_array(SWITCHYARD_STAGE_NEW_TOOLS)
    positions_toml = "[" + ", ".join(f"{pos:.2f}" for pos in DEFAULT_SWITCHYARD_POOL_POSITIONS) + "]"
    return f"""schema_version = 1

[llm_clients.litellm]
format = "openai_chat"
base_url = "{litellm_base}"

[decision_clients.decisions]
format = "openai_decisions"
endpoint = "{decisions_endpoint}"
api_key_env = "LITELLM_MASTER_KEY"
timeout_ms = 5000

[targets.efficient]
id = "local-llm"
llm_client = "litellm"

[targets.local_x570]
id = "local-llm-x570"
llm_client = "litellm"

[targets.local_gx10]
id = "local-llm-gx10"
llm_client = "litellm"

[targets.capable]
id = "{resolved_capable}"
llm_client = "litellm"

[targets.auto_capable]
id = "{resolved_auto_capable}"
llm_client = "litellm"

[targets.free_cloud]
id = "free-cloud-auto"
llm_client = "litellm"

[decision_targets.classifier]
id = "local-classifier"
decision_client = "decisions"

[routes.stage_coding]
id = "route/stage-coding"
type = "stage_router"
capable_target = "capable"
efficient_target = "efficient"
picker = "efficient_first"
confidence_threshold = 0.5
recent_turn_window = 3

[routes.stage_coding.pool]
targets = ["efficient", "auto_capable", "capable"]
positions = {positions_toml}

[routes.stage_coding.tool_semantics]
new = {new_tools_toml}

[routes.stage_coding.handoff_notes]
escalation_note = "[router-guidance] Escalating to a more capable model after signs of stalling or repeated failures. Re-evaluate the problem state directly."
only_on_wrong_signal_escalation = true

[routes.plan_execute]
id = "route/plan-execute"
type = "stage_router"
capable_target = "capable"
efficient_target = "efficient"
picker = "capable_first"
confidence_threshold = 0.5
recent_turn_window = 3

[routes.plan_execute.pool]
targets = ["efficient", "auto_capable", "capable"]
positions = {positions_toml}

[routes.plan_execute.tool_semantics]
new = {new_tools_toml}

[routes.lan_auto]
id = "{LAN_AUTO_ROUTE}"
type = "stage_router"
capable_target = "local_gx10"
efficient_target = "local_x570"
picker = "efficient_first"
confidence_threshold = 0.5
recent_turn_window = 3

[routes.lan_auto.tool_semantics]
new = {new_tools_toml}

[routes.auto]
id = "route/auto"
type = "composite"

[routes.auto.classifier]
target = "classifier"
classify_trigger = "user_turn"
fail_open = true

[routes.auto.classifier.decision]
cutoff = {resolved_threshold:.2f}

[routes.auto.stage]
capable_target = "capable"
efficient_target = "efficient"
efficient_first_threshold = 0.5
capable_first_threshold = 0.2

[routes.auto.stage.pool]
targets = ["efficient", "auto_capable", "capable"]
positions = {positions_toml}

[routes.auto.stage.tool_semantics]
new = {new_tools_toml}

[routes.free_overflow]
id = "route/free-overflow"
type = "stage_router"
capable_target = "free_cloud"
efficient_target = "efficient"
picker = "efficient_first"
confidence_threshold = 0.5
recent_turn_window = 3
"""


def _extract_ir_message_text(message: Any) -> str:
    """Extract plain text from a Switchyard IR input message."""
    if not isinstance(message, Mapping):
        return str(message)
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and "text" in block:
                parts.append(str(block.get("text") or ""))
        return " ".join(part for part in parts if part)
    return str(content)


def _format_ir_transcript(input_messages: Sequence[Any], max_chars: int = 2000) -> str:
    """Render Switchyard IR messages as a tail-truncated transcript."""
    transcript_lines: list[str] = []
    for msg in input_messages:
        role = str(msg.get("role") or "user") if isinstance(msg, Mapping) else "user"
        text = _extract_ir_message_text(msg).strip()
        if text:
            transcript_lines.append(f"[{role}] {text}")
    joined_transcript = "\n".join(transcript_lines)
    if len(joined_transcript) > max_chars:
        joined_transcript = joined_transcript[-max_chars:]
    return joined_transcript


def build_decision_prompt(
    question_cfg: Mapping[str, Any],
    input_messages: Sequence[Any],
    max_chars: int = 2000,
) -> list[dict[str, str]]:
    """Format a Switchyard decision question + IR messages into an OpenAI chat prompt."""
    instructions = str(question_cfg.get("instructions") or "").strip()
    kind = question_cfg.get("kind")
    data = kind.get("data") if isinstance(kind, Mapping) else {}
    raw_options = data.get("options") if isinstance(data, Mapping) else []
    option_lines: list[str] = []
    option_ids: list[str] = []
    if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        for opt in raw_options:
            if isinstance(opt, Mapping) and opt.get("id"):
                opt_id = str(opt["id"])
                opt_desc = str(opt.get("description") or "").strip()
                option_ids.append(opt_id)
                option_lines.append(f"- {opt_id}: {opt_desc}" if opt_desc else f"- {opt_id}")

    joined_transcript = _format_ir_transcript(input_messages, max_chars=max_chars)

    opts_str = ", ".join(option_ids) if option_ids else "efficient, capable"
    system_parts = [
        "You are a routing decision classifier.",
        f"Reply with ONLY one option ID from [{opts_str}].",
    ]
    if instructions:
        system_parts.append(instructions)
    if option_lines:
        system_parts.append("Options:\n" + "\n".join(option_lines))

    return [
        {"role": "system", "content": "\n\n".join(system_parts)},
        {"role": "user", "content": joined_transcript or "[empty input]"},
    ]


def parse_decision_logprobs(
    resp_json: Mapping[str, Any],
    option_ids: Sequence[str],
) -> tuple[str, dict[str, float]]:
    """Extract selected choice and normalized probabilities from classifier response + logprobs."""
    cleaned_options = [str(opt) for opt in option_ids if str(opt)]
    if not cleaned_options:
        return ("", {})

    choices = resp_json.get("choices")
    first_choice = choices[0] if isinstance(choices, Sequence) and choices else {}
    scores: dict[str, float] = {opt: 0.0 for opt in cleaned_options}

    if isinstance(first_choice, Mapping):
        logprobs = first_choice.get("logprobs")
        content_lp = logprobs.get("content") if isinstance(logprobs, Mapping) else None
        first_token = content_lp[0] if isinstance(content_lp, Sequence) and content_lp else None
        top_lp = first_token.get("top_logprobs") if isinstance(first_token, Mapping) else None
        if isinstance(top_lp, Sequence):
            for candidate in top_lp:
                if not isinstance(candidate, Mapping):
                    continue
                token = str(candidate.get("token") or "").strip().lower()
                raw_lp = candidate.get("logprob")
                if not token or not isinstance(raw_lp, (int, float)):
                    continue
                prob = math.exp(float(raw_lp))
                for opt in cleaned_options:
                    opt_low = opt.lower()
                    if token == opt_low or (len(token) >= 2 and opt_low.startswith(token)):
                        scores[opt] += prob
                        break

    total_lp_prob = sum(scores.values())
    if total_lp_prob > 0.0:
        normalized = {opt: round(val / total_lp_prob, 6) for opt, val in scores.items()}
        best = max(normalized, key=lambda k: normalized[k])
        return (best, normalized)

    message = first_choice.get("message") if isinstance(first_choice, Mapping) else None
    raw_text = str(message.get("content") or "").strip().lower() if isinstance(message, Mapping) else ""
    matched: str | None = None
    if raw_text:
        for opt in cleaned_options:
            if raw_text == opt.lower():
                matched = opt
                break
        if matched is None:
            for opt in cleaned_options:
                if opt.lower() in raw_text:
                    matched = opt
                    break

    if matched is not None:
        if len(cleaned_options) == 1:
            return (matched, {matched: 1.0})
        rest = round(0.15 / (len(cleaned_options) - 1), 6)
        probs = {opt: (0.85 if opt == matched else rest) for opt in cleaned_options}
        return (matched, probs)

    default_choice = "efficient" if "efficient" in cleaned_options else cleaned_options[0]
    uniform = round(1.0 / len(cleaned_options), 6)
    return (default_choice, {opt: uniform for opt in cleaned_options})


async def evaluate_decisions(
    payload: Mapping[str, Any],
    *,
    call_classifier_fn: Callable[[list[dict[str, str]]], Awaitable[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Evaluate all Switchyard decision questions in payload against local-classifier."""
    questions = payload.get("questions")
    if not isinstance(questions, Mapping):
        questions = {}
    input_msgs = payload.get("input")
    if not isinstance(input_msgs, Sequence) or isinstance(input_msgs, (str, bytes)):
        input_msgs = []

    answers: dict[str, Any] = {}
    for q_name, q_cfg in questions.items():
        if not isinstance(q_cfg, Mapping):
            continue
        kind = q_cfg.get("kind")
        data = kind.get("data") if isinstance(kind, Mapping) else {}
        raw_options = data.get("options") if isinstance(data, Mapping) else None
        opts_seq: Sequence[Any] = (
            raw_options if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)) else ()
        )
        option_ids = [str(opt["id"]) for opt in opts_seq if isinstance(opt, Mapping) and opt.get("id")] or [
            "capable",
            "efficient",
        ]
        prompt_messages = build_decision_prompt(q_cfg, input_msgs)
        resp_json = await call_classifier_fn(prompt_messages)
        selected, probs = parse_decision_logprobs(resp_json, option_ids)
        answers[str(q_name)] = {
            "value": {
                "type": "choice",
                "data": {
                    "selected": selected,
                    "probabilities": probs,
                },
            }
        }
    return {"answers": answers}


def normalize_openai_messages(
    payload: Mapping[str, Any],
    translation_engine: TranslationEngine | None = None,
) -> dict[str, Any]:
    """Convert an incoming OpenAI /v1/chat/completions payload into Switchyard IR request."""
    engine = translation_engine or TranslationEngine()
    minimal_payload = {
        "model": str(payload.get("model") or "route/stage-coding"),
        "messages": list(payload.get("messages") or []),
        "stream": bool(payload.get("stream", False)),
    }
    decoded = engine.decode_request(WireFormat.OPENAI_CHAT, minimal_payload)
    request_ir: dict[str, Any] = decoded["request"]
    return request_ir


def build_system_one_request(
    questions: Mapping[str, Any],
    input_messages: Sequence[Any],
    max_chars: int = 2000,
) -> dict[str, Any]:
    """Translate Switchyard CallDecision inputs into a llama-server /v1/systemone payload."""
    state = _format_ir_transcript(input_messages, max_chars=max_chars)
    s1_questions: dict[str, Any] = {}
    for q_name, q_cfg in questions.items():
        if not isinstance(q_cfg, Mapping):
            continue
        instructions = str(q_cfg.get("instructions") or "").strip()
        kind = q_cfg.get("kind")
        kind_type = str(kind.get("type") or "choice").strip().lower() if isinstance(kind, Mapping) else "choice"
        data = kind.get("data") if isinstance(kind, Mapping) else {}
        if kind_type == "boolean":
            s1_q: dict[str, Any] = {"type": "noul", "instructions": instructions}
        elif kind_type == "score":
            s1_q = {"type": "score", "instructions": instructions}
            if isinstance(data, Mapping):
                for bound_key in ("min", "max", "min_score", "max_score"):
                    if bound_key in data and data[bound_key] is not None:
                        s1_q[bound_key] = data[bound_key]
        else:
            raw_options = data.get("options") if isinstance(data, Mapping) else None
            criteria: dict[str, str] = {}
            if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
                for opt in raw_options:
                    if isinstance(opt, Mapping) and opt.get("id"):
                        opt_id = str(opt["id"])
                        criteria[opt_id] = str(opt.get("description") or opt_id).strip()
            if not criteria:
                criteria = {"efficient": "efficient", "capable": "capable"}
            s1_q = {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        s1_questions[str(q_name)] = s1_q
    payload: dict[str, Any] = {"state": state, "questions": s1_questions}
    return _nfc_normalize(payload)


def parse_system_one_response(
    response_data: Mapping[str, Any],
    questions: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert llama-server /v1/systemone answers back into Switchyard decision answers."""
    raw_answers = response_data.get("answers")
    answers_map = raw_answers if isinstance(raw_answers, Mapping) else {}
    parsed: dict[str, Any] = {}
    for q_name, q_cfg in questions.items():
        if not isinstance(q_cfg, Mapping):
            continue
        q_key = str(q_name)
        ans = answers_map.get(q_key)
        ans_map = ans if isinstance(ans, Mapping) else {}
        kind = q_cfg.get("kind")
        kind_type = str(kind.get("type") or "choice").strip().lower() if isinstance(kind, Mapping) else "choice"
        data = kind.get("data") if isinstance(kind, Mapping) else {}

        if kind_type == "boolean":
            raw_val = ans_map.get("value", ans_map.get("choice", False))
            if isinstance(raw_val, bool):
                bool_val = raw_val
            else:
                bool_val = str(raw_val).strip().lower() in _TRUTHY_STRINGS
            parsed[q_key] = {"value": {"type": "boolean", "data": bool_val}}
        elif kind_type == "score":
            raw_score = ans_map.get("score", ans_map.get("value", 0.0))
            try:
                score_val = float(raw_score)
            except (TypeError, ValueError):
                score_val = 0.0
            parsed[q_key] = {"value": {"type": "score", "data": score_val}}
        else:
            raw_options = data.get("options") if isinstance(data, Mapping) else None
            opts_seq: Sequence[Any] = (
                raw_options if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)) else ()
            )
            option_ids = [str(opt["id"]) for opt in opts_seq if isinstance(opt, Mapping) and opt.get("id")] or [
                "capable",
                "efficient",
            ]
            raw_probs = ans_map.get("probabilities")
            probs: dict[str, float] = {}
            if isinstance(raw_probs, Mapping):
                for opt_id in option_ids:
                    if opt_id in raw_probs:
                        try:
                            probs[opt_id] = max(0.0, float(raw_probs[opt_id]))
                        except (TypeError, ValueError):
                            pass
            if probs:
                total = sum(probs.values())
                if total > 0.0:
                    probs = {k: round(v / total, 6) for k, v in probs.items()}
                    for opt_id in option_ids:
                        probs.setdefault(opt_id, 0.0)
                else:
                    probs = {}
            selected = str(ans_map.get("choice") or "")
            if selected not in option_ids:
                if probs:
                    selected = max(option_ids, key=lambda k: probs.get(k, 0.0))
                else:
                    selected = "efficient" if "efficient" in option_ids else option_ids[0]
            if not probs:
                if len(option_ids) == 1:
                    probs = {selected: 1.0}
                else:
                    rest = round(0.15 / (len(option_ids) - 1), 6)
                    probs = {opt: (0.85 if opt == selected else rest) for opt in option_ids}
            parsed[q_key] = {
                "value": {
                    "type": "choice",
                    "data": {
                        "selected": selected,
                        "probabilities": probs,
                    },
                }
            }
    return parsed


async def evaluate_decisions_system_one(
    payload: Mapping[str, Any],
    *,
    call_system_one_fn: Callable[[dict[str, Any]], Awaitable[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Evaluate all Switchyard decision questions in payload against /v1/systemone."""
    questions = payload.get("questions")
    if not isinstance(questions, Mapping):
        questions = {}
    input_msgs = payload.get("input")
    if not isinstance(input_msgs, Sequence) or isinstance(input_msgs, (str, bytes)):
        input_msgs = []
    if not any(isinstance(v, Mapping) for v in questions.values()):
        return {"answers": {}}
    s1_payload = build_system_one_request(questions, input_msgs)
    s1_resp = await call_system_one_fn(s1_payload)
    return {"answers": parse_system_one_response(s1_resp, questions)}


class SwitchyardEngine:
    """Hosts NVIDIA NeMo Switchyard v0.5.0 policies with monotonic tier ratchet & Option 2B cache guard."""

    def __init__(
        self,
        *,
        litellm_url: str,
        router_url: str,
        capable_target: str | None = None,
        auto_base_threshold: float | None = None,
        auto_capable_target: str | None = None,
        ratchet_ttl_seconds: int | None = None,
        max_ratchet_pins: int = DEFAULT_SWITCHYARD_RATCHET_MAX_ENTRIES,
        ratchet_get_fn: Callable[[str, str], Awaitable[str | None]] | None = None,
        ratchet_set_fn: Callable[[str, str, str, int], Awaitable[None]] | None = None,
        cache_aware_max_penalty: float | None = None,
        usage_get_fn: Callable[[str], Awaitable[Mapping[str, Any] | None]] | None = None,
        usage_set_fn: Callable[[str, Mapping[str, Any], int], Awaitable[None]] | None = None,
    ) -> None:
        self._litellm_url = litellm_url
        self._router_url = router_url
        self._capable_target = capable_target
        self._auto_capable_target = auto_capable_target
        self._resolved_capable_target, self._resolved_auto_capable_target = _resolve_target_names(
            capable_target=capable_target,
            auto_capable_target=auto_capable_target,
        )
        self.auto_base_threshold = resolve_switchyard_auto_base_threshold(auto_base_threshold)
        self.cache_aware_max_penalty = resolve_switchyard_cache_aware_max_penalty(cache_aware_max_penalty)
        self._ratchet_ttl_seconds = resolve_switchyard_ratchet_ttl_seconds(ratchet_ttl_seconds)
        self._max_ratchet_pins = max(1, int(max_ratchet_pins))
        self._ratchet_get_fn = ratchet_get_fn
        self._ratchet_set_fn = ratchet_set_fn
        self._usage_get_fn = usage_get_fn
        self._usage_set_fn = usage_set_fn
        self._ratchet_pins: dict[tuple[str, str], tuple[str, float]] = {}
        self._session_usage: dict[str, tuple[SessionUsageSnapshot, float]] = {}
        self.toml = build_switchyard_toml(
            litellm_url=litellm_url,
            router_url=router_url,
            capable_target=capable_target,
            auto_base_threshold=self.auto_base_threshold,
            auto_capable_target=auto_capable_target,
        )
        self._translator = TranslationEngine()
        self._algorithms: dict[str, Any] | None = None

    def reset_ratchet(self) -> None:
        """Clear in-memory session escalation ratchet pins and usage snapshots (primarily for tests)."""
        self._ratchet_pins.clear()
        self._session_usage.clear()

    def _tier_rank(self, model: str) -> int:
        return target_tier_rank(
            model,
            auto_capable_target=self._resolved_auto_capable_target,
            capable_target=self._resolved_capable_target,
        )

    def _get_local_ratchet_pin(self, route: str, session_id: str) -> str | None:
        key = (route, session_id)
        entry = self._ratchet_pins.get(key)
        if entry is None:
            return None
        model, expires_at = entry
        now = time.monotonic()
        if now >= expires_at:
            self._ratchet_pins.pop(key, None)
            return None
        self._ratchet_pins[key] = (model, now + self._ratchet_ttl_seconds)
        return model

    def _set_local_ratchet_pin(self, route: str, session_id: str, model: str) -> None:
        now = time.monotonic()
        if len(self._ratchet_pins) >= self._max_ratchet_pins and (route, session_id) not in self._ratchet_pins:
            expired = [k for k, (_, exp) in self._ratchet_pins.items() if now >= exp]
            for k in expired:
                self._ratchet_pins.pop(k, None)
            if len(self._ratchet_pins) >= self._max_ratchet_pins:
                self._ratchet_pins.pop(next(iter(self._ratchet_pins)))
        self._ratchet_pins[(route, session_id)] = (model, now + self._ratchet_ttl_seconds)

    def _get_local_session_usage(self, session_id: str) -> SessionUsageSnapshot | None:
        entry = self._session_usage.get(session_id)
        if entry is None:
            return None
        snap, expires_at = entry
        now = time.monotonic()
        if now >= expires_at:
            self._session_usage.pop(session_id, None)
            return None
        self._session_usage[session_id] = (snap, now + self._ratchet_ttl_seconds)
        return snap

    def _set_local_session_usage(self, session_id: str, snapshot: SessionUsageSnapshot) -> None:
        now = time.monotonic()
        if len(self._session_usage) >= self._max_ratchet_pins and session_id not in self._session_usage:
            expired = [k for k, (_, exp) in self._session_usage.items() if now >= exp]
            for k in expired:
                self._session_usage.pop(k, None)
            if len(self._session_usage) >= self._max_ratchet_pins:
                self._session_usage.pop(next(iter(self._session_usage)))
        self._session_usage[session_id] = (snapshot, now + self._ratchet_ttl_seconds)

    async def record_session_usage(
        self,
        session_id: str,
        *,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Persist last observed token usage for a session (in-memory + Valkey, fail-open)."""
        clean_sid = session_id.strip()
        if self._ratchet_ttl_seconds <= 0 or not clean_sid:
            return
        snap = parse_session_usage_snapshot(
            {
                "model": model,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
            }
        )
        if snap is None:
            return
        self._set_local_session_usage(clean_sid, snap)
        if self._usage_set_fn is None:
            return
        payload = {
            "model": snap.model,
            "prompt_tokens": snap.prompt_tokens,
            "cached_tokens": snap.cached_tokens,
            "completion_tokens": snap.completion_tokens,
        }
        try:
            await self._usage_set_fn(clean_sid, payload, self._ratchet_ttl_seconds)
        except Exception as exc:
            logger.warning("Switchyard usage persist failed (%s); kept in-memory", type(exc).__name__)

    async def _lookup_session_usage(self, session_id: str) -> SessionUsageSnapshot | None:
        if self._ratchet_ttl_seconds <= 0:
            return None
        local = self._get_local_session_usage(session_id)
        if local is not None:
            return local
        if self._usage_get_fn is None:
            return None
        try:
            remote = await self._usage_get_fn(session_id)
        except Exception as exc:
            logger.warning("Switchyard usage lookup failed (%s); continuing", type(exc).__name__)
            return None
        snap = parse_session_usage_snapshot(remote)
        if snap is not None:
            self._set_local_session_usage(session_id, snap)
            return snap
        return None

    @staticmethod
    def _is_valid_ratchet_pin(route: str, model: str) -> bool:
        cleaned = model.strip()
        if not cleaned:
            return False
        if route.startswith(LAN_RATCHET_ROUTE_PREFIX):
            return cleaned == "local-llm-gx10"
        if route == "route/plan-execute":
            if cleaned.startswith(PLAN_EXECUTE_STEPPED_DOWN_PREFIX):
                return bool(cleaned[len(PLAN_EXECUTE_STEPPED_DOWN_PREFIX) :])
            if cleaned.startswith(PLAN_EXECUTE_REESCALATED_PREFIX):
                return is_escalated_target(cleaned[len(PLAN_EXECUTE_REESCALATED_PREFIX) :])
        return is_escalated_target(cleaned)

    async def _lookup_ratchet_pin(self, route: str, session_id: str) -> str | None:
        if self._ratchet_ttl_seconds <= 0:
            return None
        local = self._get_local_ratchet_pin(route, session_id)
        if local is not None:
            return local
        if self._ratchet_get_fn is None:
            return None
        try:
            remote = await self._ratchet_get_fn(route, session_id)
        except Exception as exc:
            logger.warning("Switchyard ratchet lookup failed for route=%s (%s); continuing", route, exc)
            return None
        if isinstance(remote, str) and self._is_valid_ratchet_pin(route, remote):
            cleaned = remote.strip()
            self._set_local_ratchet_pin(route, session_id, cleaned)
            return cleaned
        return None

    async def _latch_ratchet_pin(self, route: str, session_id: str, model: str) -> None:
        if self._ratchet_ttl_seconds <= 0 or not self._is_valid_ratchet_pin(route, model):
            return
        cleaned = model.strip()
        self._set_local_ratchet_pin(route, session_id, cleaned)
        if self._ratchet_set_fn is None:
            return
        try:
            await self._ratchet_set_fn(route, session_id, cleaned, self._ratchet_ttl_seconds)
        except Exception as exc:
            logger.warning("Switchyard ratchet persist failed for route=%s (%s); kept in-memory", route, exc)

    def set_auto_base_threshold(self, threshold: float) -> float:
        """Update route/auto decision cutoff dynamically and invalidate compiled algorithms."""
        parsed = parse_switchyard_auto_base_threshold(threshold)
        if parsed is None:
            raise ValueError(
                f"auto_base_threshold must be within [{MIN_SWITCHYARD_AUTO_BASE_THRESHOLD:.2f}, "
                f"{MAX_SWITCHYARD_AUTO_BASE_THRESHOLD:.2f}]"
            )
        if parsed != self.auto_base_threshold:
            self.auto_base_threshold = parsed
            self.toml = build_switchyard_toml(
                litellm_url=self._litellm_url,
                router_url=self._router_url,
                capable_target=self._capable_target,
                auto_base_threshold=parsed,
                auto_capable_target=self._auto_capable_target,
            )
            self._algorithms = None
        return self.auto_base_threshold

    def set_cache_aware_max_penalty(self, value: float) -> float:
        """Update Option 2B cache-aware max penalty dynamically (0.0 disables, [1.0, 50.0] enables)."""
        parsed = parse_switchyard_cache_aware_max_penalty(value)
        if parsed is None:
            raise ValueError(
                f"cache_aware_max_penalty must be 0.0 (disabled) or within "
                f"[{MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY:.1f}, {MAX_SWITCHYARD_CACHE_AWARE_MAX_PENALTY:.1f}]"
            )
        self.cache_aware_max_penalty = parsed
        return self.cache_aware_max_penalty

    def _get_algorithms(self) -> dict[str, Any]:
        if self._algorithms is None:
            factory = AlgorithmFactory.from_toml(self.toml)
            self._algorithms = factory.build_configured()
        return self._algorithms

    @staticmethod
    def _resolve_target_model(target_map: Mapping[str, Mapping[str, Any]], key: str) -> str:
        entry = target_map.get(key)
        if isinstance(entry, Mapping) and entry.get("id"):
            return str(entry["id"])
        return key

    async def _apply_ratchet_policy(
        self,
        *,
        route: str,
        clean_sid: str,
        locked_model: str | None,
        locked_rank: int,
        selected: str,
        algorithm: str,
        evidence: dict[str, Any],
        outcome_id: str,
        fallbacks: tuple[str, ...],
        capable_score: float | None = None,
    ) -> SwitchyardDecision:
        """Apply plan-execute step-down latch, route/auto Tier-1/4-tier mapping, monotonic ratchet, and Option 2B."""
        if route == "route/plan-execute" and locked_model is not None:
            if locked_model.startswith(PLAN_EXECUTE_STEPPED_DOWN_PREFIX):
                stepped_model = locked_model[len(PLAN_EXECUTE_STEPPED_DOWN_PREFIX) :]
                if is_hard_escalation(evidence):
                    target_cap = self._resolved_capable_target
                    await self._latch_ratchet_pin(route, clean_sid, f"{PLAN_EXECUTE_REESCALATED_PREFIX}{target_cap}")
                    return SwitchyardDecision(
                        route=route,
                        selected_model=target_cap,
                        algorithm="plan_execute_re_escalate",
                        evidence={
                            **evidence,
                            "re_escalated_from": stepped_model,
                            "re_escalated_to": target_cap,
                        },
                        outcome_id=outcome_id,
                        fallback_models=("local-llm",),
                    )
                await self._latch_ratchet_pin(route, clean_sid, locked_model)
                return SwitchyardDecision(
                    route=route,
                    selected_model=stepped_model,
                    algorithm="plan_execute_latch",
                    evidence={
                        **evidence,
                        "source": "plan_execute_step_down_latch",
                        "latched_model": stepped_model,
                        "proposed_model": selected,
                    },
                    outcome_id=outcome_id,
                    fallback_models=("local-llm",),
                )
            proposed_plan_rank = self._tier_rank(selected)
            if locked_rank >= 2 and proposed_plan_rank < locked_rank and not is_hard_escalation(evidence):
                await self._latch_ratchet_pin(route, clean_sid, f"{PLAN_EXECUTE_STEPPED_DOWN_PREFIX}{selected}")
                return SwitchyardDecision(
                    route=route,
                    selected_model=selected,
                    algorithm="plan_execute_step_down",
                    evidence={
                        **evidence,
                        "stepped_down_from": locked_model,
                        "stepped_down_to": selected,
                    },
                    outcome_id=outcome_id,
                    fallback_models=fallbacks,
                )

        if route == "route/auto" and evidence.get("source") == "decision_classifier":
            if evidence.get("verdict") == "capable":
                selected = self._resolved_auto_capable_target
            elif resolve_local_capability_config()["four_tier_active"] and capable_score is not None:
                band_low = max(0.0, self.auto_base_threshold - _FOUR_TIER_LOCAL_BAND_WIDTH)
                if capable_score >= band_low:
                    selected = "local-llm-gx10"
                    evidence = {**evidence, "local_tier_band": "gx10", "capable_score": capable_score}
                else:
                    selected = "local-llm-x570"
                    evidence = {**evidence, "local_tier_band": "x570", "capable_score": capable_score}

        proposed_rank = self._tier_rank(selected)
        if locked_model is not None:
            if proposed_rank < locked_rank:
                await self._latch_ratchet_pin(route, clean_sid, locked_model)
                return SwitchyardDecision(
                    route=route,
                    selected_model=locked_model,
                    algorithm="session_ratchet",
                    evidence={
                        **evidence,
                        "source": "session_escalation_ratchet",
                        "locked_model": locked_model,
                        "clamped_from": selected,
                    },
                    outcome_id=outcome_id,
                    fallback_models=("local-llm",),
                )
            if (
                locked_rank == 1
                and proposed_rank >= 2
                and self.cache_aware_max_penalty >= MIN_SWITCHYARD_CACHE_AWARE_MAX_PENALTY
                and not is_hard_escalation(evidence)
            ):
                usage = await self._lookup_session_usage(clean_sid)
                if usage is not None and self._tier_rank(usage.model) == 1:
                    check = evaluate_cache_aware_upgrade(usage, max_penalty=self.cache_aware_max_penalty)
                    if check["block"]:
                        await self._latch_ratchet_pin(route, clean_sid, locked_model)
                        return SwitchyardDecision(
                            route=route,
                            selected_model=locked_model,
                            algorithm="cache_aware_stay",
                            evidence={
                                **evidence,
                                "cache_penalty": check["cache_penalty"],
                                "stay_cost": check["stay_cost"],
                                "switch_cost": check["switch_cost"],
                                "same_usage_cost": check["same_usage_cost"],
                                "max_cache_penalty": self.cache_aware_max_penalty,
                                "blocked_target": selected,
                            },
                            outcome_id=outcome_id,
                            fallback_models=("local-llm",),
                        )

        if clean_sid:
            await self._latch_ratchet_pin(route, clean_sid, selected)
        return SwitchyardDecision(
            route=route,
            selected_model=selected,
            algorithm=algorithm,
            evidence=evidence,
            outcome_id=outcome_id,
            fallback_models=fallbacks,
        )

    async def _decide_lan_only(
        self,
        route: str,
        body: Mapping[str, Any],
        *,
        clean_sid: str,
    ) -> SwitchyardDecision:
        """Strictly-LAN 2-tier escalation (local-llm-x570 -> local-llm-gx10) with zero cloud egress."""
        lan_route_key = f"{LAN_RATCHET_ROUTE_PREFIX}{route}"
        if clean_sid:
            locked_lan = await self._lookup_ratchet_pin(lan_route_key, clean_sid)
            if locked_lan == "local-llm-gx10":
                return SwitchyardDecision(
                    route=route,
                    selected_model="local-llm-gx10",
                    algorithm="lan_session_ratchet",
                    evidence={"source": "lan_session_ratchet", "locked_model": "local-llm-gx10"},
                    outcome_id="",
                    lan_only=True,
                    fallback_models=("x570-llm",),
                )

        try:
            algo = self._get_algorithms().get(LAN_AUTO_ROUTE)
            if algo is None:
                return SwitchyardDecision(
                    route=route,
                    selected_model="local-llm-x570",
                    algorithm="lan_privacy_guard",
                    evidence={"source": "lan_only_override"},
                    outcome_id="",
                    lan_only=True,
                    fallback_models=("gx10-llm",),
                )

            ir_request = normalize_openai_messages(body, self._translator)
            target_map = algo.target_models()
            run_headers = {"x-switchyard-session-id": clean_sid} if clean_sid else None
            stream = algo.run_stream(ir_request, headers=run_headers, task_id=clean_sid or None)

            while True:
                try:
                    step = await anext(stream)
                except StopAsyncIteration:
                    break

                if isinstance(step, Step.CallDecision):
                    await step.call.fail(RuntimeError("lan_only forbids external decision calls"))
                    continue

                if isinstance(step, Step.CallModel):
                    raw_models = list(step.call.models)
                    primary_key = str(raw_models[0]) if raw_models else "local_x570"
                    resolved = self._resolve_target_model(target_map, primary_key)
                    selected = resolved if resolved in ("local-llm-x570", "local-llm-gx10") else "local-llm-x570"
                    evidence: dict[str, Any] = {"source": "call_model", "lan_only_route": LAN_AUTO_ROUTE}
                    outcome_id = ""
                elif isinstance(step, Step.Done):
                    outcome = step.outcome
                    raw_ids = list(outcome.selected_model_ids or ["local_x570"])
                    resolved = self._resolve_target_model(target_map, str(raw_ids[0]))
                    selected = resolved if resolved in ("local-llm-x570", "local-llm-gx10") else "local-llm-x570"
                    meta = outcome.metadata
                    evidence = {**dict(meta.evidence), "lan_only_route": LAN_AUTO_ROUTE}
                    outcome_id = str(meta.outcome_id)
                else:
                    continue

                if selected == "local-llm-gx10":
                    if clean_sid:
                        await self._latch_ratchet_pin(lan_route_key, clean_sid, "local-llm-gx10")
                    return SwitchyardDecision(
                        route=route,
                        selected_model="local-llm-gx10",
                        algorithm="lan_stage_router",
                        evidence=evidence,
                        outcome_id=outcome_id,
                        lan_only=True,
                        fallback_models=("x570-llm",),
                    )
                return SwitchyardDecision(
                    route=route,
                    selected_model="local-llm-x570",
                    algorithm="lan_stage_router",
                    evidence=evidence,
                    outcome_id=outcome_id,
                    lan_only=True,
                    fallback_models=("gx10-llm",),
                )
        except Exception as exc:
            logger.warning("LAN stage router failed for route=%s (%s); failing closed to local-llm-x570", route, exc)

        return SwitchyardDecision(
            route=route,
            selected_model="local-llm-x570",
            algorithm="lan_privacy_guard",
            evidence={"source": "lan_only_override"},
            outcome_id="",
            lan_only=True,
            fallback_models=("gx10-llm",),
        )

    async def decide(
        self,
        route: str,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        session_id: str | None = None,
        decision_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ) -> SwitchyardDecision:
        """Select a target model for route, enforcing fail-closed LAN privacy first."""
        clean_sid = session_id.strip() if isinstance(session_id, str) else ""
        if route == LAN_AUTO_ROUTE or is_lan_only_request(headers, body):
            return await self._decide_lan_only(route, body, clean_sid=clean_sid)

        locked_model: str | None = None
        locked_rank = 0
        if clean_sid and route in SWITCHYARD_ROUTES:
            locked_model = await self._lookup_ratchet_pin(route, clean_sid)
            if locked_model is not None:
                if route == "route/plan-execute":
                    if locked_model.startswith(PLAN_EXECUTE_REESCALATED_PREFIX):
                        pinned_capable = locked_model[len(PLAN_EXECUTE_REESCALATED_PREFIX) :]
                        return SwitchyardDecision(
                            route=route,
                            selected_model=pinned_capable,
                            algorithm="session_ratchet",
                            evidence={"source": "session_escalation_ratchet", "locked_model": pinned_capable},
                            outcome_id="",
                            lan_only=False,
                            fallback_models=("local-llm",),
                        )
                    if not locked_model.startswith(PLAN_EXECUTE_STEPPED_DOWN_PREFIX):
                        locked_rank = self._tier_rank(locked_model)
                else:
                    locked_rank = self._tier_rank(locked_model)
                    if locked_rank >= route_max_tier_rank(route):
                        return SwitchyardDecision(
                            route=route,
                            selected_model=locked_model,
                            algorithm="session_ratchet",
                            evidence={"source": "session_escalation_ratchet", "locked_model": locked_model},
                            outcome_id="",
                            lan_only=False,
                            fallback_models=("local-llm",),
                        )

        try:
            algorithms = self._get_algorithms()
            algo = algorithms.get(route)
            if algo is None:
                return SwitchyardDecision(
                    route=route,
                    selected_model="local-llm",
                    algorithm="switchyard_unknown_route",
                    evidence={"source": "unknown_route"},
                )

            ir_request = normalize_openai_messages(body, self._translator)
            target_map = algo.target_models()
            run_headers = {"x-switchyard-session-id": clean_sid} if clean_sid else None
            stream = algo.run_stream(ir_request, headers=run_headers, task_id=session_id)
            last_capable_score: float | None = None

            while True:
                try:
                    step = await anext(stream)
                except StopAsyncIteration:
                    break

                if isinstance(step, Step.CallDecision):
                    if decision_fn is None:
                        await step.call.fail(RuntimeError("decision client unavailable"))
                    else:
                        try:
                            decision_payload = await decision_fn(dict(step.call.request))
                            last_capable_score = extract_capable_score(decision_payload.get("answers") or {})

                            async def _deliver(val: dict[str, Any] = decision_payload) -> dict[str, Any]:
                                return val

                            await step.call.respond(_deliver())
                        except Exception as exc:
                            await step.call.fail(exc)
                    continue

                if isinstance(step, Step.CallModel):
                    raw_models = list(step.call.models)
                    primary_key = str(raw_models[0]) if raw_models else "efficient"
                    selected = self._resolve_target_model(target_map, primary_key)
                    fallbacks = tuple(self._resolve_target_model(target_map, str(k)) for k in raw_models[1:])
                    return await self._apply_ratchet_policy(
                        route=route,
                        clean_sid=clean_sid,
                        locked_model=locked_model,
                        locked_rank=locked_rank,
                        selected=selected,
                        algorithm=str(step.call.algorithm),
                        evidence={"source": "call_model"},
                        outcome_id="",
                        fallbacks=fallbacks,
                        capable_score=last_capable_score,
                    )

                if isinstance(step, Step.Done):
                    outcome = step.outcome
                    raw_ids = list(outcome.selected_model_ids or ["efficient"])
                    selected = self._resolve_target_model(target_map, str(raw_ids[0]))
                    fallbacks = tuple(self._resolve_target_model(target_map, str(k)) for k in raw_ids[1:])
                    meta = outcome.metadata
                    return await self._apply_ratchet_policy(
                        route=route,
                        clean_sid=clean_sid,
                        locked_model=locked_model,
                        locked_rank=locked_rank,
                        selected=selected,
                        algorithm=str(meta.algorithm),
                        evidence=dict(meta.evidence),
                        outcome_id=str(meta.outcome_id),
                        fallbacks=fallbacks,
                        capable_score=last_capable_score,
                    )

            return SwitchyardDecision(
                route=route,
                selected_model="local-llm",
                algorithm="switchyard_no_outcome",
                evidence={"source": "empty_stream"},
            )
        except Exception as exc:
            logger.warning("Switchyard decide failed for route=%s (%s); failing open to local-llm", route, exc)
            return SwitchyardDecision(
                route=route,
                selected_model="local-llm",
                algorithm="switchyard_fallback",
                evidence={"error": type(exc).__name__},
            )
