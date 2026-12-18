"""Switchyard v0.4.0 policy routing and /v1/decisions evaluation for LLM-Routing."""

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

SWITCHYARD_ROUTES: tuple[str, ...] = (
    "route/stage-coding",
    "route/plan-execute",
    "route/auto",
    "route/free-overflow",
)

_TRUTHY_STRINGS = frozenset({"1", "true", "yes"})
_FALSY_STRINGS = frozenset({"0", "false", "no", "off"})

DEFAULT_LOCAL_LLM_CODING_SCORE = 0.271
PARETO_HIGH_TIER_MIN = 0.66
PARETO_MEDIUM_TIER_MIN = 0.40
DEFAULT_SWITCHYARD_CAPABLE_TARGET = "openrouter-auto-code"
DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET = "openrouter-auto"
DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD = 0.75
MIN_SWITCHYARD_AUTO_BASE_THRESHOLD = 0.05
MAX_SWITCHYARD_AUTO_BASE_THRESHOLD = 0.99
DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS = 3600
DEFAULT_SWITCHYARD_RATCHET_MAX_ENTRIES = 4096
_LOCAL_TARGET_PREFIXES: tuple[str, ...] = ("local-", "x570-", "gx10-")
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
    (``>= 0.66``). With local ``Qwen3.8-Flash-Next`` scoring ``0.271`` on FrontierCode-AA 2.0,
    routing capable escalations to the ``high`` band (``0.66``) guarantees cloud escalation is
    strictly stronger than local inference; if the local model is upgraded above ``0.61``, the
    floor rises automatically to ``min(0.99, local + 0.05)``.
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
    """Build the Switchyard schema_version=1 TOML policy for homelab routes."""
    litellm_base = f"{litellm_url.rstrip('/')}/v1"
    decisions_endpoint = f"{router_url.rstrip('/')}/v1/decisions"
    resolved_capable = (
        capable_target or os.getenv("SWITCHYARD_CAPABLE_TARGET") or DEFAULT_SWITCHYARD_CAPABLE_TARGET
    ).strip() or DEFAULT_SWITCHYARD_CAPABLE_TARGET
    resolved_auto_capable = (
        auto_capable_target or os.getenv("SWITCHYARD_AUTO_CAPABLE_TARGET") or DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET
    ).strip() or DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET
    resolved_threshold = resolve_switchyard_auto_base_threshold(auto_base_threshold)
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
capable_target = "auto_capable"
efficient_target = "efficient"
efficient_first_threshold = 0.5
capable_first_threshold = 0.2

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
    """Hosts configured NVIDIA NeMo Switchyard v0.4.0 policy algorithms with session escalation ratchet."""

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
    ) -> None:
        self._litellm_url = litellm_url
        self._router_url = router_url
        self._capable_target = capable_target
        self._auto_capable_target = auto_capable_target
        self.auto_base_threshold = resolve_switchyard_auto_base_threshold(auto_base_threshold)
        self._ratchet_ttl_seconds = resolve_switchyard_ratchet_ttl_seconds(ratchet_ttl_seconds)
        self._max_ratchet_pins = max(1, int(max_ratchet_pins))
        self._ratchet_get_fn = ratchet_get_fn
        self._ratchet_set_fn = ratchet_set_fn
        self._ratchet_pins: dict[tuple[str, str], tuple[str, float]] = {}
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
        """Clear in-memory session escalation ratchet pins (primarily for tests)."""
        self._ratchet_pins.clear()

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
        if isinstance(remote, str) and is_escalated_target(remote):
            cleaned = remote.strip()
            self._set_local_ratchet_pin(route, session_id, cleaned)
            return cleaned
        return None

    async def _latch_ratchet_pin(self, route: str, session_id: str, model: str) -> None:
        if self._ratchet_ttl_seconds <= 0 or not is_escalated_target(model):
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
        if is_lan_only_request(headers, body):
            return SwitchyardDecision(
                route=route,
                selected_model="local-llm",
                algorithm="lan_privacy_guard",
                evidence={"source": "lan_only_override"},
                outcome_id="",
                lan_only=True,
                fallback_models=("gx10-llm",),
            )

        clean_sid = session_id.strip() if isinstance(session_id, str) else ""
        if clean_sid and route in SWITCHYARD_ROUTES:
            locked_model = await self._lookup_ratchet_pin(route, clean_sid)
            if locked_model is not None:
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
            stream = algo.run_stream(ir_request, task_id=session_id)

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
                    if clean_sid:
                        await self._latch_ratchet_pin(route, clean_sid, selected)
                    return SwitchyardDecision(
                        route=route,
                        selected_model=selected,
                        algorithm=str(step.call.algorithm),
                        evidence={"source": "call_model"},
                        fallback_models=fallbacks,
                    )

                if isinstance(step, Step.Done):
                    outcome = step.outcome
                    raw_ids = list(outcome.selected_model_ids or ["efficient"])
                    selected = self._resolve_target_model(target_map, str(raw_ids[0]))
                    fallbacks = tuple(self._resolve_target_model(target_map, str(k)) for k in raw_ids[1:])
                    meta = outcome.metadata
                    if clean_sid:
                        await self._latch_ratchet_pin(route, clean_sid, selected)
                    return SwitchyardDecision(
                        route=route,
                        selected_model=selected,
                        algorithm=str(meta.algorithm),
                        evidence=dict(meta.evidence),
                        outcome_id=str(meta.outcome_id),
                        fallback_models=fallbacks,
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
