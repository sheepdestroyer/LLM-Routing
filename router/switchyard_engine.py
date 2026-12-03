"""Switchyard v0.4.0 policy routing and /v1/decisions evaluation for LLM-Routing."""

from __future__ import annotations

import logging
import math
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


def build_switchyard_toml(litellm_url: str, router_url: str) -> str:
    """Build the Switchyard schema_version=1 TOML policy for homelab routes."""
    litellm_base = f"{litellm_url.rstrip('/')}/v1"
    decisions_endpoint = f"{router_url.rstrip('/')}/v1/decisions"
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
id = "openrouter-auto"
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

[routes.auto.stage]
capable_target = "capable"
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

    transcript_lines: list[str] = []
    for msg in input_messages:
        role = str(msg.get("role") or "user") if isinstance(msg, Mapping) else "user"
        text = _extract_ir_message_text(msg).strip()
        if text:
            transcript_lines.append(f"[{role}] {text}")

    joined_transcript = "\n".join(transcript_lines)
    if len(joined_transcript) > max_chars:
        joined_transcript = joined_transcript[-max_chars:]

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


class SwitchyardEngine:
    """Hosts configured NVIDIA NeMo Switchyard v0.4.0 policy algorithms."""

    def __init__(self, *, litellm_url: str, router_url: str) -> None:
        self.toml = build_switchyard_toml(litellm_url=litellm_url, router_url=router_url)
        self._translator = TranslationEngine()
        self._algorithms: dict[str, Any] | None = None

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
                        step.call.fail("decision client unavailable")
                    else:
                        try:
                            decision_payload = await decision_fn(dict(step.call.request))

                            async def _deliver(val: dict[str, Any] = decision_payload) -> dict[str, Any]:
                                return val

                            await step.call.respond(_deliver())
                        except Exception as exc:
                            step.call.fail(str(exc))
                    continue

                if isinstance(step, Step.CallModel):
                    raw_models = list(step.call.models)
                    primary_key = str(raw_models[0]) if raw_models else "efficient"
                    selected = self._resolve_target_model(target_map, primary_key)
                    fallbacks = tuple(self._resolve_target_model(target_map, str(k)) for k in raw_models[1:])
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
