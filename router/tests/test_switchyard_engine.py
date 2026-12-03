"""Unit tests for Switchyard v0.4.0 routing engine and /v1/decisions evaluator."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from switchyard.libsy import Step

from router.switchyard_engine import (
    SWITCHYARD_ROUTES,
    SwitchyardDecision,
    SwitchyardEngine,
    build_decision_prompt,
    build_switchyard_toml,
    evaluate_decisions,
    is_lan_only_request,
    normalize_openai_messages,
    parse_decision_logprobs,
)


def test_switchyard_decision_response_headers():
    plain = SwitchyardDecision(
        route="route/stage-coding",
        selected_model="local-llm",
        algorithm="stage_router",
        evidence={"source": "fall_open"},
    )
    assert plain.response_headers() == {
        "X-Switchyard-Route": "route/stage-coding",
        "X-Switchyard-Selected": "local-llm",
        "X-Switchyard-Algorithm": "stage_router",
    }

    lan = SwitchyardDecision(
        route="route/plan-execute",
        selected_model="local-llm",
        algorithm="lan_privacy_guard",
        evidence={"source": "lan_only_override"},
        lan_only=True,
    )
    assert lan.response_headers()["X-Switchyard-Lan-Only"] == "true"


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        (None, None, False),
        ({"X-Other": "1"}, {"metadata": {}}, False),
        ({"x-lan-only": "true"}, None, True),
        ({"X-Lan-Only": "1"}, None, True),
        ({"X-Lan-Only": "YES"}, None, True),
        ({"X-Lan-Only": "false"}, None, False),
        (None, {"metadata": "not-a-dict"}, False),
        (None, {"metadata": {"lan_only": True}}, True),
        (None, {"metadata": {"lan_only": False}}, False),
        (None, {"metadata": {"lan_only": 1}}, True),
        (None, {"metadata": {"lan_only": 0}}, False),
        (None, {"metadata": {"lan_only": "yes"}}, True),
        (None, {"metadata": {"lan_only": "no"}}, False),
        (None, {"metadata": {"lan_only": None}}, False),
    ],
)
def test_is_lan_only_request(headers, body, expected):
    assert is_lan_only_request(headers, body) is expected


def test_build_switchyard_toml_contains_all_routes():
    toml_str = build_switchyard_toml("http://127.0.0.1:4010/", "http://127.0.0.1:5010/")
    for route in SWITCHYARD_ROUTES:
        assert f'id = "{route}"' in toml_str
    assert 'endpoint = "http://127.0.0.1:5010/v1/decisions"' in toml_str
    assert 'base_url = "http://127.0.0.1:4010/v1"' in toml_str
    assert 'api_key_env = "LITELLM_MASTER_KEY"' in toml_str


def test_build_decision_prompt_handles_blocks_truncation_and_fallbacks():
    q_cfg = {
        "instructions": "Pick the best route.",
        "kind": {
            "type": "choice",
            "data": {
                "options": [
                    {"id": "capable", "description": "Use capable model"},
                    {"id": "efficient"},
                    "skip-non-mapping",
                ]
            },
        },
    }
    msgs = [
        {"role": "system", "content": "System hint"},
        {"role": "user", "content": ["hello", {"type": "text", "text": "world"}, {"type": "image_url"}]},
        {"role": "assistant", "content": 42},
        {"role": "user", "content": ""},
        "raw string message",
    ]
    prompt = build_decision_prompt(q_cfg, msgs, max_chars=45)
    assert prompt[0]["role"] == "system"
    assert "capable, efficient" in prompt[0]["content"]
    assert "Pick the best route." in prompt[0]["content"]
    assert "- capable: Use capable model" in prompt[0]["content"]
    assert "- efficient" in prompt[0]["content"]
    assert prompt[1]["role"] == "user"
    assert len(prompt[1]["content"]) <= 45

    minimal = build_decision_prompt({"kind": {"data": {"options": "invalid"}}}, [], max_chars=200)
    assert "efficient, capable" in minimal[0]["content"]
    assert minimal[1]["content"] == "[empty input]"


def test_parse_decision_logprobs_branches():
    assert parse_decision_logprobs({}, []) == ("", {})

    # 1) top_logprobs match (including prefix >=2 chars and skipped candidates)
    resp_lp = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                "not-dict",
                                {"token": "", "logprob": -0.1},
                                {"token": "a", "logprob": -0.1},
                                {"token": "cap", "logprob": math.log(0.8)},
                                {"token": "efficient", "logprob": math.log(0.2)},
                                {"token": "other", "logprob": math.log(0.1)},
                            ]
                        }
                    ]
                }
            }
        ]
    }
    choice, probs = parse_decision_logprobs(resp_lp, ["capable", "efficient"])
    assert choice == "capable"
    assert abs(probs["capable"] - 0.8) < 1e-4
    assert abs(probs["efficient"] - 0.2) < 1e-4

    # 2) exact message match fallback (single option & multi option)
    assert parse_decision_logprobs({"choices": [{"message": {"content": "CAPABLE"}}]}, ["capable"]) == (
        "capable",
        {"capable": 1.0},
    )
    assert parse_decision_logprobs(
        {"choices": [{"message": {"content": "Pick efficient now"}}]}, ["capable", "efficient"]
    ) == (
        "efficient",
        {"capable": 0.15, "efficient": 0.85},
    )
    assert parse_decision_logprobs({"choices": [{"message": {"content": "capable"}}]}, ["capable", "efficient"]) == (
        "capable",
        {"capable": 0.85, "efficient": 0.15},
    )

    # 3) no match fallback -> default efficient or first option
    assert parse_decision_logprobs({"choices": [{"message": {"content": "uncertain"}}]}, ["capable", "efficient"]) == (
        "efficient",
        {"capable": 0.5, "efficient": 0.5},
    )
    assert parse_decision_logprobs({"choices": ["not-a-mapping"]}, ["alpha", "beta"]) == (
        "alpha",
        {"alpha": 0.5, "beta": 0.5},
    )


@pytest.mark.asyncio
async def test_evaluate_decisions():
    async def mock_classifier(messages):
        assert len(messages) == 2
        return {"choices": [{"message": {"content": "capable"}}]}

    out = await evaluate_decisions(
        {
            "questions": {
                "skip": "invalid",
                "route": {
                    "instructions": "Choose tier.",
                    "kind": {"data": {"options": [{"id": "capable"}, {"id": "efficient"}]}},
                },
            },
            "input": [{"role": "user", "content": [{"type": "text", "text": "Build scheduler"}]}],
        },
        call_classifier_fn=mock_classifier,
    )
    assert out["answers"]["route"]["value"]["type"] == "choice"
    assert out["answers"]["route"]["value"]["data"]["selected"] == "capable"

    empty_out = await evaluate_decisions({"questions": "bad", "input": "bad"}, call_classifier_fn=mock_classifier)
    assert empty_out == {"answers": {}}


def test_normalize_openai_messages():
    ir = normalize_openai_messages({"messages": [{"role": "user", "content": "ping"}]})
    assert ir["messages"][0]["content"][0]["text"] == "ping"


@pytest.mark.asyncio
async def test_switchyard_engine_decide_all_routes_and_guards():
    engine = SwitchyardEngine(litellm_url="http://127.0.0.1:4010", router_url="http://127.0.0.1:5010")
    # Cached algorithms path
    assert set(engine._get_algorithms()) == set(SWITCHYARD_ROUTES)
    assert engine._get_algorithms() is engine._get_algorithms()

    # Unknown target falls back to raw key
    assert engine._resolve_target_model({}, "custom-model") == "custom-model"
    assert engine._resolve_target_model({"t": {"id": ""}}, "t") == "t"

    # Fail-closed LAN privacy guard skips Switchyard/decision calls completely
    called = False

    async def fail_if_called(_req):
        nonlocal called
        called = True
        return {}

    lan_dec = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "sensitive"}]},
        headers={"X-Lan-Only": "true"},
        decision_fn=fail_if_called,
    )
    assert not called
    assert lan_dec.lan_only is True
    assert lan_dec.selected_model == "local-llm"
    assert lan_dec.algorithm == "lan_privacy_guard"

    # Unknown route
    unknown = await engine.decide("route/does-not-exist", {"messages": [{"role": "user", "content": "hi"}]})
    assert unknown.selected_model == "local-llm"
    assert unknown.algorithm == "switchyard_unknown_route"

    # stage-coding, plan-execute, free-overflow
    stage = await engine.decide("route/stage-coding", {"messages": [{"role": "user", "content": "hi"}]})
    assert stage.selected_model == "local-llm"
    assert stage.algorithm == "stage_router"

    plan = await engine.decide("route/plan-execute", {"messages": [{"role": "user", "content": "architect"}]})
    assert plan.selected_model == "openrouter-auto"

    free = await engine.decide("route/free-overflow", {"messages": [{"role": "user", "content": "overflow"}]})
    assert free.selected_model == "local-llm"
    assert free.fallback_models == ("free-cloud-auto",)

    # Composite auto: capable decision, no decision_fn fail_open, exception fail_open
    async def capable_dec(_req):
        return {
            "answers": {
                "route": {
                    "value": {
                        "type": "choice",
                        "data": {"selected": "capable", "probabilities": {"capable": 0.96, "efficient": 0.04}},
                    }
                }
            }
        }

    comp = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "complex consensus protocol"}]},
        session_id="sess-auto-1",
        decision_fn=capable_dec,
    )
    assert comp.selected_model == "openrouter-auto"
    assert comp.algorithm == "composite"

    comp_no_fn = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "no client"}]},
        decision_fn=None,
    )
    assert comp_no_fn.selected_model == "local-llm"

    async def boom_dec(_req):
        raise RuntimeError("classifier down")

    comp_err = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "classifier down"}]},
        decision_fn=boom_dec,
    )
    assert comp_err.selected_model == "local-llm"


@pytest.mark.asyncio
async def test_switchyard_engine_call_model_empty_stream_and_error(monkeypatch):
    engine = SwitchyardEngine(litellm_url="http://127.0.0.1:4010", router_url="http://127.0.0.1:5010")

    class FakeCallModelStep:
        def __init__(self, models):
            self.call = SimpleNamespace(models=models, algorithm="passthrough")

    class FakeStream:
        def __init__(self, steps):
            self._steps = list(steps)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._steps:
                raise StopAsyncIteration
            return self._steps.pop(0)

    class FakeAlgo:
        def __init__(self, steps):
            self._steps = steps

        def target_models(self):
            return {"efficient": {"id": "local-llm"}, "capable": {"id": "openrouter-auto"}}

        def run_stream(self, _req, task_id=None):
            return FakeStream(self._steps)

    # Mock isinstance(..., Step.CallModel) via a lightweight subclass check hook:
    monkeypatch.setattr(Step, "CallModel", FakeCallModelStep)

    monkeypatch.setattr(
        engine,
        "_get_algorithms",
        lambda: {"route/mock-call": FakeAlgo([FakeCallModelStep(["efficient", "capable"])])},
    )
    res_cm = await engine.decide("route/mock-call", {"messages": [{"role": "user", "content": "hi"}]})
    assert res_cm.selected_model == "local-llm"
    assert res_cm.fallback_models == ("openrouter-auto",)

    monkeypatch.setattr(
        engine,
        "_get_algorithms",
        lambda: {"route/mock-call-empty": FakeAlgo([FakeCallModelStep([])])},
    )
    res_cm_empty = await engine.decide("route/mock-call-empty", {"messages": [{"role": "user", "content": "hi"}]})
    assert res_cm_empty.selected_model == "local-llm"

    # Empty stream without Done or CallModel
    monkeypatch.setattr(engine, "_get_algorithms", lambda: {"route/empty": FakeAlgo([])})
    res_empty = await engine.decide("route/empty", {"messages": [{"role": "user", "content": "hi"}]})
    assert res_empty.algorithm == "switchyard_no_outcome"

    # Unhandled step instance before stream finishes + exception handling
    monkeypatch.setattr(engine, "_get_algorithms", lambda: {"route/other": FakeAlgo(["unexpected-step"])})
    res_other = await engine.decide("route/other", {"messages": [{"role": "user", "content": "hi"}]})
    assert res_other.algorithm == "switchyard_no_outcome"

    def broken_algos():
        raise RuntimeError("boom")

    monkeypatch.setattr(engine, "_get_algorithms", broken_algos)
    res_err = await engine.decide("route/stage-coding", {"messages": [{"role": "user", "content": "hi"}]})
    assert res_err.algorithm == "switchyard_fallback"
