"""Unit tests for Switchyard v0.4.0 routing engine and /v1/decisions evaluator."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from switchyard.libsy import Step

from router.switchyard_engine import (
    DEFAULT_LOCAL_LLM_CODING_SCORE,
    DEFAULT_SWITCHYARD_CAPABLE_TARGET,
    PARETO_HIGH_TIER_MIN,
    PARETO_MEDIUM_TIER_MIN,
    SWITCHYARD_ROUTES,
    SwitchyardDecision,
    SwitchyardEngine,
    _nfc_normalize,
    attach_openrouter_decision_fields,
    build_decision_prompt,
    build_openrouter_decisions_request,
    build_switchyard_toml,
    build_system_one_request,
    evaluate_decisions,
    evaluate_decisions_system_one,
    extract_primary_choice,
    get_decision_backend,
    get_openrouter_decision_config,
    is_lan_only_request,
    normalize_openai_messages,
    parse_decision_logprobs,
    parse_system_one_response,
    resolve_pareto_config_from_env,
    resolve_pareto_min_coding_score,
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


def test_build_switchyard_toml_contains_all_routes(monkeypatch):
    monkeypatch.delenv("SWITCHYARD_CAPABLE_TARGET", raising=False)
    toml_str = build_switchyard_toml("http://127.0.0.1:4010/", "http://127.0.0.1:5010/")
    for route in SWITCHYARD_ROUTES:
        assert f'id = "{route}"' in toml_str
    assert 'endpoint = "http://127.0.0.1:5010/v1/decisions"' in toml_str
    assert 'base_url = "http://127.0.0.1:4010/v1"' in toml_str
    assert 'api_key_env = "LITELLM_MASTER_KEY"' in toml_str
    assert f'id = "{DEFAULT_SWITCHYARD_CAPABLE_TARGET}"' in toml_str

    monkeypatch.setenv("SWITCHYARD_CAPABLE_TARGET", "openrouter-auto-code")
    env_toml = build_switchyard_toml("http://127.0.0.1:4010", "http://127.0.0.1:5010")
    assert 'id = "openrouter-auto-code"' in env_toml

    explicit_toml = build_switchyard_toml(
        "http://127.0.0.1:4010", "http://127.0.0.1:5010", capable_target="openrouter-auto"
    )
    assert 'id = "openrouter-auto"' in explicit_toml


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
    assert plan.selected_model == "openrouter-auto-code"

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


def test_pareto_threshold_helpers(monkeypatch):
    assert resolve_pareto_min_coding_score() == PARETO_HIGH_TIER_MIN
    assert resolve_pareto_min_coding_score(local_coding_score=0.271) == 0.66
    assert resolve_pareto_min_coding_score(local_coding_score=0.72) == 0.77
    assert resolve_pareto_min_coding_score(local_coding_score=0.10) == PARETO_MEDIUM_TIER_MIN
    assert resolve_pareto_min_coding_score(local_coding_score=1.5) == 0.99
    assert resolve_pareto_min_coding_score(explicit_min_coding_score=0.55) == 0.55
    assert resolve_pareto_min_coding_score(explicit_min_coding_score=-0.2) == 0.0

    monkeypatch.delenv("LOCAL_LLM_CODING_SCORE", raising=False)
    monkeypatch.delenv("PARETO_MIN_CODING_SCORE", raising=False)
    assert resolve_pareto_config_from_env() == {
        "local_coding_score": DEFAULT_LOCAL_LLM_CODING_SCORE,
        "min_coding_score": PARETO_HIGH_TIER_MIN,
    }

    monkeypatch.setenv("LOCAL_LLM_CODING_SCORE", "0.70")
    monkeypatch.setenv("PARETO_MIN_CODING_SCORE", "bad-float")
    assert resolve_pareto_config_from_env() == {"local_coding_score": 0.7, "min_coding_score": 0.75}

    monkeypatch.setenv("LOCAL_LLM_CODING_SCORE", "nan")
    monkeypatch.setenv("PARETO_MIN_CODING_SCORE", "0.82")
    assert resolve_pareto_config_from_env() == {
        "local_coding_score": DEFAULT_LOCAL_LLM_CODING_SCORE,
        "min_coding_score": 0.82,
    }


def test_system_one_request_and_response_mapping():
    nfd_cafe = "Cafe\u0301"
    normalized = _nfc_normalize({"k": [nfd_cafe, 42]})
    assert normalized == {"k": ["Caf\u00e9", 42]}

    questions = {
        "skip": "not-a-mapping",
        "route": {
            "instructions": f"Route {nfd_cafe}",
            "kind": {
                "type": "choice",
                "data": {
                    "options": [
                        {"id": "efficient", "description": "Local fast"},
                        {"id": "capable", "description": "Frontier"},
                        "ignore",
                    ]
                },
            },
        },
        "needs_tools": {"instructions": "Needs tools?", "kind": {"type": "boolean"}},
        "complexity": {
            "instructions": "Complexity score",
            "kind": {"type": "score", "data": {"min_score": 0.0, "max_score": 1.0}},
        },
        "score_nodata": {"instructions": "Plain score", "kind": {"type": "score"}},
        "empty_choice": {"instructions": "Default options", "kind": {"type": "choice", "data": {}}},
    }
    msgs = [
        {"role": "user", "content": nfd_cafe},
        {"role": "assistant", "content": [{"text": "a" * 30}]},
    ]
    req = build_system_one_request(questions, msgs, max_chars=25)
    assert len(req["state"]) == 25
    assert "skip" not in req["questions"]
    assert req["questions"]["route"]["type"] == "choice"
    assert req["questions"]["route"]["criteria"] == {"efficient": "Local fast", "capable": "Frontier"}
    assert req["questions"]["needs_tools"] == {"type": "noul", "instructions": "Needs tools?"}
    assert req["questions"]["complexity"]["min_score"] == 0.0
    assert req["questions"]["score_nodata"] == {"type": "score", "instructions": "Plain score"}
    assert req["questions"]["empty_choice"]["criteria"] == {"efficient": "efficient", "capable": "capable"}

    # Parse answers: normal probs, missing/zero probs, unknown choice fallback, single option, boolean & score
    single_q = {
        "skip": "not-a-mapping",
        "route": questions["route"],
        "needs_tools": questions["needs_tools"],
        "bool_str": {"kind": {"type": "boolean"}},
        "complexity": questions["complexity"],
        "bad_score": {"kind": {"type": "score"}},
        "fallback_max": questions["empty_choice"],
        "partial_probs": questions["empty_choice"],
        "zero_probs": questions["empty_choice"],
        "single_empty": {"kind": {"type": "choice", "data": {"options": [{"id": "only"}]}}},
    }
    parsed = parse_system_one_response(
        {
            "answers": {
                "route": {"choice": "capable", "probabilities": {"efficient": 0.1, "capable": 0.9, "other": "bad"}},
                "needs_tools": {"value": True},
                "bool_str": {"choice": "YES"},
                "complexity": {"score": 0.75},
                "bad_score": {"score": "nan-err"},
                "fallback_max": {"choice": "invalid", "probabilities": {"efficient": "bad", "capable": 0.8}},
                "partial_probs": {"choice": "capable", "probabilities": {"capable": 0.9}},
                "zero_probs": {"choice": "invalid", "probabilities": {"efficient": 0.0, "capable": 0.0}},
                "single_empty": {"choice": "only"},
            }
        },
        single_q,
    )
    assert parsed["route"]["value"]["data"]["selected"] == "capable"
    assert parsed["needs_tools"]["value"] == {"type": "boolean", "data": True}
    assert parsed["bool_str"]["value"] == {"type": "boolean", "data": True}
    assert parsed["complexity"]["value"] == {"type": "score", "data": 0.75}
    assert parsed["bad_score"]["value"] == {"type": "score", "data": 0.0}
    assert parsed["fallback_max"]["value"]["data"]["selected"] == "capable"
    assert parsed["partial_probs"]["value"]["data"]["probabilities"] == {"capable": 1.0, "efficient": 0.0}
    assert parsed["zero_probs"]["value"]["data"]["selected"] == "efficient"
    assert parsed["zero_probs"]["value"]["data"]["probabilities"] == {"efficient": 0.85, "capable": 0.15}
    assert parsed["single_empty"]["value"]["data"]["probabilities"] == {"only": 1.0}


@pytest.mark.asyncio
async def test_evaluate_decisions_system_one():
    seen: list[dict] = []

    async def fake_s1(payload: dict) -> dict:
        seen.append(payload)
        return {"answers": {"route": {"choice": "capable", "probabilities": {"capable": 0.88, "efficient": 0.12}}}}

    out = await evaluate_decisions_system_one(
        {
            "questions": {
                "route": {
                    "instructions": "Classify",
                    "kind": {"type": "choice", "data": {"options": [{"id": "efficient"}, {"id": "capable"}]}},
                }
            },
            "input": [{"role": "user", "content": "Refactor distributed cache"}],
        },
        call_system_one_fn=fake_s1,
    )
    assert len(seen) == 1
    assert out["answers"]["route"]["value"]["data"]["selected"] == "capable"

    empty = await evaluate_decisions_system_one({"questions": "bad", "input": "bad"}, call_system_one_fn=fake_s1)
    assert empty == {"answers": {}}


def test_decision_backend_config_and_openrouter_helpers(monkeypatch):
    monkeypatch.delenv("DECISION_BACKEND", raising=False)
    assert get_decision_backend() == "local_system_one"
    monkeypatch.setenv("DECISION_BACKEND", "openrouter_decisions")
    assert get_decision_backend() == "openrouter_decisions"
    monkeypatch.setenv("DECISION_BACKEND", "shadow_compare")
    assert get_decision_backend() == "shadow_compare"
    monkeypatch.setenv("DECISION_BACKEND", "unknown-backend")
    assert get_decision_backend() == "local_system_one"

    monkeypatch.delenv("OPENROUTER_DECISION_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_DECISION_TIMEOUT_S", raising=False)
    monkeypatch.delenv("OPENROUTER_DECISION_ZDR", raising=False)
    monkeypatch.delenv("OPENROUTER_DECISIONS_URL", raising=False)
    cfg = get_openrouter_decision_config()
    assert cfg == {
        "model": "google/gemini-decision-2",
        "timeout_s": 1.5,
        "zdr": True,
        "url": "https://openrouter.ai/api/v1/decisions",
    }

    monkeypatch.setenv("OPENROUTER_DECISION_MODEL", "   ")
    monkeypatch.setenv("OPENROUTER_DECISION_TIMEOUT_S", "-2.0")
    monkeypatch.setenv("OPENROUTER_DECISION_ZDR", "false")
    monkeypatch.setenv("OPENROUTER_DECISIONS_URL", "https://custom.or/api/v1/decisions")
    cfg2 = get_openrouter_decision_config()
    assert cfg2 == {
        "model": "google/gemini-decision-2",
        "timeout_s": 1.5,
        "zdr": False,
        "url": "https://custom.or/api/v1/decisions",
    }

    monkeypatch.setenv("OPENROUTER_DECISION_MODEL", "perplexity/pplx-decider-v1.3:free")
    monkeypatch.setenv("OPENROUTER_DECISION_TIMEOUT_S", "2.5")
    monkeypatch.setenv("OPENROUTER_DECISION_ZDR", "true")
    cfg3 = get_openrouter_decision_config()
    assert cfg3["model"] == "perplexity/pplx-decider-v1.3:free"
    assert cfg3["timeout_s"] == 2.5
    assert cfg3["zdr"] is True

    questions = {
        "route": {
            "instructions": "Choose tier",
            "kind": {"type": "choice", "data": {"options": [{"id": "efficient"}, {"id": "capable"}]}},
        }
    }
    req_zdr = build_openrouter_decisions_request(
        questions, [{"role": "user", "content": "hi"}], model="google/gemini-decision-2", zdr=True
    )
    assert req_zdr["model"] == "google/gemini-decision-2"
    assert req_zdr["provider"] == {"zdr": True}
    assert "state" in req_zdr and "questions" in req_zdr

    req_nozdr = attach_openrouter_decision_fields({"state": "s", "questions": {}}, model="m", zdr=False)
    assert req_nozdr == {"state": "s", "questions": {}, "model": "m"}

    assert extract_primary_choice({}) == (None, None)
    assert extract_primary_choice(
        {
            "bad": "skip",
            "score": {"value": {"type": "score", "data": 0.5}},
            "nodata": {"value": {"type": "choice", "data": "bad"}},
            "empty_sel": {"value": {"type": "choice", "data": {"selected": ""}}},
            "route": {
                "value": {
                    "type": "choice",
                    "data": {"selected": "capable", "probabilities": {"capable": 0.87, "efficient": 0.13}},
                }
            },
        }
    ) == ("capable", 0.87)
    assert extract_primary_choice(
        {"route": {"value": {"type": "choice", "data": {"selected": "efficient", "probabilities": {}}}}}
    ) == ("efficient", None)


def test_resolve_openrouter_auto_allowed_models(monkeypatch):
    from router.switchyard_engine import (
        DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS,
        resolve_openrouter_auto_allowed_models,
    )

    monkeypatch.delenv("OPENROUTER_AUTO_ALLOWED_MODELS", raising=False)
    assert resolve_openrouter_auto_allowed_models() == list(DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS)
    assert resolve_openrouter_auto_allowed_models("   ") == list(DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS)
    assert resolve_openrouter_auto_allowed_models(" , , ") == list(DEFAULT_OPENROUTER_AUTO_ALLOWED_MODELS)

    monkeypatch.setenv(
        "OPENROUTER_AUTO_ALLOWED_MODELS",
        " meta/muse-ember-1.1 , openai/gpt-6.2-sol , meta/muse-ember-1.1 , ",
    )
    assert resolve_openrouter_auto_allowed_models() == ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"]
    assert resolve_openrouter_auto_allowed_models("google/gemini-3.8-flash") == ["google/gemini-3.8-flash"]


@pytest.mark.asyncio
async def test_switchyard_auto_base_threshold_parsing_reload_and_fail_open(monkeypatch):
    from router.switchyard_engine import (
        DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD,
        SwitchyardEngine,
        build_switchyard_toml,
        parse_switchyard_auto_base_threshold,
        resolve_switchyard_auto_base_threshold,
    )

    assert parse_switchyard_auto_base_threshold(None) is None
    assert parse_switchyard_auto_base_threshold(True) is None
    assert parse_switchyard_auto_base_threshold("") is None
    assert parse_switchyard_auto_base_threshold("   ") is None
    assert parse_switchyard_auto_base_threshold("not-a-float") is None
    assert parse_switchyard_auto_base_threshold(["0.75"]) is None
    assert parse_switchyard_auto_base_threshold(float("nan")) is None
    assert parse_switchyard_auto_base_threshold(0.01) is None
    assert parse_switchyard_auto_base_threshold(1.0) is None
    assert parse_switchyard_auto_base_threshold(0.754) == 0.75
    assert parse_switchyard_auto_base_threshold("0.82") == 0.82

    monkeypatch.delenv("SWITCHYARD_AUTO_BASE_THRESHOLD", raising=False)
    assert resolve_switchyard_auto_base_threshold() == DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD
    assert resolve_switchyard_auto_base_threshold(0.65) == 0.65
    assert resolve_switchyard_auto_base_threshold(99.0) == DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD

    monkeypatch.setenv("SWITCHYARD_AUTO_BASE_THRESHOLD", "0.80")
    assert resolve_switchyard_auto_base_threshold() == 0.80
    monkeypatch.setenv("SWITCHYARD_AUTO_BASE_THRESHOLD", "bad-val")
    assert resolve_switchyard_auto_base_threshold() == DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD
    monkeypatch.setenv("SWITCHYARD_AUTO_BASE_THRESHOLD", "   ")
    assert resolve_switchyard_auto_base_threshold() == DEFAULT_SWITCHYARD_AUTO_BASE_THRESHOLD
    monkeypatch.delenv("SWITCHYARD_AUTO_BASE_THRESHOLD", raising=False)

    toml_default = build_switchyard_toml("http://127.0.0.1:4000", "http://127.0.0.1:5000")
    assert "[routes.auto.classifier.decision]" in toml_default
    assert "cutoff = 0.75" in toml_default

    engine = SwitchyardEngine(litellm_url="http://127.0.0.1:4000", router_url="http://127.0.0.1:5000")
    assert engine.auto_base_threshold == 0.75
    assert engine.set_auto_base_threshold(0.75) == 0.75

    with pytest.raises(ValueError, match="auto_base_threshold must be within"):
        engine.set_auto_base_threshold(1.5)

    body = {"model": "route/auto", "messages": [{"role": "user", "content": "Prove Raft safety"}]}

    async def _prob_80(_req: dict) -> dict:
        return {
            "answers": {
                "route": {
                    "value": {
                        "type": "choice",
                        "data": {"selected": "capable", "probabilities": {"capable": 0.80, "efficient": 0.20}},
                    }
                }
            }
        }

    dec_75 = await engine.decide("route/auto", body, session_id="s-75", decision_fn=_prob_80)
    assert dec_75.selected_model == "openrouter-auto"
    assert dec_75.evidence.get("capable_threshold") == pytest.approx(0.75)

    # Dynamic reload to 0.90 should now keep the 0.80 prompt local without recreating engine
    assert engine.set_auto_base_threshold(0.90) == 0.90
    assert "cutoff = 0.90" in engine.toml
    dec_90 = await engine.decide("route/auto", body, session_id="s-90", decision_fn=_prob_80)
    assert dec_90.selected_model == "local-llm"
    assert dec_90.evidence.get("capable_threshold") == pytest.approx(0.90)

    # Real Switchyard Step.CallDecision.fail(BaseException) fail-open paths (no TypeError)
    dec_none = await engine.decide("route/auto", body, session_id="s-none", decision_fn=None)
    assert dec_none.selected_model == "local-llm"
    assert dec_none.algorithm != "switchyard_fallback"

    async def _boom(_req: dict) -> dict:
        raise RuntimeError("decision service offline")

    dec_err = await engine.decide("route/auto", body, session_id="s-err", decision_fn=_boom)
    assert dec_err.selected_model == "local-llm"
    assert dec_err.algorithm != "switchyard_fallback"


@pytest.mark.asyncio
async def test_switchyard_design_a_targets_and_session_escalation_ratchet(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch

    from switchyard.libsy import Step

    from router.switchyard_engine import (
        DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET,
        DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS,
        is_escalated_target,
        resolve_switchyard_ratchet_ttl_seconds,
    )

    # 1. Helper classification & TTL parsing
    assert is_escalated_target("openrouter-auto") is True
    assert is_escalated_target("openrouter-auto-code") is True
    assert is_escalated_target("free-cloud-auto") is True
    assert is_escalated_target("local-llm") is False
    assert is_escalated_target("x570-llm") is False
    assert is_escalated_target("gx10-llm") is False
    assert is_escalated_target("   ") is False

    monkeypatch.delenv("SWITCHYARD_RATCHET_TTL_SECONDS", raising=False)
    assert resolve_switchyard_ratchet_ttl_seconds() == DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    assert resolve_switchyard_ratchet_ttl_seconds(120) == 120
    assert resolve_switchyard_ratchet_ttl_seconds(0) == 0
    assert resolve_switchyard_ratchet_ttl_seconds(-5) == DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS

    monkeypatch.setenv("SWITCHYARD_RATCHET_TTL_SECONDS", "900")
    assert resolve_switchyard_ratchet_ttl_seconds() == 900
    monkeypatch.setenv("SWITCHYARD_RATCHET_TTL_SECONDS", "0")
    assert resolve_switchyard_ratchet_ttl_seconds() == 0
    monkeypatch.setenv("SWITCHYARD_RATCHET_TTL_SECONDS", "not-an-int")
    assert resolve_switchyard_ratchet_ttl_seconds() == DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    monkeypatch.setenv("SWITCHYARD_RATCHET_TTL_SECONDS", "-10")
    assert resolve_switchyard_ratchet_ttl_seconds() == DEFAULT_SWITCHYARD_RATCHET_TTL_SECONDS
    monkeypatch.delenv("SWITCHYARD_RATCHET_TTL_SECONDS", raising=False)

    # 2. Design A TOML split targets: route/auto -> auto_capable (openrouter-auto), stage-coding/plan-execute -> capable (openrouter-auto-code)
    monkeypatch.delenv("SWITCHYARD_AUTO_CAPABLE_TARGET", raising=False)
    toml_def = build_switchyard_toml("http://127.0.0.1:4000", "http://127.0.0.1:5000")
    assert f'[targets.auto_capable]\nid = "{DEFAULT_SWITCHYARD_AUTO_CAPABLE_TARGET}"' in toml_def
    assert 'capable_target = "auto_capable"' in toml_def
    assert 'capable_target = "capable"' in toml_def

    monkeypatch.setenv("SWITCHYARD_AUTO_CAPABLE_TARGET", "openrouter-muse-ember")
    toml_env = build_switchyard_toml("http://127.0.0.1:4000", "http://127.0.0.1:5000")
    assert '[targets.auto_capable]\nid = "openrouter-muse-ember"' in toml_env
    monkeypatch.delenv("SWITCHYARD_AUTO_CAPABLE_TARGET", raising=False)

    toml_exp = build_switchyard_toml(
        "http://127.0.0.1:4000", "http://127.0.0.1:5000", auto_capable_target="openrouter-auto-code"
    )
    assert '[targets.auto_capable]\nid = "openrouter-auto-code"' in toml_exp

    # 3. Session-sticky escalation ratchet: Turn 0 escalates -> Turn 1 tool-result stays pinned without downgrade or decider call
    persisted: dict[tuple[str, str], str] = {}

    async def fake_get(route: str, sid: str) -> str | None:
        return persisted.get((route, sid))

    async def fake_set(route: str, sid: str, model: str, _ttl: int) -> None:
        persisted[(route, sid)] = model

    clock = {"t": 100.0}
    monkeypatch.setattr("router.switchyard_engine.time.monotonic", lambda: clock["t"])

    engine = SwitchyardEngine(
        litellm_url="http://127.0.0.1:4000",
        router_url="http://127.0.0.1:5000",
        ratchet_ttl_seconds=60,
        max_ratchet_pins=2,
        ratchet_get_fn=fake_get,
        ratchet_set_fn=fake_set,
    )

    decider_calls = 0

    async def capable_dec(_req: dict) -> dict:
        nonlocal decider_calls
        decider_calls += 1
        return {
            "answers": {
                "route": {
                    "value": {
                        "type": "choice",
                        "data": {"selected": "capable", "probabilities": {"capable": 0.95, "efficient": 0.05}},
                    }
                }
            }
        }

    turn0 = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "Deep VPS audit"}]},
        session_id="sess-ratchet-1",
        decision_fn=capable_dec,
    )
    assert turn0.selected_model == "openrouter-auto"
    assert turn0.algorithm == "composite"
    assert decider_calls == 1
    assert persisted[("route/auto", "sess-ratchet-1")] == "openrouter-auto"

    # Turn 1 (tool result follow-up that Switchyard capable_first would normally downgrade to local-llm!)
    clock["t"] = 130.0
    turn1 = await engine.decide(
        "route/auto",
        {
            "messages": [
                {"role": "user", "content": "Deep VPS audit"},
                {"role": "assistant", "content": "Checking logs"},
                {"role": "tool", "content": "ok"},
            ]
        },
        session_id="sess-ratchet-1",
        decision_fn=capable_dec,
    )
    assert turn1.selected_model == "openrouter-auto"
    assert turn1.algorithm == "session_ratchet"
    assert turn1.fallback_models == ("local-llm",)
    assert decider_calls == 1  # Short-circuited before decider!

    # Fail-closed X-Lan-Only MUST override even a latched session
    lan_override = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "DIVORCE-IA confidential"}]},
        headers={"X-Lan-Only": "true"},
        session_id="sess-ratchet-1",
        decision_fn=capable_dec,
    )
    assert lan_override.selected_model == "local-llm"
    assert lan_override.algorithm == "lan_privacy_guard"
    assert lan_override.lan_only is True

    # Local-llm decision does NOT latch
    async def efficient_dec(_req: dict) -> dict:
        return {
            "answers": {
                "route": {
                    "value": {
                        "type": "choice",
                        "data": {"selected": "efficient", "probabilities": {"capable": 0.10, "efficient": 0.90}},
                    }
                }
            }
        }

    loc = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "2+2"}]},
        session_id="sess-local-only",
        decision_fn=efficient_dec,
    )
    assert loc.selected_model == "local-llm"
    assert ("route/auto", "sess-local-only") not in persisted

    # Sliding TTL refreshed at t=130 (expires at 190); advancing past 190 expires local cache
    # Clear persisted to test expiry cleanly
    persisted.clear()
    clock["t"] = 200.0
    expired_turn = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "new question"}]},
        session_id="sess-ratchet-1",
        decision_fn=efficient_dec,
    )
    assert expired_turn.selected_model == "local-llm"

    # Remote Valkey lookup hydrates local cache on cold process start; invalid/local remote ignored
    engine.reset_ratchet()
    persisted[("route/auto", "sess-from-valkey")] = "openrouter-auto"
    hydrated = await engine.decide(
        "route/auto",
        {"messages": [{"role": "user", "content": "follow-up"}]},
        session_id="sess-from-valkey",
    )
    assert hydrated.selected_model == "openrouter-auto"
    assert hydrated.algorithm == "session_ratchet"

    persisted[("route/auto", "sess-bad-valkey")] = "local-llm"
    assert await engine._lookup_ratchet_pin("route/auto", "sess-bad-valkey") is None

    # Max-pin eviction: expired entries pruned first, then oldest entry evicted when full
    engine.reset_ratchet()
    clock["t"] = 10.0
    engine._set_local_ratchet_pin("route/auto", "s1", "openrouter-auto")
    engine._set_local_ratchet_pin("route/auto", "s2", "openrouter-auto")
    # Update existing key when at capacity (no eviction)
    engine._set_local_ratchet_pin("route/auto", "s1", "openrouter-auto")
    assert len(engine._ratchet_pins) == 2
    # Insert s3 at capacity while s1/s2 still live -> evicts oldest (s1)
    engine._set_local_ratchet_pin("route/auto", "s3", "openrouter-auto")
    assert ("route/auto", "s1") not in engine._ratchet_pins
    assert len(engine._ratchet_pins) == 2
    # Advance clock so s2 & s3 expire -> inserting s4 prunes both expired entries without oldest-pop
    clock["t"] = 500.0
    engine._set_local_ratchet_pin("route/auto", "s4", "openrouter-auto")
    assert list(engine._ratchet_pins.keys()) == [("route/auto", "s4")]

    # Fail-open remote lookup & persist errors
    err_engine = SwitchyardEngine(
        litellm_url="http://127.0.0.1:4000",
        router_url="http://127.0.0.1:5000",
        ratchet_ttl_seconds=60,
        ratchet_get_fn=AsyncMock(side_effect=RuntimeError("valkey down")),
        ratchet_set_fn=AsyncMock(side_effect=RuntimeError("valkey down")),
    )
    assert await err_engine._lookup_ratchet_pin("route/auto", "s-err") is None
    await err_engine._latch_ratchet_pin("route/auto", "s-err", "openrouter-auto")
    assert err_engine._get_local_ratchet_pin("route/auto", "s-err") == "openrouter-auto"

    # Ratchet disabled (ttl=0) skips lookup & latch completely
    off_engine = SwitchyardEngine(
        litellm_url="http://127.0.0.1:4000",
        router_url="http://127.0.0.1:5000",
        ratchet_ttl_seconds=0,
        ratchet_get_fn=fake_get,
        ratchet_set_fn=fake_set,
    )
    assert await off_engine._lookup_ratchet_pin("route/auto", "sess-from-valkey") is None
    await off_engine._latch_ratchet_pin("route/auto", "s-off", "openrouter-auto")
    assert off_engine._ratchet_pins == {}

    # Step.CallModel branch with session_id latches escalated model
    call_step = MagicMock(spec=Step.CallModel)
    call_step.call = MagicMock(models=["capable", "efficient"], algorithm="stage_router")

    async def fake_stream(_ir, task_id=None):
        yield call_step

    fake_algo = MagicMock()
    fake_algo.target_models.return_value = {"capable": {"id": "openrouter-auto-code"}, "efficient": {"id": "local-llm"}}
    fake_algo.run_stream = fake_stream
    cm_engine = SwitchyardEngine(litellm_url="http://127.0.0.1:4000", router_url="http://127.0.0.1:5000")
    with patch.object(cm_engine, "_get_algorithms", return_value={"route/stage-coding": fake_algo}):
        res_cm = await cm_engine.decide(
            "route/stage-coding",
            {"messages": [{"role": "user", "content": "hard bug"}]},
            session_id="sess-cm-1",
        )
    assert res_cm.selected_model == "openrouter-auto-code"
    assert cm_engine._get_local_ratchet_pin("route/stage-coding", "sess-cm-1") == "openrouter-auto-code"
