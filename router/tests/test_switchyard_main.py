"""Unit tests covering Switchyard router/main.py wiring (/v1/decisions, /v1/models, /v1/chat/completions)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
import httpx
import pytest

from router import main
from router.switchyard_engine import SWITCHYARD_ROUTES


@pytest.mark.asyncio
async def test_get_switchyard_engine_and_classifier_calls():
    original_engine = main._switchyard_engine
    main._switchyard_engine = None
    try:
        eng1 = main.get_switchyard_engine()
        eng2 = main.get_switchyard_engine()
        assert eng1 is eng2
    finally:
        main._switchyard_engine = original_engine

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"choices": [{"message": {"content": "capable"}}]}
    mock_client = AsyncMock()
    mock_client.post.return_value = ok_resp

    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch.dict("os.environ", {"CLASSIFIER_PROTOCOL": "chat_logprobs"}),
    ):
        res = await main._call_decision_classifier([{"role": "user", "content": "hi"}])
        assert res["choices"][0]["message"]["content"] == "capable"

        dec = await main._evaluate_switchyard_decision(
            {
                "questions": {"route": {"kind": {"data": {"options": [{"id": "capable"}, {"id": "efficient"}]}}}},
                "input": [{"role": "user", "content": [{"type": "text", "text": "architecture"}]}],
            }
        )
        assert dec["answers"]["route"]["value"]["data"]["selected"] == "capable"

    err_resp = MagicMock()
    err_resp.status_code = 503
    mock_client.post.return_value = err_resp
    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        pytest.raises(RuntimeError, match="HTTP 503"),
    ):
        await main._call_decision_classifier([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_decisions_endpoint_auth_and_responses(monkeypatch):
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value=None))
    monkeypatch.setenv("CLASSIFIER_PROTOCOL", "chat_logprobs")

    async def fake_eval(payload, *, call_classifier_fn):
        assert "route" in payload["questions"]
        assert call_classifier_fn is main._call_decision_classifier
        return {"answers": {"route": {"value": {"type": "choice", "data": {"selected": "efficient"}}}}}

    transport = httpx.ASGITransport(app=main.app)
    with patch("router.main.evaluate_decisions", side_effect=fake_eval):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            ok = await client.post("/v1/decisions", json={"questions": {"route": {}}})
            assert ok.status_code == 200
            assert ok.json()["answers"]["route"]["value"]["data"]["selected"] == "efficient"

            bad = await client.post("/v1/decisions", content=b"not-json")
            assert bad.status_code == 400

    async def boom_eval(_payload, *, call_classifier_fn):
        raise RuntimeError("classifier unreachable")

    with patch("router.main.evaluate_decisions", side_effect=boom_eval):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            fail = await client.post("/v1/decisions", json={"questions": {"route": {}}})
            assert fail.status_code == 502


@pytest.mark.asyncio
async def test_system_one_decisions_and_pareto_injection(monkeypatch):
    monkeypatch.delenv("CLASSIFIER_PROTOCOL", raising=False)
    assert main.get_classifier_protocol() == "system_one"

    monkeypatch.setenv("CLASSIFIER_PROTOCOL", "bogus-proto")
    assert main.get_classifier_protocol() == "system_one"

    monkeypatch.delenv("CLASSIFIER_PROTOCOL", raising=False)
    monkeypatch.setattr(main, "router_api_base", "http://127.0.0.1:18086")
    assert main._resolve_system_one_url() == "http://127.0.0.1:18086/v1/systemone"
    monkeypatch.setattr(main, "router_api_base", "http://127.0.0.1:8080/v1")
    assert main._resolve_system_one_url() == "http://127.0.0.1:8080/v1/systemone"

    s1_ok = MagicMock(status_code=200)
    s1_ok.json.return_value = {
        "answers": {"route": {"choice": "capable", "probabilities": {"capable": 0.91, "efficient": 0.09}}}
    }
    s1_client = AsyncMock()
    s1_client.post.return_value = s1_ok
    with patch("router.main.get_classifier_client", return_value=s1_client):
        dec = await main._evaluate_switchyard_decision(
            {
                "questions": {"route": {"kind": {"data": {"options": [{"id": "capable"}, {"id": "efficient"}]}}}},
                "input": [{"role": "user", "content": "Design distributed Raft consensus"}],
            }
        )
        assert dec["answers"]["route"]["value"]["data"]["selected"] == "capable"

    s1_err = MagicMock(status_code=503)
    s1_client.post.return_value = s1_err
    with (
        patch("router.main.get_classifier_client", return_value=s1_client),
        pytest.raises(RuntimeError, match="HTTP 503"),
    ):
        await main._call_system_one({"state": "hi", "questions": {}})

    # Pareto extra_body injection and header exposure via route/plan-execute + openrouter-auto-code
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value=None))
    monkeypatch.setattr(main, "sync_cooldowns_from_valkey", AsyncMock())
    monkeypatch.setattr(main, "save_persisted_stats", AsyncMock())
    monkeypatch.setattr(main, "_validate_litellm_master_key", lambda: "sk-master")
    fake_obs = MagicMock()
    fake_span = MagicMock()
    fake_lf = MagicMock()
    fake_lf.start_observation.return_value = fake_span
    monkeypatch.setattr(main, "_start_request_trace", lambda *a, **kw: ("trace-pareto", fake_obs, None))
    monkeypatch.setattr(main, "_end_parent_obs", lambda *a, **kw: None)
    monkeypatch.setattr(main, "_close_prop_ctx", lambda ctx: None)

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "id": "chatcmpl-pareto",
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    mock_http = AsyncMock()
    mock_http.post.return_value = mock_resp

    transport = httpx.ASGITransport(app=main.app)
    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=fake_lf),
        patch.dict("os.environ", {"LOCAL_LLM_CODING_SCORE": "0.33"}, clear=False),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "route/plan-execute",
                    "messages": [{"role": "user", "content": "Refactor module"}],
                    "extra_body": {"plugins": [{"id": "other"}]},
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-Switchyard-Selected"] == "openrouter-auto-code"
            assert resp.headers["X-OpenRouter-Allowed-Models"] == "meta/muse-ember-1.1,openai/gpt-6.2-sol"
            assert "X-Pareto-Min-Coding-Score" not in resp.headers
            sent = mock_http.post.call_args.kwargs["json"]
            assert sent["model"] == "openrouter-auto-code"
            assert sent["extra_body"]["session_id"]
            assert sent["extra_body"]["usage"] == {"include": True}
            assert sent["extra_body"]["plugins"] == [
                {"id": "other"},
                {
                    "id": "auto-router",
                    "enabled": True,
                    "allowed_models": ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
                },
            ]

            resp_auto = await client.post(
                "/v1/chat/completions",
                json={"model": "openrouter-auto-code", "messages": [{"role": "user", "content": "Fix bug"}]},
            )
            assert resp_auto.status_code == 200
            assert "X-Pareto-Min-Coding-Score" not in resp_auto.headers
            sent_auto = mock_http.post.call_args.kwargs["json"]
            assert sent_auto["extra_body"]["session_id"]
            assert sent_auto["extra_body"]["usage"] == {"include": True}
            assert sent_auto["extra_body"]["plugins"] == [
                {
                    "id": "auto-router",
                    "enabled": True,
                    "allowed_models": ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
                }
            ]

            # Empty synthesized session_id skips session_id insertion
            monkeypatch.setattr(main, "extract_or_synthesize_session_id", lambda *_a, **_kw: "")
            resp_nosess = await client.post(
                "/v1/chat/completions",
                json={"model": "openrouter-auto-code", "messages": [{"role": "user", "content": "No sess"}]},
            )
            assert resp_nosess.status_code == 200
            assert "session_id" not in mock_http.post.call_args.kwargs["json"]["extra_body"]

            # Mid-stream 429 on non-agent model covers non-agent stream 429 branch
            class Stream429Error(RuntimeError):
                status_code = 429

            class Stream429Iter:
                def __aiter__(self):
                    return self

                async def __anext__(self):
                    raise Stream429Error("upstream 429")

            stream_429_resp = MagicMock(status_code=200)
            stream_429_resp.aiter_bytes = lambda: Stream429Iter()
            stream_429_resp.aclose = AsyncMock()
            mock_http.send.return_value = stream_429_resp
            stream_res = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "openrouter-auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "stream 429"}],
                },
            )
            assert stream_res.status_code == 200
            await stream_res.aread()


@pytest.mark.anyio
async def test_proxy_models_advertises_switchyard_routes():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "object": "list",
        "data": [
            {"id": "local-llm", "max_input_tokens": 262144},
            {"id": "free-cloud-auto", "max_input_tokens": 131072},
        ],
    }
    mock_client = AsyncMock()
    mock_client.get.return_value = mock_resp

    with patch("router.main.get_http_client", return_value=mock_client):
        resp = await main.proxy_models()

    body = json.loads(resp.body)
    by_id = {m["id"]: m for m in body["data"]}
    for route_id in SWITCHYARD_ROUTES:
        assert route_id in by_id
        assert by_id[route_id]["owned_by"] == "switchyard"
        assert by_id[route_id]["context_length"] == 262144


@pytest.mark.asyncio
async def test_execute_with_sticky_qfn_preserves_switchyard_headers(monkeypatch):
    captured = []

    async def fake_execute(model_name, **kwargs):
        captured.append((model_name, kwargs.get("extra_response_headers")))
        return {"ok": model_name}

    req = MagicMock()
    req.state = MagicMock(auth_key_alias=None, auth_user_id=None)

    monkeypatch.setattr(type(main.sticky_qfn_router), "enabled", property(lambda _self: True))
    res_direct = await main._execute_with_sticky_qfn(
        req,
        "openrouter-auto",
        "sess-1",
        fake_execute,
        base_response_headers={"X-Switchyard-Route": "route/plan-execute"},
    )
    assert res_direct == {"ok": "openrouter-auto"}
    assert captured[-1][1] == {"X-Switchyard-Route": "route/plan-execute"}

    decision = MagicMock(
        primary_model="local-llm",
        primary_host="x570",
        reason="sticky_pin",
        fallback_model="gx10-llm",
        fallback_host="gx10",
    )
    monkeypatch.setattr(main.sticky_qfn_router, "reserve_chat_route", AsyncMock(return_value=(decision, lambda: None)))
    monkeypatch.setattr(main.sticky_qfn_router, "acquire", MagicMock(return_value=lambda: None))
    monkeypatch.setattr(main.sticky_qfn_router, "repin", AsyncMock())

    calls = 0

    async def fail_primary_then_ok(model_name, **kwargs):
        nonlocal calls
        calls += 1
        captured.append((model_name, kwargs.get("extra_response_headers")))
        if calls == 1:
            raise HTTPException(status_code=503, detail="down")
        return {"ok": model_name}

    res_fb = await main._execute_with_sticky_qfn(
        req,
        "local-llm",
        "sess-1",
        fail_primary_then_ok,
        base_response_headers={"X-Switchyard-Route": "route/stage-coding"},
    )
    assert res_fb == {"ok": "gx10-llm"}
    assert captured[-2][1]["X-Switchyard-Route"] == "route/stage-coding"
    assert captured[-2][1]["X-LLM-Backend"] == "x570"
    assert captured[-1][1]["X-Switchyard-Route"] == "route/stage-coding"
    assert captured[-1][1]["X-LLM-Backend"] == "gx10"


@pytest.mark.asyncio
async def test_chat_completions_switchyard_route_and_lan_guard(monkeypatch):
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value=None))
    monkeypatch.setattr(main, "sync_cooldowns_from_valkey", AsyncMock())
    monkeypatch.setattr(main, "save_persisted_stats", AsyncMock())
    monkeypatch.setattr(main, "_validate_litellm_master_key", lambda: "sk-master")

    fake_obs = MagicMock()
    monkeypatch.setattr(main, "_start_request_trace", lambda *a, **kw: ("trace-1", fake_obs, None))
    monkeypatch.setattr(main, "_end_parent_obs", lambda *a, **kw: None)
    monkeypatch.setattr(main, "_close_prop_ctx", lambda ctx: None)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "id": "chatcmpl-1",
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_resp

    transport = httpx.ASGITransport(app=main.app)
    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.get_redis", return_value=None),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp_lan = await client.post(
                "/v1/chat/completions",
                headers={"X-Lan-Only": "true"},
                json={"model": "route/plan-execute", "messages": [{"role": "user", "content": "case note"}]},
            )
            assert resp_lan.status_code == 200
            assert resp_lan.headers["X-Switchyard-Selected"] == "local-llm-x570"
            assert resp_lan.headers["X-Switchyard-Algorithm"] == "lan_stage_router"
            assert resp_lan.headers["X-Switchyard-Lan-Only"] == "true"

            resp_plan = await client.post(
                "/v1/chat/completions",
                json={"model": "route/plan-execute", "messages": [{"role": "user", "content": "plan"}]},
            )
            assert resp_plan.status_code == 200
            assert resp_plan.headers["X-Switchyard-Route"] == "route/plan-execute"
            assert resp_plan.headers["X-Switchyard-Selected"] == "openrouter-auto-code"
            assert resp_plan.headers["X-Switchyard-Algorithm"] == "stage_router"

    assert fake_obs.update.called
    update_meta = fake_obs.update.call_args.kwargs["metadata"]
    assert update_meta["switchyard_route"] == "route/plan-execute"


@pytest.mark.asyncio
async def test_openrouter_decision_backend_fallback_lan_guard_and_shadow_compare(monkeypatch):
    import asyncio

    req_payload = {
        "questions": {
            "route": {
                "instructions": "Choose tier",
                "kind": {"type": "choice", "data": {"options": [{"id": "efficient"}, {"id": "capable"}]}},
            }
        },
        "input": [{"role": "user", "content": "Refactor distributed cache"}],
    }

    # 1) _call_openrouter_decisions error paths (missing key, HTTP != 200, malformed JSON)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        await main._call_openrouter_decisions({"state": "s", "questions": {}})

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-token")
    monkeypatch.setenv("OPENROUTER_DECISION_MODEL", "google/gemini-decision-2")
    monkeypatch.setenv("OPENROUTER_DECISION_ZDR", "true")
    monkeypatch.setenv("OPENROUTER_DECISION_TIMEOUT_S", "1.5")

    http_client = AsyncMock()
    http_client.post.return_value = MagicMock(status_code=502)
    with patch("router.main.get_http_client", return_value=http_client):
        with pytest.raises(RuntimeError, match="HTTP 502"):
            await main._call_openrouter_decisions({"state": "s", "questions": {}})

    bad_json_resp = MagicMock(status_code=200)
    bad_json_resp.json.return_value = {"answers": {}}
    http_client.post.return_value = bad_json_resp
    with patch("router.main.get_http_client", return_value=http_client):
        with pytest.raises(ValueError, match="malformed"):
            await main._call_openrouter_decisions({"state": "s", "questions": {}})

    # 2) openrouter_decisions success path + ZDR provider flag
    or_ok = MagicMock(status_code=200)
    or_ok.json.return_value = {
        "answers": {"route": {"choice": "capable", "probabilities": {"capable": 0.92, "efficient": 0.08}}}
    }
    http_client.post.return_value = or_ok
    monkeypatch.delenv("CLASSIFIER_PROTOCOL", raising=False)
    monkeypatch.setenv("DECISION_BACKEND", "openrouter_decisions")
    with patch("router.main.get_http_client", return_value=http_client):
        res = await main._evaluate_switchyard_decision(req_payload)
        assert res["answers"]["route"]["value"]["data"]["selected"] == "capable"
        sent_kwargs = http_client.post.call_args.kwargs
        assert sent_kwargs["json"]["model"] == "google/gemini-decision-2"
        assert sent_kwargs["json"]["provider"] == {"zdr": True}
        assert sent_kwargs["timeout"] == 1.5

    # 3) Graceful fallback to local :8086 on OpenRouter timeout/error
    local_ok = MagicMock(status_code=200)
    local_ok.json.return_value = {
        "answers": {"route": {"choice": "efficient", "probabilities": {"efficient": 0.88, "capable": 0.12}}}
    }
    local_client = AsyncMock()
    local_client.post.return_value = local_ok
    http_client.post.side_effect = httpx.TimeoutException("timeout")
    with (
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_classifier_client", return_value=local_client),
    ):
        fb = await main._evaluate_switchyard_decision(req_payload)
        assert fb["answers"]["route"]["value"]["data"]["selected"] == "efficient"
        assert local_client.post.await_count == 1

    # 4) Fail-closed LAN privacy on POST /v1/decisions (X-Lan-Only: true) AND metadata.lan_only
    http_client.post.reset_mock(side_effect=True)
    http_client.post.return_value = or_ok
    local_client.post.reset_mock()
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value=None))
    transport = httpx.ASGITransport(app=main.app)
    with (
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_classifier_client", return_value=local_client),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_lan = await client.post("/v1/decisions", headers={"X-Lan-Only": "true"}, json=req_payload)
            assert r_lan.status_code == 200
            assert r_lan.json()["answers"]["route"]["value"]["data"]["selected"] == "efficient"
            assert http_client.post.await_count == 0
            assert local_client.post.await_count == 1

            # Non-dict body hits else branch in /v1/decisions model resolution and fails gracefully
            r_list = await client.post("/v1/decisions", json=[])
            assert r_list.status_code == 502

        # metadata.lan_only inside payload also forces local
        r_meta_lan = await main._evaluate_switchyard_decision({**req_payload, "metadata": {"lan_only": True}})
        assert r_meta_lan["answers"]["route"]["value"]["data"]["selected"] == "efficient"
        assert http_client.post.await_count == 0

    # 5) shadow_compare mode: local is authoritative, background task logs shadow comparison to Langfuse
    monkeypatch.setenv("DECISION_BACKEND", "shadow_compare")
    mock_lf = MagicMock()
    http_client.post.reset_mock()
    http_client.post.return_value = or_ok
    local_client.post.reset_mock()
    with (
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_classifier_client", return_value=local_client),
        patch("router.main.get_langfuse", return_value=mock_lf),
    ):
        shadow_live = await main._evaluate_switchyard_decision(
            req_payload, langfuse_trace_id="0123456789abcdef0123456789abcdef", session_id="sess-shadow"
        )
        assert shadow_live["answers"]["route"]["value"]["data"]["selected"] == "efficient"
        if main._SHADOW_DECISION_TASKS:
            await asyncio.gather(*list(main._SHADOW_DECISION_TASKS))
        mock_lf.create_score.assert_called_once()
        kw = mock_lf.create_score.call_args.kwargs
        assert kw["name"] == "shadow_decider_agree"
        assert kw["value"] == 0.0
        assert kw["trace_id"] == "0123456789abcdef0123456789abcdef"
        assert kw["metadata"]["shadow_decider_model"] == "google/gemini-decision-2"
        assert kw["metadata"]["shadow_decider_selected"] == "capable"
        assert kw["metadata"]["shadow_decider_prob"] == 0.92
        assert kw["metadata"]["shadow_decider_agree"] is False
        assert kw["metadata"]["shadow_decider_ms"] >= 0.0

    # shadow_compare helper: agreement + session_id fallback + lf=None + non-fatal error
    mock_lf.reset_mock()
    agree_res = {"answers": {"route": {"value": {"type": "choice", "data": {"selected": "capable"}}}}}
    with (
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_langfuse", return_value=mock_lf),
    ):
        await main._run_shadow_decision_compare(req_payload, local_result=agree_res, session_id="sess-s2")
        kw2 = mock_lf.create_score.call_args.kwargs
        assert kw2["value"] == 1.0
        assert kw2["session_id"] == "sess-s2"

    with (
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_langfuse", return_value=None),
    ):
        await main._run_shadow_decision_compare(req_payload, local_result=agree_res)

    http_client.post.side_effect = RuntimeError("shadow boom")
    with patch("router.main.get_http_client", return_value=http_client):
        await main._run_shadow_decision_compare(req_payload, local_result=agree_res)


def test_w3c_traceparent_and_openrouter_extra_body_secret_hygiene():
    assert main._build_w3c_traceparent(None, "0123456789abcdef") is None
    assert main._build_w3c_traceparent("trace-short", "obs-short") is None
    assert main._build_w3c_traceparent("0" * 32, "0123456789abcdef") is None
    assert main._build_w3c_traceparent("a" * 32, "0" * 16) is None
    assert main._build_w3c_traceparent("A" * 32, "B" * 16) == f"00-{'a' * 32}-{'b' * 16}-01"

    assert main._sanitize_openrouter_identifier(None) is None
    assert main._sanitize_openrouter_identifier("   ") is None
    assert main._sanitize_openrouter_identifier("a" * 129) is None
    assert main._sanitize_openrouter_identifier("bad\nuser") is None
    assert main._sanitize_openrouter_identifier("sk-or-v1-secret123") is None
    assert main._sanitize_openrouter_identifier("Bearer tok123") is None
    assert main._sanitize_openrouter_identifier("boy-hermes") == "boy-hermes"

    # Applies user + session_id + usage accounting to all approved OpenRouter aliases, never forwards secrets
    for alias in (
        "openrouter-auto",
        "openrouter-auto-code",
        "openrouter-muse-ember",
        "openrouter-gpt-6.2-sol",
    ):
        body = {"model": alias}
        main._apply_openrouter_extra_body(
            body,
            model_name=alias,
            session_id="sess-or-1",
            user_id="boy-hermes",
        )
        expected_extra: dict = {
            "session_id": "sess-or-1",
            "user": "boy-hermes",
            "usage": {"include": True},
        }
        if alias == "openrouter-auto":
            expected_extra["plugins"] = [
                {
                    "id": "auto-router",
                    "enabled": True,
                    "allowed_models": ["meta/muse-ember-1.1"],
                    "cost_tier": "low",
                }
            ]
        elif alias == "openrouter-auto-code":
            expected_extra["plugins"] = [
                {
                    "id": "auto-router",
                    "enabled": True,
                    "allowed_models": ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
                }
            ]
        assert body["extra_body"] == expected_extra

    # Preserves existing usage keys and caller plugins while replacing auto-router cleanly
    merged_body = {
        "model": "openrouter-auto-code",
        "extra_body": {
            "usage": {"extra_flag": 1},
            "plugins": [
                {"id": "pareto-router", "min_coding_score": 0.66},
                {"id": "auto-router", "allowed_models": ["stale/model"]},
                "non-dict-entry",
            ],
        },
    }
    hdrs: dict[str, str] = {}
    main._apply_openrouter_extra_body(
        merged_body,
        model_name="openrouter-auto-code",
        session_id="sess-merge",
        user_id="boy",
        auto_allowed_models=["meta/muse-ember-1.1"],
        proxy_headers=hdrs,
    )
    assert merged_body["extra_body"]["usage"] == {"extra_flag": 1, "include": True}
    assert merged_body["extra_body"]["plugins"] == [
        {"id": "pareto-router", "min_coding_score": 0.66},
        {"id": "auto-router", "enabled": True, "allowed_models": ["meta/muse-ember-1.1"]},
    ]
    assert hdrs["X-OpenRouter-Allowed-Models"] == "meta/muse-ember-1.1"

    # Empty explicit auto_allowed_models skips auto-router plugin injection
    empty_allow_body = {"model": "openrouter-auto"}
    main._apply_openrouter_extra_body(
        empty_allow_body,
        model_name="openrouter-auto",
        session_id=None,
        user_id=None,
        auto_allowed_models=[],
    )
    assert "plugins" not in empty_allow_body["extra_body"]
    assert empty_allow_body["extra_body"]["usage"] == {"include": True}

    secret_body = {"model": "openrouter-auto"}
    main._apply_openrouter_extra_body(
        secret_body,
        model_name="openrouter-auto",
        session_id="pk-lf-secret",
        user_id="sk-or-v1-secret",
        proxy_headers=None,
    )
    assert "user" not in secret_body["extra_body"]
    assert "session_id" not in secret_body["extra_body"]
    assert secret_body["extra_body"]["plugins"] == [
        {
            "id": "auto-router",
            "enabled": True,
            "allowed_models": ["meta/muse-ember-1.1"],
            "cost_tier": "low",
        },
    ]

    local_body = {"model": "local-llm"}
    main._apply_openrouter_extra_body(
        local_body,
        model_name="local-llm",
        session_id="sess-local",
        user_id="boy-hermes",
    )
    assert "extra_body" not in local_body


@pytest.mark.asyncio
async def test_openrouter_served_model_and_billed_cost_langfuse_telemetry(monkeypatch):
    monkeypatch.setenv("LITELLM_MASTER_KEY", "test-master-key")
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value=None))
    # Unit coverage for _extract_openrouter_telemetry
    assert main._extract_openrouter_telemetry("not-a-dict") == (None, None)
    assert main._extract_openrouter_telemetry({"model": 123, "usage": "bad"}) == (None, None)
    assert main._extract_openrouter_telemetry({"model": "   ", "usage": {"cost": True}}) == (None, None)
    assert main._extract_openrouter_telemetry({"model": "openrouter/auto", "usage": {"cost": -0.5}}) == (
        "openrouter/auto",
        None,
    )
    assert main._extract_openrouter_telemetry(
        {"model": "openrouter/meta/muse-ember-1.1", "usage": {"cost": float("nan")}}
    ) == (
        "meta/muse-ember-1.1",
        None,
    )
    assert main._extract_openrouter_telemetry({"model": "openai/gpt-6.2-sol", "usage": {"cost": 0.0025}}) == (
        "openai/gpt-6.2-sol",
        0.0025,
    )

    # Unit coverage for _record_openrouter_telemetry edge branches
    span_m: dict = {}
    parent_m: dict = {}
    main._record_openrouter_telemetry(
        model_name="local-llm",
        served_model="x570-llm",
        billed_cost_usd=0.01,
        span_meta=span_m,
        parent_meta=parent_m,
        langfuse_trace_id="t1",
        session_id="s1",
    )
    assert span_m == {} and parent_m == {}

    mock_lf = MagicMock()
    with patch("router.main.get_langfuse", return_value=mock_lf):
        # Zero cost: metadata recorded, no score emitted
        main._record_openrouter_telemetry(
            model_name="openrouter-auto-code",
            served_model=None,
            billed_cost_usd=0.0,
            span_meta=span_m,
            parent_meta=parent_m,
            langfuse_trace_id="t1",
            session_id="s1",
        )
        assert span_m == {"openrouter_billed_cost_usd": 0.0}
        assert mock_lf.create_score.call_count == 0

        # Session fallback when trace_id is None
        main._record_openrouter_telemetry(
            model_name="openrouter-auto-code",
            served_model="meta/muse-ember-1.1",
            billed_cost_usd=0.0004,
            span_meta=span_m,
            parent_meta=parent_m,
            langfuse_trace_id=None,
            session_id="sess-cost-1",
        )
        assert mock_lf.create_score.call_args.kwargs["session_id"] == "sess-cost-1"
        assert "trace_id" not in mock_lf.create_score.call_args.kwargs

        # Neither trace_id nor session_id
        mock_lf.reset_mock()
        main._record_openrouter_telemetry(
            model_name="openrouter-auto-code",
            served_model="meta/muse-ember-1.1",
            billed_cost_usd=0.0005,
            span_meta=span_m,
            parent_meta=parent_m,
            langfuse_trace_id=None,
            session_id=None,
        )
        assert "trace_id" not in mock_lf.create_score.call_args.kwargs
        assert "session_id" not in mock_lf.create_score.call_args.kwargs

        # Non-fatal create_score failure
        mock_lf.create_score.side_effect = RuntimeError("lf score boom")
        main._record_openrouter_telemetry(
            model_name="openrouter-auto-code",
            served_model="openai/gpt-6.2-sol",
            billed_cost_usd=0.001,
            span_meta=span_m,
            parent_meta=parent_m,
            langfuse_trace_id="trace-err",
            session_id="s1",
        )

    with patch("router.main.get_langfuse", return_value=None):
        main._record_openrouter_telemetry(
            model_name="openrouter-auto-code",
            served_model="openai/gpt-6.2-sol",
            billed_cost_usd=0.002,
            span_meta=span_m,
            parent_meta=parent_m,
            langfuse_trace_id="trace-nolf",
            session_id="s1",
        )

    # End-to-end non-streaming + streaming telemetry verification via /v1/chat/completions
    parent_obs = MagicMock()
    child_obs = MagicMock()
    fake_lf = MagicMock()
    fake_lf.create_trace_id.return_value = "a" * 32
    fake_lf.start_observation.side_effect = [parent_obs, child_obs, parent_obs, child_obs]

    non_stream_resp = MagicMock()
    non_stream_resp.status_code = 200
    non_stream_resp.json.return_value = {
        "id": "chatcmpl-or1",
        "model": "openrouter/meta/muse-ember-1.1",
        "choices": [{"message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.00012},
    }

    sse_chunks = [
        b'data: {"id":"1","model":"openai/gpt-6.2-sol","choices":[{"delta":{"content":"ok"}}]}\n\n',
        b'data: {"id":"1","model":"openai/gpt-6.2-sol","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"cost":0.00042}}\n\n',
        b"data: [DONE]\n\n",
    ]

    class FakeStreamResp:
        status_code = 200

        async def aiter_bytes(self):
            for c in sse_chunks:
                yield c

        async def aclose(self):
            return None

    mock_http = AsyncMock()
    mock_http.post.return_value = non_stream_resp
    mock_http.build_request = MagicMock(return_value="built-req")
    mock_http.send.return_value = FakeStreamResp()

    transport = httpx.ASGITransport(app=main.app)
    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=fake_lf),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post(
                "/v1/chat/completions",
                json={"model": "openrouter-auto-code", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["X-OpenRouter-Served-Model"] == "meta/muse-ember-1.1"
            assert child_obs.update.call_args.kwargs["metadata"]["openrouter_served_model"] == "meta/muse-ember-1.1"
            assert child_obs.update.call_args.kwargs["metadata"]["openrouter_billed_cost_usd"] == 0.00012
            assert parent_obs.update.call_args.kwargs["metadata"]["openrouter_served_model"] == "meta/muse-ember-1.1"
            assert parent_obs.update.call_args.kwargs["metadata"]["openrouter_billed_cost_usd"] == 0.00012
            assert fake_lf.create_score.call_args.kwargs["name"] == "openrouter_billed_cost_usd"
            assert fake_lf.create_score.call_args.kwargs["value"] == 0.00012

            r2 = await client.post(
                "/v1/chat/completions",
                json={"model": "openrouter-auto-code", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r2.status_code == 200
            assert "openai/gpt-6.2-sol" in r2.text
            assert child_obs.update.call_args.kwargs["metadata"]["openrouter_served_model"] == "openai/gpt-6.2-sol"
            assert child_obs.update.call_args.kwargs["metadata"]["openrouter_billed_cost_usd"] == 0.00042
            assert parent_obs.update.call_args.kwargs["metadata"]["openrouter_served_model"] == "openai/gpt-6.2-sol"
            assert parent_obs.update.call_args.kwargs["metadata"]["openrouter_billed_cost_usd"] == 0.00042
            assert fake_lf.create_score.call_args.kwargs["value"] == 0.00042


@pytest.mark.asyncio
async def test_chat_completions_omitted_model_defaults_to_route_auto(monkeypatch):
    """Omitting `model` in /v1/chat/completions defaults to Switchyard `route/auto`."""
    monkeypatch.setenv("LITELLM_MASTER_KEY", "test-master-key")
    monkeypatch.setenv("STICKY_QFN_ENABLED", "false")
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value="test-key"))
    monkeypatch.setattr(main, "sync_cooldowns_from_valkey", AsyncMock())
    monkeypatch.setattr(main, "save_persisted_stats", AsyncMock())

    mock_http = AsyncMock()
    mock_http.post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"id": "c-default", "choices": [{"message": {"content": "ok"}}]}),
        headers={},
    )

    transport = httpx.ASGITransport(app=main.app)
    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=None),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hello"}]},
                headers={"X-Lan-Only": "true"},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Switchyard-Route"] == "route/auto"
            assert resp.headers["X-Switchyard-Selected"] == "local-llm-x570"
            assert resp.headers["X-Switchyard-Lan-Only"] == "true"


def test_metadata_session_and_user_id_extraction():
    from starlette.requests import Request as StarletteRequest

    def _req(headers: list[tuple[bytes, bytes]] | None = None, auth_user: str | None = None):
        r = StarletteRequest(
            {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers or []}
        )
        if auth_user is not None:
            r.state.auth_user_id = auth_user
        return r

    # Pi sends metadata.session_id and metadata.trace_user_id
    r_plain = _req(auth_user="fallback-user")
    assert main.extract_or_synthesize_session_id({"metadata": {"session_id": "  pi-sess-1  "}}, r_plain) == "pi-sess-1"
    assert main.extract_or_synthesize_session_id({"metadata": {"session": "pi-sess-2"}}, r_plain) == "pi-sess-2"
    assert (
        main.extract_or_synthesize_session_id({"metadata": {"trace_session_id": "pi-sess-3"}}, r_plain) == "pi-sess-3"
    )
    # Explicit x-session-id header takes precedence over metadata.session_id
    r_hdr = _req(headers=[(b"x-session-id", b"hdr-sess")])
    assert main.extract_or_synthesize_session_id({"metadata": {"session_id": "pi-sess-1"}}, r_hdr) == "hdr-sess"
    # Blank metadata falls through to synthesized session
    r_blank = _req()
    assert main.extract_or_synthesize_session_id({"metadata": {"session_id": "   "}}, r_blank).startswith("sess-")

    # User ID extraction from metadata
    assert main._extract_trace_user_id({"metadata": {"trace_user_id": "boy-pi"}}, r_plain) == "boy-pi"
    assert main._extract_trace_user_id({"metadata": {"user_id": "boy-meta"}}, r_plain) == "boy-meta"
    assert main._extract_trace_user_id({"metadata": {"trace_user_id": "  "}}, _req()) is None


@pytest.mark.asyncio
async def test_openrouter_generation_id_and_async_backfill(monkeypatch):
    assert main._extract_openrouter_generation_id("bad") is None
    assert main._extract_openrouter_generation_id({"id": 123}) is None
    assert main._extract_openrouter_generation_id({"id": "chatcmpl-123"}) is None
    assert main._extract_openrouter_generation_id({"id": "gen-bad id"}) is None
    assert main._extract_openrouter_generation_id({"id": "gen-12345-abc"}) == "gen-12345-abc"

    assert main._parse_openrouter_generation_record("bad") == (None, None, None)
    assert main._parse_openrouter_generation_record({"data": "bad"}) == (None, None, None)
    assert main._parse_openrouter_generation_record(
        {"data": {"model": "openai/gpt-6.2-sol-20261117", "provider_name": "OpenAI", "total_cost": 0.00065}}
    ) == ("openai/gpt-6.2-sol-20261117", "OpenAI", 0.00065)
    assert main._parse_openrouter_generation_record(
        {"data": {"model": "meta/muse-ember-1.1", "total_cost": True, "usage": 0.00012}}
    ) == ("meta/muse-ember-1.1", None, 0.00012)
    assert main._parse_openrouter_generation_record({"data": {"total_cost": -1.0, "usage": float("nan")}}) == (
        None,
        None,
        None,
    )

    # _record_openrouter_telemetry with generation_id emits deterministic score_id
    mock_lf = MagicMock()
    span_m: dict = {}
    parent_m: dict = {}
    with patch("router.main.get_langfuse", return_value=mock_lf):
        main._record_openrouter_telemetry(
            model_name="openrouter-auto-code",
            served_model="openrouter-auto-code",
            billed_cost_usd=0.0002,
            span_meta=span_m,
            parent_meta=parent_m,
            langfuse_trace_id="t-gen-1",
            session_id="s-gen-1",
            generation_id="gen-abc",
        )
    assert span_m["openrouter_generation_id"] == "gen-abc"
    assert mock_lf.create_score.call_args.kwargs["score_id"] == "or-cost-gen-abc"

    # _backfill_openrouter_generation_telemetry branches
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    await main._backfill_openrouter_generation_telemetry(
        generation_id="gen-nokey",
        model_name="openrouter-auto-code",
        langfuse_trace_id="t1",
        session_id="s1",
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_GENERATION_SETTLE_DELAY_S", "bad-delay")
    sleep_calls: list[float] = []

    async def _fake_sleep(sec: float) -> None:
        sleep_calls.append(sec)

    mock_http = AsyncMock()
    mock_http.get.return_value = MagicMock(status_code=404)
    with (
        patch("router.main.asyncio.sleep", side_effect=_fake_sleep),
        patch("router.main.get_http_client", return_value=mock_http),
    ):
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-404",
            model_name="openrouter-auto-code",
            langfuse_trace_id="t1",
            session_id="s1",
        )
    assert sleep_calls == [5.0, 10.0, 15.0, 20.0]

    # Non-404 error breaks on first attempt without retrying
    sleep_calls.clear()
    mock_http.get.return_value = MagicMock(status_code=500)
    with (
        patch("router.main.asyncio.sleep", side_effect=_fake_sleep),
        patch("router.main.get_http_client", return_value=mock_http),
    ):
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-500",
            model_name="openrouter-auto-code",
            langfuse_trace_id="t1",
            session_id="s1",
        )
    assert sleep_calls == [5.0]

    # 404 followed by 200 succeeds on retry and flushes Langfuse
    sleep_calls.clear()
    retry_lf = MagicMock()
    mock_http.get.side_effect = [
        MagicMock(status_code=404),
        MagicMock(
            status_code=200,
            json=MagicMock(
                return_value={
                    "data": {"model": "openai/gpt-6.2-sol-20261117", "provider_name": "OpenAI", "total_cost": 0.00012}
                }
            ),
        ),
    ]
    with (
        patch("router.main.asyncio.sleep", side_effect=_fake_sleep),
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_langfuse", return_value=retry_lf),
    ):
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-retry-ok",
            model_name="openrouter-auto-code",
            langfuse_trace_id="t-retry",
            session_id="s-retry",
        )
    assert sleep_calls == [5.0, 10.0]
    assert retry_lf.create_score.call_args.kwargs["score_id"] == "or-cost-gen-retry-ok"
    assert retry_lf.flush.call_count == 1
    mock_http.get.side_effect = None

    monkeypatch.setenv("OPENROUTER_GENERATION_SETTLE_DELAY_S", "0")
    # Empty data -> no Langfuse call
    mock_http.get.return_value = MagicMock(status_code=200, json=MagicMock(return_value={"data": {}}))
    with patch("router.main.get_http_client", return_value=mock_http), patch("router.main.get_langfuse") as lf_fn:
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-empty", model_name="openrouter-auto-code", langfuse_trace_id="t1", session_id="s1"
        )
        assert lf_fn.call_count == 0

    # Valid data, Langfuse disabled
    valid_payload = {"data": {"model": "openai/gpt-6.2-sol-20261117", "provider_name": "OpenAI", "total_cost": 0.00051}}
    mock_http.get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=valid_payload))
    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_langfuse", return_value=None),
    ):
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-nolf", model_name="openrouter-auto-code", langfuse_trace_id="t1", session_id="s1"
        )

    # Valid data -> trace_id, session_id fallback, and neither + no-comment branch
    fake_lf = MagicMock()
    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_langfuse", return_value=fake_lf),
    ):
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-ok-trace", model_name="openrouter-auto-code", langfuse_trace_id="t-1", session_id="s-1"
        )
        assert fake_lf.create_score.call_args.kwargs["score_id"] == "or-cost-gen-ok-trace"
        assert fake_lf.create_score.call_args.kwargs["value"] == 0.00051
        assert fake_lf.create_score.call_args.kwargs["trace_id"] == "t-1"
        assert "openai/gpt-6.2-sol-20261117" in fake_lf.create_score.call_args.kwargs["comment"]

        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-ok-sess", model_name="openrouter-auto-code", langfuse_trace_id=None, session_id="s-only"
        )
        assert fake_lf.create_score.call_args.kwargs["session_id"] == "s-only"

        mock_http.get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": {"total_cost": 0.0001}})
        )
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-no-ids", model_name="openrouter-auto-code", langfuse_trace_id=None, session_id=None
        )
        assert "comment" not in fake_lf.create_score.call_args.kwargs
        assert "trace_id" not in fake_lf.create_score.call_args.kwargs
        assert "session_id" not in fake_lf.create_score.call_args.kwargs

        # Non-fatal exception path
        mock_http.get.side_effect = RuntimeError("network down")
        await main._backfill_openrouter_generation_telemetry(
            generation_id="gen-exc", model_name="openrouter-auto-code", langfuse_trace_id="t-1", session_id="s-1"
        )

    # _schedule_openrouter_generation_backfill guard + spawn branches
    main._schedule_openrouter_generation_backfill(
        model_name="local-llm",
        generation_id="gen-1",
        served_model="x570-llm",
        billed_cost_usd=0.0,
        langfuse_trace_id="t1",
        session_id="s1",
    )
    main._schedule_openrouter_generation_backfill(
        model_name="openrouter-auto-code",
        generation_id="gen-1",
        served_model="openai/gpt-6.2-sol",
        billed_cost_usd=0.001,
        langfuse_trace_id="t1",
        session_id="s1",
    )
    assert len(main._OPENROUTER_TELEMETRY_TASKS) == 0

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    main._schedule_openrouter_generation_backfill(
        model_name="openrouter-auto-code",
        generation_id="gen-1",
        served_model="openrouter-auto-code",
        billed_cost_usd=0.0,
        langfuse_trace_id="t1",
        session_id="s1",
    )
    assert len(main._OPENROUTER_TELEMETRY_TASKS) == 0

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    mock_http.get.side_effect = None
    mock_http.get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=valid_payload))
    fake_lf.reset_mock()
    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main.get_langfuse", return_value=fake_lf),
    ):
        main._schedule_openrouter_generation_backfill(
            model_name="openrouter-auto-code",
            generation_id="gen-spawned",
            served_model="openrouter-auto-code",
            billed_cost_usd=0.0,
            langfuse_trace_id="t-spawn",
            session_id="s-spawn",
        )
        assert len(main._OPENROUTER_TELEMETRY_TASKS) == 1
        await asyncio.gather(*list(main._OPENROUTER_TELEMETRY_TASKS))
    assert fake_lf.create_score.call_args.kwargs["score_id"] == "or-cost-gen-spawned"

    # Streaming SSE chunk with gen-... ID triggers extraction path
    monkeypatch.setenv("LITELLM_MASTER_KEY", "test-master-key")
    monkeypatch.setattr(main, "_authenticate_client_request", AsyncMock(return_value=None))
    sse_gen_chunks = [
        b'data: {"id":"gen-sse-1","model":"openrouter-auto-code","choices":[{"delta":{"content":"hi"}}]}\n\n',
        b'data: {"id":"gen-sse-1","model":"openrouter-auto-code","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.0}}\n\n',
        b"data: [DONE]\n\n",
    ]

    class _GenStream:
        status_code = 200

        async def aiter_bytes(self):
            for c in sse_gen_chunks:
                yield c

        async def aclose(self):
            return None

    stream_http = AsyncMock()
    stream_http.build_request = MagicMock(return_value="req")
    stream_http.send.return_value = _GenStream()
    stream_http.get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=valid_payload))
    fake_lf.reset_mock()
    fake_lf.create_trace_id.return_value = "b" * 32
    fake_lf.start_observation.side_effect = [MagicMock(), MagicMock()]
    transport = httpx.ASGITransport(app=main.app)
    with (
        patch("router.main.get_http_client", return_value=stream_http),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=fake_lf),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "openrouter-auto-code", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
        if main._OPENROUTER_TELEMETRY_TASKS:
            await asyncio.gather(*list(main._OPENROUTER_TELEMETRY_TASKS))
    assert fake_lf.create_score.call_args.kwargs["score_id"] == "or-cost-gen-sse-1"


@pytest.mark.asyncio
async def test_switchyard_threshold_valkey_sync_and_admin_endpoints(monkeypatch):
    monkeypatch.delenv("SWITCHYARD_AUTO_BASE_THRESHOLD", raising=False)
    monkeypatch.setenv("ROUTER_API_KEY", "admin-secret")
    monkeypatch.setattr(main, "_switchyard_engine", None)
    monkeypatch.setattr(main, "_switchyard_threshold_override", None)

    assert main.get_switchyard_threshold_state()["source"] == "default"
    assert main.get_switchyard_threshold_state()["auto_base_threshold"] == 0.75

    monkeypatch.setenv("SWITCHYARD_AUTO_BASE_THRESHOLD", "0.82")
    assert main.get_switchyard_threshold_state()["source"] == "env"
    assert main.get_switchyard_threshold_state()["auto_base_threshold"] == 0.82

    # Valkey unavailable
    with patch("router.main.get_redis", return_value=None):
        await main.sync_switchyard_config_from_valkey()

    # Valkey get raises
    bad_redis = AsyncMock()
    bad_redis.get.side_effect = RuntimeError("redis down")
    bad_redis.set.side_effect = RuntimeError("redis down")
    bad_redis.delete.side_effect = RuntimeError("redis down")
    with patch("router.main.get_redis", return_value=bad_redis):
        await main.sync_switchyard_config_from_valkey()

    # Valkey returns invalid value, valid bytes, and None (with engine initialized vs None)
    fake_redis = AsyncMock()
    fake_redis.get.return_value = b"not-a-number"
    with patch("router.main.get_redis", return_value=fake_redis):
        await main.sync_switchyard_config_from_valkey()
        assert main._switchyard_threshold_override is None

        fake_redis.get.return_value = b"0.68"
        await main.sync_switchyard_config_from_valkey()
        assert main._switchyard_threshold_override == 0.68
        assert main.get_switchyard_threshold_state()["source"] == "valkey"

        # Now instantiate engine and verify sync updates engine in-place
        eng = main.get_switchyard_engine()
        assert eng.auto_base_threshold == 0.68
        fake_redis.get.return_value = "0.72"
        await main.sync_switchyard_config_from_valkey()
        assert eng.auto_base_threshold == 0.72

        fake_redis.get.return_value = None
        await main.sync_switchyard_config_from_valkey()
        assert main._switchyard_threshold_override is None
        assert eng.auto_base_threshold == 0.82

        # None when engine is None
        monkeypatch.setattr(main, "_switchyard_engine", None)
        await main.sync_switchyard_config_from_valkey()

    # Admin API endpoints + Valkey error non-fatal branches + 422 validation
    transport = httpx.ASGITransport(app=main.app)
    with patch("router.main.get_redis", return_value=fake_redis):
        fake_redis.get.return_value = None
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_unauth = await client.get("/admin/switchyard-config")
            assert r_unauth.status_code in (401, 403)

            r_get = await client.get(
                "/admin/switchyard-config",
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_get.status_code == 200
            assert r_get.json()["switchyard"]["auto_base_threshold"] == 0.82

            r_bad = await client.post(
                "/admin/switchyard-config",
                json={"auto_base_threshold": 1.25},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_bad.status_code == 422

            r_set = await client.post(
                "/admin/switchyard-config",
                json={"auto_base_threshold": 0.70},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_set.status_code == 200
            assert r_set.json()["switchyard"]["auto_base_threshold"] == 0.70
            assert r_set.json()["switchyard"]["source"] == "valkey"
            fake_redis.set.assert_awaited_with(main.VALKEY_SWITCHYARD_THRESHOLD_KEY, "0.70")

            r_reset = await client.post(
                "/admin/switchyard-config",
                json={"reset": True},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_reset.status_code == 200
            assert r_reset.json()["switchyard"]["auto_base_threshold"] == 0.82
            assert r_reset.json()["switchyard"]["source"] == "env"
            fake_redis.delete.assert_any_await(main.VALKEY_SWITCHYARD_THRESHOLD_KEY)
            fake_redis.delete.assert_any_await(main.VALKEY_SWITCHYARD_CACHE_PENALTY_KEY)

    # Redis error & Redis None on update/reset remain non-fatal
    with patch("router.main.get_redis", return_value=bad_redis):
        st1 = await main.update_switchyard_auto_base_threshold(threshold=0.73)
        assert st1["auto_base_threshold"] == 0.73
        st2 = await main.update_switchyard_auto_base_threshold(reset=True)
        assert st2["auto_base_threshold"] == 0.82

    with patch("router.main.get_redis", return_value=None):
        st3 = await main.update_switchyard_auto_base_threshold(threshold=0.74)
        assert st3["auto_base_threshold"] == 0.74
        st4 = await main.update_switchyard_auto_base_threshold(reset=True)
        assert st4["auto_base_threshold"] == 0.82

    monkeypatch.setattr(main, "_switchyard_engine", None)
    monkeypatch.setattr(main, "_switchyard_threshold_override", None)


@pytest.mark.asyncio
async def test_valkey_switchyard_ratchet_helpers_and_openrouter_auto_pinning():
    with patch("router.main.get_redis", return_value=None):
        assert await main._valkey_get_switchyard_ratchet("route/auto", "s1") is None
        await main._valkey_set_switchyard_ratchet("route/auto", "s1", "openrouter-auto", 3600)

    fake_redis = AsyncMock()
    fake_redis.get.side_effect = [b"openrouter-auto", "  openrouter-auto-code  ", b"   ", None]
    with patch("router.main.get_redis", return_value=fake_redis):
        assert await main._valkey_get_switchyard_ratchet("route/auto", "s1") == "openrouter-auto"
        assert await main._valkey_get_switchyard_ratchet("route/stage-coding", "s2") == "openrouter-auto-code"
        assert await main._valkey_get_switchyard_ratchet("route/auto", "s3") is None
        assert await main._valkey_get_switchyard_ratchet("route/auto", "s4") is None
        await main._valkey_set_switchyard_ratchet("route/auto", "s1", "openrouter-auto", 1800)

    fake_redis.set.assert_awaited_once_with(
        f"{main.VALKEY_SWITCHYARD_RATCHET_PREFIX}route/auto:s1",
        "openrouter-auto",
        ex=1800,
    )

    # openrouter-auto pins cheapest Pareto model in header and plugin while openrouter-auto-code keeps full list
    hdrs_auto: dict[str, str] = {}
    body_auto: dict = {"model": "openrouter-auto"}
    main._apply_openrouter_extra_body(
        body_auto,
        model_name="openrouter-auto",
        session_id="sess-pin",
        user_id="boy-hermes",
        auto_allowed_models=["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
        proxy_headers=hdrs_auto,
    )
    assert hdrs_auto["X-OpenRouter-Allowed-Models"] == "meta/muse-ember-1.1"
    assert body_auto["extra_body"]["plugins"] == [
        {
            "id": "auto-router",
            "enabled": True,
            "allowed_models": ["meta/muse-ember-1.1"],
            "cost_tier": "low",
        }
    ]


@pytest.mark.asyncio
async def test_switchyard_cache_aware_valkey_usage_dashboard_endpoints_and_usage_capture(monkeypatch):
    monkeypatch.delenv("SWITCHYARD_AUTO_BASE_THRESHOLD", raising=False)
    monkeypatch.delenv("SWITCHYARD_CACHE_AWARE_MAX_PENALTY", raising=False)
    monkeypatch.setenv("ROUTER_API_KEY", "admin-secret")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-master")
    monkeypatch.setattr(main, "_switchyard_engine", None)
    monkeypatch.setattr(main, "_switchyard_threshold_override", None)
    monkeypatch.setattr(main, "_switchyard_cache_penalty_override", None)

    # 1. Token extraction & Valkey usage helpers
    assert main._safe_nonneg_int(None) == 0
    assert main._safe_nonneg_int(True) == 0
    assert main._safe_nonneg_int("bad") == 0
    assert main._safe_nonneg_int(-5) == 0
    assert main._safe_nonneg_int("42") == 42

    assert main._extract_usage_token_counts({}) is None
    assert main._extract_usage_token_counts({"usage": "bad"}) is None
    assert main._extract_usage_token_counts({"usage": {"prompt_tokens": 0}}) is None
    assert main._extract_usage_token_counts(
        {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 800},
            }
        }
    ) == (1000, 800, 200)
    assert main._extract_usage_token_counts(
        {
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 50,
                "cache_read_input_tokens": 999,
            }
        }
    ) == (500, 500, 50)

    with patch("router.main.get_redis", return_value=None):
        assert await main._valkey_get_switchyard_usage("s1") is None
        await main._valkey_set_switchyard_usage("s1", {"model": "openrouter-auto"}, 60)

    fake_redis = AsyncMock()
    fake_redis.get.side_effect = [
        None,
        b"not-json",
        b"[1, 2, 3]",
        b'{"model":"openrouter-auto","prompt_tokens":100,"cached_tokens":80,"completion_tokens":10}',
    ]
    with patch("router.main.get_redis", return_value=fake_redis):
        assert await main._valkey_get_switchyard_usage("s1") is None
        assert await main._valkey_get_switchyard_usage("s2") is None
        assert await main._valkey_get_switchyard_usage("s3") is None
        assert await main._valkey_get_switchyard_usage("s4") == {
            "model": "openrouter-auto",
            "prompt_tokens": 100,
            "cached_tokens": 80,
            "completion_tokens": 10,
        }
        await main._valkey_set_switchyard_usage("s4", {"model": "openrouter-auto"}, 120)
    fake_redis.set.assert_awaited_once_with(
        f"{main.VALKEY_SWITCHYARD_USAGE_PREFIX}s4",
        '{"model":"openrouter-auto"}',
        ex=120,
    )

    # 2. cache_aware_max_penalty env/default/valkey state & sync_switchyard_config_from_valkey
    assert main.get_switchyard_threshold_state()["cache_aware_max_penalty"] == 0.0
    assert main.get_switchyard_threshold_state()["cache_aware_source"] == "default"
    monkeypatch.setenv("SWITCHYARD_CACHE_AWARE_MAX_PENALTY", "3.5")
    assert main.get_switchyard_threshold_state()["cache_aware_max_penalty"] == 3.5
    assert main.get_switchyard_threshold_state()["cache_aware_source"] == "env"

    kv_store: dict[str, object] = {
        main.VALKEY_SWITCHYARD_THRESHOLD_KEY: b"0.72",
        main.VALKEY_SWITCHYARD_CACHE_PENALTY_KEY: b"2.50",
    }
    kv_redis = AsyncMock()
    kv_redis.get.side_effect = lambda k: kv_store.get(k)
    kv_redis.set.side_effect = lambda k, v, **_kw: kv_store.__setitem__(k, v)
    kv_redis.delete.side_effect = lambda k: kv_store.pop(k, None)

    with patch("router.main.get_redis", return_value=kv_redis):
        # Sync before engine exists
        await main.sync_switchyard_config_from_valkey()
        assert main._switchyard_cache_penalty_override == 2.5
        assert main.get_switchyard_threshold_state()["cache_aware_source"] == "valkey"

        # Instantiate engine and re-sync string value + None reset
        eng = main.get_switchyard_engine()
        assert eng.cache_aware_max_penalty == 2.5
        kv_store[main.VALKEY_SWITCHYARD_CACHE_PENALTY_KEY] = "4.0"
        await main.sync_switchyard_config_from_valkey()
        assert eng.cache_aware_max_penalty == 4.0

        kv_store.pop(main.VALKEY_SWITCHYARD_CACHE_PENALTY_KEY)
        await main.sync_switchyard_config_from_valkey()
        assert main._switchyard_cache_penalty_override is None
        assert eng.cache_aware_max_penalty == 3.5

        # None with engine = None
        monkeypatch.setattr(main, "_switchyard_engine", None)
        await main.sync_switchyard_config_from_valkey()

    # 3. GET/POST /api/dashboard/switchyard + POST /admin/switchyard-config combinations
    transport = httpx.ASGITransport(app=main.app)
    with patch("router.main.get_redis", return_value=kv_redis):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_get = await client.get("/api/dashboard/switchyard")
            assert r_get.status_code == 200
            body_get = r_get.json()
            assert body_get["cache_aware_max_penalty"] == 3.5
            assert body_get["auto_base_threshold"] == 0.72
            assert body_get["switchyard"]["cache_aware_max_penalty"] == 3.5

            r_unauth = await client.post("/api/dashboard/switchyard", json={"cache_aware_max_penalty": 2.5})
            assert r_unauth.status_code in (401, 403)

            r_empty = await client.post(
                "/api/dashboard/switchyard",
                json={},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_empty.status_code == 422

            r_bad_pen = await client.post(
                "/api/dashboard/switchyard",
                json={"cache_aware_max_penalty": 0.5},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_bad_pen.status_code == 422

            r_set_pen = await client.post(
                "/api/dashboard/switchyard",
                json={"cache_aware_max_penalty": 2.5},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_set_pen.status_code == 200
            assert r_set_pen.json()["cache_aware_max_penalty"] == 2.5
            assert kv_store[main.VALKEY_SWITCHYARD_CACHE_PENALTY_KEY] == "2.50"

            r_set_both = await client.post(
                "/api/dashboard/switchyard",
                json={"auto_base_threshold": 0.80, "cache_aware_max_penalty": 0.0},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_set_both.status_code == 200
            assert r_set_both.json()["auto_base_threshold"] == 0.80
            assert r_set_both.json()["cache_aware_max_penalty"] == 0.0

            r_reset = await client.post(
                "/api/dashboard/switchyard",
                json={"reset": True},
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert r_reset.status_code == 200
            assert r_reset.json()["cache_aware_max_penalty"] == 3.5
            assert r_reset.json()["cache_aware_source"] == "env"

    # Redis error & Redis None on update_switchyard_cache_aware_max_penalty
    bad_redis = AsyncMock()
    bad_redis.set.side_effect = RuntimeError("redis down")
    bad_redis.delete.side_effect = RuntimeError("redis down")
    with patch("router.main.get_redis", return_value=bad_redis):
        st1 = await main.update_switchyard_cache_aware_max_penalty(max_penalty=2.0)
        assert st1["cache_aware_max_penalty"] == 2.0
        st2 = await main.update_switchyard_cache_aware_max_penalty(reset=True)
        assert st2["cache_aware_max_penalty"] == 3.5

    with patch("router.main.get_redis", return_value=None):
        st3 = await main.update_switchyard_cache_aware_max_penalty(max_penalty=2.5)
        assert st3["cache_aware_max_penalty"] == 2.5
        st4 = await main.update_switchyard_cache_aware_max_penalty(reset=True)
        assert st4["cache_aware_max_penalty"] == 3.5

    # 4. Streaming & non-streaming /v1/chat/completions record session usage into SwitchyardEngine
    monkeypatch.delenv("SWITCHYARD_CACHE_AWARE_MAX_PENALTY", raising=False)
    monkeypatch.setattr(main, "_switchyard_engine", None)
    monkeypatch.setattr(main, "_switchyard_threshold_override", None)
    monkeypatch.setattr(main, "_switchyard_cache_penalty_override", None)

    eng = main.get_switchyard_engine()
    eng.reset_ratchet()

    fake_non_stream_resp = MagicMock()
    fake_non_stream_resp.status_code = 200
    fake_non_stream_resp.json.return_value = {
        "id": "chatcmpl-u1",
        "model": "meta/muse-ember-1.1",
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {
            "prompt_tokens": 50000,
            "completion_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 45000},
        },
    }

    class _FakeStreamResp:
        status_code = 200

        async def aiter_bytes(self):
            yield (
                b'data: {"id":"chatcmpl-u2","choices":[{"delta":{"content":"hi"}}]}\n\n'
                b'data: {"id":"chatcmpl-u2","choices":[],"usage":{"prompt_tokens":60000,"completion_tokens":300,"prompt_tokens_details":{"cached_tokens":54000}}}\n\n'
                b"data: [DONE]\n\n"
            )

        async def aclose(self):
            return None

    fake_http = AsyncMock()
    fake_http.post.return_value = fake_non_stream_resp
    fake_http.build_request = MagicMock(return_value=MagicMock())
    fake_http.send.return_value = _FakeStreamResp()

    with (
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_http_client", return_value=fake_http),
        patch("router.main.save_persisted_stats", new_callable=AsyncMock),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_ns = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer admin-secret", "X-Session-ID": "sess-usage-ns"},
                json={"model": "openrouter-auto", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            assert r_ns.status_code == 200
            snap_ns = await eng._lookup_session_usage("sess-usage-ns")
            assert snap_ns is not None
            assert snap_ns.model == "openrouter-auto"
            assert snap_ns.prompt_tokens == 50000
            assert snap_ns.cached_tokens == 45000
            assert snap_ns.completion_tokens == 200

            r_st = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer admin-secret", "X-Session-ID": "sess-usage-st"},
                json={"model": "openrouter-auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert r_st.status_code == 200
            snap_st = await eng._lookup_session_usage("sess-usage-st")
            assert snap_st is not None
            assert snap_st.model == "openrouter-auto"
            assert snap_st.prompt_tokens == 60000
            assert snap_st.cached_tokens == 54000
            assert snap_st.completion_tokens == 300

    monkeypatch.setattr(main, "_switchyard_engine", None)
    monkeypatch.setattr(main, "_switchyard_threshold_override", None)
    monkeypatch.setattr(main, "_switchyard_cache_penalty_override", None)


@pytest.mark.asyncio
async def test_local_pool_spillover_endpoints_valkey_sync_and_origin_counters(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", raising=False)
    monkeypatch.delenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS", raising=False)
    monkeypatch.setenv("ROUTER_API_KEY", "admin-secret")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-master")
    main.sticky_qfn_router.reset()

    try:
        # 1. Default / env / valkey spillover state
        assert main.get_local_pool_spillover_state()["source"] == "default"
        assert main.get_local_pool_spillover_state()["primary_max_slots"] == 8

        monkeypatch.setenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", "3")
        assert main.get_local_pool_spillover_state()["source"] == "env"
        assert main.get_local_pool_spillover_state()["primary_max_slots"] == 3

        # Valkey absent -> sync & update still work fail-open
        with patch("router.main.get_redis", return_value=None):
            await main.sync_local_pool_config_from_valkey()
            st_no_redis = await main.update_local_pool_primary_max_slots(primary_max_slots=2)
            assert st_no_redis["primary_max_slots"] == 2
            assert st_no_redis["source"] == "valkey"
            st_reset_no_redis = await main.update_local_pool_primary_max_slots(reset=True)
            assert st_reset_no_redis["primary_max_slots"] == 3

        # Valkey sync branches: bytes, str, invalid, None, exception
        kv_store: dict[str, object] = {main.VALKEY_LOCAL_POOL_SPILLOVER_KEY: b"4"}
        kv_redis = AsyncMock()
        kv_redis.get.side_effect = lambda k: kv_store.get(k)
        kv_redis.set.side_effect = lambda k, v, **_kw: kv_store.__setitem__(k, v)
        kv_redis.delete.side_effect = lambda k: kv_store.pop(k, None)

        with patch("router.main.get_redis", return_value=kv_redis):
            await main.sync_local_pool_config_from_valkey()
            assert main.sticky_qfn_router.primary_max_slots() == 4
            kv_store[main.VALKEY_LOCAL_POOL_SPILLOVER_KEY] = "2"
            await main.sync_local_pool_config_from_valkey()
            assert main.sticky_qfn_router.primary_max_slots() == 2
            kv_store[main.VALKEY_LOCAL_POOL_SPILLOVER_KEY] = "invalid"
            await main.sync_local_pool_config_from_valkey()
            assert main.sticky_qfn_router.primary_max_slots() == 2
            kv_store.pop(main.VALKEY_LOCAL_POOL_SPILLOVER_KEY)
            await main.sync_local_pool_config_from_valkey()
            assert main.sticky_qfn_router.primary_max_slots() == 3

        err_redis = AsyncMock()
        err_redis.get.side_effect = RuntimeError("valkey read err")
        err_redis.set.side_effect = RuntimeError("valkey write err")
        err_redis.delete.side_effect = RuntimeError("valkey del err")
        with patch("router.main.get_redis", return_value=err_redis):
            await main.sync_local_pool_config_from_valkey()
            await main.update_local_pool_primary_max_slots(primary_max_slots=2)
            assert main.sticky_qfn_router.primary_max_slots() == 2
            await main.update_local_pool_primary_max_slots(reset=True)
            assert main.sticky_qfn_router.primary_max_slots() == 3

        # 2. GET / POST /api/dashboard/local-pool/spillover endpoints
        transport = httpx.ASGITransport(app=main.app)
        with patch("router.main.get_redis", return_value=kv_redis):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_get = await client.get("/api/dashboard/local-pool/spillover")
                assert r_get.status_code == 200
                assert r_get.json()["primary_max_slots"] == 3

                r_unauth = await client.post("/api/dashboard/local-pool/spillover", json={"primary_max_slots": 2})
                assert r_unauth.status_code in (401, 403)

                r_empty = await client.post(
                    "/api/dashboard/local-pool/spillover",
                    json={},
                    headers={"Authorization": "Bearer admin-secret"},
                )
                assert r_empty.status_code == 422

                r_bad = await client.post(
                    "/api/dashboard/local-pool/spillover",
                    json={"primary_max_slots": 99},
                    headers={"Authorization": "Bearer admin-secret"},
                )
                assert r_bad.status_code == 422

                r_ok = await client.post(
                    "/api/dashboard/local-pool/spillover",
                    json={"primary_max_slots": 2},
                    headers={"Authorization": "Bearer admin-secret"},
                )
                assert r_ok.status_code == 200
                assert r_ok.json()["primary_max_slots"] == 2
                assert kv_store[main.VALKEY_LOCAL_POOL_SPILLOVER_KEY] == "2"

                r_rst = await client.post(
                    "/api/dashboard/local-pool/spillover",
                    json={"reset": True},
                    headers={"Authorization": "Bearer admin-secret"},
                )
                assert r_rst.status_code == 200
                assert r_rst.json()["primary_max_slots"] == 3
                assert main.VALKEY_LOCAL_POOL_SPILLOVER_KEY not in kv_store

        # 3. Valkey sync/save merges local_pool_usage element-wise max (ignoring invalid buckets/values)
        orig_pool_usage = main.stats.get("local_pool_usage")
        try:
            main.stats["local_pool_usage"] = {
                "x570": {"direct": 2, "pooled": 5, "overflow": 0, "failover": 0, "hass": 0},
                "gx10": {"direct": 1, "pooled": 0, "overflow": 1, "failover": 0, "hass": 0},
            }
            fake_redis = AsyncMock()
            fake_redis.get.side_effect = [
                json.dumps(
                    {
                        "local_pool_usage": {
                            "x570": {"direct": 10, "pooled": 3, "overflow": True, "failover": "bad"},
                            "gx10": "not-a-dict",
                        }
                    }
                ),
                None,
            ]
            with patch("router.main.get_redis", return_value=fake_redis):
                await main.sync_stats_from_valkey()
            assert main.stats["local_pool_usage"]["x570"]["direct"] == 10
            assert main.stats["local_pool_usage"]["x570"]["pooled"] == 5
            assert main.stats["local_pool_usage"]["gx10"]["direct"] == 1
        finally:
            main.stats["local_pool_usage"] = orig_pool_usage
    finally:
        main.sticky_qfn_router.reset()
