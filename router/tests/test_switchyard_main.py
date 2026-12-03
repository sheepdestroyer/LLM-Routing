"""Unit tests covering Switchyard router/main.py wiring (/v1/decisions, /v1/models, /v1/chat/completions)."""

from __future__ import annotations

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
        patch.dict("os.environ", {"LOCAL_LLM_CODING_SCORE": "0.271"}, clear=False),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "route/plan-execute",
                    "messages": [{"role": "user", "content": "Refactor module"}],
                    "extra_body": {"plugins": [{"id": "pareto-router", "min_coding_score": 0.1}, {"id": "other"}]},
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-Switchyard-Selected"] == "openrouter-pareto-code"
            assert resp.headers["X-Pareto-Min-Coding-Score"] == "0.66"
            sent = mock_http.post.call_args.kwargs["json"]
            assert sent["model"] == "openrouter-pareto-code"
            assert sent["extra_body"]["session_id"]
            assert sent["extra_body"]["plugins"] == [
                {"id": "other"},
                {"id": "pareto-router", "min_coding_score": 0.66},
            ]

            resp_auto = await client.post(
                "/v1/chat/completions",
                json={"model": "openrouter-auto-code", "messages": [{"role": "user", "content": "Fix bug"}]},
            )
            assert resp_auto.status_code == 200
            assert "X-Pareto-Min-Coding-Score" not in resp_auto.headers
            sent_auto = mock_http.post.call_args.kwargs["json"]
            assert sent_auto["extra_body"]["session_id"]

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
            assert resp_lan.headers["X-Switchyard-Selected"] == "local-llm"
            assert resp_lan.headers["X-Switchyard-Algorithm"] == "lan_privacy_guard"
            assert resp_lan.headers["X-Switchyard-Lan-Only"] == "true"

            resp_plan = await client.post(
                "/v1/chat/completions",
                json={"model": "route/plan-execute", "messages": [{"role": "user", "content": "plan"}]},
            )
            assert resp_plan.status_code == 200
            assert resp_plan.headers["X-Switchyard-Route"] == "route/plan-execute"
            assert resp_plan.headers["X-Switchyard-Selected"] == "openrouter-pareto-code"
            assert resp_plan.headers["X-Switchyard-Algorithm"] == "stage_router"

    assert fake_obs.update.called
    update_meta = fake_obs.update.call_args.kwargs["metadata"]
    assert update_meta["switchyard_route"] == "route/plan-execute"
