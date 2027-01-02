"""Tests for sticky session + slot-overflow + cooldown QFN routing."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml
from httpx import ASGITransport

import router.main as rm
from router.sticky_qfn import (
    CHAT_POOL_FIXED_PRIMARY,
    CHAT_POOL_MODELS,
    DEFAULT_ACTIVE_PIN_WINDOW_SECONDS,
    HASS_POOL_MODEL,
    StickyQfnRouter,
    is_failover_eligible_error,
    is_transient_status,
    make_pin_session_key,
)


class _SSEStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


@pytest.fixture(autouse=True)
def _reset_sticky_router():
    rm.sticky_qfn_router.reset()
    yield
    rm.sticky_qfn_router.reset()


def test_env_helpers_and_transient_status(monkeypatch):
    qfn = StickyQfnRouter()

    # Default config
    for var in (
        "LOCAL_LLM_STICKY_ROUTING",
        "LOCAL_LLM_PRIMARY_MAX_SLOTS",
        "LOCAL_LLM_STICKY_TTL_SECONDS",
        "LOCAL_LLM_COOLDOWN_SECONDS",
        "LOCAL_LLM_HASS_PRIMARY",
        "LOCAL_QWEN_STICKY_ROUTING",
        "LOCAL_QWEN_PRIMARY_MAX_SLOTS",
        "LOCAL_QWEN_STICKY_TTL_SECONDS",
        "LOCAL_QWEN_COOLDOWN_SECONDS",
        "LOCAL_QWEN_HASS_PRIMARY",
    ):
        monkeypatch.delenv(var, raising=False)

    assert qfn.enabled is True
    assert qfn.primary_max_slots() == 8
    assert qfn.sticky_ttl_seconds() == 1800
    assert qfn.cooldown_seconds() == 60
    assert qfn.hass_primary() == "x570"

    # Legacy env var fallback still works when new LOCAL_LLM_* vars are unset
    monkeypatch.setenv("LOCAL_QWEN_STICKY_ROUTING", "off")
    assert qfn.enabled is False
    monkeypatch.setenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS", "3")
    assert qfn.primary_max_slots() == 3
    monkeypatch.delenv("LOCAL_QWEN_STICKY_ROUTING", raising=False)
    monkeypatch.delenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS", raising=False)

    # Explicit overrides via canonical LOCAL_LLM_* env vars
    monkeypatch.setenv("LOCAL_LLM_STICKY_ROUTING", "off")
    assert qfn.enabled is False
    monkeypatch.setenv("LOCAL_LLM_STICKY_ROUTING", "  ")
    assert qfn.enabled is True
    monkeypatch.setenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", "2")
    assert qfn.primary_max_slots() == 2
    monkeypatch.setenv("LOCAL_LLM_STICKY_TTL_SECONDS", "900")
    assert qfn.sticky_ttl_seconds() == 900
    monkeypatch.setenv("LOCAL_LLM_COOLDOWN_SECONDS", "45")
    assert qfn.cooldown_seconds() == 45
    monkeypatch.setenv("LOCAL_LLM_HASS_PRIMARY", "gx10")
    assert qfn.hass_primary() == "gx10"

    # Invalid overrides fall back cleanly
    monkeypatch.setenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", "0")
    assert qfn.primary_max_slots() == 8
    monkeypatch.setenv("LOCAL_LLM_STICKY_TTL_SECONDS", "invalid")
    assert qfn.sticky_ttl_seconds() == 1800
    monkeypatch.setenv("LOCAL_LLM_COOLDOWN_SECONDS", "-5")
    assert qfn.cooldown_seconds() == 60
    monkeypatch.setenv("LOCAL_LLM_HASS_PRIMARY", "cloud")
    assert qfn.hass_primary() == "x570"

    for code in (408, 429, 500, 502, 503, 504):
        assert is_transient_status(code) is True
    for code in (200, 400, 401, 404):
        assert is_transient_status(code) is False

    # Tenant-scoped URL-safe pin keys prevent cross-client session collisions and colon boundary ambiguity
    assert make_pin_session_key(None, "client-a") is None
    assert make_pin_session_key("   ", "client-a") is None
    assert make_pin_session_key("shared-id", None) == make_pin_session_key("shared-id", "")
    key_a = make_pin_session_key("shared-id", "divorce-ia")
    key_b = make_pin_session_key("shared-id", "hermes")
    assert key_a is not None and key_b is not None and key_a != key_b
    assert make_pin_session_key("c", "a:b") != make_pin_session_key("b:c", "a")


def test_acquire_release_is_idempotent():
    qfn = StickyQfnRouter()
    release = qfn.acquire("x570")
    assert qfn._inflight["x570"] == 1
    release()
    assert qfn._inflight["x570"] == 0
    # Second call must be a no-op
    release()
    assert qfn._inflight["x570"] == 0


@pytest.mark.asyncio
async def test_pin_storage_redis_and_bounded_local_fallback():
    qfn = StickyQfnRouter(max_local_pins=2)

    # Empty session or invalid host are no-ops
    assert await qfn.get_pin(None, "chat", None) is None
    await qfn.set_pin(None, "chat", None, "x570")
    await qfn.set_pin(None, "chat", "s0", "unknown")
    assert qfn._local_pins == {}

    # Redis hit wins
    redis_ok = AsyncMock()
    redis_ok.get.return_value = "gx10"
    assert await qfn.get_pin(redis_ok, "chat", "s1") == "gx10"
    await qfn.set_pin(redis_ok, "chat", "s1", "gx10", ttl_seconds=120)
    redis_ok.setex.assert_awaited_once_with("qfn:pin:chat:s1", 120, "gx10")

    # Redis returns invalid/None -> falls back to local pins
    redis_miss = AsyncMock()
    redis_miss.get.return_value = "invalid"
    assert await qfn.get_pin(redis_miss, "chat", "s1") == "gx10"
    assert await qfn.get_pin(redis_miss, "chat", "missing") is None

    # Redis exception on get/setex falls back cleanly to local pins
    redis_err = AsyncMock()
    redis_err.get.side_effect = RuntimeError("valkey down")
    redis_err.setex.side_effect = RuntimeError("valkey down")
    await qfn.set_pin(redis_err, "chat", "s2", "x570", ttl_seconds=60)
    assert await qfn.get_pin(redis_err, "chat", "s2") == "x570"

    # Capacity eviction drops oldest entry; expired entry is purged before eviction
    await qfn.set_pin(None, "chat", "s3", "gx10", ttl_seconds=60)
    assert "qfn:pin:chat:s1" not in qfn._local_pins
    assert len(qfn._local_pins) == 2

    qfn._local_pins["qfn:pin:chat:s2"] = ("x570", 0.0)
    assert await qfn.get_pin(None, "chat", "s2") is None

    qfn._local_pins["qfn:pin:chat:expired"] = ("x570", 0.0)
    await qfn.set_pin(None, "chat", "s4", "x570", ttl_seconds=60)
    assert "qfn:pin:chat:expired" not in qfn._local_pins


@pytest.mark.asyncio
async def test_select_chat_route_pinning_overflow_and_cooldowns(monkeypatch):
    qfn = StickyQfnRouter()
    monkeypatch.setenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS", "1")
    redis = AsyncMock()
    redis.get.return_value = None

    # 1. Fresh session lands on primary x570 and pins it
    d1 = await qfn.select_chat_route(redis, "sess-1")
    assert (d1.primary_host, d1.fallback_host, d1.primary_model, d1.fallback_model, d1.reason) == (
        "x570",
        "gx10",
        "x570-llm",
        "gx10-llm",
        "primary",
    )
    rel1 = qfn.acquire(d1.primary_host)

    # 2. Second concurrent session overflows to gx10
    d2 = await qfn.select_chat_route(redis, "sess-2")
    assert (d2.primary_host, d2.fallback_host, d2.primary_model, d2.fallback_model, d2.reason) == (
        "gx10",
        "x570",
        "gx10-llm",
        "x570-llm",
        "overflow",
    )

    # 3. Subsequent turn on sess-1 stays pinned to x570 even when x570 slot is full
    d1_next = await qfn.select_chat_route(redis, "sess-1")
    assert d1_next.primary_host == "x570"
    assert d1_next.reason == "pinned"

    # 4. Subsequent turn on sess-2 stays pinned to gx10 even after sess-1 releases x570
    rel1()
    d2_next = await qfn.select_chat_route(redis, "sess-2")
    assert d2_next.primary_host == "gx10"
    assert d2_next.reason == "pinned"

    # 5. Cooldown on pinned host routes via peer WITHOUT overwriting pin until repin()
    qfn.mark_transient_failure("x570")
    d1_cooled = await qfn.select_chat_route(redis, "sess-1")
    assert d1_cooled.primary_host == "gx10"
    assert d1_cooled.fallback_host == "x570"
    assert d1_cooled.reason == "failover_cooldown"
    assert qfn._local_pins["qfn:pin:chat:sess-1"][0] == "x570"

    await qfn.repin(redis, "chat", "sess-1", "gx10")
    assert qfn._local_pins["qfn:pin:chat:sess-1"][0] == "gx10"
    assert qfn.metrics["failover"] == 1

    # 6. Fresh session while x570 cooled down goes to gx10 with failover_cooldown
    d3 = await qfn.select_chat_route(redis, "sess-3")
    assert d3.primary_host == "gx10"
    assert d3.reason == "failover_cooldown"

    # 7. Fresh session when BOTH hosts cooled down defaults to x570 primary
    qfn.mark_transient_failure("gx10")
    d4 = await qfn.select_chat_route(redis, "sess-4")
    assert d4.primary_host == "x570"
    assert d4.reason == "primary"

    # 8. Unidentified session (session_id=None) still routes & records failover safely
    qfn.reset()
    d_anon = await qfn.select_chat_route(redis, None)
    assert d_anon.primary_host == "x570"
    assert d_anon.reason == "primary"
    await qfn.repin(redis, "chat", None, "gx10")
    assert qfn.metrics["failover"] == 1

    # 9. Concurrent reserve_chat_route() reserves slot BEFORE awaiting set_pin (no race)
    import asyncio

    qfn.reset()
    entered_setex = asyncio.Event()
    release_setex = asyncio.Event()

    async def slow_setex(key, ttl, val):
        entered_setex.set()
        await release_setex.wait()

    redis_slow = AsyncMock()
    redis_slow.get.return_value = None
    redis_slow.setex.side_effect = slow_setex

    task1 = asyncio.create_task(qfn.reserve_chat_route(redis_slow, "race-1"))
    await entered_setex.wait()
    task2 = asyncio.create_task(qfn.reserve_chat_route(redis_slow, "race-2"))
    await asyncio.sleep(0)
    release_setex.set()
    (r1_dec, r1_rel), (r2_dec, r2_rel) = await asyncio.gather(task1, task2)
    r1_rel()
    r2_rel()
    assert r1_dec.primary_host == "x570" and r1_dec.reason == "primary"
    assert r2_dec.primary_host == "gx10" and r2_dec.reason == "overflow"
    assert qfn._inflight == {"x570": 0, "gx10": 0}

    # Cooldown failover via reserve_chat_route preserves pin (pin_target=None branch)
    qfn.mark_transient_failure("x570")
    c_dec, c_rel = await qfn.reserve_chat_route(redis, "race-1")
    c_rel()
    assert c_dec.primary_host == "gx10" and c_dec.reason == "failover_cooldown"
    assert qfn._local_pins["qfn:pin:chat:race-1"][0] == "x570"


def test_select_hass_route_and_prometheus_lines(monkeypatch):
    qfn = StickyQfnRouter()
    monkeypatch.delenv("LOCAL_LLM_HASS_PRIMARY", raising=False)
    monkeypatch.delenv("LOCAL_QWEN_HASS_PRIMARY", raising=False)

    d1 = qfn.select_hass_route()
    assert (d1.primary_host, d1.primary_model, d1.fallback_model, d1.reason) == (
        "x570",
        "x570-llm-hass",
        "gx10-llm-hass",
        "hass_primary",
    )

    qfn.mark_transient_failure("x570")
    d2 = qfn.select_hass_route()
    assert (d2.primary_host, d2.primary_model, d2.fallback_model, d2.reason) == (
        "gx10",
        "gx10-llm-hass",
        "x570-llm-hass",
        "hass_failover",
    )

    qfn.mark_transient_failure("gx10")
    d3 = qfn.select_hass_route()
    assert d3.primary_host == "x570"
    assert d3.reason == "hass_primary"

    monkeypatch.setenv("LOCAL_LLM_HASS_PRIMARY", "gx10")
    qfn.reset()
    d4 = qfn.select_hass_route()
    assert d4.primary_host == "gx10"
    assert d4.primary_model == "gx10-llm-hass"
    qfn.record_hass_failover()

    prom = "\n".join(qfn.prometheus_lines())
    assert 'qfn_inflight_requests{host="x570"} 0' in prom
    assert 'qfn_inflight_requests{host="gx10"} 0' in prom
    assert 'qfn_route_total{reason="hass_primary"} 1' in prom
    assert 'qfn_route_total{reason="hass_failover"} 1' in prom


def _json_ok(content: str = "ok") -> MagicMock:
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    return resp


def _json_err(status_code: int, text: str = "err") -> MagicMock:
    return MagicMock(status_code=status_code, text=text)


async def _post_chat(http_client: AsyncMock, model: str, *, session_id: str | None = "sess-a", stream: bool = False):
    headers = {"Authorization": "Bearer test-key"}
    if session_id:
        headers["x-session-id"] = session_id
    with (
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.save_persisted_stats", new=AsyncMock()),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch("router.main.record_tool_usage"),
    ):
        transport = ASGITransport(app=rm.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": model, "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
                headers=headers,
            )
            await resp.aread()
            return resp


@pytest.mark.asyncio
@pytest.mark.parametrize("client_model", ["local-llm", "local-llm-x570"])
async def test_chat_pool_routing_sticky_and_overflow(client_model):
    http = AsyncMock()
    http.post.return_value = _json_ok()

    # Hold all 8 x570 slots to force overflow for a new session
    releases_x570 = [rm.sticky_qfn_router.acquire("x570") for _ in range(8)]
    try:
        r_over = await _post_chat(http, client_model, session_id="overflow-sess")
        assert r_over.status_code == 200
        assert r_over.headers["x-llm-backend"] == "gx10"
        assert r_over.headers["x-llm-route-reason"] == "overflow"
        assert http.post.call_args.kwargs["json"]["model"] == "gx10-llm"
    finally:
        for rel in releases_x570:
            rel()

    # Now x570 is free: fresh session lands on x570
    r_prim = await _post_chat(http, client_model, session_id="primary-sess")
    assert r_prim.status_code == 200
    assert r_prim.headers["x-llm-backend"] == "x570"
    assert r_prim.headers["x-llm-route-reason"] == "primary"
    assert http.post.call_args.kwargs["json"]["model"] == "x570-llm"

    # Follow-up on overflow-sess stays pinned to gx10 even though x570 is free
    r_pin = await _post_chat(http, client_model, session_id="overflow-sess")
    assert r_pin.status_code == 200
    assert r_pin.headers["x-llm-backend"] == "gx10"
    assert r_pin.headers["x-llm-route-reason"] == "pinned"
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}


@pytest.mark.asyncio
async def test_chat_pool_failover_repin_and_streaming():
    # Primary fails with 503 stream status, fallback succeeds streaming SSE
    err_stream = MagicMock(status_code=503)
    err_stream.aread = AsyncMock(return_value=b"busy")
    err_stream.aclose = AsyncMock()

    ok_stream = MagicMock(status_code=200)
    ok_stream.aiter_bytes = lambda: _SSEStream(
        [b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n', b"data: [DONE]\n\n"]
    )
    ok_stream.aclose = AsyncMock()

    http = AsyncMock()
    http.build_request = MagicMock(return_value=MagicMock())
    http.send.side_effect = [err_stream, ok_stream]

    r = await _post_chat(http, "local-llm", session_id="stream-failover", stream=True)
    assert r.status_code == 200
    assert r.headers["x-llm-backend"] == "gx10"
    assert r.headers["x-llm-route-reason"] == "failover"
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router._local_pins[f"qfn:pin:chat:{make_pin_session_key('stream-failover')}"][0] == "gx10"
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}


@pytest.mark.asyncio
async def test_chat_pool_non_transient_and_double_failure_behavior():
    # Non-transient 400 must NOT fail over or trip cooldown
    http_400 = AsyncMock()
    http_400.post.return_value = _json_err(400)
    r400 = await _post_chat(http_400, "local-llm", session_id="err-400")
    assert r400.status_code == 400
    assert http_400.post.call_count == 1
    assert rm.sticky_qfn_router.is_cooled_down("x570") is False

    # local-llm double transient failure must NEVER escalate to Ollama/cloud (strictly LAN-only)
    rm.sticky_qfn_router.reset()
    http_lan_503 = AsyncMock()
    http_lan_503.post.side_effect = [_json_err(503), _json_err(503)]
    r_lan = await _post_chat(http_lan_503, "local-llm", session_id="double-lan")
    assert r_lan.status_code == 503
    assert [c.kwargs["json"]["model"] for c in http_lan_503.post.call_args_list] == [
        "x570-llm",
        "gx10-llm",
    ]
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is True

    # local-llm fallback non-transient 400 does NOT cool down gx10 or escalate
    rm.sticky_qfn_router.reset()
    http_fb_400 = AsyncMock()
    http_fb_400.post.side_effect = [_json_err(503), _json_err(400)]
    r_fb400 = await _post_chat(http_fb_400, "local-llm", session_id="fb-400")
    assert r_fb400.status_code == 400
    assert [c.kwargs["json"]["model"] for c in http_fb_400.post.call_args_list] == [
        "x570-llm",
        "gx10-llm",
    ]
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is False


@pytest.mark.asyncio
async def test_hass_pool_routing_and_lan_only_failover():
    http_ok = AsyncMock()
    http_ok.post.return_value = _json_ok("lights on")
    r_ok = await _post_chat(http_ok, HASS_POOL_MODEL, session_id="hass-1")
    assert r_ok.status_code == 200
    assert r_ok.headers["x-llm-backend"] == "x570"
    assert r_ok.headers["x-llm-route-reason"] == "hass_primary"
    assert http_ok.post.call_args.kwargs["json"]["model"] == "x570-llm-hass"

    # Transient x570 error fails over to GX10 gx10-llm-hass
    http_fb = AsyncMock()
    http_fb.post.side_effect = [_json_err(503), _json_ok("lights on fallback")]
    r_fb = await _post_chat(http_fb, HASS_POOL_MODEL, session_id="hass-2")
    assert r_fb.status_code == 200
    assert r_fb.headers["x-llm-backend"] == "gx10"
    assert r_fb.headers["x-llm-route-reason"] == "hass_failover"
    assert [c.kwargs["json"]["model"] for c in http_fb.post.call_args_list] == [
        "x570-llm-hass",
        "gx10-llm-hass",
    ]

    # Double transient HASS failure stays strictly LAN-only (never cloud)
    rm.sticky_qfn_router.reset()
    http_fail = AsyncMock()
    http_fail.post.side_effect = [_json_err(503), _json_err(503)]
    r_fail = await _post_chat(http_fail, HASS_POOL_MODEL, session_id="hass-3")
    assert r_fail.status_code == 503
    assert [c.kwargs["json"]["model"] for c in http_fail.post.call_args_list] == [
        "x570-llm-hass",
        "gx10-llm-hass",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "explicit_model",
    ["x570-llm", "gx10-llm", "x570-llm-hass", "gx10-llm-hass"],
)
async def test_explicit_targets_bypass_sticky_pool(explicit_model):
    http = AsyncMock()
    http.post.return_value = _json_ok()
    r = await _post_chat(http, explicit_model, session_id="explicit-sess")
    assert r.status_code == 200
    assert "x-llm-backend" not in r.headers
    assert http.post.call_args.kwargs["json"]["model"] == explicit_model


@pytest.mark.asyncio
async def test_sticky_routing_kill_switch(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_STICKY_ROUTING", "false")
    http = AsyncMock()
    http.post.return_value = _json_ok()
    r = await _post_chat(http, "local-llm", session_id="kill-switch")
    assert r.status_code == 200
    assert "x-llm-backend" not in r.headers
    assert http.post.call_args.kwargs["json"]["model"] == "local-llm"


@pytest.mark.asyncio
async def test_metrics_endpoint_exposes_qfn_metrics():
    rm.sticky_qfn_router.acquire("x570")
    transport = ASGITransport(app=rm.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        with (
            patch("router.main.sync_stats_from_valkey", new=AsyncMock()),
            patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        ):
            r = await client.get("/metrics")
            assert r.status_code == 200
            assert 'qfn_inflight_requests{host="x570"} 1' in r.text
            assert 'qfn_inflight_requests{host="gx10"} 0' in r.text
            assert 'qfn_route_total{reason="primary"} 0' in r.text


def test_context_limits_and_litellm_fallback_contracts():
    for model in (
        "local-llm",
        "local-llm-x570",
        "local-llm-gx10",
        "local-llm-hass",
        "local-llm-vl",
        "x570-llm",
        "x570-llm-hass",
        "x570-llm-vl",
        "gx10-llm",
        "gx10-llm-hass",
        "gx10-llm-vl",
    ):
        assert rm.ROUTER_CONTEXT_LIMITS[model] == 1048576

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    assert fallbacks["local-llm"] == ["gx10-llm"]
    assert fallbacks["local-llm-x570"] == ["gx10-llm"]
    assert fallbacks["local-llm-gx10"] == ["x570-llm"]
    assert fallbacks["local-llm-hass"] == ["gx10-llm-hass"]
    assert "gx10-llm-hass" not in fallbacks
    assert "x570-llm-hass" not in fallbacks
    assert "gx10-llm-hass" in config["litellm_settings"]["public_model_groups"]

    # Langfuse managed model definition matches all generic/host local LLM names
    local_defs = [entry for entry in rm.LANGFUSE_MANAGED_MODELS if entry[0] == "local-llm-model-def"]
    assert len(local_defs) == 1
    for sample in (
        "local-llm",
        "local-llm-x570",
        "openai/local-llm-gx10",
        "gx10-llm-hass",
        "openai/x570-llm-vl",
        "openai/gx10-llm",
    ):
        assert re.match(local_defs[0][2], sample)


@pytest.mark.asyncio
async def test_cancellation_setup_errors_cooldown_repin_and_stream_failure_coverage(monkeypatch):
    qfn = StickyQfnRouter()
    monkeypatch.setenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS", "1")

    # 1. Cancellation during set_pin releases acquired slot (and select_chat_route re-raises cleanly)
    redis_cancel = AsyncMock()
    redis_cancel.get.return_value = None
    redis_cancel.setex.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await qfn.reserve_chat_route(redis_cancel, "cancel-sess-1")
    assert qfn._inflight == {"x570": 0, "gx10": 0}
    with pytest.raises(asyncio.CancelledError):
        await qfn.select_chat_route(redis_cancel, "cancel-sess-2")

    # 2. Mid-stream error marks host transient failure without leaking slot
    class _BrokenSSE:
        def __aiter__(self):
            return self

        async def __anext__(self) -> bytes:
            raise RuntimeError("mid-stream reset")

    broken_stream = MagicMock(status_code=200)
    broken_stream.aiter_bytes = lambda: _BrokenSSE()
    broken_stream.aclose = AsyncMock()

    http_stream_err = AsyncMock()
    http_stream_err.build_request = MagicMock(return_value=MagicMock())
    http_stream_err.send.return_value = broken_stream

    r_stream_err = await _post_chat(http_stream_err, "local-llm", session_id="stream-err", stream=True)
    assert r_stream_err.status_code == 200
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}

    # 2b. Fallback mid-stream error marks fallback host cooled down cleanly too
    rm.sticky_qfn_router.reset()
    err_503 = MagicMock(status_code=503)
    err_503.aread = AsyncMock(return_value=b"busy")
    err_503.aclose = AsyncMock()
    broken_fb_stream = MagicMock(status_code=200)
    broken_fb_stream.aiter_bytes = lambda: _BrokenSSE()
    broken_fb_stream.aclose = AsyncMock()
    http_fb_stream_err = AsyncMock()
    http_fb_stream_err.build_request = MagicMock(return_value=MagicMock())
    http_fb_stream_err.send.side_effect = [err_503, broken_fb_stream]
    r_fb_stream_err = await _post_chat(http_fb_stream_err, "local-llm", session_id="fb-stream-err", stream=True)
    assert r_fb_stream_err.status_code == 200
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is True
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}

    # 3. Non-sticky stream error covers False branch of on_stream_error check
    http_non_sticky_err = AsyncMock()
    http_non_sticky_err.build_request = MagicMock(return_value=MagicMock())
    broken_stream_2 = MagicMock(status_code=200)
    broken_stream_2.aiter_bytes = lambda: _BrokenSSE()
    broken_stream_2.aclose = AsyncMock()
    http_non_sticky_err.send.return_value = broken_stream_2
    r_explicit_err = await _post_chat(http_non_sticky_err, "gx10-llm", session_id="exp-stream-err", stream=True)
    assert r_explicit_err.status_code == 200

    # 4. Pinned host in cooldown repins to peer upon cooldown failover success
    rm.sticky_qfn_router.reset()
    pin_key = make_pin_session_key("cool-repin")
    assert pin_key is not None
    await rm.sticky_qfn_router.set_pin(None, "chat", pin_key, "x570")
    rm.sticky_qfn_router.mark_transient_failure("x570")
    http_cool_ok = AsyncMock()
    http_cool_ok.post.return_value = _json_ok("served on gx10")
    r_cool = await _post_chat(http_cool_ok, "local-llm", session_id="cool-repin")
    assert r_cool.status_code == 200
    assert r_cool.headers["x-llm-backend"] == "gx10"
    assert r_cool.headers["x-llm-route-reason"] == "failover_cooldown"
    assert rm.sticky_qfn_router._local_pins[f"qfn:pin:chat:{pin_key}"][0] == "gx10"

    # 5. Setup error inside execute_proxy before HTTP releases slot via outer finally
    rm.sticky_qfn_router.reset()
    with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
        transport = ASGITransport(app=rm.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with (
                patch(
                    "router.main._validate_litellm_master_key",
                    side_effect=rm.HTTPException(status_code=500, detail="setup key error"),
                ),
                patch("router.main.get_redis", return_value=None),
                patch("router.main.get_langfuse", return_value=None),
                patch("router.main.save_persisted_stats", new=AsyncMock()),
                patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
            ):
                r_setup = await client.post(
                    "/v1/chat/completions",
                    json={"model": "local-llm", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": "Bearer test-key", "x-session-id": "setup-err"},
                )
    assert r_setup.status_code == 500
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}

    # 6. Cancellation during repin after failover_cooldown releases slot cleanly
    rm.sticky_qfn_router.reset()
    pin_key_2 = make_pin_session_key("repin-cancel")
    assert pin_key_2 is not None
    await rm.sticky_qfn_router.set_pin(None, "chat", pin_key_2, "x570")
    rm.sticky_qfn_router.mark_transient_failure("x570")
    http_cool_cancel = AsyncMock()
    http_cool_cancel.post.return_value = _json_ok("ok")
    with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
        transport = ASGITransport(app=rm.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with (
                patch("router.main.get_http_client", return_value=http_cool_cancel),
                patch("router.main.get_redis", return_value=None),
                patch("router.main.get_langfuse", return_value=None),
                patch("router.main.save_persisted_stats", new=AsyncMock()),
                patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
                patch("router.main.record_tool_usage"),
                patch.object(rm.sticky_qfn_router, "repin", side_effect=asyncio.CancelledError()),
                pytest.raises(asyncio.CancelledError),
            ):
                await client.post(
                    "/v1/chat/completions",
                    json={"model": "local-llm", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": "Bearer test-key", "x-session-id": "repin-cancel"},
                )
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}


async def _post_responses(
    http_client: AsyncMock, model: str, *, session_id: str | None = "resp-sess", stream: bool = False
):
    headers = {"Authorization": "Bearer test-key"}
    if session_id:
        headers["x-session-id"] = session_id
    with (
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
        patch("router.main.get_http_client", return_value=http_client),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
    ):
        transport = ASGITransport(app=rm.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": model, "stream": stream, "input": "hi"},
                headers=headers,
            )
            await resp.aread()
            return resp


def _responses_ok(text: str = "ok") -> MagicMock:
    resp = MagicMock(status_code=200, headers={"content-type": "application/json"})
    resp.content = f'{{"id":"resp_1","output_text":"{text}"}}'.encode()
    return resp


@pytest.mark.asyncio
async def test_responses_sticky_qfn_chat_and_hass_routing():
    http = AsyncMock()
    http.post.return_value = _responses_ok()

    # Hold all 8 x570 slots -> overflow to gx10
    releases_x570 = [rm.sticky_qfn_router.acquire("x570") for _ in range(8)]
    try:
        r_over = await _post_responses(http, "local-llm", session_id="resp-over")
        assert r_over.status_code == 200
        assert r_over.headers["x-llm-backend"] == "gx10"
        assert r_over.headers["x-llm-route-reason"] == "overflow"
        assert r_over.headers["x-session-id"] == "resp-over"
        assert http.post.call_args.kwargs["json"]["model"] == "gx10-llm"
    finally:
        for rel in releases_x570:
            rel()

    # Pinned to gx10 even when x570 is free
    r_pin = await _post_responses(http, "local-llm", session_id="resp-over")
    assert r_pin.status_code == 200
    assert r_pin.headers["x-llm-backend"] == "gx10"
    assert r_pin.headers["x-llm-route-reason"] == "pinned"

    # Non-streaming 503 failover from x570 to gx10
    rm.sticky_qfn_router.reset()
    http_fb = AsyncMock()
    http_fb.post.side_effect = [_json_err(503), _responses_ok("fallback")]
    r_fb = await _post_responses(http_fb, "local-llm", session_id="resp-fb")
    assert r_fb.status_code == 200
    assert r_fb.headers["x-llm-backend"] == "gx10"
    assert r_fb.headers["x-llm-route-reason"] == "failover"
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True

    # HASS pool primary + failover on /v1/responses
    rm.sticky_qfn_router.reset()
    http_hass = AsyncMock()
    http_hass.post.side_effect = [_json_err(503), _responses_ok("hass fallback")]
    r_hass = await _post_responses(http_hass, HASS_POOL_MODEL, session_id="resp-hass")
    assert r_hass.status_code == 200
    assert r_hass.headers["x-llm-backend"] == "gx10"
    assert r_hass.headers["x-llm-route-reason"] == "hass_failover"
    assert [c.kwargs["json"]["model"] for c in http_hass.post.call_args_list] == [
        "x570-llm-hass",
        "gx10-llm-hass",
    ]

    # Streaming failover releases slots cleanly
    rm.sticky_qfn_router.reset()
    err_stream = MagicMock(status_code=503)
    err_stream.aread = AsyncMock(return_value=b"busy")
    err_stream.aclose = AsyncMock()
    ok_stream = MagicMock(status_code=200)
    ok_stream.aiter_bytes = lambda: _SSEStream([b'data: {"type":"response.created"}\n\n', b"data: [DONE]\n\n"])
    ok_stream.aclose = AsyncMock()
    http_stream = AsyncMock()
    http_stream.build_request = MagicMock(return_value=MagicMock())
    http_stream.send.side_effect = [err_stream, ok_stream]
    r_stream = await _post_responses(http_stream, "local-llm", session_id="resp-stream-fb", stream=True)
    assert r_stream.status_code == 200
    assert r_stream.headers["x-llm-backend"] == "gx10"
    assert r_stream.headers["x-llm-route-reason"] == "failover"
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}


@pytest.mark.asyncio
async def test_chat_pool_gx10_primary_metadata_and_pin_isolation(monkeypatch):
    assert CHAT_POOL_MODELS == frozenset({"local-llm", "local-llm-x570", "local-llm-gx10"})
    assert CHAT_POOL_FIXED_PRIMARY == {"local-llm-x570": "x570", "local-llm-gx10": "gx10"}

    qfn = StickyQfnRouter()
    # gx10_max_slots() and host_max_slots()
    monkeypatch.delenv("LOCAL_LLM_GX10_MAX_SLOTS", raising=False)
    assert qfn.gx10_max_slots() == 8
    monkeypatch.setenv("LOCAL_LLM_GX10_MAX_SLOTS", "2")
    assert qfn.gx10_max_slots() == 2
    monkeypatch.setenv("LOCAL_LLM_GX10_MAX_SLOTS", "0")
    assert qfn.gx10_max_slots() == 8
    monkeypatch.setenv("LOCAL_LLM_GX10_MAX_SLOTS", "bad")
    assert qfn.gx10_max_slots() == 8
    monkeypatch.delenv("LOCAL_LLM_GX10_MAX_SLOTS", raising=False)

    assert qfn.host_max_slots("x570") == 8
    assert qfn.host_max_slots("gx10") == 8

    # Invalid primary_host falls back cleanly to x570
    d_bad_host, _, _ = qfn._plan_chat_decision(None, primary_host="unknown")
    assert d_bad_host.primary_host == "x570"

    # local-llm-gx10 lands on gx10 primary, allows 8 concurrent slots, then overflows to x570
    http = AsyncMock()
    http.post.return_value = _json_ok()
    r1 = await _post_chat(http, "local-llm-gx10", session_id="gx10-s1")
    assert r1.status_code == 200
    assert r1.headers["x-llm-backend"] == "gx10"
    assert r1.headers["x-llm-route-reason"] == "primary"

    releases = [rm.sticky_qfn_router.acquire("gx10") for _ in range(8)]
    try:
        r_over = await _post_chat(http, "local-llm-gx10", session_id="gx10-s2")
        assert r_over.status_code == 200
        assert r_over.headers["x-llm-backend"] == "x570"
        assert r_over.headers["x-llm-route-reason"] == "overflow"
    finally:
        for rel in releases:
            rel()

    # Virtual key metadata local_llm_primary=gx10 routes local-llm -> gx10, while local-llm-x570 stays x570
    # and pool pins stay isolated across pools for the same session.
    rm.sticky_qfn_router.reset()
    vkey_info = {
        "user_id": "florent",
        "key_alias": "florent",
        "models": ["local-llm", "local-llm-x570", "local-llm-gx10"],
        "aliases": {"strata-qwen": "local-llm"},
        "metadata": {"local_llm_primary": "gx10"},
    }
    headers = {"Authorization": "Bearer sk-vkey-florent", "x-session-id": "shared-sess"}
    with (
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
        patch("router.main._validate_litellm_virtual_key", AsyncMock(return_value=vkey_info)),
        patch("router.main.get_http_client", return_value=http),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.save_persisted_stats", new=AsyncMock()),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch("router.main.record_tool_usage"),
    ):
        transport = ASGITransport(app=rm.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_meta = await client.post(
                "/v1/chat/completions",
                json={"model": "strata-qwen", "messages": [{"role": "user", "content": "hi"}]},
                headers=headers,
            )
            assert r_meta.status_code == 200
            assert r_meta.headers["x-llm-backend"] == "gx10"
            assert r_meta.headers["x-llm-route-reason"] == "primary"

            # Same session on local-llm-x570 ignores local-llm's gx10 pin and routes to x570
            r_x570 = await client.post(
                "/v1/chat/completions",
                json={"model": "local-llm-x570", "messages": [{"role": "user", "content": "hi"}]},
                headers=headers,
            )
            assert r_x570.status_code == 200
            assert r_x570.headers["x-llm-backend"] == "x570"
            assert r_x570.headers["x-llm-route-reason"] == "primary"

    assert (
        rm.sticky_qfn_router._local_pins[f"qfn:pin:chat:{make_pin_session_key('shared-sess', 'florent')}"][0] == "gx10"
    )
    assert (
        rm.sticky_qfn_router._local_pins[
            f"qfn:pin:chat:local-llm-x570:{make_pin_session_key('shared-sess', 'florent')}"
        ][0]
        == "x570"
    )


@pytest.mark.asyncio
async def test_live_slot_cap_romm_unload_and_runtime_spillover_override(monkeypatch):
    """Dynamic live_slots cap handles RomM full unload (0 slots) and single-GPU presets, plus runtime override."""
    from router.sticky_qfn import parse_primary_max_slots

    assert parse_primary_max_slots(None) is None
    assert parse_primary_max_slots(True) is None
    assert parse_primary_max_slots(0) is None
    assert parse_primary_max_slots(17) is None
    assert parse_primary_max_slots(1) == 1
    assert parse_primary_max_slots(8) == 8
    assert parse_primary_max_slots("") is None
    assert parse_primary_max_slots("   ") is None
    assert parse_primary_max_slots("bad") is None
    assert parse_primary_max_slots("4") == 4
    assert parse_primary_max_slots("99") is None
    assert parse_primary_max_slots(["4"]) is None

    qfn = StickyQfnRouter()
    monkeypatch.delenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", raising=False)
    monkeypatch.delenv("LOCAL_QWEN_PRIMARY_MAX_SLOTS", raising=False)

    # Unknown host ignored; live slots update & clear cleanly
    qfn.set_host_live_slots("unknown", 2)
    assert qfn.get_host_live_slots("unknown") is None
    assert qfn.effective_max_slots("x570") == 8

    # Runtime override validation & reset
    assert qfn.set_primary_max_slots_override(2) == 2
    assert qfn.primary_max_slots() == 2
    assert qfn.effective_max_slots("x570") == 2
    with pytest.raises(ValueError, match="primary_max_slots must be"):
        qfn.set_primary_max_slots_override(0)
    assert qfn.set_primary_max_slots_override(None) == 8
    assert qfn.primary_max_slots() == 8

    # Single-GPU preset (e.g. 2 live slots on x570) clamps effective_max_slots to min(8, 2) = 2
    qfn.set_host_live_slots("x570", 2)
    qfn.set_host_live_slots("gx10", 8)
    assert qfn.effective_max_slots("x570") == 2
    rel1 = qfn.acquire("x570")
    rel2 = qfn.acquire("x570")
    try:
        dec_over = await qfn.select_chat_route(None, "s-single-gpu")
        assert dec_over.primary_host == "gx10"
        assert dec_over.reason == "overflow"
    finally:
        rel1()
        rel2()

    # RomM GPU lease full unload (live_slots = 0 on x570) immediately routes unpinned, pinned, and HASS to gx10
    await qfn.set_pin(None, "chat", "s-pinned-x570", "x570")
    qfn.set_host_live_slots("x570", 0)
    dec_unpinned = await qfn.select_chat_route(None, "s-new-during-romm")
    assert dec_unpinned.primary_host == "gx10"
    assert dec_unpinned.reason == "failover_cooldown"

    dec_pinned = await qfn.select_chat_route(None, "s-pinned-x570")
    assert dec_pinned.primary_host == "gx10"
    assert dec_pinned.reason == "failover_cooldown"

    dec_hass = qfn.select_hass_route()
    assert dec_hass.primary_host == "gx10"
    assert dec_hass.reason == "hass_failover"

    # When x570 is full and gx10 has 0 live slots (offline/loading), stay on primary x570 rather than dead peer
    qfn.set_host_live_slots("x570", 1)
    qfn.set_host_live_slots("gx10", 0)
    rel_x = qfn.acquire("x570")
    try:
        dec_stay = await qfn.select_chat_route(None, "s-gx10-offline")
        assert dec_stay.primary_host == "x570"
        assert dec_stay.reason == "primary"
    finally:
        rel_x()

    snap = qfn.dashboard_snapshot()
    assert snap["primary_max_slots"] == 8
    by_host = {h["host"]: h for h in snap["hosts"]}
    assert by_host["x570"]["max_slots"] == 1
    assert by_host["x570"]["configured_max_slots"] == 8
    assert by_host["x570"]["live_slots"] == 1
    assert by_host["gx10"]["max_slots"] == 0
    qfn.reset()
    assert qfn.get_host_live_slots("x570") is None


@pytest.mark.asyncio
async def test_bursty_agent_active_pin_saturation_and_window_controls(monkeypatch):
    """Bursty staggered agents split 4/4 across x570 and gx10 even during inter-turn inflight=0 gaps."""
    qfn = StickyQfnRouter(max_local_pins=3)
    monkeypatch.delenv("LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", raising=False)
    assert qfn.active_pin_window_seconds() == DEFAULT_ACTIVE_PIN_WINDOW_SECONDS

    monkeypatch.setenv("LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", "0")
    assert qfn.active_pin_window_seconds() == 0
    monkeypatch.setenv("LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", "-10")
    assert qfn.active_pin_window_seconds() == DEFAULT_ACTIVE_PIN_WINDOW_SECONDS
    monkeypatch.setenv("LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", "not-an-int")
    assert qfn.active_pin_window_seconds() == DEFAULT_ACTIVE_PIN_WINDOW_SECONDS

    # Window=0 disables pin saturation and recording cleanly
    monkeypatch.setenv("LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", "0")
    monkeypatch.setenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", "1")
    d_a = await qfn.select_chat_route(None, "win0-1")
    d_b = await qfn.select_chat_route(None, "win0-2")
    assert d_a.primary_host == "x570" and d_b.primary_host == "x570"
    assert qfn._recent_pin_activity == {}

    # Active window + capacity eviction + stale expiry cleanup
    qfn.reset()
    monkeypatch.setenv("LOCAL_LLM_ACTIVE_PIN_WINDOW_SECONDS", "60")
    now_check = time.monotonic()
    qfn._recent_pin_activity["stale-key"] = ("x570", now_check - 120.0)
    qfn._recent_pin_activity["unknown-host"] = ("other", now_check + 100.0)
    counts = qfn._count_recent_pins(now_check)
    assert "stale-key" not in qfn._recent_pin_activity
    assert counts == {"x570": 0, "gx10": 0}
    qfn._recent_pin_activity.clear()

    # Evict stale & oldest entries inside _record_recent_pin when hitting max_local_pins=3
    now = time.monotonic()
    qfn._recent_pin_activity["k-stale"] = ("x570", now - 120.0)
    qfn._record_recent_pin("k1", "x570", now)
    assert "k-stale" not in qfn._recent_pin_activity
    qfn._record_recent_pin("k2", "x570", now)
    qfn._record_recent_pin("k3", "x570", now)
    qfn._record_recent_pin("k4", "gx10", now)
    assert len(qfn._recent_pin_activity) == 3
    assert "k1" not in qfn._recent_pin_activity

    # 8 bursty staggered trials with primary_cap=4, inflight=0 between turns -> exact 4 x570 + 4 gx10 split
    qfn_burst = StickyQfnRouter()
    monkeypatch.setenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", "4")
    monkeypatch.setenv("LOCAL_LLM_GX10_MAX_SLOTS", "8")
    hosts: list[str] = []
    reasons: list[str] = []
    for idx in range(8):
        dec, rel = await qfn_burst.reserve_chat_route(None, f"trial-{idx}")
        rel()  # simulate completing turn 1 and entering bash gap before next trial starts
        hosts.append(dec.primary_host)
        reasons.append(dec.reason)
    assert hosts == ["x570", "x570", "x570", "x570", "gx10", "gx10", "gx10", "gx10"]
    assert reasons == [
        "primary",
        "primary",
        "primary",
        "primary",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
    ]
    # 9th and 10th trials balance across both hosts rather than piling onto one host
    d9, r9 = await qfn_burst.reserve_chat_route(None, "trial-8")
    r9()
    d10, r10 = await qfn_burst.reserve_chat_route(None, "trial-9")
    r10()
    assert (d9.primary_host, d10.primary_host) == ("x570", "gx10")

    snap = qfn_burst.dashboard_snapshot()
    assert snap["active_pin_window_seconds"] == 60
    by_host = {h["host"]: h for h in snap["hosts"]}
    assert by_host["x570"]["recent_active_pins"] == 5
    assert by_host["gx10"]["recent_active_pins"] == 5

    # Changing spillover override clears stale recent pin activity (spillover_bench.py predictability)
    qfn_burst.set_primary_max_slots_override(2)
    assert qfn_burst._recent_pin_activity == {}
    qfn_burst.set_primary_max_slots_override(None)
    assert qfn_burst._recent_pin_activity == {}


@pytest.mark.asyncio
async def test_romm_mid_swap_400_is_not_running_failover():
    """HTTP 400 with 'is not running' during x570 RomM preset swap fails over cleanly to gx10."""
    assert is_failover_eligible_error(503) is True
    assert is_failover_eligible_error(400, "Model 'x570-llm' is not running") is True
    assert is_failover_eligible_error(400, "Invalid JSON payload") is False
    assert is_failover_eligible_error(400, None) is False
    assert is_failover_eligible_error(404, "is not running") is False

    # 1. Non-streaming chat completion fails over on 400 "is not running"
    http_chat = AsyncMock()
    http_chat.post.side_effect = [
        _json_err(400, '{"error":{"message":"Model x570-llm is not running"}}'),
        _json_ok("served on gx10 during swap"),
    ]
    r_chat = await _post_chat(http_chat, "local-llm", session_id="romm-swap-chat")
    assert r_chat.status_code == 200
    assert r_chat.headers["x-llm-backend"] == "gx10"
    assert r_chat.headers["x-llm-route-reason"] == "failover"
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert [c.kwargs["json"]["model"] for c in http_chat.post.call_args_list] == ["x570-llm", "gx10-llm"]

    # 2. Streaming chat completion fails over on 400 "is not running"
    rm.sticky_qfn_router.reset()
    err_400_stream = MagicMock(status_code=400)
    err_400_stream.aread = AsyncMock(return_value=b'{"error":{"message":"Model x570-llm is not running"}}')
    err_400_stream.aclose = AsyncMock()
    ok_stream = MagicMock(status_code=200)
    ok_stream.aiter_bytes = lambda: _SSEStream(
        [b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n', b"data: [DONE]\n\n"]
    )
    ok_stream.aclose = AsyncMock()
    http_stream = AsyncMock()
    http_stream.build_request = MagicMock(return_value=MagicMock())
    http_stream.send.side_effect = [err_400_stream, ok_stream]
    r_stream = await _post_chat(http_stream, "local-llm", session_id="romm-swap-stream", stream=True)
    assert r_stream.status_code == 200
    assert r_stream.headers["x-llm-backend"] == "gx10"
    assert r_stream.headers["x-llm-route-reason"] == "failover"

    # 3. Non-streaming & streaming /v1/responses fail over on 400 "is not running",
    #    and double 400 "is not running" cools down fallback too without leaking raw error text.
    rm.sticky_qfn_router.reset()
    http_resp = AsyncMock()
    http_resp.post.side_effect = [
        _json_err(400, "Model x570-llm is not running"),
        _responses_ok("resp gx10"),
    ]
    r_resp = await _post_responses(http_resp, "local-llm", session_id="romm-swap-resp")
    assert r_resp.status_code == 200
    assert r_resp.headers["x-llm-backend"] == "gx10"
    assert r_resp.headers["x-llm-route-reason"] == "failover"

    rm.sticky_qfn_router.reset()
    http_double = AsyncMock()
    http_double.post.side_effect = [
        _json_err(400, "Model x570-llm is not running"),
        _json_err(400, "Model gx10-llm is not running"),
    ]
    r_double = await _post_chat(http_double, "local-llm", session_id="romm-swap-double")
    assert r_double.status_code == 400
    assert "is not running" not in r_double.text
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is True

    # Non-str response.text on error mock stays safe (covers isinstance(..., str) False branch)
    rm.sticky_qfn_router.reset()
    non_str_err = MagicMock(status_code=400)
    non_str_err.text = MagicMock()
    http_nonstr = AsyncMock()
    http_nonstr.post.return_value = non_str_err
    assert (await _post_chat(http_nonstr, "local-llm", session_id="nonstr-chat")).status_code == 400
    assert (await _post_responses(http_nonstr, "local-llm", session_id="nonstr-resp")).status_code == 400


def test_sticky_qfn_multi_replica_slots_and_effective_max_slots(monkeypatch):
    """Per-replica live slot sums drive effective_max_slots cleanly across DP=2, GPU-1 lease, and outage."""
    qfn = StickyQfnRouter()
    monkeypatch.setenv("LOCAL_LLM_PRIMARY_MAX_SLOTS", "8")

    # Unknown host ignored
    assert qfn.set_host_replica_slots("unknown", [4, 4]) is None
    assert qfn.get_host_replica_slots("unknown") == []

    # Normal DP=2 (4 + 4 = 8)
    assert qfn.set_host_replica_slots("x570", [4, 4]) == 8
    assert qfn.get_host_replica_slots("x570") == [4, 4]
    assert qfn.get_host_live_slots("x570") == 8
    assert qfn.effective_max_slots("x570") == 8

    # RomM GPU 1 lease stops replica 1 (4 + 0 = 4) -> effective_max_slots automatically drops from 8 to 4
    assert qfn.set_host_replica_slots("x570", [4, 0]) == 4
    assert qfn.effective_max_slots("x570") == 4
    snap = qfn.dashboard_snapshot()
    x570_row = next(h for h in snap["hosts"] if h["host"] == "x570")
    assert x570_row["replica_slots"] == [4, 0]
    assert x570_row["max_slots"] == 4

    # Both replicas down -> 0
    assert qfn.set_host_replica_slots("x570", [0, 0]) == 0
    assert qfn.effective_max_slots("x570") == 0

    # All unknown (None) replicas -> live_slots=None, falls back to configured cap
    assert qfn.set_host_replica_slots("x570", [None, None]) is None
    assert qfn.get_host_live_slots("x570") is None
    assert qfn.effective_max_slots("x570") == 8

    # Empty / None clears replica list & live_slots
    assert qfn.set_host_replica_slots("x570", []) is None
    assert qfn.get_host_replica_slots("x570") == []
    assert qfn.set_host_replica_slots("x570", None) is None

    # set_host_live_slots clears stale per-replica list
    qfn.set_host_replica_slots("x570", [4, 4])
    qfn.set_host_live_slots("x570", 6)
    assert qfn.get_host_replica_slots("x570") == []
    assert qfn.effective_max_slots("x570") == 6


@pytest.mark.asyncio
async def test_sticky_qfn_context_overflow_routes_to_gx10_and_failover_skips_cooldown(monkeypatch):
    """Prompts exceeding x570 context route directly to gx10 without pinning x570; 400 context errors fail over without cooldown."""
    from router.dashboard_telemetry import origin_for_sticky_reason
    from router.sticky_qfn import is_context_length_exceeded_error, is_failover_eligible_error

    monkeypatch.setenv("X570_LLM_MAX_INPUT_TOKENS", "524288")
    qfn = StickyQfnRouter()

    # 1. Context error classification
    assert is_context_length_exceeded_error(400, "exceed_context_size_error: request exceeds limit") is True
    assert is_context_length_exceeded_error(400, "prompt (550000 tokens) exceeds the available context size") is True
    assert is_context_length_exceeded_error(400, "Context window exceeded.") is True
    assert is_context_length_exceeded_error(400, "invalid json") is False
    assert is_context_length_exceeded_error(500, "exceed_context_size_error") is False
    assert is_failover_eligible_error(400, "exceed_context_size_error") is True
    assert origin_for_sticky_reason("context_overflow") == "overflow"
    assert origin_for_sticky_reason("hass_context_overflow") == "hass"

    # 2. Pre-routing >512K prompts directly to gx10 without pinning x570
    assert qfn.x570_max_input_tokens() == 524288
    assert qfn.exceeds_x570_context(None) is False
    assert qfn.exceeds_x570_context(400_000) is False
    assert qfn.exceeds_x570_context(522_000) is True

    decision, release = await qfn.reserve_chat_route(
        None,
        "sess-large-1",
        primary_host="x570",
        estimated_input_tokens=550_000,
    )
    release()
    assert decision.primary_host == "gx10"
    assert decision.primary_model == "gx10-llm"
    assert decision.reason == "context_overflow"
    assert await qfn.get_pin(None, "chat", "sess-large-1") == "gx10"
    assert qfn.metrics["context_overflow"] == 1

    # Even if a session was previously pinned to x570, a >512K turn moves straight to gx10
    await qfn.set_pin(None, "chat", "sess-grew", "x570")
    dec_grew = await qfn.select_chat_route(None, "sess-grew", estimated_input_tokens=560_000)
    assert dec_grew.primary_host == "gx10"
    assert dec_grew.reason == "context_overflow"
    assert await qfn.get_pin(None, "chat", "sess-grew") == "gx10"

    # HASS pool >512K routes straight to gx10-llm-hass
    hass_dec = qfn.select_hass_route(estimated_input_tokens=560_000)
    assert hass_dec.primary_host == "gx10"
    assert hass_dec.primary_model == "gx10-llm-hass"
    assert hass_dec.reason == "hass_context_overflow"
    assert qfn.metrics["hass_context_overflow"] == 1

    # 3. Runtime upstream 400 context-length-exceeded from x570 fails over to gx10 WITHOUT tripping x570 cooldown
    rm.sticky_qfn_router.reset()
    ctx_400 = MagicMock(
        status_code=400,
        text='{"error":{"code":400,"message":"request (530000 tokens) exceeds the available context size (524288)","type":"exceed_context_size_error"}}',
    )
    ok_200 = _json_ok("served on gx10")
    http_ctx_failover = AsyncMock()
    http_ctx_failover.post.side_effect = [ctx_400, ok_200]
    r_ctx = await _post_chat(http_ctx_failover, "local-llm", session_id="ctx-400-failover")
    assert r_ctx.status_code == 200
    assert r_ctx.headers["X-LLM-Backend"] == "gx10"
    assert r_ctx.headers["X-LLM-Route-Reason"] == "context_overflow"
    assert rm.sticky_qfn_router.is_cooled_down("x570") is False
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is False

    # 4. If gx10 itself returns 400 context-length-exceeded (e.g. >1M), do NOT failover to x570 or trip cooldown
    rm.sticky_qfn_router.reset()
    http_gx10_ctx = AsyncMock()
    http_gx10_ctx.post.return_value = ctx_400
    r_gx10_ctx = await _post_chat(http_gx10_ctx, "local-llm-gx10", session_id="gx10-ctx-400")
    assert r_gx10_ctx.status_code == 400
    assert http_gx10_ctx.post.call_count == 1
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is False
    assert rm.sticky_qfn_router.is_cooled_down("x570") is False

    # 5. If both x570 and gx10 return 400 context-length-exceeded, neither host enters cooldown
    rm.sticky_qfn_router.reset()
    http_both_ctx = AsyncMock()
    http_both_ctx.post.side_effect = [ctx_400, ctx_400]
    r_both_ctx = await _post_chat(http_both_ctx, "local-llm", session_id="both-ctx-400")
    assert r_both_ctx.status_code == 400
    assert http_both_ctx.post.call_count == 2
    assert rm.sticky_qfn_router.is_cooled_down("x570") is False
    assert rm.sticky_qfn_router.is_cooled_down("gx10") is False

    # 6. Pre-screening >512K on /v1/chat/completions routes directly to gx10-llm in a single upstream call
    rm.sticky_qfn_router.reset()
    http_large_chat = AsyncMock()
    http_large_chat.post.return_value = _json_ok("served on gx10")
    with patch("router.main.estimate_prompt_tokens", return_value=560_000):
        r_large = await _post_chat(http_large_chat, "local-llm", session_id="large-chat-560k")
    assert r_large.status_code == 200
    assert r_large.headers["X-LLM-Backend"] == "gx10"
    assert r_large.headers["X-LLM-Route-Reason"] == "context_overflow"
    assert http_large_chat.post.call_count == 1
    assert http_large_chat.post.call_args.kwargs["json"]["model"] == "gx10-llm"
    assert rm.sticky_qfn_router.is_cooled_down("x570") is False
    rm.sticky_qfn_router.reset()
