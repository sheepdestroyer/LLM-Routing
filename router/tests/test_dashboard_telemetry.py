"""Comprehensive unit tests for dashboard telemetry, Switchyard/activity tracking, and pool snapshots."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from router.dashboard_telemetry import (
    MAX_RECENT_ACTIVITY,
    MAX_RECENT_DECISIONS,
    _as_non_negative_float,
    _format_engine_detail,
    _is_engine_loaded,
    _parse_iso_utc,
    _probe_json_health,
    _probe_strata_slots,
    build_health_groups,
    default_switchyard_stats,
    ensure_switchyard_stats,
    extract_port_label,
    get_openrouter_spend_snapshot,
    is_local_model,
    load_google_ultra_quota,
    probe_backend_health,
    record_recent_activity,
    record_switchyard_decision,
    reset_telemetry_caches,
    resolve_console_links,
    resolve_monthly_budget_usd,
    strip_v1_suffix,
    summarize_switchyard_stats,
    update_recent_activity_openrouter,
)
from router.sticky_qfn import StickyQfnRouter
from router.switchyard_engine import SWITCHYARD_ROUTES, extract_capable_score


@pytest.fixture(autouse=True)
def _clean_caches():
    reset_telemetry_caches()
    yield
    reset_telemetry_caches()


def test_url_and_number_helpers():
    assert is_local_model("local-llm") is True
    assert is_local_model("x570-llm") is True
    assert is_local_model("gx10-llm-hass") is True
    assert is_local_model("openrouter-auto-code") is False

    assert strip_v1_suffix("http://127.0.0.1:8086/v1/") == "http://127.0.0.1:8086"
    assert strip_v1_suffix("http://127.0.0.1:8087/") == "http://127.0.0.1:8087"

    assert extract_port_label("http://127.0.0.1:8087") == ":8087"
    assert extract_port_label("http://localhost:8083") == ":8083"
    assert extract_port_label("http://192.168.0.31:8080") == "192.168.0.31:8080"
    assert extract_port_label("https://llama.vendeuvre.lan", ":8083") == ":8083"
    assert extract_port_label("llama.vendeuvre.lan") == "llama.vendeuvre.lan"

    assert _as_non_negative_float(True) is None
    assert _as_non_negative_float(None) is None
    assert _as_non_negative_float("not-a-float") is None
    assert _as_non_negative_float(-1.0) is None
    assert _as_non_negative_float(float("nan")) is None
    assert _as_non_negative_float("1.5") == 1.5

    assert _parse_iso_utc(None) is None
    assert _parse_iso_utc("   ") is None
    assert _parse_iso_utc("not-a-date") is None
    dt_z = _parse_iso_utc("2026-12-18T14:00:00Z")
    assert dt_z is not None and dt_z.tzinfo == UTC
    dt_naive = _parse_iso_utc("2026-12-18T14:00:00")
    assert dt_naive is not None and dt_naive.tzinfo == UTC


def test_resolve_monthly_budget_usd():
    with patch.dict(os.environ, {"OPENROUTER_MONTHLY_BUDGET_USD": "25.5"}):
        assert resolve_monthly_budget_usd() == 25.5
    with patch.dict(os.environ, {"OPENROUTER_MONTHLY_BUDGET_USD": "invalid"}):
        assert resolve_monthly_budget_usd(datetime(2026, 12, 18, tzinfo=UTC)) == 20.0
        assert resolve_monthly_budget_usd(datetime(2027, 1, 1, tzinfo=UTC)) == 10.0
    with patch.dict(os.environ, {"OPENROUTER_MONTHLY_BUDGET_USD": "0"}):
        assert resolve_monthly_budget_usd(datetime(2027, 2, 1, tzinfo=UTC)) == 10.0
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("OPENROUTER_MONTHLY_BUDGET_USD", None)
        assert resolve_monthly_budget_usd(datetime(2026, 12, 31, tzinfo=UTC)) == 20.0
        assert resolve_monthly_budget_usd(datetime(2027, 1, 1, tzinfo=UTC)) == 10.0


def test_switchyard_and_activity_stats_helpers():
    st: dict = {}
    sy = ensure_switchyard_stats(st, SWITCHYARD_ROUTES)
    assert set(sy["routes"]) == set(SWITCHYARD_ROUTES)

    # Corrupted sub-shapes recover cleanly
    corrupt = {
        "switchyard": {
            "routes": "bad",
            "recent_decisions": "bad",
        }
    }
    fixed = ensure_switchyard_stats(corrupt, SWITCHYARD_ROUTES)
    assert isinstance(fixed["routes"], dict)
    assert fixed["recent_decisions"] == []

    partial_corrupt = {
        "switchyard": {
            "routes": {
                "route/auto": {"total": "bad", "local": 2, "escalated": 1, "lan_only": 0},
                "route/stage-coding": "not-a-dict",
            },
            "recent_decisions": [],
        }
    }
    fixed2 = ensure_switchyard_stats(partial_corrupt, SWITCHYARD_ROUTES)
    assert fixed2["routes"]["route/auto"]["total"] == 0
    assert fixed2["routes"]["route/auto"]["local"] == 2
    assert fixed2["routes"]["route/stage-coding"]["total"] == 0

    # Record > MAX_RECENT_DECISIONS to cover trimming + both local/escalated/lan_only branches
    st2: dict = {}
    for idx in range(MAX_RECENT_DECISIONS + 3):
        is_esc = idx % 2 == 0
        record_switchyard_decision(
            st2,
            SWITCHYARD_ROUTES,
            route="route/auto",
            selected_model="openrouter-auto-code" if is_esc else "local-llm",
            algorithm="classifier",
            lan_only=not is_esc,
            capable_score=0.81 if is_esc else None,
            cutoff=0.75,
            latency_ms=42.6,
            client="hermes",
        )
    assert len(st2["switchyard"]["recent_decisions"]) == MAX_RECENT_DECISIONS
    summary = summarize_switchyard_stats(st2, SWITCHYARD_ROUTES)
    assert summary["total"] == MAX_RECENT_DECISIONS + 3
    assert summary["local"] > 0 and summary["escalated"] > 0 and summary["lan_only"] > 0
    assert summary["local_pct"] + summary["escalated_pct"] == pytest.approx(100.0, abs=0.2)

    # Empty summary
    empty_sum = summarize_switchyard_stats({}, SWITCHYARD_ROUTES)
    assert empty_sum["total"] == 0
    assert empty_sum["local_pct"] == 0.0

    # Activity recording, trimming, and in-place OpenRouter update
    act_stats: dict = {}
    assert (
        update_recent_activity_openrouter(act_stats, generation_id="gen-1", served_model="m", billed_cost_usd=0.01)
        is False
    )
    for idx in range(MAX_RECENT_ACTIVITY + 2):
        record_recent_activity(
            act_stats,
            client="hermes",
            requested_model="route/auto",
            routed_model="openrouter-auto-code",
            served_model=None,
            lan_only=False,
            latency_ms=120.4,
            tokens=500,
            cost_usd=0.001 if idx == 0 else None,
            generation_id=f"gen-{idx}",
        )
    assert len(act_stats["recent_activity"]) == MAX_RECENT_ACTIVITY
    target_gen = f"gen-{MAX_RECENT_ACTIVITY + 1}"
    assert (
        update_recent_activity_openrouter(
            act_stats,
            generation_id=target_gen,
            served_model="meta/muse-ember-1.1",
            billed_cost_usd=0.0042,
        )
        is True
    )
    assert act_stats["recent_activity"][-1]["served_model"] == "meta/muse-ember-1.1"
    assert act_stats["recent_activity"][-1]["cost_usd"] == 0.0042
    # Update with None served_model / None cost_usd preserves existing values
    assert (
        update_recent_activity_openrouter(
            act_stats,
            generation_id=target_gen,
            served_model=None,
            billed_cost_usd=None,
        )
        is True
    )
    assert (
        update_recent_activity_openrouter(act_stats, generation_id="missing", served_model="x", billed_cost_usd=0.1)
        is False
    )


@pytest.mark.asyncio
async def test_openrouter_spend_snapshot_success_cache_stale_and_errors():
    # No API key
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
        res = await get_openrouter_spend_snapshot(lambda: None, allowed_models=["meta/muse-ember-1.1"])
        assert res["available"] is False
        assert res["reason"] == "no_api_key"
        assert res["allowed_models"] == ["meta/muse-ember-1.1"]

    mock_client = AsyncMock()
    mock_client.get.return_value = MagicMock(
        status_code=200,
        json=lambda: {
            "data": {
                "usage_daily": 0.25,
                "usage_weekly": 1.5,
                "usage_monthly": 4.5,
                "limit_remaining": 10.5,
            }
        },
    )
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test", "OPENROUTER_MONTHLY_BUDGET_USD": "15"}):
        snap1 = await get_openrouter_spend_snapshot(lambda: mock_client, allowed_models=["meta/muse-ember-1.1"])
        assert snap1["available"] is True
        assert snap1["monthly_usd"] == 4.5
        assert snap1["monthly_pct"] == 30.0
        assert snap1["stale"] is False
        assert mock_client.get.call_count == 1

        # Cached hit (no second HTTP call)
        snap2 = await get_openrouter_spend_snapshot(lambda: mock_client, allowed_models=["openai/gpt-6.2-sol"])
        assert snap2["allowed_models"] == ["openai/gpt-6.2-sol"]
        assert mock_client.get.call_count == 1

        # Force refresh fails -> stale cache returned
        mock_client.get.side_effect = RuntimeError("timeout")
        snap3 = await get_openrouter_spend_snapshot(
            lambda: mock_client, allowed_models=["meta/muse-ember-1.1"], force_refresh=True
        )
        assert snap3["available"] is True
        assert snap3["stale"] is True

    # Fresh failure with empty cache -> unavailable
    reset_telemetry_caches()
    mock_client.get.side_effect = None
    mock_client.get.return_value = MagicMock(status_code=500, json=lambda: {})
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}):
        snap_err = await get_openrouter_spend_snapshot(lambda: mock_client, allowed_models=[])
        assert snap_err["available"] is False
        assert snap_err["reason"] == "unavailable"

    # Non-mapping payload or data
    mock_client.get.return_value = MagicMock(status_code=200, json=lambda: {"data": "not-a-dict"})
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}):
        snap_bad = await get_openrouter_spend_snapshot(lambda: mock_client, allowed_models=[])
        assert snap_bad["available"] is False


def test_load_google_ultra_quota(tmp_path: Path):
    missing = tmp_path / "missing.jsonl"
    assert load_google_ultra_quota(str(missing))["available"] is False

    # OSError when reading directory as file / read_text error
    with (
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "read_text", side_effect=OSError("denied")),
    ):
        assert load_google_ultra_quota(str(missing))["available"] is False

    # File with blank lines, invalid JSON, non-dict, ok=false, invalid ts/pct, and valid rows (>24h + within 24h)
    qfile = tmp_path / "quota.jsonl"
    lines = [
        "",
        "not-json",
        "[]",
        json.dumps({"ts": "2026-12-17T00:00:00+00:00", "used_pct": 1.0, "ok": False}),
        json.dumps({"ts": "bad-ts", "used_pct": 1.0, "ok": True}),
        json.dumps(
            {"ts": "2026-12-16T10:00:00+00:00", "used_pct": 0.5, "reset_at": "2027-01-01T08:00:00+00:00", "ok": True}
        ),
        json.dumps(
            {"ts": "2026-12-18T00:00:00+00:00", "used_pct": 2.0, "reset_at": "2027-01-01T08:00:00+00:00", "ok": True}
        ),
        json.dumps(
            {"ts": "2026-12-18T14:00:00+00:00", "used_pct": 4.6, "reset_at": "2027-01-01T08:00:00+00:00", "ok": True}
        ),
    ]
    qfile.write_text("\n".join(lines), encoding="utf-8")
    q = load_google_ultra_quota(str(qfile))
    assert q["available"] is True
    assert q["used_pct"] == 4.6
    assert q["delta_24h_pct"] == 2.6
    assert q["reset_label"] == "2027-01-01 08:00 UTC"
    assert q["samples"] == 3

    # File with only invalid rows
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"ok": false}\n', encoding="utf-8")
    assert load_google_ultra_quota(str(bad_file))["available"] is False


@pytest.mark.asyncio
async def test_probe_backend_health_and_health_groups():
    mock_llama = AsyncMock()
    mock_http = AsyncMock()

    # _probe_json_health edge cases
    mock_http.get.return_value = MagicMock(status_code=503)
    assert await _probe_json_health(mock_http, "http://127.0.0.1:8888/health") == (False, {})
    mock_http.get.return_value = MagicMock(status_code=200, json=MagicMock(side_effect=ValueError("html")))
    assert await _probe_json_health(mock_http, "http://127.0.0.1:3015/") == (True, {})
    mock_http.get.return_value = MagicMock(status_code=200, json=lambda: ["list"])
    assert await _probe_json_health(mock_http, "http://127.0.0.1:3015/") == (True, {})
    mock_http.get.side_effect = RuntimeError("conn refused")
    assert await _probe_json_health(mock_http, "http://127.0.0.1:3015/") == (False, {})

    # _probe_strata_slots edge cases
    mock_llama.get.return_value = MagicMock(status_code=404)
    assert await _probe_strata_slots(mock_llama, "http://127.0.0.1:8087") == []
    mock_llama.get.return_value = MagicMock(status_code=200, json=lambda: {"not": "a-list"})
    assert await _probe_strata_slots(mock_llama, "http://127.0.0.1:8087") == []
    mock_llama.get.return_value = MagicMock(
        status_code=200,
        json=lambda: ["bad-slot", {"id": 0, "is_processing": True, "n_ctx": 262144, "n_prompt_tokens": 120}],
    )
    slots = await _probe_strata_slots(mock_llama, "http://127.0.0.1:8087")
    assert len(slots) == 1 and slots[0]["is_processing"] is True
    mock_llama.get.side_effect = RuntimeError("down")
    assert await _probe_strata_slots(mock_llama, "http://127.0.0.1:8087") == []

    assert _format_engine_detail({"service": "strata", "max_context": 262144}) == "strata · 256k ctx"
    assert _format_engine_detail({}, fallback="whisper") == "whisper"
    assert _is_engine_loaded(False, {"loaded": True}) is False
    assert _is_engine_loaded(True, {"loaded": True}) is True
    assert _is_engine_loaded(True, {"loaded": False}) is False
    assert _is_engine_loaded(True, {"status": "ok"}) is True
    assert _is_engine_loaded(True, {"status": "loading model"}) is False
    assert _is_engine_loaded(True, {}) is True

    # Full probe_backend_health + cache hit (stock llama-server {"status": "ok"} on x570 + basalt on gx10)
    mock_llama.get.side_effect = None
    mock_http.get.side_effect = None

    async def fake_llama_get(url: str, timeout: float = 2.0):
        if url.endswith("/slots"):
            return MagicMock(
                status_code=200,
                json=lambda: [{"id": 0, "is_processing": False, "n_ctx": 262144, "n_prompt_tokens": 53}],
            )
        if "8087" in url:
            return MagicMock(status_code=200, json=lambda: {"status": "ok"})
        if "192.168.0.31" in url:
            return MagicMock(status_code=200, json=lambda: {"service": "basalt", "max_context": 262144, "loaded": True})
        return MagicMock(status_code=200, json=lambda: {"status": "ok"})

    async def fake_http_get(url: str, timeout: float = 2.0):
        if "8084" in url:
            return MagicMock(status_code=200, json=lambda: {"engine": "parakeet-tdt"})
        if "8888" in url:
            return MagicMock(status_code=200, json=lambda: {"status": "healthy"})
        return MagicMock(status_code=200, json=MagicMock(side_effect=ValueError("html")))

    mock_llama.get.side_effect = fake_llama_get
    mock_http.get.side_effect = fake_http_get

    endpoints = {
        "x570_llm": "http://127.0.0.1:8087",
        "gx10_llm": "http://192.168.0.31:8080",
        "local_embed": "http://127.0.0.1:8083",
        "local_classifier": "http://127.0.0.1:8086/v1",
        "local_stt": "http://127.0.0.1:8084/v1",
        "freellmapi": "http://127.0.0.1:3015/v1",
        "hindsight": "http://127.0.0.1:8888",
    }
    res1 = await probe_backend_health(lambda: mock_llama, lambda: mock_http, endpoints=endpoints)
    assert res1["x570_llm"]["online"] is True
    assert res1["x570_llm"]["loaded"] is True
    assert res1["x570_llm"]["detail"] == "llama-server · 256k ctx"
    assert len(res1["x570_llm"]["slots"]) == 1
    assert res1["gx10_llm"]["online"] is True
    assert res1["gx10_llm"]["loaded"] is True
    assert res1["gx10_llm"]["port"] == "192.168.0.31:8080"
    assert len(res1["gx10_llm"]["slots"]) == 1
    assert res1["local_stt"]["detail"] == "parakeet-tdt"
    assert res1["freellmapi"]["online"] is True
    assert res1["hindsight"]["detail"] == "healthy"

    # Cached hit
    call_count_before = mock_llama.get.call_count
    res2 = await probe_backend_health(lambda: mock_llama, lambda: mock_http, endpoints=endpoints)
    assert res2 is res1
    assert mock_llama.get.call_count == call_count_before

    groups = build_health_groups(
        core_statuses={"litellm": True, "valkey": True, "langfuse": False},
        backend_health=res1,
        ports={"router": "5000", "litellm": "4000", "valkey": 6379, "langfuse": "3001"},
    )
    assert len(groups) == 3
    assert groups[0]["services"][3]["online"] is False
    assert groups[1]["services"][0]["name"] == "x570-llm"

    # Fallback when backend_health is empty
    groups_empty = build_health_groups(core_statuses={}, backend_health={}, ports={})
    assert groups_empty[1]["services"][0]["online"] is False


def test_resolve_console_links_lan_and_localhost():
    req = MagicMock()
    req.base_url.hostname = "llm-routing.vendeuvre.lan"
    req.url.scheme = "https"

    with patch.dict(
        os.environ, {"PUBLIC_BASE_URL": "https://llm-routing.vendeuvre.lan", "ROUTING_DOMAIN": "vendeuvre.lan"}
    ):
        links = resolve_console_links(
            req, langfuse_url="https://langfuse.vendeuvre.lan", litellm_url="https://litellm.vendeuvre.lan/ui/"
        )
        urls = {item["badge"]: item["url"] for item in links}
        assert urls["HERMES"] == "https://hermes.vendeuvre.lan"
        assert urls["HINDSIGHT"] == "https://hindsight.vendeuvre.lan"
        assert urls["FREELLMAPI"] == "https://freellmapi.vendeuvre.lan"
        assert urls["COROOT"] == "https://coroot.vendeuvre.lan"

    # Localhost fallback + IPv6 formatting
    req_local = MagicMock()
    req_local.base_url.hostname = "::1"
    req_local.url.scheme = "http"
    with patch.dict(
        os.environ, {"PUBLIC_BASE_URL": "", "BASEURL": "", "BASE_URL": "", "ROUTING_DOMAIN": "vendeuvre.lan"}
    ):
        links_local = resolve_console_links(
            req_local, langfuse_url="http://[::1]:3001", litellm_url="http://[::1]:4000/ui"
        )
        urls_local = {item["badge"]: item["url"] for item in links_local}
        assert urls_local["HERMES"] == "http://[::1]:9119"
        assert urls_local["HINDSIGHT"] == "http://[::1]:9999"


@pytest.mark.asyncio
async def test_sticky_qfn_dashboard_snapshot_and_extract_capable_score():
    qfn = StickyQfnRouter()
    release = qfn.acquire("x570")
    await qfn.set_pin(None, "chat", "active-sess", "x570", ttl_seconds=60)
    qfn._local_pins["qfn:pin:chat:expired-sess"] = ("gx10", time.monotonic() - 10.0)
    qfn.mark_transient_failure("gx10")

    snap = qfn.dashboard_snapshot()
    assert snap["enabled"] is True
    by_host = {h["host"]: h for h in snap["hosts"]}
    assert by_host["x570"]["inflight"] == 1
    assert by_host["x570"]["active_pins"] == 1
    assert by_host["x570"]["cooldown_remaining_s"] == 0
    assert by_host["gx10"]["active_pins"] == 0
    assert by_host["gx10"]["cooldown_remaining_s"] > 0
    release()

    assert extract_capable_score({}) is None
    assert extract_capable_score({"a": "not-dict"}) is None
    assert extract_capable_score({"a": {"value": {"type": "other"}}}) is None
    assert extract_capable_score({"a": {"value": {"type": "choice", "data": "bad"}}}) is None
    assert (
        extract_capable_score({"a": {"value": {"type": "choice", "data": {"probabilities": {"efficient": 0.9}}}}})
        is None
    )
    assert (
        extract_capable_score({"a": {"value": {"type": "choice", "data": {"probabilities": {"capable": "bad"}}}}})
        is None
    )
    assert (
        extract_capable_score(
            {
                "tier": {
                    "value": {"type": "choice", "data": {"probabilities": {"capable": 0.78234, "efficient": 0.21766}}}
                }
            }
        )
        == 0.7823
    )


@pytest.mark.asyncio
async def test_main_valkey_switchyard_sync_client_label_and_backfill_activity():
    import router.main as rm

    # _resolve_client_label
    req_named = MagicMock()
    req_named.state.auth_key_alias = "  hermes  "
    assert rm._resolve_client_label(req_named) == "hermes"
    req_anon = MagicMock()
    req_anon.state.auth_key_alias = None
    assert rm._resolve_client_label(req_anon) == "direct"

    # Valkey sync merging switchyard + hydrating recent_decisions/recent_activity
    orig_stats = rm.stats
    try:
        rm.stats = {
            "total_requests": 0,
            "simple_requests": 0,
            "medium_requests": 0,
            "complex_requests": 0,
            "reasoning_requests": 0,
            "advanced_requests": 0,
            "cache_hits": 0,
            "last_triage_decision": "None",
            "avg_triage_latency_ms": 0.0,
            "avg_proxy_latency_ms": 0.0,
            "total_triage_time_ms": 0.0,
            "total_proxy_time_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "tool_tokens": {},
            "routing_paths": {},
            "timeline": [],
            "switchyard": default_switchyard_stats(SWITCHYARD_ROUTES),
            "recent_activity": [],
        }
        valkey_payload = json.dumps(
            {
                "total_requests": 5,
                "switchyard": {
                    "routes": {
                        "route/auto": {"total": 4, "local": 3, "escalated": 1, "lan_only": 1},
                        "bad_route": "ignored",
                        "route/stage-coding": {"total": "bad", "local": 1, "escalated": 0, "lan_only": 0},
                    },
                    "recent_decisions": [{"ts": "12:00:00", "route": "route/auto", "selected_model": "local-llm"}],
                },
                "recent_activity": [{"ts": "12:00:01", "client": "hermes", "generation_id": "gen-abc"}],
            }
        )
        fake_redis = AsyncMock()
        fake_redis.get.side_effect = [valkey_payload, None]
        with patch("router.main.get_redis", return_value=fake_redis):
            await rm.sync_stats_from_valkey()
        assert rm.stats["switchyard"]["routes"]["route/auto"]["total"] == 4
        assert len(rm.stats["switchyard"]["recent_decisions"]) == 1
        assert len(rm.stats["recent_activity"]) == 1

        # Second sync with non-dict routes inside switchyard (covers False branch of isinstance(val_routes, dict))
        fake_redis2 = AsyncMock()
        fake_redis2.get.side_effect = [json.dumps({"switchyard": {"routes": "bad"}}), None]
        with patch("router.main.get_redis", return_value=fake_redis2):
            await rm.sync_stats_from_valkey()

        # OpenRouter generation backfill updates recent_activity in-place and persists stats
        mock_http = AsyncMock()
        mock_http.get.return_value = MagicMock(
            status_code=200,
            json=lambda: {"data": {"model": "meta/muse-ember-1.1", "provider_name": "DeepInfra", "total_cost": 0.0021}},
        )
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test", "OPENROUTER_GENERATION_SETTLE_DELAY_S": "0"}),
            patch("router.main.get_http_client", return_value=mock_http),
            patch("router.main.save_persisted_stats", new_callable=AsyncMock) as mock_save,
            patch("router.main.get_langfuse", return_value=None),
        ):
            await rm._backfill_openrouter_generation_telemetry(
                generation_id="gen-abc",
                model_name="openrouter-auto-code",
                langfuse_trace_id="trace-1",
                session_id="sess-1",
            )
        assert rm.stats["recent_activity"][0]["served_model"] == "meta/muse-ember-1.1"
        assert rm.stats["recent_activity"][0]["cost_usd"] == 0.0021
        mock_save.assert_awaited_once()

        # End-to-end route/auto chat_completions exercising _decision_with_capture -> capable_score
        mock_engine = MagicMock()

        async def fake_decide(route, body, *, headers=None, session_id=None, decision_fn=None):
            assert decision_fn is not None
            await decision_fn({"input": []})
            from router.switchyard_engine import SwitchyardDecision

            return SwitchyardDecision(
                route=route,
                selected_model="openrouter-auto-code",
                algorithm="classifier",
                evidence={},
                lan_only=False,
            )

        mock_engine.decide = fake_decide
        mock_engine.record_session_usage = AsyncMock()
        mock_eval = AsyncMock(
            return_value={
                "answers": {
                    "tier": {
                        "value": {
                            "type": "choice",
                            "data": {"selected": "capable", "probabilities": {"capable": 0.88, "efficient": 0.12}},
                        }
                    }
                }
            }
        )
        mock_proxy_client = AsyncMock()
        mock_proxy_client.post.return_value = MagicMock(
            status_code=200,
            json=lambda: {
                "id": "gen-sw-1",
                "model": "meta/muse-ember-1.1",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "cost": 0.0004},
            },
        )
        req_sw = MagicMock()
        req_sw.headers = {"Authorization": "Bearer test-key"}
        req_sw.state = MagicMock(auth_key_alias="hermes")
        req_sw.json = AsyncMock(
            return_value={
                "model": "route/auto",
                "messages": [{"role": "user", "content": "complex architecture task"}],
            }
        )
        with (
            patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
            patch("router.main._authenticate_client_request", new=AsyncMock()),
            patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
            patch("router.main.save_persisted_stats", new=AsyncMock()),
            patch("router.main.get_switchyard_engine", return_value=mock_engine),
            patch("router.main._evaluate_switchyard_decision", mock_eval),
            patch("router.main.get_http_client", return_value=mock_proxy_client),
            patch("router.main.get_langfuse", return_value=None),
        ):
            resp_sw = await rm.chat_completions(req_sw)
            assert resp_sw.status_code == 200
        assert rm.stats["switchyard"]["recent_decisions"][-1]["capable_score"] == 0.88
        assert rm.stats["recent_activity"][-1]["served_model"] == "meta/muse-ember-1.1"
    finally:
        rm.stats = orig_stats


@pytest.mark.asyncio
async def test_local_pool_usage_db_stats_slots_models_and_gpu_lease_states():
    from router.dashboard_telemetry import (
        _format_context_label,
        _parse_cli_flag,
        _parse_positive_int,
        _probe_models_metadata,
        _probe_x570_props,
        _resolve_backend_state,
        default_local_pool_usage,
        direct_local_host_for_model,
        ensure_local_pool_usage,
        get_local_backend_usage_from_db,
        origin_for_sticky_reason,
        record_local_backend_dispatch,
    )

    # 1. Local pool dispatch origin helpers + corruption recovery
    st: dict = {}
    u = ensure_local_pool_usage(st)
    assert u == default_local_pool_usage()
    corrupt = {"local_pool_usage": {"x570": "bad", "gx10": {"direct": True, "pooled": -1, "overflow": 3}}}
    fixed = ensure_local_pool_usage(corrupt)
    assert fixed["x570"]["direct"] == 0
    assert fixed["gx10"]["direct"] == 0
    assert fixed["gx10"]["pooled"] == 0
    assert fixed["gx10"]["overflow"] == 3

    record_local_backend_dispatch(st, host="invalid", origin="direct")
    record_local_backend_dispatch(st, host="x570", origin="invalid")
    record_local_backend_dispatch(st, host="x570", origin="pooled")
    record_local_backend_dispatch(st, host="gx10", origin="overflow")
    assert st["local_pool_usage"]["x570"]["pooled"] == 1
    assert st["local_pool_usage"]["gx10"]["overflow"] == 1

    assert direct_local_host_for_model("x570-llm") == "x570"
    assert direct_local_host_for_model("gx10-llm-vl") == "gx10"
    assert direct_local_host_for_model("local-llm-vl") == "gx10"
    assert direct_local_host_for_model("openrouter-auto") is None

    assert origin_for_sticky_reason("primary") == "pooled"
    assert origin_for_sticky_reason("pinned") == "pooled"
    assert origin_for_sticky_reason("overflow") == "overflow"
    assert origin_for_sticky_reason("hass_primary") == "hass"
    assert origin_for_sticky_reason("failover_cooldown") == "failover"

    # 2. DB usage stats: missing URL, success + 60s cache + zero calls + unknown host + error/stale + close error
    with patch.dict(os.environ, {"DATABASE_URL": ""}):
        empty_db = await get_local_backend_usage_from_db()
        assert empty_db["available"] is False

    fake_conn = AsyncMock()
    fake_conn.fetch.return_value = [
        {"host": "other", "calls_24h": 5, "calls_7d": 5},
        {
            "host": "x570",
            "calls_24h": 150,
            "errors_24h": 3,
            "prompt_tokens_24h": 1_000_000,
            "completion_tokens_24h": 50_000,
            "cached_tokens_24h": 920_000,
            "avg_latency_ms_24h": 8500.0,
            "calls_7d": 750,
            "errors_7d": 6,
            "prompt_tokens_7d": 5_000_000,
            "completion_tokens_7d": 250_000,
            "cached_tokens_7d": 4_500_000,
            "avg_latency_ms_7d": 9100.0,
        },
        {
            "host": "gx10",
            "calls_24h": 50,
            "errors_24h": 0,
            "prompt_tokens_24h": 500_000,
            "completion_tokens_24h": 25_000,
            "cached_tokens_24h": 450_000,
            "avg_latency_ms_24h": 42000.0,
            "calls_7d": 250,
            "errors_7d": 5,
            "prompt_tokens_7d": 2_000_000,
            "completion_tokens_7d": 100_000,
            "cached_tokens_7d": 1_800_000,
            "avg_latency_ms_7d": 45000.0,
        },
    ]
    with patch("router.dashboard_telemetry.asyncpg.connect", new=AsyncMock(return_value=fake_conn)) as mock_conn:
        db1 = await get_local_backend_usage_from_db("postgresql://test/postgres")
        assert db1["available"] is True
        assert db1["total_calls_24h"] == 200
        assert db1["x570_pct_24h"] == 75.0
        assert db1["gx10_pct_24h"] == 25.0
        assert db1["x570_24h"]["cache_hit_pct"] == 92.0
        assert db1["x570_24h"]["error_rate_pct"] == 2.0
        assert db1["total_calls_7d"] == 1000
        assert mock_conn.await_count == 1

        # Cache hit
        db2 = await get_local_backend_usage_from_db("postgresql://test/postgres")
        assert db2["total_calls_24h"] == 200
        assert mock_conn.await_count == 1

        # Zero-row DB query (covers tot_24h == 0 / tot_7d == 0 branches) + close exception
        fake_conn.fetch.return_value = []
        fake_conn.close.side_effect = RuntimeError("close err")
        db_zero = await get_local_backend_usage_from_db("postgresql://test/postgres", force_refresh=True)
        assert db_zero["available"] is True
        assert db_zero["total_calls_24h"] == 0
        assert db_zero["x570_pct_24h"] == 0.0

    # Failure with warm cache returns stale cache
    with patch("router.dashboard_telemetry.asyncpg.connect", new=AsyncMock(side_effect=RuntimeError("pg down"))):
        db_stale = await get_local_backend_usage_from_db("postgresql://test/postgres", force_refresh=True)
        assert db_stale["available"] is True

    # Failure with empty cache returns unavailable
    reset_telemetry_caches()
    with patch("router.dashboard_telemetry.asyncpg.connect", new=AsyncMock(side_effect=RuntimeError("pg down"))):
        db_fail = await get_local_backend_usage_from_db("postgresql://test/postgres")
        assert db_fail["available"] is False

    # 3. Formatting, CLI flag, positive int, backend state helpers
    assert _parse_cli_flag(["--ctx-size", "1048576", "--parallel"], "--ctx-size") == "1048576"
    assert _parse_cli_flag(["--parallel"], "--parallel") is None
    assert _parse_positive_int(True) is None
    assert _parse_positive_int("bad") is None
    assert _parse_positive_int(0) is None
    assert _parse_positive_int("1048576") == 1048576

    assert _format_context_label(None) == ""
    assert _format_context_label(0) == ""
    assert _format_context_label(1_048_576) == "1M ctx"
    assert _format_context_label(524_288) == "512k ctx"
    assert _format_engine_detail({}, fallback="") == ""
    assert (
        _format_engine_detail({"service": "basalt"}, max_context=1_048_576, kv_format="int8")
        == "basalt · 1M ctx (int8 KV)"
    )

    assert _resolve_backend_state(False, {}, None) == (False, "offline")
    assert _resolve_backend_state(True, {"status": "ok"}, "unloaded") == (False, "unloaded")
    assert _resolve_backend_state(True, {"status": "ok"}, "loading") == (False, "loading")
    assert _resolve_backend_state(True, {"status": "ok"}, "loaded") == (True, "online")
    assert _resolve_backend_state(True, {"loading": True, "loaded": False}, None) == (False, "loading")
    assert _resolve_backend_state(True, {"loaded": False}, None) == (False, "unloaded")
    assert _resolve_backend_state(True, {"status": "ok"}, None) == (True, "online")

    # 4. _probe_strata_slots HTTP 400 -> ?model=... retry + Basalt fields + _probe_models_metadata + _probe_x570_props
    mock_client = AsyncMock()

    async def fake_slots_get(url: str, timeout: float = 2.0):
        if url == "http://127.0.0.1:8087/slots":
            return MagicMock(status_code=400)
        if url == "http://127.0.0.1:8087/slots?model=x570-llm":
            return MagicMock(
                status_code=200,
                json=lambda: [
                    {
                        "id": 0,
                        "is_processing": True,
                        "n_ctx": 1_048_576,
                        "prompt_tokens": 4200,
                        "reused": 3800,
                        "tok_s": 64.44,
                    }
                ],
            )
        return MagicMock(status_code=404)

    mock_client.get.side_effect = fake_slots_get
    retried_slots = await _probe_strata_slots(mock_client, "http://127.0.0.1:8087", model_query="x570-llm")
    assert len(retried_slots) == 1
    assert retried_slots[0]["n_prompt_tokens"] == 4200
    assert retried_slots[0]["n_prompt_tokens_cache"] == 3800
    assert retried_slots[0]["tok_s"] == 64.4

    # _probe_models_metadata edge cases
    mock_client.get.side_effect = None
    mock_client.get.return_value = MagicMock(status_code=503)
    assert await _probe_models_metadata(mock_client, "http://127.0.0.1:8087") == {}
    mock_client.get.return_value = MagicMock(status_code=200, json=lambda: {"data": "not-list"})
    assert await _probe_models_metadata(mock_client, "http://127.0.0.1:8087") == {}
    mock_client.get.return_value = MagicMock(status_code=200, json=lambda: {"data": ["not-dict"]})
    assert await _probe_models_metadata(mock_client, "http://127.0.0.1:8087") == {}
    mock_client.get.return_value = MagicMock(
        status_code=200,
        json=lambda: {
            "data": [
                {"id": "x570-llm", "status": {"value": "unloaded"}},
                {
                    "id": "x570-llm-gpu0",
                    "status": {
                        "value": "loaded",
                        "args": [
                            "--ctx-size",
                            "1048576",
                            "--cache-type-k",
                            "q8_0",
                            "--parallel",
                            "4",
                            "--model",
                            "/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
                        ],
                    },
                },
            ]
        },
    )
    meta_x570 = await _probe_models_metadata(mock_client, "http://127.0.0.1:8087")
    assert meta_x570["model_id"] == "x570-llm-gpu0"
    assert meta_x570["status_value"] == "loaded"
    assert meta_x570["max_context"] == 1_048_576
    assert meta_x570["kv_format"] == "q8_0"
    assert meta_x570["total_slots"] == 4
    assert meta_x570["model_label"] == "Muse-Glimmer-1.5-30B-UD-Q4_K_XL"

    # Non-mapping status + Basalt kv/slots
    mock_client.get.return_value = MagicMock(
        status_code=200,
        json=lambda: {
            "data": [
                {
                    "id": "gx10-llm",
                    "status": "plain",
                    "meta": {"n_ctx": 1_048_576},
                    "basalt": {"kv": "int8", "slots": 8},
                }
            ]
        },
    )
    meta_gx10 = await _probe_models_metadata(mock_client, "http://192.168.0.31:8080")
    assert meta_gx10["kv_format"] == "int8"
    assert meta_gx10["total_slots"] == 8
    assert meta_gx10["status_value"] is None

    # _probe_x570_props error + success
    mock_client.get.return_value = MagicMock(status_code=503)
    assert await _probe_x570_props(mock_client, "http://127.0.0.1:8087", "x570-llm") == {}
    mock_client.get.return_value = MagicMock(
        status_code=200,
        json=lambda: {"model_path": "/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "total_slots": 8},
    )
    props = await _probe_x570_props(mock_client, "http://127.0.0.1:8087", "x570-llm")
    assert props == {"model_label": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL", "total_slots": 8}

    # 5. Full probe_backend_health when x570 is unloaded (RomM GPU lease) and gx10 is loaded at 1M ctx
    reset_telemetry_caches()
    mock_llama = AsyncMock()
    mock_http = AsyncMock()

    async def fake_romm_llama(url: str, timeout: float = 2.0):
        if url == "http://127.0.0.1:8087/health":
            return MagicMock(status_code=200, json=lambda: {"status": "ok"})
        if url == "http://127.0.0.1:8087/v1/models":
            return MagicMock(
                status_code=200, json=lambda: {"data": [{"id": "x570-llm", "status": {"value": "unloaded"}}]}
            )
        if url == "http://192.168.0.31:8080/health":
            return MagicMock(
                status_code=200, json=lambda: {"service": "basalt", "max_context": 1_048_576, "loaded": True}
            )
        if url == "http://192.168.0.31:8080/v1/models":
            return MagicMock(
                status_code=200,
                json=lambda: {
                    "data": [
                        {
                            "id": "gx10-llm",
                            "status": {"value": "loaded"},
                            "context_length": 1_048_576,
                            "basalt": {"kv": "int8", "slots": 8},
                        }
                    ]
                },
            )
        if url == "http://192.168.0.31:8080/slots":
            return MagicMock(
                status_code=200,
                json=lambda: [
                    {"id": 0, "is_processing": True, "n_ctx": 1_048_576, "prompt_tokens": 500, "tok_s": 55.2}
                ],
            )
        return MagicMock(status_code=200, json=lambda: {"status": "ok"})

    mock_llama.get.side_effect = fake_romm_llama
    mock_http.get.return_value = MagicMock(status_code=200, json=lambda: {"status": "ok"})
    endpoints = {
        "x570_llm": "http://127.0.0.1:8087",
        "gx10_llm": "http://192.168.0.31:8080",
        "local_embed": "http://127.0.0.1:8083",
        "local_classifier": "http://127.0.0.1:8086/v1",
        "local_stt": "http://127.0.0.1:8084/v1",
        "freellmapi": "http://127.0.0.1:3015/v1",
        "hindsight": "http://127.0.0.1:8888",
    }
    res_romm = await probe_backend_health(lambda: mock_llama, lambda: mock_http, endpoints=endpoints)
    assert res_romm["x570_llm"]["online"] is False
    assert res_romm["x570_llm"]["loaded"] is False
    assert res_romm["x570_llm"]["status"] == "unloaded"
    assert res_romm["x570_llm"]["live_slots"] == 0
    assert res_romm["x570_llm"]["slots"] == []
    assert res_romm["gx10_llm"]["online"] is True
    assert res_romm["gx10_llm"]["context_label"] == "1M ctx"
    assert res_romm["gx10_llm"]["detail"] == "basalt · 1M ctx (int8 KV)"
    assert res_romm["gx10_llm"]["live_slots"] == 1
    assert res_romm["gx10_llm"]["slots"][0]["tok_s"] == 55.2

    # Verify Jinja partials render cleanly for unloaded/loading/online/opt-in states
    import router.main as rm

    rendered_pool = rm.templates.get_template("partials/local_pool.html").render(
        {
            "data": {
                "local_pool": {
                    "enabled": True,
                    "primary_max_slots": 4,
                    "sticky_ttl_seconds": 1800,
                    "hass_primary": "x570",
                    "db_usage": {
                        "available": True,
                        "total_calls_24h": 100,
                        "total_calls_7d": 500,
                        "x570_pct_24h": 70.0,
                        "gx10_pct_24h": 30.0,
                        "x570_pct_7d": 75.0,
                        "gx10_pct_7d": 25.0,
                    },
                    "hosts": [
                        {
                            "host": "x570",
                            "model": "x570-llm",
                            "model_label": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
                            "detail": "llama-server · 1M ctx (q8_0 KV)",
                            "port": ":8087",
                            "online": False,
                            "status": "unloaded",
                            "inflight": 0,
                            "max_slots": 0,
                            "configured_max_slots": 4,
                            "active_pins": 0,
                            "cooldown_remaining_s": 0,
                            "usage_24h": {"calls": 70, "errors": 1, "error_rate_pct": 1.4},
                            "usage_7d": {"calls": 375, "errors": 2, "error_rate_pct": 0.5},
                            "origins": {"direct": 10, "pooled": 60, "overflow": 0, "failover": 0, "hass": 0},
                            "slots": [],
                        },
                        {
                            "host": "gx10",
                            "model": "gx10-llm",
                            "model_label": "Mistral-5-Nano-95B-A7B-MXFP4",
                            "detail": "basalt · 1M ctx (int8 KV)",
                            "port": "192.168.0.31:8080",
                            "online": True,
                            "status": "online",
                            "inflight": 1,
                            "max_slots": 8,
                            "configured_max_slots": 8,
                            "active_pins": 1,
                            "cooldown_remaining_s": 0,
                            "usage_24h": {"calls": 30, "errors": 0, "error_rate_pct": 0.0},
                            "usage_7d": {"calls": 125, "errors": 0, "error_rate_pct": 0.0},
                            "origins": {"direct": 5, "pooled": 0, "overflow": 15, "failover": 10, "hass": 0},
                            "slots": [
                                {"id": 0, "is_processing": True, "n_prompt_tokens": 2048, "tok_s": 55.2},
                            ],
                        },
                    ],
                    "metrics": {},
                }
            }
        }
    )
    assert "Unloaded (GPU Lease)" in rendered_pool
    assert "Muse-Glimmer-1.5-30B-UD-Q4_K_XL" in rendered_pool
    assert "55.2 tok/s" in rendered_pool
    assert "24h Host Split" in rendered_pool

    rendered_sy = rm.templates.get_template("partials/switchyard_routes.html").render(
        {
            "data": {
                "switchyard": {
                    "routes": [
                        {
                            "route": "route/plan-execute",
                            "total": 0,
                            "local": 0,
                            "escalated": 0,
                            "lan_only": 0,
                            "local_pct": 0.0,
                            "escalated_pct": 0.0,
                        }
                    ],
                    "recent_decisions": [],
                }
            }
        }
    )
    assert "opt-in" in rendered_sy


@pytest.mark.asyncio
async def test_multi_replica_x570_probe_aggregation_and_templates():
    """X570_LLM_REPLICA_URLS probes DP=2 replicas in parallel and aggregates slots, active slots, status, and n_ctx."""
    from router.dashboard_telemetry import _aggregate_x570_replicas, parse_replica_urls

    assert parse_replica_urls(None) == []
    assert parse_replica_urls("   ") == []
    assert parse_replica_urls("http://127.0.0.1:18087/v1/, , http://127.0.0.1:18088/, http://127.0.0.1:18087") == [
        "http://127.0.0.1:18087",
        "http://127.0.0.1:18088",
    ]

    endpoints = {
        "x570_llm": "http://127.0.0.1:8087",
        "gx10_llm": "http://192.168.0.31:8080",
        "local_embed": "http://127.0.0.1:8083",
        "local_classifier": "http://127.0.0.1:8086/v1",
        "local_stt": "http://127.0.0.1:8084/v1",
        "freellmapi": "http://127.0.0.1:3015/v1",
        "hindsight": "http://127.0.0.1:8888",
    }

    def _make_replica_slots(busy_count: int) -> list[dict]:
        return [
            {
                "id": i,
                "is_processing": i < busy_count,
                "n_ctx": 524_288,
                "n_prompt_tokens": 2048 if i < busy_count else 0,
                "tok_s": 88.5 if i < busy_count else None,
            }
            for i in range(4)
        ]

    # Case 1: 2/2 replicas online (4 + 4 = 8 slots, 3 active, 512k/rep -> 1M agg)
    mock_llama = AsyncMock()
    mock_http = AsyncMock()
    mock_http.get.return_value = MagicMock(status_code=200, json=lambda: {"status": "ok"})

    async def fake_dp2_both_up(url: str, timeout: float = 2.0):
        if url in ("http://127.0.0.1:18087/health", "http://127.0.0.1:18088/health"):
            return MagicMock(status_code=200, json=lambda: {"status": "ok"})
        if url in ("http://127.0.0.1:18087/v1/models", "http://127.0.0.1:18088/v1/models"):
            return MagicMock(
                status_code=200,
                json=lambda: {
                    "data": [
                        {
                            "id": "x570-llm",
                            "context_length": 1_048_576,
                            "meta": {"n_ctx": 524_288, "n_ctx_train": 1_048_576},
                            "status": {
                                "value": "loaded",
                                "args": ["--ctx-size", "524288", "--cache-type-k", "q8_0", "--parallel", "4"],
                            },
                        }
                    ]
                },
            )
        if url in ("http://127.0.0.1:18087/slots", "http://127.0.0.1:18088/slots"):
            return MagicMock(status_code=400)
        if url == "http://127.0.0.1:18087/slots?model=x570-llm":
            return MagicMock(status_code=200, json=lambda: _make_replica_slots(1))
        if url == "http://127.0.0.1:18088/slots?model=x570-llm":
            return MagicMock(status_code=200, json=lambda: _make_replica_slots(2))
        if "/props?model=x570-llm" in url:
            return MagicMock(
                status_code=200,
                json=lambda: {"model_path": "/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "total_slots": 4},
            )
        if "192.168.0.31:8080/health" in url:
            return MagicMock(
                status_code=200, json=lambda: {"service": "basalt", "max_context": 1_048_576, "loaded": True}
            )
        if "192.168.0.31:8080/slots" in url:
            return MagicMock(status_code=200, json=lambda: [])
        return MagicMock(status_code=200, json=lambda: {"status": "ok"})

    mock_llama.get.side_effect = fake_dp2_both_up
    with patch.dict(os.environ, {"X570_LLM_REPLICA_URLS": "http://127.0.0.1:18087,http://127.0.0.1:18088"}):
        res_both = await probe_backend_health(
            lambda: mock_llama, lambda: mock_http, endpoints=endpoints, force_refresh=True
        )
    x570 = res_both["x570_llm"]
    assert x570["online"] is True
    assert x570["loaded"] is True
    assert x570["status"] == "online"
    assert x570["port"] == ":8087"
    assert x570["replica_status"] == "2/2 replicas online"
    assert x570["replicas_online"] == 2
    assert x570["replicas_total"] == 2
    assert x570["live_slots"] == 8
    assert x570["active_slots"] == 3
    assert len(x570["slots"]) == 8
    assert x570["slots"][0]["replica"] == 0 and x570["slots"][0]["replica_port"] == ":18087"
    assert x570["slots"][4]["replica"] == 1 and x570["slots"][4]["replica_port"] == ":18088"
    assert x570["max_context"] == 524_288
    assert x570["aggregate_context"] == 1_048_576
    assert x570["context_label"] == "512k/rep · 1M agg"
    assert x570["detail"] == "llama-server · 2/2 replicas online · 512k/rep · 1M agg (q8_0 KV)"

    # Case 2: 1/2 GPU-0 lease fallback (replica 1 down during RomM GPU 1 lease -> 4 live slots, status degraded)
    async def fake_dp2_gpu0_lease(url: str, timeout: float = 2.0):
        if "18088" in url:
            raise RuntimeError("connection refused")
        return await fake_dp2_both_up(url, timeout=timeout)

    mock_llama.get.side_effect = fake_dp2_gpu0_lease
    res_lease = await probe_backend_health(
        lambda: mock_llama,
        lambda: mock_http,
        endpoints=endpoints,
        x570_replica_urls=["http://127.0.0.1:18087", "http://127.0.0.1:18088"],
        force_refresh=True,
    )
    x570_lease = res_lease["x570_llm"]
    assert x570_lease["online"] is True
    assert x570_lease["status"] == "degraded"
    assert x570_lease["replica_status"] == "1/2 GPU-0 lease fallback"
    assert x570_lease["live_slots"] == 4
    assert x570_lease["active_slots"] == 1
    assert x570_lease["max_context"] == 524_288
    assert x570_lease["aggregate_context"] == 524_288
    assert x570_lease["context_label"] == "512k ctx"
    assert x570_lease["replicas"][0]["online"] is True
    assert x570_lease["replicas"][1]["online"] is False
    assert x570_lease["replicas"][1]["status"] == "offline"

    # Case 3: _aggregate_x570_replicas edge states (GPU-1-only online, loading, unloaded, offline, custom engine, no ctx/kv)
    rep_down = {
        "url": "http://127.0.0.1:18087",
        "port": ":18087",
        "online": False,
        "loaded": False,
        "status": "offline",
        "payload": {},
        "model_id": "x570-llm",
        "model_label": None,
        "max_context": None,
        "kv_format": None,
        "slots": [],
        "live_slots": 0,
        "active_slots": 0,
    }
    rep_gpu1_custom = {
        "url": "http://127.0.0.1:18088",
        "port": ":18088",
        "online": True,
        "loaded": True,
        "status": "online",
        "payload": {"service": "llama-dp"},
        "model_id": "x570-llm",
        "model_label": None,
        "max_context": 524_288,
        "kv_format": None,
        "slots": [],
        "live_slots": 4,
        "active_slots": 0,
    }
    agg_gpu1_only = _aggregate_x570_replicas([rep_down, rep_gpu1_custom], gateway_base="http://127.0.0.1:8087")
    assert agg_gpu1_only["status"] == "degraded"
    assert agg_gpu1_only["replica_status"] == "1/2 replicas online"
    assert agg_gpu1_only["detail"] == "llama-dp · 1/2 replicas online · 512k ctx"

    rep_online_no_ctx_no_slots = {
        **rep_gpu1_custom,
        "payload": "not-a-dict",
        "max_context": None,
        "live_slots": None,
    }
    agg_minimal = _aggregate_x570_replicas([rep_online_no_ctx_no_slots], gateway_base="http://127.0.0.1:8087")
    assert agg_minimal["online"] is True
    assert agg_minimal["live_slots"] is None
    assert agg_minimal["context_label"] == ""
    assert agg_minimal["detail"] == "llama-server · 1/1 replicas online"

    agg_loading = _aggregate_x570_replicas(
        [{**rep_down, "status": "loading"}, rep_down], gateway_base="http://127.0.0.1:8087"
    )
    assert agg_loading["online"] is False and agg_loading["status"] == "loading" and agg_loading["live_slots"] == 0
    assert agg_loading["replica_status"] == "0/2 replicas loading"

    agg_unloaded = _aggregate_x570_replicas(
        [{**rep_down, "status": "unloaded"}, rep_down], gateway_base="http://127.0.0.1:8087"
    )
    assert agg_unloaded["online"] is False and agg_unloaded["status"] == "unloaded" and agg_unloaded["live_slots"] == 0
    assert agg_unloaded["replica_status"] == "0/2 replicas unloaded"

    agg_offline = _aggregate_x570_replicas([rep_down, rep_down], gateway_base="http://127.0.0.1:8087")
    assert agg_offline["online"] is False and agg_offline["status"] == "offline" and agg_offline["live_slots"] == 0
    assert agg_offline["replica_status"] == "0/2 replicas offline"

    # Case 4: Verify Jinja templates render degraded DP=2 replica badges & GPU0·0 slot labels
    import router.main as rm

    pool_html = rm.templates.get_template("partials/local_pool.html").render(
        {
            "data": {
                "local_pool": {
                    "enabled": True,
                    "primary_max_slots": 4,
                    "sticky_ttl_seconds": 1800,
                    "hass_primary": "x570",
                    "db_usage": {"available": False},
                    "hosts": [
                        {
                            "host": "x570",
                            "model": "x570-llm",
                            "model_label": x570_lease["model_label"],
                            "detail": x570_lease["detail"],
                            "port": ":8087",
                            "online": True,
                            "status": "degraded",
                            "replica_status": x570_lease["replica_status"],
                            "replicas": x570_lease["replicas"],
                            "inflight": 1,
                            "max_slots": 4,
                            "configured_max_slots": 4,
                            "active_pins": 1,
                            "cooldown_remaining_s": 0,
                            "slots": x570_lease["slots"],
                        }
                    ],
                    "metrics": {},
                }
            }
        }
    )
    assert "1/2 GPU-0 lease fallback" in pool_html
    assert "GPU0 (:18087)" in pool_html
    assert "GPU1 (:18088)" in pool_html
    assert "GPU0·0" in pool_html

    groups_degraded = build_health_groups(
        core_statuses={"litellm": True, "valkey": True, "langfuse": True},
        backend_health=res_lease,
        ports={"router": "5000", "litellm": "4000", "valkey": 6379, "langfuse": "3001"},
    )
    health_html = rm.templates.get_template("partials/health_map.html").render(
        {"data": {"health_groups": groups_degraded}}
    )
    assert "Degraded" in health_html
    assert "1/2 GPU-0 lease fallback" in health_html
