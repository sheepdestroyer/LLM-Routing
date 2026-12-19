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
        assert resolve_monthly_budget_usd(datetime(2026, 12, 18, tzinfo=UTC)) == 15.0
        assert resolve_monthly_budget_usd(datetime(2027, 1, 1, tzinfo=UTC)) == 10.0
    with patch.dict(os.environ, {"OPENROUTER_MONTHLY_BUDGET_USD": "0"}):
        assert resolve_monthly_budget_usd(datetime(2027, 2, 1, tzinfo=UTC)) == 10.0
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("OPENROUTER_MONTHLY_BUDGET_USD", None)
        assert resolve_monthly_budget_usd(datetime(2026, 12, 31, tzinfo=UTC)) == 15.0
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
    assert res1["x570_llm"]["detail"] == "llama-server"
    assert len(res1["x570_llm"]["slots"]) == 1
    assert res1["gx10_llm"]["online"] is True
    assert res1["gx10_llm"]["loaded"] is True
    assert res1["gx10_llm"]["port"] == "192.168.0.31:8080"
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
