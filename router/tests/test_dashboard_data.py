"""Unit tests for get_dashboard_data() structure and Switchyard/pool/spend/quota aggregation."""

from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_get_dashboard_data_structure():
    from router import main

    backend_probe = {
        "x570_llm": {
            "online": True,
            "port": ":8087",
            "detail": "strata · 256k ctx",
            "slots": [{"id": 0, "is_processing": False, "n_ctx": 262144, "n_prompt_tokens": 53}],
            "loaded": True,
        },
        "gx10_llm": {
            "online": True,
            "port": "192.168.0.31:8080",
            "detail": "basalt · 256k ctx",
            "loaded": True,
        },
        "local_embed": {"online": True, "port": ":8083", "detail": "llama-router"},
        "local_classifier": {"online": True, "port": ":8086", "detail": "system-one"},
        "local_stt": {"online": True, "port": ":8084", "detail": "parakeet-tdt"},
        "freellmapi": {"online": True, "port": ":3015", "detail": "free overflow"},
        "hindsight": {"online": True, "port": ":8888", "detail": "healthy"},
    }
    spend_mock = {
        "available": True,
        "reason": "ok",
        "daily_usd": 0.12,
        "weekly_usd": 1.25,
        "monthly_usd": 3.4,
        "monthly_budget_usd": 15.0,
        "monthly_pct": 22.7,
        "limit_remaining_usd": 11.6,
        "allowed_models": ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
        "stale": False,
    }
    quota_mock = {
        "available": True,
        "used_pct": 4.6,
        "delta_24h_pct": 2.8,
        "reset_at": "2027-01-01T08:00:00+00:00",
        "reset_label": "2027-01-01 08:00 UTC",
        "latest_ts": "2026-12-18T14:02:00+00:00",
        "latest_label": "2026-12-18 14:02 UTC",
        "samples": 15,
    }
    mock_stats_dict = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "avg_triage_latency_ms": 50.0,
        "avg_proxy_latency_ms": 150.0,
        "cache_hits": 5,
        "total_requests": 100,
        "last_triage_decision": "local-llm",
        "switchyard": {
            "routes": {
                "route/auto": {"total": 10, "local": 8, "escalated": 2, "lan_only": 1},
            },
            "recent_decisions": [],
        },
        "recent_activity": [
            {
                "ts": "14:00:00",
                "client": "hermes",
                "requested_model": "route/auto",
                "routed_model": "x570-llm",
                "served_model": "x570-llm",
                "lan_only": False,
                "latency_ms": 210,
                "tokens": 500,
                "cost_usd": 0.0,
                "generation_id": None,
                "status": "ok",
            }
        ],
    }

    with (
        patch("router.main.sync_stats_from_valkey", new_callable=AsyncMock) as mock_sync_stats,
        patch("router.main.sync_cooldowns_from_valkey", new_callable=AsyncMock) as mock_sync,
        patch("router.main.sync_switchyard_config_from_valkey", new_callable=AsyncMock),
        patch("router.main.check_tcp_port", new_callable=AsyncMock, return_value=True) as mock_tcp,
        patch("router.main.check_http_endpoint", new_callable=AsyncMock, return_value=True) as mock_http,
        patch("router.main.probe_backend_health", new_callable=AsyncMock, return_value=backend_probe) as mock_probe,
        patch("router.main.get_openrouter_spend_snapshot", new_callable=AsyncMock, return_value=spend_mock),
        patch("router.main.load_google_ultra_quota", return_value=quota_mock),
        patch("router.main.stats", mock_stats_dict),
    ):
        data = await main.get_dashboard_data()

        assert data["valkey_status"] is True
        assert data["litellm_status"] is True
        assert data["llama_server_status"] is True
        assert data["langfuse_status"] is True
        assert "oauth_status" not in data
        assert "goose_sessions" not in data
        assert "llamacpp" not in data
        assert "best_free_model" not in data
        assert data["p_tokens"] == 1000
        assert data["c_tokens"] == 500
        assert data["t_tokens"] == 1500
        assert data["switchyard"]["total"] == 10
        assert data["switchyard"]["local_pct"] == 80.0
        assert len(data["health_groups"]) == 3
        assert data["local_pool"]["hosts"][0]["online"] is True
        assert len(data["local_pool"]["hosts"][0]["slots"]) == 1
        assert data["openrouter_spend"]["monthly_usd"] == 3.4
        assert data["google_ultra_quota"]["used_pct"] == 4.6
        assert len(data["recent_activity"]) == 1

        assert mock_sync_stats.called
        assert mock_sync.called
        assert mock_tcp.called
        assert mock_http.called
        assert mock_probe.called
