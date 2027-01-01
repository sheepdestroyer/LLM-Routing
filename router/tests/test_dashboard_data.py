"""Unit tests for get_dashboard_data() structure and Switchyard/pool/spend/quota aggregation."""

from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_get_dashboard_data_structure():
    from router import main

    backend_probe = {
        "x570_llm": {
            "online": True,
            "loaded": True,
            "status": "online",
            "port": ":8087",
            "detail": "llama-server · 1M ctx (q8_0 KV)",
            "model_label": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
            "max_context": 1048576,
            "context_label": "1M ctx",
            "kv_format": "q8_0",
            "slots": [{"id": 0, "is_processing": False, "n_ctx": 1048576, "n_prompt_tokens": 53}],
            "live_slots": 8,
        },
        "gx10_llm": {
            "online": True,
            "loaded": True,
            "status": "online",
            "port": "192.168.0.31:8080",
            "detail": "basalt · 1M ctx (int8 KV)",
            "model_label": "Mistral-5-Nano-95B-A7B-MXFP4",
            "max_context": 1048576,
            "context_label": "1M ctx",
            "kv_format": "int8",
            "slots": [{"id": 0, "is_processing": True, "n_ctx": 1048576, "n_prompt_tokens": 1200, "tok_s": 54.2}],
            "live_slots": 8,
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

    local_db_mock = {
        "available": True,
        "x570_24h": {
            "calls": 80,
            "errors": 1,
            "error_rate_pct": 1.2,
            "prompt_tokens": 100000,
            "completion_tokens": 5000,
            "cached_tokens": 90000,
            "cache_hit_pct": 90.0,
            "avg_latency_ms": 4200.0,
        },
        "gx10_24h": {
            "calls": 20,
            "errors": 0,
            "error_rate_pct": 0.0,
            "prompt_tokens": 40000,
            "completion_tokens": 2000,
            "cached_tokens": 35000,
            "cache_hit_pct": 87.5,
            "avg_latency_ms": 18000.0,
        },
        "x570_7d": {"calls": 400, "errors": 2, "error_rate_pct": 0.5},
        "gx10_7d": {"calls": 100, "errors": 1, "error_rate_pct": 1.0},
        "total_calls_24h": 100,
        "total_calls_7d": 500,
        "x570_pct_24h": 80.0,
        "gx10_pct_24h": 20.0,
        "x570_pct_7d": 80.0,
        "gx10_pct_7d": 20.0,
    }

    with (
        patch("router.main.sync_stats_from_valkey", new_callable=AsyncMock) as mock_sync_stats,
        patch("router.main.sync_cooldowns_from_valkey", new_callable=AsyncMock) as mock_sync,
        patch("router.main.sync_switchyard_config_from_valkey", new_callable=AsyncMock),
        patch("router.main.sync_local_pool_config_from_valkey", new_callable=AsyncMock),
        patch("router.main.check_tcp_port", new_callable=AsyncMock, return_value=True) as mock_tcp,
        patch("router.main.check_http_endpoint", new_callable=AsyncMock, return_value=True) as mock_http,
        patch("router.main.probe_backend_health", new_callable=AsyncMock, return_value=backend_probe) as mock_probe,
        patch("router.main.get_local_backend_usage_from_db", new_callable=AsyncMock, return_value=local_db_mock),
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
        assert data["local_pool"]["hosts"][0]["model_label"] == "Muse-Glimmer-1.5-30B-UD-Q4_K_XL"
        assert data["local_pool"]["hosts"][1]["model_label"] == "Mistral-5-Nano-95B-A7B-MXFP4"
        assert len(data["local_pool"]["hosts"][0]["slots"]) == 1
        assert len(data["local_pool"]["hosts"][1]["slots"]) == 1
        assert data["local_pool"]["db_usage"]["x570_pct_24h"] == 80.0
        assert data["openrouter_spend"]["monthly_usd"] == 3.4
        assert data["google_ultra_quota"]["used_pct"] == 4.6
        assert len(data["recent_activity"]) == 1

        assert mock_sync_stats.called
        assert mock_sync.called
        assert mock_tcp.called
        assert mock_http.called
        assert mock_probe.called
        main.sticky_qfn_router.reset()


@pytest.mark.asyncio
async def test_get_dashboard_data_multi_replica_x570_feeds_sticky_qfn():
    """Multi-replica x570 probe updates StickyQfnRouter replica slots and populates dashboard host fields."""
    from router import main

    backend_probe = {
        "x570_llm": {
            "online": True,
            "loaded": True,
            "status": "degraded",
            "port": ":8087",
            "detail": "llama-server · 1/2 GPU-0 lease fallback · 512k ctx (q8_0 KV)",
            "model_label": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
            "max_context": 524288,
            "aggregate_context": 524288,
            "context_label": "512k ctx",
            "kv_format": "q8_0",
            "slots": [
                {"id": 0, "replica": 0, "replica_port": ":18087", "is_processing": True, "n_ctx": 524288},
                {"id": 1, "replica": 0, "replica_port": ":18087", "is_processing": False, "n_ctx": 524288},
                {"id": 2, "replica": 0, "replica_port": ":18087", "is_processing": False, "n_ctx": 524288},
                {"id": 3, "replica": 0, "replica_port": ":18087", "is_processing": False, "n_ctx": 524288},
            ],
            "live_slots": 4,
            "active_slots": 1,
            "replicas": [
                {"index": 0, "port": ":18087", "online": True, "status": "online", "live_slots": 4, "active_slots": 1},
                {
                    "index": 1,
                    "port": ":18088",
                    "online": False,
                    "status": "offline",
                    "live_slots": 0,
                    "active_slots": 0,
                },
            ],
            "replicas_online": 1,
            "replicas_total": 2,
            "replica_status": "1/2 GPU-0 lease fallback",
        },
        "gx10_llm": {
            "online": True,
            "loaded": True,
            "status": "online",
            "port": "192.168.0.31:8080",
            "detail": "basalt · 1M ctx (int8 KV)",
            "model_label": "Mistral-5-Nano-95B-A7B-MXFP4",
            "max_context": 1048576,
            "aggregate_context": 1048576,
            "context_label": "1M ctx",
            "kv_format": "int8",
            "slots": [],
            "active_slots": 0,
            "replicas": [],
        },
        "local_embed": {"online": True, "port": ":8083", "detail": "llama-router"},
    }
    main.sticky_qfn_router.reset()
    try:
        with (
            patch("router.main.sync_stats_from_valkey", new_callable=AsyncMock),
            patch("router.main.sync_cooldowns_from_valkey", new_callable=AsyncMock),
            patch("router.main.sync_switchyard_config_from_valkey", new_callable=AsyncMock),
            patch("router.main.sync_local_pool_config_from_valkey", new_callable=AsyncMock),
            patch("router.main.check_tcp_port", new_callable=AsyncMock, return_value=True),
            patch("router.main.check_http_endpoint", new_callable=AsyncMock, return_value=True),
            patch("router.main.probe_backend_health", new_callable=AsyncMock, return_value=backend_probe),
            patch(
                "router.main.get_local_backend_usage_from_db", new_callable=AsyncMock, return_value={"available": False}
            ),
            patch(
                "router.main.get_openrouter_spend_snapshot", new_callable=AsyncMock, return_value={"available": False}
            ),
            patch("router.main.load_google_ultra_quota", return_value={"available": False}),
        ):
            data = await main.get_dashboard_data()
        x570_host = data["local_pool"]["hosts"][0]
        assert x570_host["live_slots"] == 4
        assert x570_host["replica_slots"] == [4, 0]
        assert x570_host["active_slots"] == 1
        assert x570_host["aggregate_context"] == 524288
        assert x570_host["replicas_online"] == 1
        assert x570_host["replicas_total"] == 2
        assert x570_host["replica_status"] == "1/2 GPU-0 lease fallback"
        assert main.sticky_qfn_router.get_host_replica_slots("x570") == [4, 0]
        assert main.sticky_qfn_router.get_host_live_slots("x570") == 4
    finally:
        main.sticky_qfn_router.reset()
