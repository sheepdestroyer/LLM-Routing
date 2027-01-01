import os
import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock

from router import main


@pytest.mark.asyncio
async def test_push_aggregate_scores_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LANGFUSE_EXPORT_AGGREGATE_KPIS", raising=False)
    mock_lf = MagicMock()
    with (
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch("router.main.logger") as mock_logger,
        patch("router.main.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        await main.push_aggregate_scores()
        mock_sleep.assert_not_called()
        mock_lf.create_score.assert_not_called()
        mock_logger.info.assert_called_once()

    monkeypatch.setenv("LANGFUSE_EXPORT_AGGREGATE_KPIS", "false")
    assert main._is_langfuse_aggregate_kpis_enabled() is False
    monkeypatch.setenv("LANGFUSE_EXPORT_AGGREGATE_KPIS", "true")
    assert main._is_langfuse_aggregate_kpis_enabled() is True


@pytest.mark.asyncio
async def test_push_aggregate_scores_success():
    mock_lf = MagicMock()
    mock_lf.create_trace_id.return_value = "trace_123"

    mock_router = MagicMock()
    mock_router.google.tier = 1
    mock_router.vendor.tier = 2

    mock_stats = {
        "total_requests": 100,
        "simple_requests": 20,
        "medium_requests": 30,
        "complex_requests": 40,
        "reasoning_requests": 5,
        "advanced_requests": 5,
        "cache_hits": 10,
        "avg_triage_latency_ms": 150.0,
        "avg_proxy_latency_ms": 800.0,
        "routing_paths": {"google_oauth_direct": 25},
    }

    with (
        patch.dict(os.environ, {"LANGFUSE_EXPORT_AGGREGATE_KPIS": "true"}),
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch("router.main.get_breaker", return_value=mock_router),
        patch.dict("router.main.stats", mock_stats, clear=True),
        patch("router.main.logger") as mock_logger,
        patch("router.main.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        # Make sleep raise CancelledError on second call to break the infinite loop
        mock_sleep.side_effect = [None, asyncio.CancelledError()]

        try:
            await main.push_aggregate_scores()
        except asyncio.CancelledError:
            pass

        assert mock_sleep.call_count == 2
        mock_lf.create_trace_id.assert_not_called()
        mock_lf.start_observation.assert_not_called()

        # Dynamically verify pushed score names, values, and session scoping (no empty noise traces)
        pushed_scores = {kwargs["name"]: kwargs["value"] for _, kwargs in mock_lf.create_score.call_args_list}
        assert all(
            kwargs["session_id"] == "router-aggregate-kpis" and kwargs["data_type"] == "NUMERIC"
            for _, kwargs in mock_lf.create_score.call_args_list
        )
        expected_scores = {
            "simple_ratio_pct": 20.0,
            "medium_ratio_pct": 30.0,
            "complex_ratio_pct": 40.0,
            "reasoning_ratio_pct": 5.0,
            "advanced_ratio_pct": 5.0,
            "cache_hit_rate_pct": 10.0,
            "avg_triage_latency_ms": 150.0,
            "avg_proxy_latency_ms": 800.0,
            "total_requests": 100.0,
            "circuit_breaker_google_tier": 1.0,
            "circuit_breaker_vendor_tier": 2.0,
            "google_oauth_direct_ratio_pct": 25.0,
        }
        assert mock_lf.create_score.call_count == len(expected_scores)
        assert pushed_scores == expected_scores

        mock_lf.flush.assert_called_once()
        mock_logger.info.assert_called_once()


@pytest.mark.asyncio
async def test_push_aggregate_scores_no_langfuse():
    with (
        patch.dict(os.environ, {"LANGFUSE_EXPORT_AGGREGATE_KPIS": "1"}),
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        mock_sleep.side_effect = [None, asyncio.CancelledError()]

        try:
            await main.push_aggregate_scores()
        except asyncio.CancelledError:
            pass

        assert mock_sleep.call_count == 2
        # Should not throw exception and should just continue


@pytest.mark.asyncio
async def test_push_aggregate_scores_zero_requests():
    mock_lf = MagicMock()
    mock_stats = {"total_requests": 0}

    with (
        patch.dict(os.environ, {"LANGFUSE_EXPORT_AGGREGATE_KPIS": "yes"}),
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch.dict("router.main.stats", mock_stats, clear=True),
        patch("router.main.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        mock_sleep.side_effect = [None, asyncio.CancelledError()]

        try:
            await main.push_aggregate_scores()
        except asyncio.CancelledError:
            pass

        assert mock_sleep.call_count == 2
        mock_lf.create_trace_id.assert_not_called()


@pytest.mark.asyncio
async def test_push_aggregate_scores_exception_handling():
    mock_lf = MagicMock()
    mock_lf.create_score.side_effect = Exception("Langfuse error")

    mock_router = MagicMock()

    mock_stats = {
        "total_requests": 100,
        "simple_requests": 20,
        "medium_requests": 30,
        "complex_requests": 40,
        "reasoning_requests": 5,
        "advanced_requests": 5,
        "cache_hits": 10,
        "avg_triage_latency_ms": 150.0,
        "avg_proxy_latency_ms": 800.0,
        "routing_paths": {"google_oauth_direct": 25},
    }

    with (
        patch.dict(os.environ, {"LANGFUSE_EXPORT_AGGREGATE_KPIS": "on"}),
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch("router.main.get_breaker", return_value=mock_router),
        patch.dict("router.main.stats", mock_stats, clear=True),
        patch("router.main.logger") as mock_logger,
        patch("router.main.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        mock_sleep.side_effect = [None, asyncio.CancelledError()]

        try:
            await main.push_aggregate_scores()
        except asyncio.CancelledError:
            pass

        mock_logger.warning.assert_called_once()
        assert "Langfuse error" in mock_logger.warning.call_args[0][0]
