"""Tests for scripts/efficiency_scorecard.py (100% statement + branch coverage)."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

import efficiency_scorecard as es


def test_resolve_env_path_and_base_url(tmp_path, monkeypatch):
    explicit = tmp_path / "custom.env"
    assert es.resolve_env_path(explicit) == explicit

    # Repo .env vs fallback ~/prod/LLM-Routing/.env
    fake_script = tmp_path / "scripts" / "efficiency_scorecard.py"
    fake_script.parent.mkdir(parents=True)
    fake_script.touch()
    monkeypatch.setattr(es, "__file__", str(fake_script))
    monkeypatch.setattr(es.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert es.resolve_env_path() == tmp_path / "home" / "prod" / "LLM-Routing" / ".env"

    repo_env = tmp_path / ".env"
    repo_env.write_text("LANGFUSE_WEB_PORT=3011\n", encoding="utf-8")
    assert es.resolve_env_path() == repo_env

    # Base URL resolution order
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.delenv("LANGFUSE_WEB_PORT", raising=False)
    assert es.resolve_base_url(repo_env, "http://custom:9000/") == "http://custom:9000"
    assert es.resolve_base_url(repo_env) == "http://127.0.0.1:3011"

    repo_env.write_text("LANGFUSE_HOST=http://lf.local/\n", encoding="utf-8")
    assert es.resolve_base_url(repo_env) == "http://lf.local"

    monkeypatch.setenv("LANGFUSE_HOST", "http://env-lf:3005/")
    assert es.resolve_base_url(tmp_path / "missing.env") == "http://env-lf:3005"

    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    assert es.resolve_base_url(tmp_path / "missing.env") == "http://127.0.0.1:3001"


def test_is_local_model_and_scalar_helpers():
    assert es.is_local_model(None) is False
    assert es.is_local_model("") is False
    assert es.is_local_model("local-llm") is True
    assert es.is_local_model("openai/x570-llm") is True
    assert es.is_local_model("openai/gx10-llm-hass") is True
    assert es.is_local_model("openrouter/openrouter/auto") is False

    assert es._as_int(True) == 0
    assert es._as_int("bad") == 0
    assert es._as_int(-5) == 0
    assert es._as_int("42") == 42

    assert es._as_float(False) is None
    assert es._as_float("nan") is None
    assert es._as_float("bad") is None
    assert es._as_float("1.5") == 1.5

    assert es._parse_iso_dt(None) is None
    assert es._parse_iso_dt("not-a-date") is None
    assert es._parse_iso_dt("2026-12-03T01:00:00Z").tzinfo is not None
    assert es._parse_iso_dt("2026-12-03T01:00:00").tzinfo is not None


def test_extract_latency_tokens_cost_and_percentiles():
    assert es.extract_latency_ms({"latency": 1.25}) == 1250.0
    assert (
        es.extract_latency_ms(
            {
                "latency": None,
                "startTime": "2026-12-03T01:00:00.000Z",
                "endTime": "2026-12-03T01:00:02.500Z",
            }
        )
        == 2500.0
    )
    assert es.extract_latency_ms({"startTime": "2026-12-03T01:00:00Z"}) is None

    # Langfuse v4.90 OTel format: input excludes cached, output_reasoning_tokens separate
    assert es.extract_token_counts(
        {
            "usageDetails": {
                "input": 84,
                "output": 69,
                "output_reasoning_tokens": 39,
                "cache_read_input_tokens": 13833,
                "total": 14025,
            }
        }
    ) == (13917, 13833, 108)

    # Legacy format where input already includes cached tokens
    assert es.extract_token_counts(
        {
            "usageDetails": {
                "input": 1000,
                "output": 200,
                "cache_read_input_tokens": 800,
                "total": 1200,
            }
        }
    ) == (1000, 800, 200)

    # Fallback without usageDetails dict
    assert es.extract_token_counts({"usageDetails": None, "inputUsage": 10, "outputUsage": 5}) == (10, 0, 5)

    assert es.extract_cost_usd({"totalCost": 0.012}) == 0.012
    assert es.extract_cost_usd({"totalCost": None, "calculatedTotalCost": 0.03}) == 0.03
    assert es.extract_cost_usd({"costDetails": {"total": 0.04}}) == 0.04
    assert es.extract_cost_usd({"costDetails": {"total": "bad"}}) == 0.0
    assert es.extract_cost_usd({"costDetails": "invalid"}) == 0.0

    assert es.percentile_ms([], 50.0) == 0.0
    assert es.percentile_ms([123.456], 95.0) == 123.46
    assert es.percentile_ms([10.0, 20.0, 30.0], 50.0) == 20.0
    assert es.percentile_ms([10.0, 20.0, 30.0, 40.0], 95.0) == 38.5


def test_build_scorecard_and_format_text():
    observations = [
        {
            "id": "1",
            "sessionId": "sess-1",
            "userId": "boy-hermes",
            "model": "openai/x570-llm",
            "level": "DEFAULT",
            "startTime": "2026-12-03T01:00:00Z",
            "endTime": "2026-12-03T01:00:01Z",
            "usageDetails": {"input": 100, "cache_read_input_tokens": 300, "output": 100, "total": 500},
            "totalCost": 0.0,
        },
        {
            "id": "2",
            "sessionId": "sess-2",
            "userId": "boy-pi",
            "model": "openrouter/openrouter/auto",
            "level": "ERROR",
            "latency": 2.0,
            "usageDetails": {"input": 400, "output": 100, "total": 500},
            "totalCost": 0.0025,
        },
        {
            "id": "3",
            "sessionId": None,
            "userId": None,
            "model": None,
            "level": "DEFAULT",
            "usageDetails": {},
        },
    ]
    empty_card = es.build_scorecard([])
    assert empty_card["summary"]["total_calls"] == 0
    assert empty_card["summary"]["error_rate"] == 0.0
    assert empty_card["summary"]["cache_hit_ratio_pct"] == 0.0
    assert empty_card["summary"]["local_token_share_pct"] == 0.0

    card = es.build_scorecard(observations)
    s = card["summary"]
    assert s["total_calls"] == 3
    assert s["error_calls"] == 1
    assert s["error_rate"] == 0.3333
    assert s["error_rate_pct"] == 33.33
    assert s["prompt_tokens"] == 800
    assert s["cached_tokens"] == 300
    assert s["cache_hit_ratio_pct"] == 37.5
    assert s["completion_tokens"] == 200
    assert s["local_tokens"] == 500
    assert s["local_token_share_pct"] == 50.0
    assert s["total_cost_usd"] == 0.0025
    assert s["latency_p50_ms"] == 1500.0
    assert s["latency_p95_ms"] == 1950.0

    assert "sess-1" in card["by_session_id"]
    assert "unknown" in card["by_session_id"]
    assert "boy-hermes" in card["by_user_id"]
    assert "openai/x570-llm" in card["by_model"]

    txt = es.format_text_report(card, hours=24.0)
    assert "LLM-Routing Efficiency Scorecard (last 24h)" in txt
    assert "By Model:" in txt
    assert "By User:" in txt
    assert "By Session:" in txt

    empty_txt = es.format_text_report(empty_card, hours=1.0)
    assert "By Model:" not in empty_txt


def test_fetch_observations_pagination_and_cli(tmp_path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("LANGFUSE_READ_PUBLIC_KEY=pk-read\nLANGFUSE_READ_SECRET_KEY=sk-read\n", encoding="utf-8")

    page1 = {
        "data": [
            {
                "id": "obs-1",
                "sessionId": "s1",
                "userId": "u1",
                "model": "local-llm",
                "level": "DEFAULT",
                "latency": 0.5,
                "usageDetails": {"input": 50, "cache_read_input_tokens": 50, "output": 20, "total": 120},
                "totalCost": 0.0,
            },
            "not-a-dict",
        ],
        "meta": {"cursor": "cur-2"},
    }
    page2 = {
        "data": [
            {
                "id": "obs-2",
                "sessionId": "s1",
                "userId": "u1",
                "model": "local-llm",
                "level": "DEFAULT",
                "latency": 1.5,
                "usageDetails": {"input": 80, "output": 20, "total": 100},
                "totalCost": 0.0,
            }
        ],
        "meta": {"cursor": None},
    }

    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=15):
        seen_urls.append(req.full_url)
        expected_auth = base64.b64encode(b"pk-read:sk-read").decode()
        assert req.headers["Authorization"] == f"Basic {expected_auth}"
        payload = page1 if len(seen_urls) == 1 else page2
        resp = MagicMock()
        resp.__enter__.return_value = BytesIO(json.dumps(payload).encode("utf-8"))
        resp.__exit__.return_value = False
        return resp

    with patch("efficiency_scorecard.urllib.request.urlopen", side_effect=fake_urlopen):
        rc = es.main(
            [
                "--hours",
                "2",
                "--user-id",
                "u1",
                "--session-id",
                "s1",
                "--env-file",
                str(env_file),
                "--base-url",
                "http://127.0.0.1:3011",
                "--json",
            ]
        )
    assert rc == 0
    assert len(seen_urls) == 2
    assert "userId=u1" in seen_urls[0]
    assert "sessionId=s1" in seen_urls[0]
    assert "cursor=cur-2" in seen_urls[1]
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["total_calls"] == 2
    assert out["summary"]["cache_hit_ratio_pct"] == 27.78
    assert out["summary"]["local_token_share_pct"] == 100.0

    # max_pages=1 stops at page cap even when cursor is present
    with patch("efficiency_scorecard.urllib.request.urlopen", side_effect=fake_urlopen):
        seen_urls.clear()
        capped = es.fetch_observations(
            base_url="http://127.0.0.1:3011",
            auth_b64=base64.b64encode(b"pk-read:sk-read").decode(),
            from_start_time="2026-12-03T00:00:00Z",
            max_pages=1,
        )
        assert len(capped) == 1

    with patch("efficiency_scorecard.urllib.request.urlopen", side_effect=fake_urlopen):
        seen_urls.clear()
        rc_txt = es.main(["--env-file", str(env_file), "--base-url", "http://127.0.0.1:3011"])
    assert rc_txt == 0
    assert "LLM-Routing Efficiency Scorecard" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        es.parse_args(["--hours", "0"])
