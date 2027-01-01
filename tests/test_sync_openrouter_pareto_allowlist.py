"""Unit tests for scripts/sync_openrouter_pareto_allowlist.py (100% statement + branch coverage)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import sync_openrouter_pareto_allowlist as mod


class _FakeResponse:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _sample_catalog() -> list[dict]:
    return [
        {
            "id": "meta/muse-ember-1.1",
            "context_length": 1048576,
            "pricing": {"prompt": "0.00000007", "completion": "0.00000035", "input_cache_read": "0.000000002"},
        },
        {
            "id": "deepseek/deepseek-v4.1-flash-1214",
            "context_length": 1048576,
            "pricing": {"prompt": "0.000000034", "completion": "0.00000046", "input_cache_read": "0.000000009"},
        },
        {
            "id": "anthropic/claude-haiku-5.5",
            "context_length": 1000000,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000005", "input_cache_read": "0.00000001"},
        },
        {
            "id": "google/gemini-3.8-flash",
            "context_length": 1048576,
            "pricing": {"prompt": "0.000000825", "completion": "0.000004125"},
        },
        {
            "id": "openai/gpt-6.2-sol",
            "context_length": 1050000,
            "pricing": {"prompt": "0.000002", "completion": "0.00001", "input_cache_read": "0.0000001"},
        },
        {
            "id": "anthropic/claude-sonnet-5.5",
            "context_length": 1000000,
            "pricing": {"prompt": "0.000002", "completion": "0.00001", "input_cache_read": "0.0000001"},
        },
        {
            "id": "anthropic/claude-opus-5.5",
            "context_length": 1000000,
            "pricing": {"prompt": "0.000004", "completion": "0.00002"},
        },
        {
            "id": "openrouter/free",
            "context_length": 200000,
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "vendor/free-variant:free",
            "context_length": 200000,
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "bad/no-pricing",
            "context_length": True,
            "pricing": "invalid",
        },
        {
            "id": "bad/neg-price",
            "pricing": {"prompt": "-1", "completion": "0.000001"},
        },
        {
            "id": "",
            "pricing": {"prompt": "0.000001", "completion": "0.000001"},
        },
    ]


def test_price_parsing_and_aaii_loading(tmp_path: Path):
    assert mod._parse_price_per_million(None) is None
    assert mod._parse_price_per_million(True) is None
    assert mod._parse_price_per_million("bad") is None
    assert mod._parse_price_per_million(-0.01) is None
    assert mod._parse_price_per_million(float("inf")) is None
    assert mod._parse_price_per_million("0.000002") == 2.0
    assert mod.compute_blended_usd_per_m(2.0, 10.0) == 4.0
    assert mod._canonicalize_guardrail_model("meta/muse-ember-1.1-20261208") == "meta/muse-ember-1.1"
    assert mod._canonicalize_guardrail_model("perplexity/pplx-decider-v1.3-20261112:free") == (
        "perplexity/pplx-decider-v1.3:free"
    )
    assert mod._canonicalize_model_family("deepseek/deepseek-v4.1-flash-1214") == "deepseek/deepseek-v4.1-flash"
    assert mod._canonicalize_model_family("meta/muse-ember-1.1-20261208") == "meta/muse-ember-1.1"
    assert mod._parse_positive_float_map("not-a-mapping") == {}
    assert mod._parse_csv_list(None) == []
    assert mod._parse_csv_list("a, ,b") == ["a", "b"]
    assert mod._parse_int_thresholds("80, 50, 0, -5, 80") == [50, 80]

    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"no_scores": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="scores"):
        mod.load_static_aaii_scores(bad_file)

    good_file = tmp_path / "scores.json"
    good_file.write_text(
        json.dumps(
            {
                "scores": {
                    "meta/muse-ember-1.1": 41.0,
                    "skip/bool": True,
                    "skip/str": "nan-ish",
                    "skip/zero": 0,
                    "skip/neg": -5,
                    "openai/gpt-6.2-sol": "61.0",
                },
                "index_total_cost_usd": {
                    "meta/muse-ember-1.1": 73.64,
                    "openai/gpt-6.2-sol": 1014.39,
                },
                "cost_per_task_usd": {
                    "meta/muse-ember-1.1": 0.0882,
                },
            }
        ),
        encoding="utf-8",
    )
    assert mod.load_static_aaii_scores(good_file) == {
        "meta/muse-ember-1.1": 41.0,
        "openai/gpt-6.2-sol": 61.0,
    }
    static_metrics = mod.load_static_aa_metrics(good_file)
    assert static_metrics["meta/muse-ember-1.1"] == mod.ArtificialAnalysisMetrics(
        aaii=41.0, index_total_cost_usd=73.64, cost_per_task_usd=0.0882
    )
    assert static_metrics["openai/gpt-6.2-sol"] == mod.ArtificialAnalysisMetrics(
        aaii=61.0, index_total_cost_usd=1014.39, cost_per_task_usd=None
    )


def test_http_helpers_and_paginated_artificial_analysis_refresh():
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": [{"id": "a"}, "skip"]})):
        assert mod.fetch_openrouter_models() == [{"id": "a"}]

    with patch("urllib.request.urlopen", return_value=_FakeResponse(["not-a-dict"])):
        with pytest.raises(ValueError, match="JSON object"):
            mod._http_json("https://example.test/obj")

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": "not-list"})):
        with pytest.raises(ValueError, match="missing 'data' list"):
            mod.fetch_openrouter_models()

    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": 58.5}}) == 58.5
    assert mod._extract_aa_index({"artificial_analysis_intelligence_index": "62.0"}) == 62.0
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": True}}) is None
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": "bad"}}) is None
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": -1}}) is None
    assert mod._extract_aa_index({}) is None
    assert mod._extract_aa_metrics({}) is None
    assert mod._extract_aa_metrics(
        {
            "evaluations": {"artificial_analysis_intelligence_index": 54.0},
            "artificial_analysis_intelligence_index_cost": {
                "total_cost": 1014.39,
                "cost_per_task": {"total_cost": 1.14},
            },
        }
    ) == mod.ArtificialAnalysisMetrics(aaii=54.0, index_total_cost_usd=1014.39, cost_per_task_usd=1.14)
    assert mod._extract_aa_metrics(
        {
            "evaluations": {"artificial_analysis_intelligence_index": 37.0},
            "artificial_analysis_intelligence_index_cost": {"total_cost": 73.64, "cost_per_task": "invalid"},
        }
    ) == mod.ArtificialAnalysisMetrics(aaii=37.0, index_total_cost_usd=73.64, cost_per_task_usd=None)

    # _prefer_aa_metrics tie-breaking (higher AAII wins, else fills missing index cost, else keeps existing)
    m_low = mod.ArtificialAnalysisMetrics(aaii=37.0, index_total_cost_usd=None)
    m_with_cost = mod.ArtificialAnalysisMetrics(aaii=37.0, index_total_cost_usd=73.64)
    m_other = mod.ArtificialAnalysisMetrics(aaii=37.0, index_total_cost_usd=90.0)
    m_high = mod.ArtificialAnalysisMetrics(aaii=40.0, index_total_cost_usd=100.0)
    assert mod._prefer_aa_metrics(None, m_low) == m_low
    assert mod._prefer_aa_metrics(m_low, m_with_cost) == m_with_cost
    assert mod._prefer_aa_metrics(m_with_cost, m_other) == m_with_cost
    assert mod._prefer_aa_metrics(m_with_cost, m_high) == m_high

    page1 = {
        "pagination": {"page": 1, "has_more": True},
        "data": [
            "skip-non-mapping",
            {
                "slug": "muse-ember-1-1",
                "evaluations": {"artificial_analysis_intelligence_index": 42.5},
                "artificial_analysis_intelligence_index_cost": {
                    "total_cost": 73.64,
                    "cost_per_task": {"total_cost": 0.0882},
                },
            },
            {"slug": "openai/gpt-6.2-sol", "artificial_analysis_intelligence_index": 62.0},
            {"slug": "", "artificial_analysis_intelligence_index": 70.0},
            {"slug": "unknown-model", "artificial_analysis_intelligence_index": 50.0},
            {"slug": "muse-ember-1-1", "evaluations": {"artificial_analysis_intelligence_index": None}},
        ],
    }
    page2 = {
        "pagination": {"page": 2, "has_more": False},
        "data": [
            {"slug": "claude-haiku-5-5", "evaluations": {"artificial_analysis_intelligence_index": 44.0}},
        ],
    }
    with patch("urllib.request.urlopen", side_effect=[_FakeResponse(page1), _FakeResponse(page2)]):
        refreshed = mod.fetch_artificial_analysis_scores(
            "aa-key",
            known_model_ids=["meta/muse-ember-1.1", "openai/gpt-6.2-sol", "bad/---"],
            openrouter_models=_sample_catalog(),
        )
        assert refreshed == {
            "meta/muse-ember-1.1": 42.5,
            "openai/gpt-6.2-sol": 62.0,
            "anthropic/claude-haiku-5.5": 44.0,
        }
    with patch("urllib.request.urlopen", side_effect=[_FakeResponse(page1), _FakeResponse(page2)]):
        refreshed_m = mod.fetch_artificial_analysis_metrics(
            "aa-key",
            known_model_ids=["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
            openrouter_models=_sample_catalog(),
        )
        assert refreshed_m["meta/muse-ember-1.1"].index_total_cost_usd == 73.64
        assert refreshed_m["meta/muse-ember-1.1"].cost_per_task_usd == 0.0882

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": "bad"})):
        assert (
            mod.fetch_artificial_analysis_scores(
                "aa-key",
                known_model_ids=["meta/muse-ember-1.1"],
                url="https://aa.test/models?x=1",
                max_pages=1,
            )
            == {}
        )
    with patch("urllib.request.urlopen", return_value=_FakeResponse(page1)):
        assert mod.fetch_artificial_analysis_scores(
            "aa-key",
            known_model_ids=["meta/muse-ember-1.1"],
            max_pages=1,
        ) == {"meta/muse-ember-1.1": 42.5}


def test_pareto_frontier_guardrail_budget_and_email_helpers(tmp_path: Path, monkeypatch):
    scores = {
        "meta/muse-ember-1.1": 41.0,
        "deepseek/deepseek-v4.1-flash-1214": 41.0,
        "anthropic/claude-haiku-5.5": 43.0,
        "google/gemini-3.8-flash": 59.0,
        "openai/gpt-6.2-sol": 61.0,
        "anthropic/claude-sonnet-5.5": 58.0,
        "anthropic/claude-opus-5.5": 65.0,
        "openrouter/free": 50.0,
        "low/score": 25.0,
        "missing/from-catalog": 60.0,
        "bad/no-pricing": 55.0,
        "bad/neg-price": 55.0,
    }
    cands = mod.build_candidates(
        _sample_catalog(),
        scores,
        refreshed_ids={"openai/gpt-6.2-sol"},
        min_aaii=40.0,
        max_blended_usd=5.0,
    )
    frontier = mod.compute_pareto_frontier(cands)
    assert [c.model_id for c in frontier] == [
        "meta/muse-ember-1.1",
        "anthropic/claude-haiku-5.5",
        "google/gemini-3.8-flash",
        "openai/gpt-6.2-sol",
    ]
    assert mod.select_top_k_from_frontier(frontier, 0) == []
    assert [c.model_id for c in mod.select_top_k_from_frontier(frontier, 1)] == ["openai/gpt-6.2-sol"]
    assert [c.model_id for c in mod.select_top_k_from_frontier(frontier, 2)] == [
        "meta/muse-ember-1.1",
        "openai/gpt-6.2-sol",
    ]
    assert [c.model_id for c in mod.select_top_k_from_frontier(frontier, 10)] == [c.model_id for c in frontier]

    # Real-cost upper convex hull eliminates concave models (deepseek-v4.1-flash, gpt-6.1-terra) & caps expensive models (gemini-helium)
    real_catalog = [
        {
            "id": "meta/muse-ember-1.1",
            "context_length": 1048576,
            "pricing": {"prompt": "0.00000007", "completion": "0.00000035", "input_cache_read": "0.000000002"},
        },
        {
            "id": "deepseek/deepseek-v4.1-flash",
            "context_length": 1048576,
            "pricing": {"prompt": "0.00000005", "completion": "0.00000048", "input_cache_read": "0.000000018"},
        },
        {
            "id": "openai/gpt-6.1-terra",
            "context_length": 1050000,
            "pricing": {"prompt": "0.000001", "completion": "0.000005", "input_cache_read": "0.00000005"},
        },
        {
            "id": "openai/gpt-6.2-sol",
            "context_length": 1050000,
            "pricing": {"prompt": "0.000002", "completion": "0.00001", "input_cache_read": "0.0000001"},
        },
        {
            "id": "google/gemini-helium",
            "context_length": 1048576,
            "pricing": {"prompt": "0.0000015", "completion": "0.0000075"},
        },
    ]
    real_metrics = {
        "meta/muse-ember-1.1": mod.ArtificialAnalysisMetrics(37.0, 73.64, 0.0882),
        "deepseek/deepseek-v4.1-flash": mod.ArtificialAnalysisMetrics(38.0, 608.88, 0.97),
        "openai/gpt-6.1-terra": mod.ArtificialAnalysisMetrics(47.0, 932.54, 1.08),
        "openai/gpt-6.2-sol": mod.ArtificialAnalysisMetrics(54.0, 1014.39, 1.14),
        "google/gemini-helium": mod.ArtificialAnalysisMetrics(55.0, 4271.67, 3.80),
    }
    real_cands = mod.build_candidates(
        real_catalog,
        real_metrics,
        refreshed_ids=set(real_metrics),
        min_aaii=36.0,
        max_blended_usd=5.0,
        max_index_cost_usd=1500.0,
    )
    assert "google/gemini-helium" not in [c.model_id for c in real_cands]
    real_frontier = mod.compute_pareto_frontier(real_cands)
    assert [c.model_id for c in real_frontier] == ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"]
    md_real = mod.render_markdown_report(real_cands, real_frontier, real_frontier)
    assert "$73.64" in md_real and "$1,014.39" in md_real and "Index Cost" in md_real and "$/Task" in md_real

    # Guardrail model dedup + idempotency checks
    gm = mod.build_guardrail_allowed_models(
        ["meta/muse-ember-1.1", " "],
        ["meta/muse-ember-1.1-20261208", "openrouter/auto-code"],
    )
    assert gm == ["meta/muse-ember-1.1", "openrouter/auto-code"]
    assert mod.guardrail_needs_update(None, gm) is True
    assert mod.guardrail_needs_update({"allowed_models": None}, gm) is True
    assert mod.guardrail_needs_update({"allowed_models": ["other/x"]}, gm) is True
    cur_g = {
        "allowed_models": ["meta/muse-ember-1.1-20261208", "openrouter/auto-code"],
        "limit_usd": 10.0,
        "reset_interval": "monthly",
    }
    assert mod.guardrail_needs_update(cur_g, gm, desired_limit_usd=10.0, desired_reset_interval="monthly") is False
    assert mod.guardrail_needs_update(cur_g, gm, desired_limit_usd=20.0, desired_reset_interval="monthly") is True
    assert mod.guardrail_needs_update(cur_g, gm, desired_limit_usd=10.0, desired_reset_interval="daily") is True

    # Guardrail GET + PATCH + unavailable-model 400 retry
    assert "langchain/raven-1:free" not in mod.DEFAULT_GUARDRAIL_EXTRA_MODELS
    assert "langchain/raven-1" in mod.DEFAULT_GUARDRAIL_EXTRA_MODELS
    assert mod._parse_invalid_allowed_models('{"error":{"message":"Invalid allowed_models: langchain/raven-1"}}') == {
        "langchain/raven-1"
    }
    assert mod._parse_invalid_allowed_models('{"error":"not-a-dict"}') == set()
    assert mod._parse_invalid_allowed_models("[]") == set()
    assert mod._parse_invalid_allowed_models("not-json-at-all") == set()
    assert mod._parse_invalid_allowed_models("Invalid allowed_models: a/b, c/d") == {"a/b", "c/d"}

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": {"id": "g1", "allowed_models": None}})):
        assert mod.get_guardrail("g1", "mgmt-key") == {"id": "g1", "allowed_models": None}
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"id": "g2", "allowed_models": ["a"]})):
        assert mod.patch_guardrail_allowed_models("g2", ["a"], "mgmt-key") == {"id": "g2", "allowed_models": ["a"]}
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": {"id": "g3", "limit_usd": 10}})):
        assert mod.patch_guardrail_allowed_models("g3", ["b"], "mgmt-key", limit_usd=10.0) == {
            "id": "g3",
            "limit_usd": 10,
        }

    import io
    import urllib.error

    def _http_err(code: int, body: str) -> urllib.error.HTTPError:
        return urllib.error.HTTPError("https://or.test/g", code, "err", {}, io.BytesIO(body.encode("utf-8")))  # type: ignore[arg-type]

    with patch(
        "urllib.request.urlopen",
        side_effect=[
            _http_err(400, '{"error":{"message":"Invalid allowed_models: langchain/raven-1","code":400}}'),
            _FakeResponse({"data": {"id": "g4", "allowed_models": ["langchain/raven-1:free"]}}),
        ],
    ):
        assert mod.patch_guardrail_allowed_models(
            "g4", ["langchain/raven-1:free", "langchain/raven-1"], "mgmt-key"
        ) == {"id": "g4", "allowed_models": ["langchain/raven-1:free"]}

    with patch("urllib.request.urlopen", side_effect=_http_err(500, "boom")):
        with pytest.raises(urllib.error.HTTPError):
            mod.patch_guardrail_allowed_models("g5", ["a"], "mgmt-key")

    with patch(
        "urllib.request.urlopen",
        side_effect=_http_err(400, '{"error":{"message":"Invalid allowed_models: a","code":400}}'),
    ):
        with pytest.raises(urllib.error.HTTPError):
            mod.patch_guardrail_allowed_models("g6", ["a"], "mgmt-key")

    with patch(
        "urllib.request.urlopen",
        side_effect=_http_err(400, '{"error":{"message":"Some other bad request","code":400}}'),
    ):
        with pytest.raises(urllib.error.HTTPError):
            mod.patch_guardrail_allowed_models("g7", ["a", "b"], "mgmt-key")

    # Budget fetch & threshold crossing
    keys_payload = {
        "data": [
            "skip",
            {"name": "prod", "usage_monthly": 8.2, "usage_daily": 1.1},
            {"label": "dev", "usage_monthly": 0.3, "usage_daily": 0.0},
        ]
    }
    with patch("urllib.request.urlopen", return_value=_FakeResponse(keys_payload)):
        bs = mod.fetch_workspace_budget_status("mgmt", limit_usd=10.0, now_utc=datetime(2026, 12, 17, tzinfo=UTC))
    assert bs.month == "2026-12"
    assert bs.monthly_spend_usd == 8.5
    assert bs.pct_used == 85.0
    assert mod.compute_new_budget_alerts(bs, {"month": "2026-12", "notified_thresholds": [50]}, [50, 80, 95]) == [80]
    assert mod.compute_new_budget_alerts(bs, {"month": "2026-11", "notified_thresholds": [50, 80]}, [50, 80]) == [
        50,
        80,
    ]
    bs_unlim = mod.BudgetStatus("2026-12", 1.0, 0.1, None, None, ())
    assert mod.compute_new_budget_alerts(bs_unlim, {}, [50]) == []

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": "bad"})):
        with pytest.raises(ValueError, match="missing 'data' list"):
            mod.fetch_workspace_budget_status("mgmt")

    # write_allowed_models_env idempotency
    env_file = tmp_path / ".env"
    assert mod.write_allowed_models_env(env_file, ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"]) is True
    assert mod.write_allowed_models_env(env_file, ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"]) is False
    env_file.write_text("# comment\nFOO=bar\nOPENROUTER_AUTO_ALLOWED_MODELS=old\n", encoding="utf-8")
    assert mod.write_allowed_models_env(env_file, ["openai/gpt-6.2-sol"]) is True
    assert (
        env_file.read_text(encoding="utf-8")
        == "# comment\nFOO=bar\nOPENROUTER_AUTO_ALLOWED_MODELS=openai/gpt-6.2-sol\n"
    )

    # State load/save
    state_file = tmp_path / "sub" / "state.json"
    assert mod.load_sync_state(state_file) == {}
    mod.save_sync_state(state_file, {"month": "2026-12"})
    assert mod.load_sync_state(state_file) == {"month": "2026-12"}
    state_file.write_text("not-json", encoding="utf-8")
    assert mod.load_sync_state(state_file) == {}
    state_file.write_text('["list"]', encoding="utf-8")
    assert mod.load_sync_state(state_file) == {}

    # Email helper loading & sending
    assert mod._load_alert_smtp_module(tmp_path / "missing.py") is None
    with pytest.raises(RuntimeError, match="alert_smtp helper not found"):
        mod.send_alert_email(subject="s", text_body="b", helper_path=tmp_path / "missing.py")

    fake_helper = tmp_path / "fake_alert_smtp.py"
    fake_helper.write_text(
        "def send_alert(msg, host, port, timeout):\n    return f'{host}:{port}:{msg[\"Subject\"]}'\n"
    )
    monkeypatch.setenv("SMTP_HOST", "smtp.test")
    monkeypatch.setenv("SMTP_PORT", "2525")
    res = mod.send_alert_email(subject="Hello", text_body="Line <1>", helper_path=fake_helper)
    assert res == "smtp.test:2525:Hello"

    # Markdown report with budget + unlimited budget
    md1 = mod.render_markdown_report(cands, frontier, mod.select_top_k_from_frontier(frontier, 2), budget=bs)
    assert "Monthly Spend (2026-12)" in md1 and "85.0%" in md1
    md2 = mod.render_markdown_report(cands, frontier, mod.select_top_k_from_frontier(frontier, 2), budget=bs_unlim)
    assert "unlimited" in md2


def test_cli_main_full_lifecycle_alerts_and_errors(tmp_path: Path, capsys, monkeypatch):
    aaii_file = tmp_path / "aaii.json"
    aaii_file.write_text(
        json.dumps(
            {
                "scores": {
                    "meta/muse-ember-1.1": 41.0,
                    "openai/gpt-6.2-sol": 57.0,
                    "openai/gpt-6.2-sol-1214": 59.0,
                }
            }
        ),
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_MANAGEMENT_KEY=mgmt-123\nARTIFICIAL_ANALYSIS_API_KEY=aa-123\n"
        "OPENROUTER_GUARDRAIL_EXTRA_MODELS=openrouter/auto-code,google/gemini-decision-2\n",
        encoding="utf-8",
    )
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps({"last_selected_models": ["old/model"], "month": "2026-12", "notified_thresholds": []}),
        encoding="utf-8",
    )
    for var in (
        "OPENROUTER_MANAGEMENT_KEY",
        "ARTIFICIAL_ANALYSIS_API_KEY",
        "OPENROUTER_GUARDRAIL_ID",
        "OPENROUTER_GUARDRAIL_EXTRA_MODELS",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Full apply + write-env + reload-cmd + check-budget + notify-email (JSON)
    emailed = []
    reloaded = []
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(
            mod,
            "fetch_artificial_analysis_metrics",
            return_value={
                "openai/gpt-6.2-sol": mod.ArtificialAnalysisMetrics(58.0, 1014.39, 1.14),
            },
        ),
        patch.object(
            mod,
            "get_guardrail",
            return_value={"id": "g1", "name": "Def", "limit_usd": None, "reset_interval": None, "allowed_models": None},
        ),
        patch.object(
            mod,
            "patch_guardrail_allowed_models",
            return_value={
                "id": "g1",
                "name": "Def",
                "limit_usd": 10.0,
                "reset_interval": "monthly",
                "allowed_models": [
                    "meta/muse-ember-1.1",
                    "openai/gpt-6.2-sol",
                    "openrouter/auto-code",
                    "google/gemini-decision-2",
                ],
            },
        ),
        patch.object(
            mod,
            "fetch_workspace_budget_status",
            return_value=mod.BudgetStatus("2026-12", 8.5, 1.0, 10.0, 85.0, ()),
        ),
        patch.object(mod, "send_alert_email", side_effect=lambda **kw: emailed.append(kw) or "ok"),
        patch.object(
            mod.subprocess, "run", side_effect=lambda cmd, **_kw: reloaded.append(cmd) or SimpleNamespace(returncode=0)
        ),
    ):
        rc = mod.main(
            [
                "--apply-guardrail",
                "--guardrail-limit-usd",
                "10",
                "--write-env",
                "--reload-cmd",
                "echo reload",
                "--check-budget",
                "--notify-email",
                "--env-file",
                str(env_file),
                "--aaii-file",
                str(aaii_file),
                "--state-file",
                str(state_file),
                "--json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["applied"] is True
        assert out["env_changed"] is True
        assert out["budget"]["new_alert_thresholds"] == [50, 80]
        assert len(emailed) == 1
        assert reloaded == ["echo reload"]
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["notified_thresholds"] == [50, 80]

    # 2. Second run idempotent: guardrail matches, env unchanged, no new alerts, markdown output, explicit extra-models
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "fetch_artificial_analysis_metrics", side_effect=RuntimeError("aa down")),
        patch.object(
            mod,
            "get_guardrail",
            return_value={
                "id": "g1",
                "name": "Def",
                "limit_usd": 10.0,
                "reset_interval": "monthly",
                "allowed_models": [
                    "meta/muse-ember-1.1-20261208",
                    "openai/gpt-6.2-sol-20261117",
                    "openrouter/auto-code",
                ],
            },
        ),
        patch.object(
            mod,
            "fetch_workspace_budget_status",
            return_value=mod.BudgetStatus("2026-12", 8.5, 1.0, 10.0, 85.0, ()),
        ),
    ):
        rc = mod.main(
            [
                "--apply-guardrail",
                "--guardrail-extra-models",
                "openrouter/auto-code",
                "--write-env",
                "--check-budget",
                "--env-file",
                str(env_file),
                "--aaii-file",
                str(aaii_file),
                "--state-file",
                str(state_file),
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert "Artificial Analysis refresh failed" in captured.err
        assert "DRY-RUN" in captured.out

    # 3. Guardrail inspection failure + dry-run + missing env_file + no keys
    missing_env = tmp_path / "none.env"
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "get_guardrail", side_effect=OSError("net")),
    ):
        monkeypatch.setenv("OPENROUTER_MANAGEMENT_KEY", "mgmt")
        rc = mod.main(["--dry-run", "--env-file", str(missing_env), "--aaii-file", str(aaii_file), "--json"])
        assert rc == 0
        assert "guardrail inspection failed" in capsys.readouterr().err
        monkeypatch.delenv("OPENROUTER_MANAGEMENT_KEY")

    # 4. --apply-guardrail without management key -> exit 2
    with patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()):
        rc = mod.main(["--apply-guardrail", "--env-file", str(missing_env), "--aaii-file", str(aaii_file)])
        assert rc == 2
        assert "OPENROUTER_MANAGEMENT_KEY is required" in capsys.readouterr().err

    # 5. --apply-guardrail with empty frontier -> exit 1
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "get_guardrail", return_value={"id": "g1", "allowed_models": None}),
    ):
        rc = mod.main(
            [
                "--apply-guardrail",
                "--min-aaii",
                "99",
                "--env-file",
                str(env_file),
                "--aaii-file",
                str(aaii_file),
            ]
        )
        assert rc == 1
        assert "refusing to apply empty allowlist" in capsys.readouterr().err

    # 6. Branch coverage: --write-env changed without --reload-cmd, new month budget state without --notify-email, and --notify-email with budget-only alert
    env_file2 = tmp_path / "env2"
    env_file2.write_text("OPENROUTER_MANAGEMENT_KEY=mgmt\n", encoding="utf-8")
    state_file2 = tmp_path / "state2.json"
    state_file2.write_text(
        json.dumps(
            {
                "last_selected_models": ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
                "month": "2026-11",
                "notified_thresholds": [50],
            }
        ),
        encoding="utf-8",
    )
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "get_guardrail", return_value={"id": "g1", "limit_usd": None, "allowed_models": None}),
        patch.object(
            mod,
            "fetch_workspace_budget_status",
            return_value=mod.BudgetStatus("2026-12", 6.0, 0.5, 10.0, 60.0, ()),
        ),
    ):
        rc = mod.main(
            [
                "--write-env",
                "--check-budget",
                "--env-file",
                str(env_file2),
                "--aaii-file",
                str(aaii_file),
                "--state-file",
                str(state_file2),
                "--json",
            ]
        )
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["env_changed"] is True

    # budget-only email (frontier unchanged) + state without budget
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "get_guardrail", return_value={"id": "g1", "limit_usd": 10.0, "allowed_models": None}),
        patch.object(
            mod,
            "fetch_workspace_budget_status",
            return_value=mod.BudgetStatus("2026-12", 6.0, 0.5, 10.0, 60.0, ()),
        ),
        patch.object(mod, "send_alert_email", return_value="ok"),
    ):
        rc = mod.main(
            [
                "--check-budget",
                "--notify-email",
                "--env-file",
                str(env_file2),
                "--aaii-file",
                str(aaii_file),
                "--state-file",
                str(state_file2),
                "--json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert len(out["emailed_reasons"]) == 1

    # write-env without check-budget (budget is None in state write) + frontier-only email
    state_file3 = tmp_path / "state3.json"
    state_file3.write_text(json.dumps({"last_selected_models": ["old/x"]}), encoding="utf-8")
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "send_alert_email", return_value="ok"),
    ):
        rc = mod.main(
            [
                "--write-env",
                "--notify-email",
                "--env-file",
                str(missing_env),
                "--aaii-file",
                str(aaii_file),
                "--state-file",
                str(state_file3),
                "--json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert len(out["emailed_reasons"]) == 1
