"""Unit tests for scripts/sync_openrouter_pareto_allowlist.py (100% statement + branch coverage)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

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
                }
            }
        ),
        encoding="utf-8",
    )
    assert mod.load_static_aaii_scores(good_file) == {
        "meta/muse-ember-1.1": 41.0,
        "openai/gpt-6.2-sol": 61.0,
    }


def test_http_helpers_and_artificial_analysis_refresh():
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": [{"id": "a"}, "skip"]})):
        models = mod.fetch_openrouter_models()
        assert models == [{"id": "a"}]

    with patch("urllib.request.urlopen", return_value=_FakeResponse(["not-a-dict"])):
        with pytest.raises(ValueError, match="JSON object"):
            mod._http_json("https://example.test/obj")

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": "not-list"})):
        with pytest.raises(ValueError, match="missing 'data' list"):
            mod.fetch_openrouter_models()

    # _extract_aa_index coverage
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": 58.5}}) == 58.5
    assert mod._extract_aa_index({"artificial_analysis_intelligence_index": "62.0"}) == 62.0
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": True}}) is None
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": "bad"}}) is None
    assert mod._extract_aa_index({"evaluations": {"artificial_analysis_intelligence_index": -1}}) is None
    assert mod._extract_aa_index({}) is None

    aa_payload = {
        "data": [
            "skip-non-mapping",
            {"slug": "muse-ember-1.1", "evaluations": {"artificial_analysis_intelligence_index": 42.5}},
            {"slug": "openai/gpt-6.2-sol", "artificial_analysis_intelligence_index": 62.0},
            {"slug": "", "artificial_analysis_intelligence_index": 70.0},
            {"slug": "unknown-model", "artificial_analysis_intelligence_index": 50.0},
            {"slug": "muse-ember-1.1", "evaluations": {"artificial_analysis_intelligence_index": None}},
        ]
    }
    with patch("urllib.request.urlopen", return_value=_FakeResponse(aa_payload)):
        refreshed = mod.fetch_artificial_analysis_scores(
            "aa-key",
            known_model_ids=["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
        )
        assert refreshed == {"meta/muse-ember-1.1": 42.5, "openai/gpt-6.2-sol": 62.0}

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": "bad"})):
        assert mod.fetch_artificial_analysis_scores("aa-key", known_model_ids=["meta/muse-ember-1.1"]) == {}


def test_pareto_frontier_selection_and_guardrail_helpers(tmp_path: Path):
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
    cand_ids = [c.model_id for c in cands]
    assert cand_ids == [
        "meta/muse-ember-1.1",
        "deepseek/deepseek-v4.1-flash-1214",
        "anthropic/claude-haiku-5.5",
        "google/gemini-3.8-flash",
        "openai/gpt-6.2-sol",
        "anthropic/claude-sonnet-5.5",
    ]
    assert next(c for c in cands if c.model_id == "openai/gpt-6.2-sol").aaii_source == "artificial_analysis"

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

    # Guardrail GET + PATCH (wrapped and unwrapped responses)
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": {"id": "g1", "allowed_models": None}})):
        assert mod.get_guardrail("g1", "mgmt-key") == {"id": "g1", "allowed_models": None}
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"id": "g2", "allowed_models": ["a"]})):
        assert mod.patch_guardrail_allowed_models("g2", ["a"], "mgmt-key") == {"id": "g2", "allowed_models": ["a"]}
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": {"id": "g3", "allowed_models": ["b"]}})):
        assert mod.patch_guardrail_allowed_models("g3", ["b"], "mgmt-key") == {"id": "g3", "allowed_models": ["b"]}

    # write_allowed_models_env: create new, then replace existing preserving comments/other keys
    env_file = tmp_path / ".env"
    mod.write_allowed_models_env(env_file, ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"])
    assert (
        env_file.read_text(encoding="utf-8")
        == "OPENROUTER_AUTO_ALLOWED_MODELS=meta/muse-ember-1.1,openai/gpt-6.2-sol\n"
    )
    env_file.write_text("# comment\nFOO=bar\nOPENROUTER_AUTO_ALLOWED_MODELS=old\n", encoding="utf-8")
    mod.write_allowed_models_env(env_file, ["openai/gpt-6.2-sol"])
    assert (
        env_file.read_text(encoding="utf-8")
        == "# comment\nFOO=bar\nOPENROUTER_AUTO_ALLOWED_MODELS=openai/gpt-6.2-sol\n"
    )

    # Markdown report rendering
    md = mod.render_markdown_report(
        cands,
        frontier,
        mod.select_top_k_from_frontier(frontier, 2),
        guardrail={"id": "g1", "name": "Default", "limit_usd": None, "reset_interval": None, "allowed_models": None},
        applied=False,
    )
    assert "meta/muse-ember-1.1" in md
    assert "openai/gpt-6.2-sol" in md
    assert "n/a" in md  # google/gemini-3.8-flash has no input_cache_read in sample catalog
    assert "DRY-RUN" in md


def test_cli_main_dry_run_apply_write_env_and_error_paths(tmp_path: Path, capsys, monkeypatch):
    aaii_file = tmp_path / "aaii.json"
    aaii_file.write_text(
        json.dumps(
            {
                "scores": {
                    "meta/muse-ember-1.1": 41.0,
                    "openai/gpt-6.2-sol": 61.0,
                }
            }
        ),
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_MANAGEMENT_KEY=mgmt-secret\nARTIFICIAL_ANALYSIS_API_KEY=aa-secret\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_MANAGEMENT_KEY", raising=False)
    monkeypatch.delenv("ARTIFICIAL_ANALYSIS_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_GUARDRAIL_ID", raising=False)

    # 1) Dry-run with AA refresh success + guardrail inspect success + Markdown output
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "fetch_artificial_analysis_scores", return_value={"openai/gpt-6.2-sol": 62.0}),
        patch.object(mod, "get_guardrail", return_value={"id": "g1", "name": "Default", "allowed_models": None}),
    ):
        rc = mod.main(["--dry-run", "--env-file", str(env_file), "--aaii-file", str(aaii_file)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY-RUN" in out
        assert "mgmt-secret" not in out

    # 2) Dry-run with AA refresh failure + guardrail inspect failure + JSON output
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "fetch_artificial_analysis_scores", side_effect=RuntimeError("aa down")),
        patch.object(mod, "get_guardrail", side_effect=RuntimeError("or down")),
    ):
        rc = mod.main(["--dry-run", "--json", "--env-file", str(env_file), "--aaii-file", str(aaii_file)])
        assert rc == 0
        captured = capsys.readouterr()
        assert "Artificial Analysis refresh failed" in captured.err
        assert "guardrail inspection failed" in captured.err
        data = json.loads(captured.out)
        assert data["recommended_allowed_models"] == ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"]
        assert data["guardrail"] is None
        assert data["applied"] is False

    # 3) --apply-guardrail + --write-env success + JSON output
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "fetch_artificial_analysis_scores", return_value={}),
        patch.object(
            mod,
            "patch_guardrail_allowed_models",
            return_value={
                "id": "g1",
                "name": "Default",
                "limit_usd": 20,
                "reset_interval": "monthly",
                "allowed_models": ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"],
            },
        ) as mock_patch,
    ):
        rc = mod.main(
            [
                "--apply-guardrail",
                "--write-env",
                "--json",
                "--guardrail-id",
                "g1",
                "--env-file",
                str(env_file),
                "--aaii-file",
                str(aaii_file),
            ]
        )
        assert rc == 0
        mock_patch.assert_called_once_with("g1", ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"], "mgmt-secret")
        data = json.loads(capsys.readouterr().out)
        assert data["applied"] is True
        assert data["guardrail"]["allowed_models"] == ["meta/muse-ember-1.1", "openai/gpt-6.2-sol"]
        assert "OPENROUTER_AUTO_ALLOWED_MODELS=meta/muse-ember-1.1,openai/gpt-6.2-sol" in env_file.read_text(
            encoding="utf-8"
        )

    # 4) --apply-guardrail with empty frontier returns 1
    with (
        patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()),
        patch.object(mod, "fetch_artificial_analysis_scores", return_value={}),
    ):
        rc = mod.main(
            [
                "--apply-guardrail",
                "--min-aaii",
                "99.0",
                "--env-file",
                str(env_file),
                "--aaii-file",
                str(aaii_file),
            ]
        )
        assert rc == 1
        assert "empty allowlist" in capsys.readouterr().err

    # 5) Missing env file + --apply-guardrail without OPENROUTER_MANAGEMENT_KEY returns 2
    missing_env = tmp_path / "does-not-exist.env"
    with patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()):
        rc = mod.main(["--apply-guardrail", "--env-file", str(missing_env), "--aaii-file", str(aaii_file)])
        assert rc == 2
        assert "OPENROUTER_MANAGEMENT_KEY" in capsys.readouterr().err

    # 6) Missing env file + dry-run (no management key, no AA key) succeeds cleanly
    with patch.object(mod, "fetch_openrouter_models", return_value=_sample_catalog()):
        rc = mod.main(["--env-file", str(missing_env), "--aaii-file", str(aaii_file)])
        assert rc == 0
        assert "DRY-RUN" in capsys.readouterr().out
