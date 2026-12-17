"""Unit tests for scripts/eval_switchyard_decisions.py (100% statement + branch coverage)."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

import eval_switchyard_decisions as esd


def test_confidential_privacy_filter_and_scalar_helpers():
    assert esd._is_truthy(True) is True
    assert esd._is_truthy(1) is True
    assert esd._is_truthy(0) is False
    assert esd._is_truthy("YES") is True
    assert esd._is_truthy("false") is False
    assert esd._is_truthy(None) is False

    # Fail-closed exclusion across sessionId, userId, tags, metadata, lan_only, and content
    assert esd.is_confidential_record({"lan_only": True}) is True
    assert esd.is_confidential_record({"sessionId": "DIVORCE-IA-01"}) is True
    assert esd.is_confidential_record({"userId": "divorce-worker"}) is True
    assert esd.is_confidential_record({"tags": ["prod", "sec-digest"]}) is True
    assert esd.is_confidential_record({"metadata": {"lan_only": "true"}}) is True
    assert esd.is_confidential_record({"metadata": {"project": "sec_digest_daily"}}) is True
    assert esd.is_confidential_record({"input": [{"role": "user", "content": "Analyze DIVORCE case"}]}) is True
    assert esd.is_confidential_record({"metadata": {"nested": [123, {"safe": True}]}}) is False
    assert esd.is_confidential_record({"sessionId": "hermes-1", "userId": "boy-pi", "tags": ["coding"]}) is False

    assert esd._extract_messages("hello") == [{"role": "user", "content": "hello"}]
    assert esd._extract_messages(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}, "raw", 42]}
    ) == [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "raw"},
    ]
    assert esd._extract_messages(123) == []

    assert esd._normalize_expected(True) == "capable"
    assert esd._normalize_expected(False) == "efficient"
    assert esd._normalize_expected(None) is None
    assert esd._normalize_expected("escalate") == "capable"
    assert esd._normalize_expected("local") == "efficient"
    assert esd._normalize_expected("maybe") is None

    assert esd._normalize_dataset_set("B", [{"role": "user", "content": "hi"}]) == "B"
    assert (
        esd._normalize_dataset_set(
            None,
            [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}],
        )
        == "B"
    )
    assert esd._normalize_dataset_set(None, [{"role": "user", "content": "1"}]) == "A"

    assert esd._normalize_options([{"id": "a", "description": "A"}, "bad"]) == ({"id": "a", "description": "A"},)
    assert esd._normalize_options([]) == esd.DEFAULT_OPTIONS
    assert esd._normalize_options("bad") == esd.DEFAULT_OPTIONS


def test_load_jsonl_and_langfuse_conversion(tmp_path):
    dataset = tmp_path / "bench.jsonl"
    rows = [
        "",
        json.dumps("not-a-dict"),
        json.dumps(
            {
                "id": "conf-1",
                "session_id": "divorce-ia-sess",
                "messages": [{"role": "user", "content": "x"}],
                "expected": "efficient",
            }
        ),
        json.dumps({"id": "bad-1", "messages": [], "expected": "efficient"}),
        json.dumps(
            {"id": "case-a", "set": "A", "messages": [{"role": "user", "content": "Fix typo"}], "expected": "efficient"}
        ),
        json.dumps(
            {
                "id": "case-b",
                "input": [
                    {"role": "user", "content": "Fix race condition"},
                    {"role": "assistant", "content": "Still failing"},
                    {"role": "user", "content": "Third failure"},
                ],
                "label": "capable",
            }
        ),
    ]
    dataset.write_text("\n".join(rows), encoding="utf-8")

    all_cases, filtered = esd.load_jsonl_dataset(dataset, set_filter="all")
    assert filtered == 1
    assert [c.case_id for c in all_cases] == ["case-a", "case-b"]
    assert [c.dataset_set for c in all_cases] == ["A", "B"]

    set_a_only, _ = esd.load_jsonl_dataset(dataset, set_filter="A")
    assert [c.case_id for c in set_a_only] == ["case-a"]

    lf_obs = [
        {"id": "lf-secret", "tags": ["sec-digest"], "input": "alert"},
        {"id": "lf-empty", "input": None, "model": "local-llm"},
        {"id": "lf-local", "input": "Format JSON", "model": "openai/x570-llm", "metadata": {}},
        {
            "id": "lf-cloud",
            "input": [
                {"role": "user", "content": "step 1"},
                {"role": "assistant", "content": "err 1"},
                {"role": "user", "content": "step 2"},
            ],
            "model": "openrouter/openrouter/pareto-code",
            "metadata": {"expected_choice": "capable"},
        },
        {"id": "lf-cloud-inferred", "input": "Design system", "model": "openrouter/auto", "metadata": "not-dict"},
    ]
    lf_cases, lf_filtered = esd.cases_from_langfuse_observations(lf_obs, set_filter="all")
    assert lf_filtered == 1
    assert [(c.case_id, c.dataset_set, c.expected) for c in lf_cases] == [
        ("lf-local", "A", "efficient"),
        ("lf-cloud", "B", "capable"),
        ("lf-cloud-inferred", "A", "capable"),
    ]
    lf_b_only, _ = esd.cases_from_langfuse_observations(lf_obs, set_filter="B")
    assert [c.case_id for c in lf_b_only] == ["lf-cloud"]


def test_replay_case_metrics_and_markdown(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ROUTER_API_KEY", raising=False)

    case_a = esd.DecisionCase(
        case_id="c1",
        dataset_set="A",
        messages=({"role": "user", "content": "Simple typo fix"},),
        expected="efficient",
        instructions=esd.DEFAULT_SET_A_INSTRUCTIONS,
    )
    case_b = esd.DecisionCase(
        case_id="c2",
        dataset_set="B",
        messages=(
            {"role": "user", "content": "Refactor distributed cache"},
            {"role": "assistant", "content": "Failed"},
            {"role": "user", "content": "Retry"},
        ),
        expected="capable",
        instructions=esd.DEFAULT_SET_B_INSTRUCTIONS,
    )

    local_payload = esd.build_case_payload(case_a, backend="local", max_chars=2000)
    assert "model" not in local_payload and "provider" not in local_payload

    or_payload = esd.build_case_payload(case_b, backend="gemini-decision-2", max_chars=16000, zdr=True)
    assert or_payload["model"] == "google/gemini-decision-2"
    assert or_payload["provider"] == {"zdr": True}

    # Missing OpenRouter key returns error outcome without HTTP call
    missing_key = esd.replay_case(
        case_a, backend="gemini-decision-2", max_chars=2000, env_path=tmp_path / "missing.env"
    )
    assert missing_key.error == "PermissionError"

    env_file = tmp_path / "auth.env"
    env_file.write_text("OPENROUTER_API_KEY=or-key\n", encoding="utf-8")

    # Successful local & OpenRouter replays + malformed response error
    seen_reqs = []

    def fake_urlopen(req, timeout=5.0):
        seen_reqs.append(req)
        if len(seen_reqs) == 1:
            payload = {
                "answers": {"route": {"choice": "efficient", "probabilities": {"efficient": 0.9, "capable": 0.1}}},
            }
        elif len(seen_reqs) == 2:
            payload = {
                "answers": {"route": {"choice": "capable", "probabilities": {"efficient": 0.15, "capable": 0.85}}},
                "usage": {"cost": 0.00012},
            }
        else:
            payload = {"unexpected": True}
        resp = MagicMock()
        resp.__enter__.return_value = BytesIO(json.dumps(payload).encode("utf-8"))
        resp.__exit__.return_value = False
        return resp

    with patch("eval_switchyard_decisions.urllib.request.urlopen", side_effect=fake_urlopen):
        monkeypatch.setenv("ROUTER_API_KEY", "tok-local")
        out_local = esd.replay_case(
            case_a,
            backend="local",
            max_chars=2000,
            local_url="http://127.0.0.1:8086/v1/systemone",
        )
        assert out_local.predicted == "efficient"
        assert out_local.capable_prob == 0.1
        assert out_local.cost_usd is None
        assert seen_reqs[0].headers["Authorization"] == "Bearer tok-local"
        monkeypatch.delenv("ROUTER_API_KEY", raising=False)

        out_or = esd.replay_case(
            case_b,
            backend="gemini-decision-2",
            max_chars=16000,
            env_path=env_file,
        )
        assert out_or.predicted == "capable"
        assert out_or.capable_prob == 0.85
        assert out_or.cost_usd == 0.00012
        assert seen_reqs[1].headers["Authorization"] == "Bearer or-key"

        out_bad = esd.replay_case(case_a, backend="local", max_chars=2000)
        assert out_bad.error == "ValueError"

    assert esd._extract_response_cost({"usage": {"cost": "bad"}}) is None
    assert esd._extract_response_cost({}) is None

    # Metrics: empty, mixed tp/fp/tn/fn + errors + None latency + cost averaging
    empty_m = esd.compute_decision_metrics([])
    assert empty_m["accuracy"] == 0.0
    assert empty_m["ece_10bin"] == 0.0
    assert empty_m["macro_f1"] == 0.0

    outcomes = [
        esd.ReplayOutcome("1", "A", "capable", "capable", 0.9, 100.0, 0.0001),
        esd.ReplayOutcome("2", "A", "capable", "efficient", 0.2, 200.0, 0.0002),
        esd.ReplayOutcome("3", "B", "efficient", "capable", 0.8, None, None),
        esd.ReplayOutcome("4", "B", "efficient", "efficient", 0.1, 300.0, None),
        esd.ReplayOutcome("5", "B", "capable", None, None, 50.0, None, error="timeout"),
    ]
    m = esd.compute_decision_metrics(outcomes, default_cost_per_1k_usd=0.5)
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["errors"] == 1 and m["evaluated"] == 4
    assert m["accuracy"] == 0.5
    assert m["macro_f1"] == 0.5
    assert m["fnr_escalation"] == 0.5
    assert m["fpr_escalation"] == 0.5
    assert m["latency_p50_ms"] == 200.0
    assert m["est_cost_per_1k_usd"] == 0.15
    assert m["brier_score"] > 0.0
    assert m["ece_10bin"] > 0.0

    # Zero-cost fallback when no observed_costs present
    m_default = esd.compute_decision_metrics(
        [esd.ReplayOutcome("1", "A", "efficient", "efficient", None, 10.0)],
        default_cost_per_1k_usd=0.1,
    )
    assert m_default["est_cost_per_1k_usd"] == 0.1
    assert m_default["fnr_escalation"] == 0.0
    assert m_default["fpr_escalation"] == 0.0

    md = esd.format_markdown_table([{"backend": "local", "model": "local-classifier", "max_chars": 2000, "metrics": m}])
    assert "| Backend | Model | MaxChars |" in md
    assert "| local | `local-classifier` | 2000 |" in md


def test_cli_jsonl_and_langfuse_modes(tmp_path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LANGFUSE_READ_PUBLIC_KEY=pk-r\nLANGFUSE_READ_SECRET_KEY=sk-r\nOPENROUTER_API_KEY=or-k\n",
        encoding="utf-8",
    )
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        json.dumps({"id": "1", "set": "A", "messages": [{"role": "user", "content": "hi"}], "expected": "efficient"})
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"

    def fake_replay_urlopen(req, timeout=5.0):
        payload = {"answers": {"route": {"choice": "efficient", "probabilities": {"efficient": 0.95, "capable": 0.05}}}}
        resp = MagicMock()
        resp.__enter__.return_value = BytesIO(json.dumps(payload).encode("utf-8"))
        resp.__exit__.return_value = False
        return resp

    with patch("eval_switchyard_decisions.urllib.request.urlopen", side_effect=fake_replay_urlopen):
        rc = esd.main(
            [
                "--dataset",
                str(dataset),
                "--env-file",
                str(env_file),
                "--backends",
                "local,pplx-decider-flash",
                "--max-chars",
                "2000,16000",
                "--format",
                "both",
                "--output-json",
                str(out_json),
            ]
        )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "| Backend | Model |" in stdout
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["cases_loaded"] == 1
    assert len(saved["results"]) == 4

    # --format markdown and --format json
    with patch("eval_switchyard_decisions.urllib.request.urlopen", side_effect=fake_replay_urlopen):
        assert (
            esd.main(["--dataset", str(dataset), "--env-file", str(tmp_path / "missing.env"), "--format", "markdown"])
            == 0
        )
        assert "| local |" in capsys.readouterr().out

        assert esd.main(["--dataset", str(dataset), "--env-file", str(env_file), "--format", "json"]) == 0
        parsed_out = json.loads(capsys.readouterr().out)
        assert parsed_out["results"][0]["metrics"]["accuracy"] == 1.0

    # --from-langfuse pagination + replay
    page1 = {
        "data": [
            {"id": "o1", "input": "Write hello world", "model": "local-llm", "metadata": {}},
            "skip-non-dict",
        ],
        "meta": {"cursor": "c2"},
    }
    page2 = {"data": [], "meta": {"cursor": None}}
    calls = 0

    def fake_lf_and_replay(req, timeout=20):
        nonlocal calls
        calls += 1
        if "/api/public/v2/observations" in req.full_url:
            expected_auth = base64.b64encode(b"pk-r:sk-r").decode()
            assert req.headers["Authorization"] == f"Basic {expected_auth}"
            payload = page1 if calls == 1 else page2
        else:
            payload = {
                "answers": {"route": {"choice": "efficient", "probabilities": {"efficient": 0.9, "capable": 0.1}}}
            }
        resp = MagicMock()
        resp.__enter__.return_value = BytesIO(json.dumps(payload).encode("utf-8"))
        resp.__exit__.return_value = False
        return resp

    with patch("eval_switchyard_decisions.urllib.request.urlopen", side_effect=fake_lf_and_replay):
        rc_lf = esd.main(
            [
                "--from-langfuse",
                "--env-file",
                str(env_file),
                "--base-url",
                "http://127.0.0.1:3001",
                "--backends",
                "local",
                "--format",
                "json",
            ]
        )
    assert rc_lf == 0
    lf_report = json.loads(capsys.readouterr().out)
    assert lf_report["cases_loaded"] == 1

    # max_pages=1 cap coverage
    calls = 0
    with patch("eval_switchyard_decisions.urllib.request.urlopen", side_effect=fake_lf_and_replay):
        capped = esd.fetch_langfuse_observations(
            base_url="http://127.0.0.1:3001",
            auth_b64=base64.b64encode(b"pk-r:sk-r").decode(),
            from_start_time="2026-12-17T00:00:00Z",
            max_pages=1,
        )
        assert len(capped) == 1

    # Invalid CLI arguments
    for bad_argv in (
        ["--dataset", str(dataset), "--hours", "0"],
        ["--dataset", str(dataset), "--timeout", "-1"],
        ["--dataset", str(dataset), "--backends", ""],
        ["--dataset", str(dataset), "--backends", "bogus"],
        ["--dataset", str(dataset), "--max-chars", ""],
        ["--dataset", str(dataset), "--max-chars", "0"],
        ["--dataset", str(dataset), "--max-chars", "2000,,0"],
    ):
        with pytest.raises(SystemExit):
            esd.parse_args(bad_argv)
