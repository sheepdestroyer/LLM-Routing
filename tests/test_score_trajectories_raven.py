"""Unit tests for scripts/score_trajectories_raven.py (100% statement + branch coverage)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import score_trajectories_raven as mod


class _FakeResponse:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _sample_raven_response(
    *,
    noul: float = 0.94,
    regret: str = "appropriate",
    deleg: float = 3.8,
    tool: float = 3.9,
    memory: str = "not_applicable",
) -> dict:
    return {
        "model": "langchain/raven-1-20261208",
        "answers": {
            "raven_task_completed": {
                "type": "noul",
                "noul": noul,
                "confidence": 0.91,
                "evidence": [
                    {"text": "All 40 tests passed cleanly.", "score": 0.92},
                    {"text": "All 40 tests passed cleanly.", "score": 0.85},
                    {"text": "X" * 260, "score": 0.70},
                    {"text": "Third lower-priority quote", "score": 0.40},
                ],
            },
            "raven_routing_regret": {
                "type": "choice",
                "choice": regret,
                "confidence": 0.88,
                "probabilities": {
                    "appropriate": 0.88,
                    "under_routed_should_escalate": 0.05,
                    "over_routed_local_suffices": 0.07,
                    "bad_prob": "nan-ish",
                },
                "evidence": [{"text": "models=[local-llm] completed cleanly", "score": 0.81}],
            },
            "raven_delegation_quality": {
                "type": "score",
                "score": deleg,
                "confidence": 0.87,
                "probabilities": {"0": 0.01, "4": 0.9},
                "evidence": [{"text": "Worker handled implementation directly", "score": 0.75}],
            },
            "raven_tool_efficiency": {
                "type": "score",
                "score": tool,
                "confidence": 0.9,
                "probabilities": {"4": 0.92},
                "evidence": [{"text": "Single pytest invocation succeeded", "score": 0.89}],
            },
            "raven_memory_helpfulness": {
                "type": "choice",
                "choice": memory,
                "confidence": 0.95,
                "probabilities": {"not_applicable": 0.95},
                "evidence": [],
            },
        },
        "usage": {"input_tokens": 512, "output_tokens": 0, "cost": 0.0},
    }


def _sample_trace_detail(
    trace_id: str = "tr-1",
    *,
    session_id: str = "sess-1",
    ts: str = "2026-12-17T20:00:00Z",
    user_id: str = "boy-hermes",
    messages: list | None = None,
    output: object = None,
    scores: list | None = None,
) -> dict:
    return {
        "id": trace_id,
        "sessionId": session_id,
        "timestamp": ts,
        "userId": user_id,
        "totalCost": 0.0,
        "scores": scores or [],
        "observations": [
            {
                "id": f"obs-raw-{trace_id}",
                "type": "SPAN",
                "name": "raw_gen_ai_request",
                "startTime": ts,
            },
            {
                "id": f"obs-triage-{trace_id}",
                "type": "SPAN",
                "name": "triage-route/stage-coding",
                "startTime": ts,
                "output": {"route": "coding", "model": "openrouter-auto-code"},
            },
            {
                "id": f"obs-gen-{trace_id}",
                "type": "GENERATION",
                "name": "litellm_request",
                "model": "openrouter-auto-code",
                "level": "DEFAULT",
                "startTime": ts,
                "usageDetails": {"input": 100, "output": 50, "total": 250, "input_cached_tokens": 100},
                "calculatedTotalCost": 0.0012,
                "input": messages
                if messages is not None
                else [
                    {"role": "system", "content": "You are a helpful coding agent."},
                    {"role": "user", "content": "Fix the bug in router.py"},
                ],
                "output": output
                if output is not None
                else {"role": "assistant", "content": "Fixed router.py and verified tests pass."},
            },
        ],
    }


def test_model_auth_base_url_and_http_helpers(monkeypatch):
    # Model auto-switching around 2027-01-01 UTC
    assert mod.resolve_raven_model("auto", now_utc=datetime(2026, 12, 31, 23, 59, tzinfo=UTC)) == (
        "langchain/raven-1:free"
    )
    assert mod.resolve_raven_model("auto", now_utc=datetime(2026, 12, 17, 12, 0)) == "langchain/raven-1:free"
    assert mod.resolve_raven_model("auto", now_utc=datetime(2027, 1, 1, 0, 0, tzinfo=UTC)) == "langchain/raven-1"
    assert mod.resolve_raven_model("custom/raven-test") == "custom/raven-test"

    for key in (
        "LANGFUSE_READ_PUBLIC_KEY",
        "LANGFUSE_READ_SECRET_KEY",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY",
        "LANGFUSE_INIT_PROJECT_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_WEB_PORT",
    ):
        monkeypatch.delenv(key, raising=False)

    # Auth resolution combinations
    with pytest.raises(ValueError, match="read credentials missing"):
        mod.resolve_langfuse_auth({})

    r_only = {"LANGFUSE_READ_PUBLIC_KEY": "pk-r", "LANGFUSE_READ_SECRET_KEY": "sk-r"}
    with pytest.raises(ValueError, match="write credentials missing"):
        mod.resolve_langfuse_auth(r_only, dry_run=False)
    ra, wa = mod.resolve_langfuse_auth(r_only, dry_run=True)
    assert ra and wa is None

    both = {
        **r_only,
        "LANGFUSE_PUBLIC_KEY": "pk-w",
        "LANGFUSE_SECRET_KEY": "sk-w",
    }
    ra2, wa2 = mod.resolve_langfuse_auth(both, dry_run=False)
    assert ra2 != wa2 and wa2 is not None

    init_only = {
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": "pk-i",
        "LANGFUSE_INIT_PROJECT_SECRET_KEY": "sk-i",
    }
    ra3, wa3 = mod.resolve_langfuse_auth(init_only, dry_run=False)
    assert ra3 == wa3

    # Base URL resolution
    assert mod.resolve_langfuse_base_url({}, explicit="http://custom:4000/") == "http://custom:4000"
    assert mod.resolve_langfuse_base_url({"LANGFUSE_HOST": "https://lf.local/"}) == "https://lf.local"
    assert mod.resolve_langfuse_base_url({"LANGFUSE_WEB_PORT": "3002"}) == "http://127.0.0.1:3002"
    assert mod.resolve_langfuse_base_url({}) == "http://127.0.0.1:3001"

    # Helpers: v3 score subject extraction + raw JSON IO parsing
    assert mod._extract_score_trace_id({"subject": {"kind": "trace", "id": "t-subj"}}) == "t-subj"
    assert mod._extract_score_trace_id({"subject": {"kind": "observation", "traceId": "t-obs"}}) == "t-obs"
    assert mod._extract_score_trace_id({"subject": {"kind": "trace"}, "traceId": "t-flat"}) == "t-flat"
    assert mod._extract_score_trace_id({"subject": "not-a-map", "traceId": "t-flat2"}) == "t-flat2"
    assert mod._extract_score_trace_id({"traceId": "t-plain"}) == "t-plain"
    assert mod._extract_score_trace_id({}) == ""
    assert mod._maybe_parse_json_io('{"route": "coding"}') == {"route": "coding"}
    assert mod._maybe_parse_json_io('  [{"role": "user"}]  ') == [{"role": "user"}]
    assert mod._maybe_parse_json_io("plain text") == "plain text"
    assert mod._maybe_parse_json_io("") == ""
    assert mod._maybe_parse_json_io("{bad json") == "{bad json"
    assert mod._maybe_parse_json_io(None) is None
    assert mod._maybe_parse_json_io({"already": "dict"}) == {"already": "dict"}
    assert mod._cursor_from_payload({"meta": {"cursor": "c1"}}) == "c1"
    assert mod._cursor_from_payload({"meta": {"cursor": ""}}) is None
    assert mod._cursor_from_payload({"meta": "not-a-map"}) is None
    assert mod._cursor_from_payload({}) is None

    # HTTP & paginated Langfuse v2 observation fetches (grouped by traceId)
    with patch("urllib.request.urlopen", return_value=_FakeResponse(["bad"])):
        with pytest.raises(ValueError, match="JSON object"):
            mod._http_json("http://lf.test/x")

    obs_page1 = {
        "data": [
            {"traceId": "t1", "sessionId": "s1", "userId": "u1", "startTime": "2026-12-17T12:00:00Z", "name": "child"},
            "skip",
            {"no_trace": True},
            {"traceId": "", "sessionId": "sX"},
            {"traceId": 123},
            {"traceId": "t1", "startTime": "2026-12-17T11:00:00Z"},
            {"traceId": "t1", "startTime": "2026-12-17T13:00:00Z", "sessionId": "s1", "userId": "u1"},
            {"traceId": "t1", "startTime": ""},
            {"traceId": "t1", "startTime": None, "traceName": "root-name", "name": "root-obs"},
            {"traceId": "t1", "sessionId": 0, "userId": "", "startTime": "2026-12-17T14:00:00Z"},
            {"traceId": "t-late", "sessionId": None, "userId": None, "startTime": None},
            {
                "traceId": "t-late",
                "sessionId": "s2",
                "userId": "u2",
                "startTime": "2026-12-17T10:00:00Z",
                "name": "late-root",
                "isRootObservation": True,
            },
            {"traceId": "t-late"},
        ],
        "meta": {"cursor": "cur-2"},
    }
    obs_page2 = {
        "data": [
            {
                "traceId": "t2",
                "sessionId": "s9",
                "userId": "u9",
                "startTime": "2026-12-17T09:00:00Z",
                "traceName": "trace-two",
            },
        ],
        "meta": {},
    }
    seen_urls: list[str] = []

    def _record_pages(url, headers=None, timeout_s=20.0, **kwargs):
        seen_urls.append(url)
        return obs_page1 if len(seen_urls) == 1 else obs_page2

    with patch.object(mod, "_http_json", side_effect=_record_pages):
        got = mod.fetch_recent_traces("http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z")
    assert "v2/observations" in seen_urls[0] and "fromStartTime=2026-12-17T00%3A00%3A00Z" in seen_urls[0]
    assert "fields=core%2Cbasic%2Ctrace_context" in seen_urls[0] and "limit=100" in seen_urls[0]
    assert "cursor=cur-2" in seen_urls[1]
    assert [t["id"] for t in got] == ["t1", "t-late", "t2"]
    assert got[0] == {
        "id": "t1",
        "sessionId": "s1",
        "userId": "u1",
        "timestamp": "2026-12-17T11:00:00Z",
        "name": "root-name",
        "tags": [],
    }
    assert got[1]["timestamp"] == "2026-12-17T10:00:00Z" and got[1]["name"] == "late-root"
    assert got[2]["name"] == "trace-two"

    with patch.object(mod, "_http_json", return_value={"data": []}):
        assert mod.fetch_recent_traces("http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z") == []
    with patch.object(mod, "_http_json", return_value={"data": "not-a-list", "meta": {"cursor": "c"}}):
        assert (
            mod.fetch_recent_traces("http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z", max_pages=1) == []
        )
    with patch.object(mod, "_http_json", return_value=obs_page1):
        got_cap = mod.fetch_recent_traces(
            "http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z", max_pages=1, limit_per_page=9999
        )
        assert [t["id"] for t in got_cap] == ["t1", "t-late"]

    with patch(
        "urllib.request.urlopen",
        side_effect=[
            _FakeResponse(
                {
                    "data": [
                        {"subject": {"kind": "trace", "id": "t1"}},
                        "bad",
                        {},
                        {"subject": {"kind": "observation", "traceId": "t-obs-scoped"}},
                        {"traceId": "t-flat"},
                    ],
                    "meta": {"cursor": "cur-2"},
                }
            ),
            _FakeResponse({"data": [{"subject": {"kind": "trace", "id": "t2"}}], "meta": {}}),
        ],
    ):
        assert mod.fetch_scored_trace_ids("http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z") == {
            "t1",
            "t2",
            "t-obs-scoped",
            "t-flat",
        }

    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": []})):
        assert mod.fetch_scored_trace_ids("http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z") == set()
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"data": "not-a-list", "meta": {"cursor": "c"}})):
        assert (
            mod.fetch_scored_trace_ids("http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z", max_pages=1)
            == set()
        )
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse({"data": [{"subject": {"kind": "trace", "id": "t1"}}], "meta": {"cursor": "cur-2"}}),
    ):
        assert mod.fetch_scored_trace_ids(
            "http://lf.test", "auth", from_timestamp="2026-12-17T00:00:00Z", max_pages=1
        ) == {"t1"}

    detail_obs_page1 = {
        "data": [
            {
                "id": "o-gen",
                "traceId": "t1",
                "sessionId": "s1",
                "userId": "u1",
                "startTime": "2026-12-17T12:00:00Z",
                "endTime": "2026-12-17T12:01:00Z",
                "name": "litellm_request",
                "traceName": "agent-trace",
                "type": "GENERATION",
                "level": "DEFAULT",
                "parentObservationId": "o-root",
                "totalCost": 0.002,
                "input": '[{"role":"user","content":"hi"}]',
                "output": '{"route":"coding"}',
                "metadata": {},
            },
            "bad-item",
            {
                "id": "o-root",
                "traceId": "t1",
                "sessionId": "s1",
                "userId": "u1",
                "startTime": "2026-12-17T11:00:00Z",
                "name": "root-span",
                "type": "SPAN",
                "parentObservationId": None,
                "isRootObservation": True,
                "totalCost": 0.001,
                "input": '{"prompt":"root-in"}',
                "output": "plain-output",
            },
            {
                "id": "o-nocost",
                "traceId": "t1",
                "startTime": 123,
                "name": "helper",
                "parentObservationId": "o-root",
                "totalCost": None,
                "input": None,
                "output": "{bad",
            },
        ],
        "meta": {"cursor": "cur-scores"},
    }
    detail_obs_page2 = {"data": [], "meta": {}}
    detail_scores_page1 = {
        "data": [{"name": "raven_task_completed", "value": 0.9, "subject": {"kind": "trace", "id": "t1"}}],
        "meta": {"cursor": "cur-scores-2"},
    }
    detail_scores_page2 = {"data": "not-a-list", "meta": {"cursor": "cur-scores-3"}}
    detail_payloads = [
        detail_obs_page1,
        detail_obs_page2,
        detail_scores_page1,
        detail_scores_page2,
        {"data": [], "meta": {}},
    ]
    detail_urls: list[str] = []

    def _detail_side_effect(url, headers=None, timeout_s=20.0, **kwargs):
        detail_urls.append(url)
        return detail_payloads[len(detail_urls) - 1]

    with patch.object(mod, "_http_json", side_effect=_detail_side_effect):
        detail = mod.fetch_trace_detail("http://lf.test", "auth", "t1")
    assert "v2/observations" in detail_urls[0] and "traceId=t1" in detail_urls[0]
    assert "cursor=cur-scores" in detail_urls[1]
    assert "/api/public/v3/scores" in detail_urls[2] and "fields=details%2Csubject" in detail_urls[2]
    assert detail["id"] == "t1" and detail["sessionId"] == "s1" and detail["userId"] == "u1"
    assert detail["timestamp"] == "2026-12-17T11:00:00Z"
    assert detail["name"] == "agent-trace"
    assert detail["totalCost"] == 0.003
    assert detail["input"] == {"prompt": "root-in"} and detail["output"] == "plain-output"
    assert len(detail["observations"]) == 3
    assert detail["observations"][0]["input"] == [{"role": "user", "content": "hi"}]
    assert detail["observations"][0]["output"] == {"route": "coding"}
    assert detail["observations"][2]["output"] == "{bad"
    assert detail["scores"] == detail_scores_page1["data"]

    with patch.object(
        mod,
        "_http_json",
        side_effect=[
            {"data": [{"id": "o1", "name": "only-span", "parentObservationId": "p", "totalCost": -5}], "meta": {}},
            {"data": [], "meta": {}},
        ],
    ):
        bare = mod.fetch_trace_detail("http://lf.test", "auth", "t-bare")
    assert bare["sessionId"] is None and bare["userId"] is None and bare["timestamp"] == ""
    assert bare["name"] is None and bare["totalCost"] == 0.0 and bare["input"] is None and bare["output"] is None
    assert len(bare["observations"]) == 1 and bare["scores"] == []

    with patch.object(
        mod,
        "_http_json",
        side_effect=[
            {"data": "not-a-list", "meta": {"cursor": "c1"}},
            {
                "data": [
                    {"name": "s1", "value": 1.0},
                    "not-a-mapping",
                    {"name": "s2", "value": 2.0},
                ],
                "meta": {"cursor": "sc1"},
            },
        ],
    ):
        capped = mod.fetch_trace_detail("http://lf.test", "auth", "t-cap", max_pages=1, scores_max_pages=1)
    assert capped["observations"] == [] and capped["scores"] == [
        {"name": "s1", "value": 1.0},
        {"name": "s2", "value": 2.0},
    ]


def test_grouping_normalization_truncation_and_reconstruction():
    # Group traces by session (newest first, traces oldest first inside session)
    grouped = mod.group_traces_by_session(
        [
            {"id": "", "sessionId": "ignored"},
            {"id": "t2", "sessionId": "s1", "timestamp": "2026-12-17T12:00:00Z"},
            {"id": "t1", "sessionId": "s1", "timestamp": "2026-12-17T11:00:00Z"},
            {"id": "t3", "sessionId": None, "timestamp": "2026-12-17T13:00:00Z"},
        ]
    )
    assert grouped[0][0] == "trace:t3"
    assert grouped[1][0] == "s1"
    assert [t["id"] for t in grouped[1][1]] == ["t1", "t2"]

    # Primitive helpers
    assert mod._as_int(True) == 0
    assert mod._as_int("bad") == 0
    assert mod._as_int(-5) == 0
    assert mod._as_int("42") == 42
    assert mod._as_float(True) is None
    assert mod._as_float("bad") is None
    assert mod._as_float(float("inf")) is None
    assert mod._as_float("1.5") == 1.5

    assert mod._stringify_content(None) == ""
    assert mod._stringify_content(["a", {"text": "b"}, {"k": 1}, 99]) == 'a\nb\n{"k": 1}\n99'
    assert mod._stringify_content({"x": 2}) == '{"x": 2}'
    assert mod._stringify_content(123) == "123"

    # Message & tool call normalization
    ctr = [0]
    pending: list[str] = []
    assert mod._normalize_tool_calls("not-a-list", ctr) == []
    assert mod._normalize_tool_calls(["skip", {"name": "bash", "arguments": {"cmd": "ls"}}], ctr) == [
        {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
    ]

    msgs = mod._normalize_messages(
        [
            "skip-non-dict",
            {"role": "human", "content": "hi"},
            {"role": "ai", "content": ""},  # dropped empty assistant
            {"role": "weird", "content": "mapped-to-user"},
            {"type": "function_call", "name": "read", "arguments": {"path": "a.py"}},
            {"role": "tool", "content": ""},  # pops pending call_2
            {"role": "tool", "content": "orphan"},  # synthesizes call_3
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [{"id": "explicit_1", "function": {"name": "ls", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "explicit_1", "content": "ok"},
            {"role": "tool", "tool_call_id": "untracked_99", "content": "ok2"},
            {"role": "user", "content": ""},  # dropped empty user
        ],
        ctr,
        pending,
    )
    assert msgs[0] == {"role": "user", "content": "hi"}
    assert msgs[1] == {"role": "user", "content": "mapped-to-user"}
    assert msgs[2]["tool_calls"][0]["id"] == "call_2"
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_2", "content": "(empty)"}
    assert msgs[4] == {"role": "tool", "tool_call_id": "call_3", "content": "orphan"}
    assert msgs[6] == {"role": "tool", "tool_call_id": "explicit_1", "content": "ok"}

    # List of function_calls + dict wrappers + plain outputs
    assert mod._normalize_messages(None, ctr, pending) == []
    fc_msgs = mod._normalize_messages([{"type": "function_call", "name": "f", "arguments": {}}], ctr, pending)
    assert fc_msgs[0]["role"] == "assistant" and len(fc_msgs[0]["tool_calls"]) == 1
    assert mod._normalize_messages({"messages": [{"role": "user", "content": "nested"}]}, ctr, pending) == [
        {"role": "user", "content": "nested"}
    ]
    assert mod._normalize_messages({"role": "assistant", "content": "single"}, ctr, pending) == [
        {"role": "assistant", "content": "single"}
    ]
    assert mod._normalize_messages({"role": "assistant", "content": ""}, ctr, pending) == []
    assert mod._normalize_messages({"plain": "dict"}, ctr, pending) == [
        {"role": "user", "content": '{"plain": "dict"}'}
    ]
    assert mod._normalize_messages("plain text", ctr, pending) == [{"role": "user", "content": "plain text"}]
    assert mod._normalize_messages("   ", ctr, pending) == []

    assert mod._extract_output_messages(None, ctr, pending) == []
    assert mod._extract_output_messages("done", ctr, pending) == [{"role": "assistant", "content": "done"}]
    assert mod._extract_output_messages({"role": "assistant", "content": "ok"}, ctr, pending) == [
        {"role": "assistant", "content": "ok"}
    ]
    assert mod._first_user_fingerprint([{"role": "system", "content": "s"}]) is None

    # Truncation: under budget, pass 1 (per-msg + tool_calls), pass 2 (with/without user & ultra-tight head)
    short = [{"role": "system", "content": "meta"}, {"role": "user", "content": "hello"}]
    assert mod.truncate_trajectory_messages(short, max_chars=5000) == short
    assert mod._clip_middle("short", 100) == "short"

    pass1 = [
        {"role": "system", "content": "meta"},
        {"role": "user", "content": "A" * 2500},
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "B" * 2500}},
                {"id": "c2", "type": "function", "function": {"name": "ls", "arguments": "{}"}},
            ],
        },
    ]
    t1 = mod.truncate_trajectory_messages(pass1, max_chars=2500)
    assert "[truncated" in t1[1]["content"]
    assert "[truncated" in t1[2]["tool_calls"][0]["function"]["arguments"]

    pass2 = [
        {"role": "system", "content": "S" * 300},
        {"role": "user", "content": "U" * 300},
        *[{"role": "assistant", "content": f"turn {i} " + ("Z" * 300)} for i in range(15)],
    ]
    t2 = mod.truncate_trajectory_messages(pass2, max_chars=2000)
    assert any("omitted for max_chars budget" in str(m.get("content")) for m in t2)
    assert len(t2) >= 4

    pass2_no_user = [
        {"role": "system", "content": "S" * 2100},
        *[{"role": "assistant", "content": f"a {i} " + ("Y" * 200)} for i in range(3)],
    ]
    t2_nu = mod.truncate_trajectory_messages(pass2_no_user, max_chars=2000)
    assert len(t2_nu[0]["content"]) < 2100

    # Pass 2 where remaining is empty (single oversized system message) -> hits len(tail) == len(remaining)
    t2_single = mod.truncate_trajectory_messages([{"role": "system", "content": "S" * 2200}], max_chars=2000)
    assert len(t2_single) == 1 and len(t2_single[0]["content"]) < 2200

    # trace_has_score
    assert mod.trace_has_score({"scores": None}) is False
    assert mod.trace_has_score({"scores": [{"name": "other"}]}) is False
    assert mod.trace_has_score({"scores": [{"name": "raven_task_completed"}]}) is True

    # Full multi-trace reconstruction: cumulative history replacement, billed score cost, ERROR level, fallback & empty
    tr1 = _sample_trace_detail("t1", ts="2026-12-17T20:00:00Z")
    tr1["scores"] = [{"name": "openrouter_billed_cost_usd", "value": 0.005}]
    tr2 = _sample_trace_detail(
        "t2",
        ts="2026-12-17T20:01:00Z",
        messages=[
            {"role": "system", "content": "You are a helpful coding agent."},
            {"role": "user", "content": "Fix the bug in router.py"},
            {"role": "assistant", "content": "Inspecting"},
            {"role": "tool", "tool_call_id": "c1", "content": "diff"},
        ],
        output={"role": "assistant", "content": "All done!"},
    )
    # Add an error span + non-triage span + total==in+out generation + empty generation
    tr2["observations"].extend(
        [
            {"id": "err1", "type": "SPAN", "name": "tool-err", "level": "ERROR", "startTime": "2026-12-17T20:01:01Z"},
            {
                "id": "triage-empty",
                "type": "SPAN",
                "name": "triage-plain",
                "output": "plain-str",
                "startTime": "2026-12-17T20:01:02Z",
            },
            {
                "id": "triage-dict-empty",
                "type": "SPAN",
                "name": "triage-nodata",
                "output": {"other": 1},
                "startTime": "2026-12-17T20:01:02.5Z",
            },
            {
                "id": "gen-empty",
                "type": "GENERATION",
                "name": "litellm_request",
                "model": None,
                "startTime": "2026-12-17T20:01:03Z",
                "usageDetails": {"input": 100, "output": 50, "total": 150, "cached_tokens": 40},
                "input": None,
                "output": None,
            },
            {
                "id": "gen-local",
                "type": "GENERATION",
                "name": "litellm_request",
                "model": "local-llm",
                "startTime": "2026-12-17T20:01:04Z",
                "usageDetails": {},
                "input": None,
                "output": None,
            },
        ]
    )
    # Third trace with no generation observations -> falls back to trace.input / trace.output
    tr3 = {
        "id": "t3",
        "sessionId": "sess-1",
        "timestamp": "2026-12-17T20:02:00Z",
        "userId": "boy-hermes",
        "input": "Final check",
        "output": "Verified",
        "observations": [],
        "scores": [{"name": "other_score", "value": 1.0}, {"name": "openrouter_billed_cost_usd", "value": 0.0}],
    }
    telem, traj = mod.reconstruct_session_trajectory("sess-1", [tr2, tr1, tr3])
    assert telem.representative_trace_id == "t3"
    assert telem.error_count == 1
    assert telem.total_cost_usd == round(0.005 + 0.0012, 6)
    assert "openrouter-auto-code" in telem.models and "local-llm" in telem.models
    assert "coding" in telem.routes
    assert traj[0]["role"] == "system" and "Session telemetry summary" in traj[0]["content"]
    assert any(m.get("content") == "All done!" for m in traj)
    assert any(m.get("content") == "Verified" for m in traj)

    # Completely empty trace produces synthetic user message
    empty_telem, empty_traj = mod.reconstruct_session_trajectory(
        "sess-empty",
        [{"id": "te", "timestamp": "2026-12-17T20:00:00Z", "observations": []}],
    )
    assert empty_telem.prompt_tokens == 0 and empty_telem.cache_hit_pct == 0.0
    assert empty_traj[-1]["role"] == "user" and "Empty trajectory" in empty_traj[-1]["content"]

    # Raw v2 observation payloads (JSON-string input/output) parse identically
    raw_detail = _sample_trace_detail("t-raw")
    for obs in raw_detail["observations"]:
        if isinstance(obs.get("input"), list):
            obs["input"] = json.dumps(obs["input"])
        if isinstance(obs.get("output"), (dict, list)):
            obs["output"] = json.dumps(obs["output"])
    raw_telem, raw_traj = mod.reconstruct_session_trajectory("sess-1", [raw_detail])
    assert "coding" in raw_telem.routes and "openrouter-auto-code" in raw_telem.models
    assert any(m.get("content") == "Fix the bug in router.py" for m in raw_traj)
    assert any(m.get("content") == "Fixed router.py and verified tests pass." for m in raw_traj)

    # Raw JSON-string trace-level input/output fallback
    fallback_detail = {
        "id": "t-fb",
        "timestamp": "2026-12-17T21:00:00Z",
        "input": '[{"role":"user","content":"fallback-q"}]',
        "output": '[{"role":"assistant","content":"fallback-a"}]',
        "observations": [],
    }
    _fb_telem, fb_traj = mod.reconstruct_session_trajectory("sess-fb", [fallback_detail])
    assert any(m.get("content") == "fallback-q" for m in fb_traj)
    assert any(m.get("content") == "fallback-a" for m in fb_traj)


def test_raven_eval_parsing_severity_scoring_state_report_and_email(tmp_path: Path, monkeypatch):
    telem, traj = mod.reconstruct_session_trajectory("sess-ok", [_sample_trace_detail("t-ok")])

    with patch("urllib.request.urlopen", return_value=_FakeResponse(_sample_raven_response())) as mock_open:
        raw = mod.evaluate_trajectory_raven(traj, api_key="or-key", model="langchain/raven-1:free")
        assert raw["model"] == "langchain/raven-1-20261208"
        assert mock_open.called

    # Healthy parsed result
    res_ok = mod.parse_raven_response(raw, telem, model="langchain/raven-1:free")
    assert res_ok.rubrics["raven_task_completed"].value == 0.94
    assert res_ok.rubrics["raven_delegation_quality"].value == 4.8
    assert res_ok.rubrics["raven_tool_efficiency"].value == 4.9
    assert res_ok.severity == 0.0
    assert "Healthy trajectory" in res_ok.tuning_hints[0]
    assert len(res_ok.rubrics["raven_task_completed"].evidence_quotes) == 2
    assert res_ok.rubrics["raven_task_completed"].evidence_quotes[1].endswith("...")

    # Under-routed, low completion, low delegation, low tool efficiency, noisy memory
    bad_raw = _sample_raven_response(
        noul=0.15,
        regret="under_routed_should_escalate",
        deleg=1.0,
        tool=1.5,
        memory="noisy",
    )
    res_bad = mod.parse_raven_response(bad_raw, telem, model="langchain/raven-1:free")
    assert res_bad.severity > 8.0
    assert len(res_bad.tuning_hints) == 5

    # Over-routed regret branch
    over_raw = _sample_raven_response(regret="over_routed_local_suffices", deleg=4.0, tool=4.0)
    res_over = mod.parse_raven_response(over_raw, telem, model="langchain/raven-1:free")
    assert any("Over-routed" in h for h in res_over.tuning_hints)

    # Error parsing branches
    with pytest.raises(ValueError, match="missing 'answers'"):
        mod.parse_raven_response({}, telem, model="m")
    with pytest.raises(ValueError, match="raven_task_completed"):
        mod.parse_raven_response({"answers": {"raven_task_completed": {}}}, telem, model="m")
    with pytest.raises(ValueError, match="Missing 'choice'"):
        mod.parse_raven_response({"answers": {"raven_task_completed": {"noul": 0.5}}}, telem, model="m")
    with pytest.raises(ValueError, match="Unexpected choice"):
        mod.parse_raven_response(
            {
                "answers": {
                    "raven_task_completed": {"noul": 0.5},
                    "raven_routing_regret": {"choice": "bogus"},
                }
            },
            telem,
            model="m",
        )
    with pytest.raises(ValueError, match="Missing numeric 'score'"):
        mod.parse_raven_response(
            {
                "answers": {
                    "raven_task_completed": {"noul": 0.5},
                    "raven_routing_regret": {"choice": "appropriate"},
                    "raven_memory_helpfulness": {"choice": "neutral"},
                    "raven_delegation_quality": {},
                }
            },
            telem,
            model="m",
        )

    assert mod._extract_evidence_quotes({"evidence": "bad"}) == ()
    assert mod._extract_probabilities({"probabilities": "bad"}) == {}

    # Posting scores back to Langfuse
    posted: list[dict] = []

    def _capture_post(url: str, *, method: str = "GET", headers=None, payload=None, timeout_s: float = 15.0):
        posted.append({"url": url, "method": method, "payload": payload})
        return {"id": payload["id"]}

    with patch.object(mod, "_http_json", side_effect=_capture_post):
        written = mod.post_langfuse_scores("http://lf.test", "write-auth", res_ok)
    assert written == 5
    assert [p["payload"]["name"] for p in posted] == list(mod.SCORE_NAMES)
    assert mod._format_score_comment(mod.RavenRubricScore("x", "NUMERIC", 1.0, None, {}, ()), "m") == "model=m"

    # State load/save edge cases
    sf = tmp_path / "sub" / "state.json"
    assert mod.load_scorer_state(sf) == {"scored_sessions": {}}
    mod.save_scorer_state(sf, {"scored_sessions": {"s1": {"trace_id": "t1"}}})
    assert mod.load_scorer_state(sf)["scored_sessions"]["s1"]["trace_id"] == "t1"
    sf.write_text("not-json", encoding="utf-8")
    assert mod.load_scorer_state(sf) == {"scored_sessions": {}}
    sf.write_text('{"scored_sessions": []}', encoding="utf-8")
    assert mod.load_scorer_state(sf) == {"scored_sessions": {}}

    # Digest summary & Markdown rendering (empty + populated with >3 quotes + zero quotes + quota header)
    empty_md = mod.render_digest_markdown(
        [],
        model="langchain/raven-1:free",
        hours=24,
        skipped_count=2,
        failed_count=0,
        dry_run=True,
        quota_summary={
            "current_used_pct": 1.8,
            "delta_pct": None,
            "reset_at": None,
            "samples": 0,
            "window_hours": 24.0,
        },
    )
    assert "No new unscored sessions" in empty_md
    assert "Google AI Ultra Quota:** `1.80%` used (`n/a` over 24h, samples=0) | resets `unknown`" in empty_md

    no_ev_raw = _sample_raven_response()
    for ans in no_ev_raw["answers"].values():
        ans["evidence"] = []
    res_no_ev = mod.parse_raven_response(no_ev_raw, telem, model="langchain/raven-1:free")
    full_md = mod.render_digest_markdown(
        [res_ok, res_bad, res_over, res_no_ev],
        model="langchain/raven-1:free",
        hours=48,
        skipped_count=1,
        failed_count=1,
        dry_run=False,
        quota_summary={
            "current_used_pct": 2.1,
            "delta_pct": 0.4,
            "reset_at": "2027-01-01T08:00:00+00:00",
            "samples": 12,
            "window_hours": 48.0,
        },
    )
    assert "Google AI Ultra Quota:** `2.10%` used (`+0.40%` over 48h, samples=12) | resets `2027-01-01`" in full_md
    assert "Top 5 Lowest-Scoring / Highest-Regret Sessions" in full_md
    assert "Evidence Excerpts" in full_md
    assert "Tuning Hints" in full_md

    # Email helper loading & sending
    assert mod._load_alert_smtp_module(tmp_path / "missing.py") is None
    with pytest.raises(RuntimeError, match="alert_smtp helper not found"):
        mod.send_digest_email(subject="s", text_body="b", helper_path=tmp_path / "missing.py")

    fake_helper = tmp_path / "fake_alert_smtp.py"
    fake_helper.write_text(
        "def send_alert(msg, host, port, timeout):\n    return f'{host}:{port}:{msg[\"Subject\"]}'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SMTP_HOST", "smtp.test")
    monkeypatch.setenv("SMTP_PORT", "2525")
    assert mod.send_digest_email(subject="Digest", text_body="Body <ok>", helper_path=fake_helper) == (
        "smtp.test:2525:Digest"
    )


def test_cli_main_lifecycle_dry_run_live_skip_fail_and_errors(tmp_path: Path, capsys, monkeypatch):
    for key in (
        "OPENROUTER_API_KEY",
        "LANGFUSE_READ_PUBLIC_KEY",
        "LANGFUSE_READ_SECRET_KEY",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY",
        "LANGFUSE_INIT_PROJECT_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    # CLI validation errors
    with pytest.raises(SystemExit):
        mod.main(["--hours", "0"])
    with pytest.raises(SystemExit):
        mod.main(["--limit", "0"])

    missing_env = tmp_path / "missing.env"
    assert mod.main(["--env-file", str(missing_env)]) == 2
    assert "OPENROUTER_API_KEY is required" in capsys.readouterr().err

    env_no_lf = tmp_path / "no_lf.env"
    env_no_lf.write_text("OPENROUTER_API_KEY=or-123\n", encoding="utf-8")
    assert mod.main(["--env-file", str(env_no_lf)]) == 2
    assert "Langfuse read credentials missing" in capsys.readouterr().err

    env_full = tmp_path / "full.env"
    env_full.write_text(
        "OPENROUTER_API_KEY=or-123\n"
        "LANGFUSE_READ_PUBLIC_KEY=pk-r\nLANGFUSE_READ_SECRET_KEY=sk-r\n"
        "LANGFUSE_PUBLIC_KEY=pk-w\nLANGFUSE_SECRET_KEY=sk-w\n",
        encoding="utf-8",
    )
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"scored_sessions": {"sess-state": {"trace_id": "t0"}}}), encoding="utf-8")

    traces_list = [
        {"id": "t0", "sessionId": "sess-state", "timestamp": "2026-12-17T22:00:00Z"},
        {"id": "t1", "sessionId": "sess-lf-pre", "timestamp": "2026-12-17T21:00:00Z"},
        {"id": "t2", "sessionId": "sess-detail-scored", "timestamp": "2026-12-17T20:00:00Z"},
        {"id": "t3", "sessionId": "sess-fail", "timestamp": "2026-12-17T19:00:00Z"},
        {"id": "t4", "sessionId": "sess-good", "timestamp": "2026-12-17T18:00:00Z"},
        {"id": "t5", "sessionId": "sess-limit-cut", "timestamp": "2026-12-17T17:00:00Z"},
    ]

    def _fake_detail(_base: str, _auth: str, tid: str):
        if tid == "t2":
            return _sample_trace_detail(
                "t2", session_id="sess-detail-scored", scores=[{"name": "raven_task_completed"}]
            )
        if tid == "t3":
            raise RuntimeError("transient network error")
        return _sample_trace_detail(tid, session_id="sess-good")

    emailed: list[dict] = []
    out_file = tmp_path / "report.json"
    quota_log = tmp_path / "quota.jsonl"
    quota_log.write_text(
        json.dumps(
            {
                "ts": datetime.now(UTC).isoformat(),
                "used_pct": 1.8,
                "reset_at": "2027-01-01T08:00:00+00:00",
                "plan": None,
                "ok": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with (
        patch.object(mod, "fetch_recent_traces", return_value=traces_list),
        patch.object(mod, "fetch_scored_trace_ids", return_value={"t1"}),
        patch.object(mod, "fetch_trace_detail", side_effect=_fake_detail),
        patch.object(mod, "evaluate_trajectory_raven", return_value=_sample_raven_response()),
        patch.object(mod, "post_langfuse_scores", return_value=5) as mock_post,
        patch.object(mod, "send_digest_email", side_effect=lambda **kw: emailed.append(kw) or "ok"),
        patch.object(mod, "fetch_hindsight_llm_traces", return_value=[]),
        patch.object(
            mod,
            "fetch_hindsight_summary",
            return_value={
                "available": True,
                "bank_id": "hermes",
                "total_documents": 2,
                "total_nodes": 64,
                "total_observations": 48,
                "total_links": 492,
                "pending_operations": 0,
                "failed_operations": 0,
                "pending_consolidation": 0,
                "failed_consolidation": 0,
                "last_consolidated_at": "2026-12-17T23:16:46+00:00",
                "llm_calls_total": 4,
                "llm_input_tokens": 1200,
                "llm_cached_tokens": 900,
                "llm_output_tokens": 150,
                "llm_thoughts_tokens": 80,
                "retain_documents_total": 2,
                "recall_calls_total": 5,
            },
        ),
    ):
        rc = mod.main(
            [
                "--env-file",
                str(env_full),
                "--state-file",
                str(state_file),
                "--quota-log",
                str(quota_log),
                "--limit",
                "1",
                "--notify-email",
                "--json",
                "--output",
                str(out_file),
            ]
        )
    assert rc == 0
    assert mock_post.call_count == 1
    assert len(emailed) == 1
    assert "Google AI Ultra Quota:" in emailed[0]["text_body"]
    assert "Hindsight Memory (`hermes`):" in emailed[0]["text_body"]
    captured = capsys.readouterr()
    assert "failed to evaluate session sess-fail" in captured.err
    payload = json.loads(captured.out)
    assert payload["skipped_count"] == 3
    assert payload["failed_count"] == 1
    assert payload["emailed"] is True
    assert payload["google_ultra_quota"]["current_used_pct"] == 1.8
    assert payload["hindsight_memory"]["total_nodes"] == 64
    assert payload["summary"]["sessions_scored"] == 1
    assert payload["sessions"][0]["scores_written"] == 5
    assert out_file.exists()
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert "sess-good" in saved["scored_sessions"]

    # Dry-run with Markdown output, missing quota log -> no quota header, no writes, no state change, no email
    state_before = state_file.read_text(encoding="utf-8")
    with (
        patch.object(
            mod,
            "fetch_recent_traces",
            return_value=[{"id": "t9", "sessionId": "sess-dry", "timestamp": "2026-12-17T22:00:00Z"}],
        ),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(mod, "fetch_trace_detail", return_value=_sample_trace_detail("t9", session_id="sess-dry")),
        patch.object(mod, "evaluate_trajectory_raven", return_value=_sample_raven_response()),
        patch.object(mod, "post_langfuse_scores") as mock_post_dry,
        patch.object(mod, "send_digest_email") as mock_mail_dry,
    ):
        rc2 = mod.main(
            [
                "--dry-run",
                "--notify-email",
                "--env-file",
                str(env_full),
                "--state-file",
                str(state_file),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
                "--hindsight-url",
                "",
            ]
        )
    assert rc2 == 0
    assert mock_post_dry.call_count == 0
    assert mock_mail_dry.call_count == 0
    assert state_file.read_text(encoding="utf-8") == state_before
    dry_out = capsys.readouterr().out
    assert "DRY-RUN" in dry_out
    assert "Google AI Ultra Quota:" not in dry_out
    assert "Hindsight Memory" not in dry_out

    # JSON output when quota log is missing and hindsight disabled omits both keys
    with (
        patch.object(mod, "fetch_recent_traces", return_value=[]),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
    ):
        rc3 = mod.main(
            [
                "--dry-run",
                "--json",
                "--env-file",
                str(env_full),
                "--state-file",
                str(state_file),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
                "--hindsight-url",
                "",
            ]
        )
    assert rc3 == 0
    payload3 = json.loads(capsys.readouterr().out)
    assert "google_ultra_quota" not in payload3
    assert "hindsight_memory" not in payload3


def test_hindsight_prometheus_parser_and_summary():
    sample_metrics = (
        "# HELP hindsight_llm_calls_total Total calls\n"
        "# TYPE hindsight_llm_calls_total counter\n"
        "\n"
        "malformed_single_token\n"
        'hindsight_llm_calls_total{model="gx10-llm",scope="retain"} 3.0\n'
        'hindsight_llm_calls_total{model="gx10-llm",scope="recall"} 2.0\n'
        'hindsight_llm_calls_total{model="gx10-llm",scope="bad"} not_a_float\n'
        'other_metric{foo="bar"} 99.0\n'
        "hindsight_retain_documents_total 7\n"
    )
    totals = mod.parse_prometheus_counter_totals(
        sample_metrics,
        ("hindsight_llm_calls_total", "hindsight_retain_documents_total"),
    )
    assert totals == {"hindsight_llm_calls_total": 5.0, "hindsight_retain_documents_total": 7.0}

    # Empty URL disables Hindsight query
    assert mod.fetch_hindsight_summary("   ") is None

    # Happy path with stats + metrics
    stats_body = json.dumps(
        {
            "bank_id": "hermes",
            "total_documents": 3,
            "total_nodes": 70,
            "total_observations": 50,
            "total_links": 510,
            "pending_operations": 1,
            "failed_operations": 0,
            "pending_consolidation": 2,
            "failed_consolidation": 0,
            "last_consolidated_at": "2026-12-18T00:00:00Z",
        }
    ).encode()
    metrics_body = (
        b'hindsight_llm_calls_total{model="gx10-llm"} 4.0\n'
        b'hindsight_llm_tokens_input_tokens_total{model="gx10-llm"} 100.0\n'
        b'hindsight_llm_tokens_cached_input_tokens_total{model="gx10-llm"} 80.0\n'
        b'hindsight_llm_tokens_output_tokens_total{model="gx10-llm"} 20.0\n'
        b'hindsight_llm_tokens_thoughts_tokens_total{model="gx10-llm"} 10.0\n'
        b'hindsight_retain_documents_total{bank="hermes"} 3.0\n'
        b'hindsight_recall_phase_duration_seconds_count{bank="hermes"} 6.0\n'
    )

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_open(url: str, timeout: float = 5.0):
        if url.endswith("/stats"):
            return _FakeResp(stats_body)
        return _FakeResp(metrics_body)

    with patch.object(mod.urllib.request, "urlopen", side_effect=_fake_open):
        summary = mod.fetch_hindsight_summary("http://127.0.0.1:8888/", bank="hermes")
    assert summary is not None
    assert summary["available"] is True
    assert summary["total_nodes"] == 70
    assert summary["llm_calls_total"] == 4
    assert summary["llm_cached_tokens"] == 80
    assert summary["recall_calls_total"] == 6
    line = mod._format_hindsight_header_line(summary)
    assert "docs=3, nodes=70 (obs=50), links=510" in line
    assert "pending=1/2, failed=0/0" in line
    assert "LLM calls=4 (in=100, cached=80, out=20, thoughts=10)" in line

    # Metrics endpoint fails softly while stats still succeed
    def _metrics_fail(url: str, timeout: float = 5.0):
        if url.endswith("/stats"):
            return _FakeResp(stats_body)
        raise OSError("metrics refused")

    with patch.object(mod.urllib.request, "urlopen", side_effect=_metrics_fail):
        summary_no_metrics = mod.fetch_hindsight_summary("http://127.0.0.1:8888", bank="hermes")
    assert summary_no_metrics is not None
    assert summary_no_metrics["available"] is True
    assert summary_no_metrics["llm_calls_total"] == 0

    # Non-dict stats payload -> fail-open unavailable
    with patch.object(mod.urllib.request, "urlopen", return_value=_FakeResp(b"[]")):
        bad_summary = mod.fetch_hindsight_summary("http://127.0.0.1:8888", bank="hermes")
    assert bad_summary is not None
    assert bad_summary["available"] is False
    assert "not a JSON object" in bad_summary["error"]
    assert "unavailable" in mod._format_hindsight_header_line(bad_summary)

    # Stats endpoint unreachable -> fail-open unavailable
    with patch.object(mod.urllib.request, "urlopen", side_effect=OSError("conn refused")):
        down_summary = mod.fetch_hindsight_summary("http://127.0.0.1:8888", bank="hermes")
    assert down_summary is not None
    assert down_summary["available"] is False
    assert "conn refused" in mod._format_hindsight_header_line(down_summary)


def _sample_hindsight_item(
    trace_id: str = "hs-trace-001",
    *,
    operation: str = "consolidation",
    scope: str = "consolidation",
    status: str = "success",
    started_at: str = "2026-12-18T00:10:00+00:00",
    error: str | None = None,
    output: Any = '{"facts": [{"fact_id": "F1"}]}',
    input_msgs: Any = None,
    thoughts_tokens: int = 100,
    output_tokens: int = 200,
) -> dict[str, Any]:
    if input_msgs is None:
        input_msgs = [
            {"role": "system", "content": "Extract and consolidate memories."},
            {"role": "user", "content": "User upgraded local-embed to embeddinggemma-2."},
        ]
    return {
        "id": trace_id,
        "operation": operation,
        "scope": scope,
        "model": "gx10-llm",
        "status": status,
        "error": error,
        "duration_ms": 12000,
        "input_tokens": 2000,
        "cached_tokens": 1500,
        "output_tokens": output_tokens,
        "thoughts_tokens": thoughts_tokens,
        "started_at": started_at,
        "input": input_msgs,
        "output": output,
    }


def _sample_hindsight_raven_response(
    *,
    precision_raw: float = 3.5,
    efficiency_raw: float = 3.2,
    consolidation: str = "accurate",
    evidence: bool = True,
) -> dict[str, Any]:
    ev = [{"text": "Evidence line 1", "score": 0.9}, {"text": "Evidence line 2", "score": 0.8}] if evidence else []
    return {
        "model": "langchain/raven-1:free",
        "answers": {
            "hindsight_extraction_precision": {
                "score": precision_raw,
                "confidence": 0.9,
                "probabilities": {"4": 0.9},
                "evidence": ev,
            },
            "hindsight_consolidation_quality": {
                "choice": consolidation,
                "confidence": 0.85,
                "probabilities": {consolidation: 0.85},
                "evidence": ev,
            },
            "hindsight_llm_efficiency": {
                "score": efficiency_raw,
                "confidence": 0.88,
                "probabilities": {"4": 0.88},
                "evidence": ev,
            },
        },
        "usage": {"input_tokens": 1234, "cost": 0.0},
    }


def test_hindsight_native_trace_fetch_build_parse_and_render(tmp_path: Path, capsys):
    # _parse_iso_dt edge cases
    assert mod._parse_iso_dt("") is None
    assert mod._parse_iso_dt("not-a-date") is None
    assert mod._parse_iso_dt("2026-12-18T00:00:00").tzinfo is UTC
    assert mod._parse_iso_dt("2026-12-18T00:00:00Z").tzinfo is not None

    # fetch_hindsight_llm_traces edge cases
    assert mod.fetch_hindsight_llm_traces("  ") == []
    assert mod.fetch_hindsight_llm_traces("http://127.0.0.1:8888", limit=0) == []

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch.object(mod.urllib.request, "urlopen", side_effect=OSError("down")):
        assert mod.fetch_hindsight_llm_traces("http://127.0.0.1:8888") == []

    with patch.object(mod.urllib.request, "urlopen", return_value=_FakeResp(b'{"items": "bad"}')):
        assert mod.fetch_hindsight_llm_traces("http://127.0.0.1:8888") == []

    raw_items = [
        "not-a-dict",
        {"id": ""},
        _sample_hindsight_item("old-1", started_at="2026-12-10T00:00:00+00:00"),
        _sample_hindsight_item("new-1", started_at="2026-12-18T00:10:00+00:00"),
        _sample_hindsight_item("nodate-1", started_at=""),
    ]
    payload_bytes = json.dumps({"items": raw_items}).encode()
    with patch.object(mod.urllib.request, "urlopen", return_value=_FakeResp(payload_bytes)):
        got = mod.fetch_hindsight_llm_traces(
            "http://127.0.0.1:8888",
            from_dt=datetime(2026, 12, 17, 0, 0, tzinfo=UTC),
        )
    assert [it["id"] for it in got] == ["new-1", "nodate-1"]

    with patch.object(mod.urllib.request, "urlopen", return_value=_FakeResp(payload_bytes)):
        got_all = mod.fetch_hindsight_llm_traces("http://127.0.0.1:8888", from_dt=None)
    assert [it["id"] for it in got_all] == ["old-1", "new-1", "nodate-1"]

    # build_hindsight_trace_messages edge cases (invalid entries, weird role, dict content, dict/empty output, no user msg)
    msgs_clean = mod.build_hindsight_trace_messages(_sample_hindsight_item())
    assert msgs_clean[0]["role"] == "system"
    assert msgs_clean[-1]["role"] == "assistant"

    msgs_edge = mod.build_hindsight_trace_messages(
        _sample_hindsight_item(
            status="error",
            error="timeout",
            output=None,
            input_msgs=[
                "skip-non-mapping",
                {"role": "weird_role", "content": {"k": "v"}},
                {"role": "system", "content": "   "},
            ],
        )
    )
    assert "error=timeout" in msgs_edge[0]["content"]
    assert any(m["role"] == "user" and '{"k": "v"}' in m["content"] for m in msgs_edge)
    assert "[no assistant output; status=error; error=timeout]" in msgs_edge[-1]["content"]

    msgs_dict_out = mod.build_hindsight_trace_messages(
        _sample_hindsight_item(
            output={"ok": True},
            input_msgs="not-a-list",
        )
    )
    assert msgs_dict_out[1]["role"] == "user"
    assert '{"ok": true}' in msgs_dict_out[-1]["content"]

    # parse_hindsight_raven_response error branches
    item = _sample_hindsight_item()
    with pytest.raises(ValueError, match="missing 'answers'"):
        mod.parse_hindsight_raven_response({}, item, model="langchain/raven-1:free")

    bad_score_resp = _sample_hindsight_raven_response()
    bad_score_resp["answers"]["hindsight_extraction_precision"] = {}
    with pytest.raises(ValueError, match="Missing numeric 'score'"):
        mod.parse_hindsight_raven_response(bad_score_resp, item, model="langchain/raven-1:free")

    bad_choice_resp = _sample_hindsight_raven_response()
    bad_choice_resp["answers"]["hindsight_consolidation_quality"] = {}
    with pytest.raises(ValueError, match="Missing 'choice'"):
        mod.parse_hindsight_raven_response(bad_choice_resp, item, model="langchain/raven-1:free")

    bad_opt_resp = _sample_hindsight_raven_response(consolidation="bogus")
    with pytest.raises(ValueError, match="Unexpected choice"):
        mod.parse_hindsight_raven_response(bad_opt_resp, item, model="langchain/raven-1:free")

    # Happy, partial, degraded, error & clean tuning hints
    res_clean = mod.parse_hindsight_raven_response(
        _sample_hindsight_raven_response(precision_raw=3.5, efficiency_raw=3.5, consolidation="accurate"),
        item,
        model="langchain/raven-1:free",
    )
    assert res_clean.tuning_hints == ("Memory extraction/consolidation trace looks clean.",)

    res_bad = mod.parse_hindsight_raven_response(
        _sample_hindsight_raven_response(
            precision_raw=1.0, efficiency_raw=1.0, consolidation="degraded", evidence=False
        ),
        _sample_hindsight_item(status="error", thoughts_tokens=1000, output_tokens=100),
        model="langchain/raven-1:free",
    )
    assert res_bad.severity > res_clean.severity
    assert any("status=error" in h for h in res_bad.tuning_hints)
    assert any("Low extraction precision" in h for h in res_bad.tuning_hints)
    assert any("Degraded consolidation" in h for h in res_bad.tuning_hints)
    assert any("High reasoning/output ratio" in h for h in res_bad.tuning_hints)

    res_partial = mod.parse_hindsight_raven_response(
        _sample_hindsight_raven_response(precision_raw=3.5, efficiency_raw=3.5, consolidation="partial"),
        item,
        model="langchain/raven-1:free",
    )
    assert any("Partial consolidation" in h for h in res_partial.tuning_hints)

    # summarize_hindsight_eval_results empty vs populated + render_digest_markdown section
    empty_sum = mod.summarize_hindsight_eval_results([])
    assert empty_sum["traces_scored"] == 0
    md_empty_hs = mod.render_digest_markdown(
        [],
        model="langchain/raven-1:free",
        hours=24,
        skipped_count=0,
        failed_count=0,
        dry_run=True,
        hindsight_traces_skipped=2,
    )
    assert "## Hindsight Internal LLM Trace Audit" in md_empty_hs
    assert "_No new unscored Hindsight LLM traces found in this window._" in md_empty_hs

    md_with_hs = mod.render_digest_markdown(
        [],
        model="langchain/raven-1:free",
        hours=24,
        skipped_count=0,
        failed_count=0,
        dry_run=True,
        hindsight_trace_results=[res_clean, res_bad],
    )
    assert "### Top Lowest-Scoring Hindsight Traces" in md_with_hs
    assert "- **Evidence Excerpts:**" in md_with_hs

    # End-to-end main() with Hindsight trace evaluation: skip, score, fail, limit, state save & JSON
    env_full = tmp_path / ".env"
    env_full.write_text(
        "OPENROUTER_API_KEY=sk-or-test\nLANGFUSE_READ_PUBLIC_KEY=pk-r\nLANGFUSE_READ_SECRET_KEY=sk-r\n"
        "LANGFUSE_PUBLIC_KEY=pk-w\nLANGFUSE_SECRET_KEY=sk-w\n",
        encoding="utf-8",
    )
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps({"scored_sessions": {}, "scored_hindsight_traces": {"hs-skip": {"scored_at": "2026-12-17"}}}),
        encoding="utf-8",
    )

    hs_batch = [
        _sample_hindsight_item("hs-skip"),
        _sample_hindsight_item("hs-fail"),
        _sample_hindsight_item("hs-ok-1"),
        _sample_hindsight_item("hs-ok-2"),
    ]

    def _fake_eval(msgs, **kwargs):
        if "hs-fail" in msgs[0]["content"]:
            raise RuntimeError("transient raven error")
        return _sample_hindsight_raven_response()

    with (
        patch.object(mod, "fetch_recent_traces", return_value=[]),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(mod, "fetch_hindsight_summary", return_value={"available": True, "bank_id": "hermes"}),
        patch.object(mod, "fetch_hindsight_llm_traces", return_value=hs_batch),
        patch.object(mod, "evaluate_trajectory_raven", side_effect=_fake_eval),
        patch.object(mod, "post_hindsight_langfuse_scores", return_value=3) as mock_post_hs,
    ):
        rc = mod.main(
            [
                "--env-file",
                str(env_full),
                "--state-file",
                str(state_file),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
                "--hindsight-trace-limit",
                "1",
                "--json",
            ]
        )
    assert rc == 0
    assert mock_post_hs.call_count == 1
    captured = capsys.readouterr()
    assert "failed to evaluate Hindsight trace hs-fail" in captured.err
    payload = json.loads(captured.out)
    audit = payload["hindsight_trace_audit"]
    assert audit["skipped_count"] == 1
    assert audit["failed_count"] == 1
    assert audit["summary"]["traces_scored"] == 1
    assert audit["traces"][0]["trace_id"] == "hs-ok-1"
    assert audit["traces"][0]["scores_written"] == 3
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert "hs-ok-1" in saved["scored_hindsight_traces"]
    assert "hs-ok-2" not in saved["scored_hindsight_traces"]

    # --dry-run does not save scored_hindsight_traces or post Langfuse scores; --no-hindsight-trace-eval skips entirely
    with (
        patch.object(mod, "fetch_recent_traces", return_value=[]),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(mod, "fetch_hindsight_summary", return_value={"available": True, "bank_id": "hermes"}),
        patch.object(mod, "fetch_hindsight_llm_traces", return_value=[_sample_hindsight_item("hs-dry")]),
        patch.object(mod, "evaluate_trajectory_raven", return_value=_sample_hindsight_raven_response()),
        patch.object(mod, "post_hindsight_langfuse_scores") as mock_post_hs_dry,
    ):
        rc_dry = mod.main(
            [
                "--dry-run",
                "--env-file",
                str(env_full),
                "--state-file",
                str(state_file),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
            ]
        )
    assert rc_dry == 0
    assert mock_post_hs_dry.call_count == 0
    assert "## Hindsight Internal LLM Trace Audit" in capsys.readouterr().out
    assert "hs-dry" not in json.loads(state_file.read_text(encoding="utf-8"))["scored_hindsight_traces"]

    with (
        patch.object(mod, "fetch_recent_traces", return_value=[]),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(mod, "fetch_hindsight_summary", return_value={"available": True, "bank_id": "hermes"}),
        patch.object(mod, "fetch_hindsight_llm_traces") as mock_fetch_hs,
    ):
        rc_off = mod.main(
            [
                "--dry-run",
                "--no-hindsight-trace-eval",
                "--json",
                "--env-file",
                str(env_full),
                "--state-file",
                str(state_file),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
            ]
        )
    assert rc_off == 0
    assert mock_fetch_hs.call_count == 0
    assert "hindsight_trace_audit" not in json.loads(capsys.readouterr().out)


def test_raven_retry_on_429_and_pacing(tmp_path: Path, monkeypatch):
    import urllib.error

    assert mod._parse_retry_after(None) is None
    assert mod._parse_retry_after(object()) is None
    assert mod._parse_retry_after({}) is None
    assert mod._parse_retry_after({"Retry-After": "not-a-number"}) is None
    assert mod._parse_retry_after({"Retry-After": "-5"}) is None
    assert mod._parse_retry_after({"Retry-After": "4"}) == 4.0
    assert mod._parse_retry_after({"Retry-After": "999"}) == mod.MAX_RAVEN_RETRY_DELAY_S

    assert mod.resolve_min_interval_s("langchain/raven-1:free") == mod.DEFAULT_FREE_MIN_INTERVAL_S
    assert mod.resolve_min_interval_s("langchain/raven-1") == 0.0
    assert mod.resolve_min_interval_s("langchain/raven-1:free", 0.25) == 0.25
    assert mod.resolve_min_interval_s("langchain/raven-1:free", -1.0) == 0.0

    # Retry on 429 (with Retry-After) then 503 (exponential backoff) then succeed
    sleeps: list[float] = []
    err_429 = urllib.error.HTTPError(mod.OPENROUTER_DECISIONS_URL, 429, "Too Many Requests", {"Retry-After": "3"}, None)
    err_503 = urllib.error.HTTPError(mod.OPENROUTER_DECISIONS_URL, 503, "Service Unavailable", {}, None)
    calls = {"n": 0}

    def _flaky_http(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise err_429
        if calls["n"] == 2:
            raise err_503
        return {"answers": {}}

    with patch.object(mod, "_http_json", side_effect=_flaky_http):
        out = mod.evaluate_trajectory_raven(
            [{"role": "user", "content": "hi"}],
            api_key="or-k",
            model="langchain/raven-1:free",
            backoff_base_s=2.0,
            sleep_fn=sleeps.append,
        )
    assert out == {"answers": {}}
    assert sleeps == [3.0, 4.0]

    # Retry-After: 0 skips sleep_fn
    sleeps.clear()
    err_429_zero = urllib.error.HTTPError(
        mod.OPENROUTER_DECISIONS_URL, 429, "Too Many Requests", {"Retry-After": "0"}, None
    )
    with patch.object(mod, "_http_json", side_effect=[err_429_zero, {"answers": {}}]):
        mod.evaluate_trajectory_raven(
            [{"role": "user", "content": "hi"}],
            api_key="or-k",
            model="langchain/raven-1:free",
            sleep_fn=sleeps.append,
        )
    assert sleeps == []

    # Non-retryable 400 raises immediately
    err_400 = urllib.error.HTTPError(mod.OPENROUTER_DECISIONS_URL, 400, "Bad Request", {}, None)
    with patch.object(mod, "_http_json", side_effect=err_400):
        with pytest.raises(urllib.error.HTTPError):
            mod.evaluate_trajectory_raven(
                [{"role": "user", "content": "hi"}],
                api_key="or-k",
                model="langchain/raven-1:free",
                sleep_fn=sleeps.append,
            )

    # Exhausting retries re-raises 429
    with patch.object(mod, "_http_json", side_effect=err_429):
        with pytest.raises(urllib.error.HTTPError):
            mod.evaluate_trajectory_raven(
                [{"role": "user", "content": "hi"}],
                api_key="or-k",
                model="langchain/raven-1:free",
                max_retries=1,
                sleep_fn=sleeps.append,
            )

    # CLI pacing sleeps between consecutive evaluations (mocked clock/sleep — zero wall wait)
    env_file = tmp_path / "pacing.env"
    env_file.write_text(
        "OPENROUTER_API_KEY=or-k\nLANGFUSE_READ_PUBLIC_KEY=pk\nLANGFUSE_READ_SECRET_KEY=sk\n",
        encoding="utf-8",
    )
    pace_sleeps: list[float] = []
    mono_vals = iter([10.0, 10.0, 10.2, 11.0, 13.0, 13.0])
    traces = [
        {"id": "tp1", "sessionId": "sp1", "timestamp": "2026-12-18T10:00:00Z"},
        {"id": "tp2", "sessionId": "sp2", "timestamp": "2026-12-18T10:01:00Z"},
        {"id": "tp3", "sessionId": "sp3", "timestamp": "2026-12-18T10:02:00Z"},
    ]
    with (
        patch.object(mod, "fetch_recent_traces", return_value=traces),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(
            mod, "fetch_trace_detail", side_effect=lambda _b, _a, tid: _sample_trace_detail(tid, session_id=tid)
        ),
        patch.object(mod, "evaluate_trajectory_raven", return_value=_sample_raven_response()),
        patch.object(mod, "fetch_hindsight_summary", return_value=None),
        patch.object(mod.time, "monotonic", side_effect=lambda: next(mono_vals)),
        patch.object(mod.time, "sleep", side_effect=pace_sleeps.append),
    ):
        rc = mod.main(
            [
                "--dry-run",
                "--no-hindsight-trace-eval",
                "--min-interval",
                "1.0",
                "--env-file",
                str(env_file),
                "--state-file",
                str(tmp_path / "state.json"),
                "--quota-log",
                str(tmp_path / "missing.jsonl"),
            ]
        )
    assert rc == 0
    assert pace_sleeps == [pytest.approx(0.8)]


def test_probe_filtering_and_hindsight_langfuse_score_persistence(tmp_path: Path, capsys):
    # 1. _extract_item_tags across tags, traceTags, metadata.tags, non-strings, and duplicates
    assert mod._extract_item_tags(
        {
            "tags": ["hermes", " ", 123, "hermes"],
            "traceTags": ["cron", "hermes"],
            "metadata": {"tags": ["tb41", "cron", 456]},
        }
    ) == ["hermes", "cron", "tb41"]
    assert mod._extract_item_tags({"tags": "not-a-list", "metadata": "not-a-map"}) == []

    # 2. Summary-level probe skips (verify-script, e2e-verify-, models probe, benchmark/tb41)
    assert mod.probe_skip_reason_from_summary("e2e-verify-deadbeef", []) == "verify_script_probe"
    assert mod.probe_skip_reason_from_summary("my-verify-script-run", []) == "verify_script_probe"
    assert mod.probe_skip_reason_from_summary("litellm-/v1/models-1", []) == "models_probe"
    assert mod.probe_skip_reason_from_summary("tb41-trial-001", []) == "benchmark_tag"
    assert mod.probe_skip_reason_from_summary("s1", [{"id": "t1", "userId": "verify-script"}]) == "verify_script_probe"
    assert mod.probe_skip_reason_from_summary("s1", [{"id": "t1", "name": "litellm-/v1/models"}]) == "models_probe"
    assert mod.probe_skip_reason_from_summary("s1", [{"id": "t1", "tags": ["benchmark"]}]) == "benchmark_tag"
    assert mod.probe_skip_reason_from_summary("hermes-abc", [{"id": "t1", "userId": "boy"}]) is None

    # 3. Detail-level probe skips (observation name/tags/metadata + 0-tool single-turn non-agentic probe)
    single_traj = [
        {"role": "system", "content": "meta"},
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "pong"},
    ]
    assert mod.probe_skip_reason("e2e-verify-1", [{"id": "t1"}], single_traj) == "verify_script_probe"
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "observations": ["skip", {"name": "litellm-/v1/models"}]}],
            single_traj,
        )
        == "models_probe"
    )
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "observations": [{"name": "gen", "tags": ["tb41"]}]}],
            single_traj,
        )
        == "benchmark_tag"
    )
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "observations": [{"name": "gen", "metadata": {"suite": "benchmark-v2"}}]}],
            single_traj,
        )
        == "benchmark_tag"
    )
    # 0-tool single-turn probe with synthetic session & no agent metadata -> skipped
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "userId": "default_user_id", "observations": [{"name": "litellm_request", "metadata": {}}]}],
            single_traj,
        )
        == "single_turn_non_agentic_probe"
    )
    assert (
        mod.probe_skip_reason(
            "sess-anon-123",
            [{"id": "t1", "userId": "", "observations": [{"name": "litellm_request"}]}],
            single_traj,
        )
        == "single_turn_non_agentic_probe"
    )
    # Kept when any agent signal is present: tools, multi-turn, multi-trace, agent metadata, tags, or named user
    tool_traj = [
        {"role": "system", "content": "meta"},
        {"role": "user", "content": "check"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    assert mod.probe_skip_reason("trace:t1", [{"id": "t1", "userId": ""}], tool_traj) is None
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "userId": ""}, {"id": "t2", "userId": ""}],
            single_traj,
        )
        is None
    )
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "userId": "", "tags": ["hermes"]}],
            single_traj,
        )
        is None
    )
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "userId": "", "observations": [{"name": "gen", "tags": ["vision-ocr"]}]}],
            single_traj,
        )
        is None
    )
    assert (
        mod.probe_skip_reason(
            "trace:t1",
            [{"id": "t1", "userId": "", "observations": [{"name": "gen", "metadata": {"profile": "hermes"}}]}],
            single_traj,
        )
        is None
    )
    assert mod.probe_skip_reason("hermes-sess-1", [{"id": "t1", "userId": ""}], single_traj) is None

    # 4. fetch_recent_traces & fetch_trace_detail preserve merged tags
    obs_pages = {
        "data": [
            {
                "traceId": "tr-tag",
                "sessionId": "s-tag",
                "userId": "u1",
                "startTime": "2027-01-01T00:00:00Z",
                "tags": ["hermes"],
            },
            {
                "traceId": "tr-tag",
                "sessionId": "s-tag",
                "userId": "u1",
                "startTime": "2027-01-01T00:00:01Z",
                "tags": ["hermes", "cron"],
            },
        ]
    }
    with patch.object(mod, "_http_json", return_value=obs_pages):
        recent = mod.fetch_recent_traces("http://lf:3001", "auth", from_timestamp="2027-01-01T00:00:00Z")
    assert recent[0]["tags"] == ["hermes", "cron"]

    with patch.object(mod, "_http_json", side_effect=[obs_pages, {"data": []}]):
        detail = mod.fetch_trace_detail("http://lf:3001", "auth", "tr-tag")
    assert detail["tags"] == ["hermes", "cron"]

    # 5. post_hindsight_langfuse_scores writes 3 session-level scores under hindsight-<bank>
    hs_res = mod.parse_hindsight_raven_response(
        _sample_hindsight_raven_response(),
        _sample_hindsight_item("hs-persist-1"),
        model="langchain/raven-1",
    )
    posted: list[dict[str, Any]] = []

    def _capture_post(url: str, *, method: str = "GET", headers=None, payload=None, timeout_s=15.0):
        posted.append({"url": url, "method": method, "payload": payload})
        return {"id": payload["id"]}

    with patch.object(mod, "_http_json", side_effect=_capture_post):
        written = mod.post_hindsight_langfuse_scores("http://127.0.0.1:3001/", "auth-w", hs_res, bank="hermes")
    assert written == 3
    assert [p["payload"]["name"] for p in posted] == list(mod.HINDSIGHT_SCORE_NAMES)
    assert all(p["payload"]["sessionId"] == "hindsight-hermes" for p in posted)
    assert all("traceId" not in p["payload"] for p in posted)
    assert all(p["payload"]["metadata"]["hindsight_trace_id"] == "hs-persist-1" for p in posted)

    # 6. main() skips summary-level probes without fetching detail AND skips detail-level probes without calling Raven
    env_file = tmp_path / "probe.env"
    env_file.write_text(
        "OPENROUTER_API_KEY=or-k\nLANGFUSE_READ_PUBLIC_KEY=pk-r\nLANGFUSE_READ_SECRET_KEY=sk-r\n",
        encoding="utf-8",
    )
    traces = [
        {"id": "p1", "sessionId": "e2e-verify-1234", "userId": "verify-script", "timestamp": "2027-01-01T00:01:00Z"},
        {"id": "p2", "sessionId": "trace:p2", "userId": "", "timestamp": "2027-01-01T00:00:00Z"},
    ]
    detail_probe = {
        "id": "p2",
        "sessionId": None,
        "userId": None,
        "timestamp": "2027-01-01T00:00:00Z",
        "tags": [],
        "scores": [],
        "observations": [
            {
                "id": "o2",
                "type": "GENERATION",
                "name": "litellm_request",
                "startTime": "2027-01-01T00:00:00Z",
                "input": [{"role": "user", "content": "Say hi"}],
                "output": {"role": "assistant", "content": "hi"},
            }
        ],
    }
    with (
        patch.object(mod, "fetch_recent_traces", return_value=traces),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(mod, "fetch_trace_detail", return_value=detail_probe) as mock_det,
        patch.object(mod, "evaluate_trajectory_raven") as mock_eval,
        patch.object(mod, "fetch_hindsight_summary", return_value=None),
    ):
        rc_probe = mod.main(
            [
                "--dry-run",
                "--no-hindsight-trace-eval",
                "--json",
                "--env-file",
                str(env_file),
                "--state-file",
                str(tmp_path / "probe-state.json"),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
            ]
        )
    assert rc_probe == 0
    assert mock_det.call_count == 1  # p1 skipped before detail fetch; p2 skipped after detail check
    assert mock_eval.call_count == 0
    probe_out = json.loads(capsys.readouterr().out)
    assert probe_out["skipped_count"] == 2
    assert probe_out["summary"]["sessions_scored"] == 0


def test_option5a_stratified_sampling_hindsight_model_and_three_bugfixes(tmp_path, capsys):
    """Covers Option 5a stratified sampling, ZDR hindsight-model selection, and the 3 Wave A1 bugfixes."""
    # 1. Bugfix (a): default max_pages raised well above 20 so benchmark bursts never starve real sessions
    assert mod.DEFAULT_FETCH_RECENT_MAX_PAGES >= 500
    assert mod.DEFAULT_FETCH_SCORED_MAX_PAGES >= 100

    # 2. Bugfix (b): BENCHMARK_MARKERS filters spill-* and prod-dp2-stick-* probe sessions
    for marker_sid in ("spill-c4-run-1", "prod-dp2-stick-20270102"):
        assert mod.probe_skip_reason_from_summary(marker_sid, []) == "benchmark_tag"

    # 3. Bugfix (c): Hindsight API {"_truncated": true, "preview": ...} wrapper annotated in rubric & header
    for q_cfg in mod.HINDSIGHT_RAVEN_QUESTIONS.values():
        assert "_truncated" in q_cfg["instructions"]
    assert mod._has_hindsight_api_truncation({"_truncated": True, "preview": "ok"}) is True
    assert mod._has_hindsight_api_truncation([{"content": {"_truncated": True, "preview": "..."}}]) is True
    assert mod._has_hindsight_api_truncation({"nested": {"_truncated": False}}) is False
    assert mod._has_hindsight_api_truncation("plain") is False

    trunc_item = {
        "id": "hs-trunc-1",
        "operation": "consolidate",
        "scope": "observation",
        "model": "gx10-llm",
        "status": "success",
        "input": [{"role": "user", "content": {"_truncated": True, "preview": "merged facts"}}],
        "output": {"_truncated": True, "preview": '{"actions": []}'},
    }
    trunc_msgs = mod.build_hindsight_trace_messages(trunc_item)
    assert "API-level preview truncation" in trunc_msgs[0]["content"]

    # 4. Stratified sampling: error & cloud-spend always 1.0; routine local respects sample_rate deterministically
    def _mk_tel(sid: str, *, errors: int = 0, cost: float = 0.0) -> mod.SessionTelemetry:
        return mod.SessionTelemetry(
            session_id=sid,
            representative_trace_id=f"tr-{sid}",
            user_id="boy-hermes",
            trace_count=1,
            models=("local-llm",),
            routes=("local-llm",),
            error_count=errors,
            prompt_tokens=100,
            cached_tokens=0,
            completion_tokens=20,
            cache_hit_pct=0.0,
            total_cost_usd=cost,
            started_at="2027-01-02T00:00:00Z",
            ended_at="2027-01-02T00:01:00Z",
        )

    assert mod.should_sample_session(_mk_tel("err-1", errors=1), sample_rate=0.0) == (True, "error")
    assert mod.should_sample_session(_mk_tel("cloud-1", cost=0.0012), sample_rate=0.0) == (True, "cloud_spend")
    assert mod.should_sample_session(_mk_tel("full-1"), sample_rate=1.0) == (True, "routine_full")
    assert mod.should_sample_session(_mk_tel("zero-1"), sample_rate=0.0) == (False, "routine_sampled_out")
    sampled_results = [mod.should_sample_session(_mk_tel(f"sess-{i}"), sample_rate=0.20) for i in range(50)]
    assert any(ok and reason == "routine_sampled" for ok, reason in sampled_results)
    assert any((not ok) and reason == "routine_sampled_out" for ok, reason in sampled_results)

    # 5. Hindsight model selector: <7.6K est tokens -> ZDR google/gemini-decision-2; >=7.6K or 'auto' -> raven
    short_msgs = [{"role": "user", "content": "short trace"}]
    long_msgs = [{"role": "user", "content": "x" * 35_000}]
    assert mod.select_hindsight_evaluator_model(short_msgs) == (mod.DEFAULT_HINDSIGHT_MODEL, True)
    assert mod.select_hindsight_evaluator_model(long_msgs) == (mod.RAVEN_PAID_MODEL, False)
    assert mod.select_hindsight_evaluator_model(short_msgs, hindsight_model="auto") == (mod.RAVEN_PAID_MODEL, False)
    assert mod.select_hindsight_evaluator_model(short_msgs, hindsight_model="langchain/raven-1") == (
        "langchain/raven-1",
        False,
    )

    # 6. evaluate_trajectory_raven attaches provider.zdr when zdr=True
    captured_payloads = []

    def _fake_http(url, *, method="GET", headers=None, payload=None, timeout_s=30.0):
        captured_payloads.append(payload)
        return {"answers": {}}

    with patch.object(mod, "_http_json", side_effect=_fake_http):
        mod.evaluate_trajectory_raven(short_msgs, api_key="or-k", model=mod.DEFAULT_HINDSIGHT_MODEL, zdr=True)
    assert captured_payloads[0]["provider"] == {"zdr": True}

    # 7. CLI validation & main() sampled-out accounting with --sample-rate 0.0
    env_file = tmp_path / "opt5a.env"
    env_file.write_text(
        "OPENROUTER_API_KEY=or-k\nLANGFUSE_READ_PUBLIC_KEY=pk-r\nLANGFUSE_READ_SECRET_KEY=sk-r\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        mod.main(["--sample-rate", "1.5"])
    with pytest.raises(SystemExit):
        mod.main(["--sample-rate", "-0.1"])

    routine_trace = [
        {"id": "rt-1", "sessionId": "boy-hermes-routine", "userId": "boy-hermes", "timestamp": "2027-01-02T01:00:00Z"}
    ]
    routine_detail = {
        "id": "rt-1",
        "sessionId": "boy-hermes-routine",
        "userId": "boy-hermes",
        "timestamp": "2027-01-02T01:00:00Z",
        "tags": [],
        "scores": [],
        "observations": [
            {
                "id": "obs-rt-1",
                "type": "GENERATION",
                "name": "litellm_request",
                "model": "local-llm",
                "startTime": "2027-01-02T01:00:00Z",
                "input": [{"role": "user", "content": "check status"}],
                "output": {"role": "assistant", "content": "all healthy"},
            }
        ],
    }
    with (
        patch.object(mod, "fetch_recent_traces", return_value=routine_trace),
        patch.object(mod, "fetch_scored_trace_ids", return_value=set()),
        patch.object(mod, "fetch_trace_detail", return_value=routine_detail),
        patch.object(mod, "evaluate_trajectory_raven") as mock_eval_5a,
        patch.object(mod, "fetch_hindsight_summary", return_value=None),
    ):
        rc_s0 = mod.main(
            [
                "--dry-run",
                "--sample-rate",
                "0.0",
                "--no-hindsight-trace-eval",
                "--json",
                "--env-file",
                str(env_file),
                "--state-file",
                str(tmp_path / "s0-state.json"),
                "--quota-log",
                str(tmp_path / "missing-quota.jsonl"),
            ]
        )
    assert rc_s0 == 0
    assert mock_eval_5a.call_count == 0
    out_s0 = json.loads(capsys.readouterr().out)
    assert out_s0["sampled_out_count"] == 1
    assert out_s0["sample_rate"] == 0.0
    assert out_s0["hindsight_model"] == mod.DEFAULT_HINDSIGHT_MODEL
