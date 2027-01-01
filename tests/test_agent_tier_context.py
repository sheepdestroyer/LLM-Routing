"""/v1/models advertises for configured models what the router itself accepts.

The completion pre-screen rejects a prompt that does not fit ROUTER_CONTEXT_LIMITS,
so /v1/models caps advertised context_length / max_input_tokens / max_output_tokens
to ROUTER_CONTEXT_LIMITS for any configured model group.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from router.main import DEFAULT_ROUTER_CONTEXT_LIMIT, ROUTER_CONTEXT_LIMITS, proxy_models

CAPPED_MODELS = (
    "local-classifier",
    "local-stt",
    "free-cloud-auto",
    "local-llm",
    "openrouter-gpt-6.2-sol",
)


def _litellm_entry(model_id: str, window: int | None, output: int | None = None) -> dict:
    """An entry as LiteLLM v1.108 /v1/models lists it."""
    entry: dict = {"id": model_id, "object": "model", "created": 1677610602, "owned_by": "openai", "mode": "chat"}
    if window is not None:
        entry["max_input_tokens"] = window
    if output is not None:
        entry["max_output_tokens"] = output
    return entry


async def _listed(entries: list[dict]) -> dict[str, dict]:
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": entries}
    client = AsyncMock()
    client.get.return_value = response
    with patch("router.main.get_http_client", return_value=client):
        result = await proxy_models()
    return {entry["id"]: entry for entry in json.loads(result.body)["data"]}


@pytest.mark.parametrize(
    ("reported", "case"),
    [
        (2097152, "wider than every configured limit"),
        (240896, "mid-range window"),
        (4096, "smaller than every configured limit"),
    ],
)
async def test_configured_models_never_advertise_more_than_the_router_accepts(reported, case):
    listed = await _listed([_litellm_entry(model, reported, output=943718) for model in CAPPED_MODELS])
    for model in CAPPED_MODELS:
        limit = ROUTER_CONTEXT_LIMITS[model]
        entry = listed[model]
        assert entry["context_length"] == entry["max_input_tokens"] == min(reported, limit), (model, case)
        assert entry["max_tokens"] <= entry["context_length"]
        assert entry["max_output_tokens"] <= entry["context_length"]


async def test_single_model_groups_keep_their_window():
    listed = await _listed(
        [
            _litellm_entry("local-llm", 262144),
            _litellm_entry("openrouter-auto-code", 1048576, output=65536),
            _litellm_entry("local-embed", 2048),
            _litellm_entry("litellm-divorce-ia", 1050000),  # no router limit: listed as is
            _litellm_entry("local-stt", None),
        ]
    )
    assert listed["local-llm"]["context_length"] == 262144
    assert listed["openrouter-auto-code"]["context_length"] == 1048576
    assert listed["openrouter-auto-code"]["max_output_tokens"] == 65536
    assert listed["local-embed"]["context_length"] == 2048
    assert listed["litellm-divorce-ia"]["context_length"] == 1050000
    assert "context_length" not in listed["local-stt"]


def test_retired_models_removed_from_router_context_limits():
    """Retired models are absent from ROUTER_CONTEXT_LIMITS; active LAN pools keep the default."""
    for retired in (
        "agent-simple-core",
        "agent-medium-core",
        "agent-complex-core",
        "agent-reasoning-core",
        "agent-advanced-core",
        "openrouter-pareto-code",
        "openrouter-deepseek-flash-latest",
    ):
        assert retired not in ROUTER_CONTEXT_LIMITS
    assert ROUTER_CONTEXT_LIMITS["local-llm"] == 1048576
    assert DEFAULT_ROUTER_CONTEXT_LIMIT == 262144


async def test_models_endpoint_honors_x570_max_input_tokens_override(monkeypatch):
    """/v1/models caps x570-llm* & local-llm-x570 at X570_LLM_MAX_INPUT_TOKENS while keeping local-llm & gx10 at 1M."""
    monkeypatch.setenv("X570_LLM_MAX_INPUT_TOKENS", "524288")
    listed = await _listed(
        [
            _litellm_entry("x570-llm", 1048576),
            _litellm_entry("x570-llm-vl", 1048576),
            _litellm_entry("x570-llm-hass", 1048576),
            _litellm_entry("local-llm-x570", 1048576),
            _litellm_entry("local-llm", 1048576),
            _litellm_entry("gx10-llm", 1048576),
        ]
    )
    for model in ("x570-llm", "x570-llm-vl", "x570-llm-hass", "local-llm-x570"):
        assert listed[model]["context_length"] == 524288
        assert listed[model]["max_input_tokens"] == 524288
    assert listed["local-llm"]["context_length"] == 1048576
    assert listed["gx10-llm"]["context_length"] == 1048576
