import os
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient

os.environ.setdefault("CONFIG_PATH", "router/config.yaml")
os.environ.setdefault("ROUTER_API_KEY", "test-key")
os.environ.setdefault("ROUTER_API_BASE", "http://localhost:8080/v1")
os.environ.setdefault("ROUTER_MODEL_NAME", "qwen-test")
os.environ.setdefault("LITELLM_MASTER_KEY", "test-master-key")

from router.main import app, classify_request, extract_model_context_length


@pytest.mark.asyncio
async def test_classify_request_truncation_default():
    """Verify that classify_request truncates the user prompt based on CLASSIFIER_INPUT_MAX_CHARS (default 300)."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "agent-medium-core"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    # Force bypass_cache=True to ensure classify_request always hits llama-server
    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch.dict(os.environ, {"CLASSIFIER_PROTOCOL": "chat_logprobs"}, clear=False),
    ):
        # We verify behavior with default (no env var set -> defaults to 300)
        long_prompt = "a" * 500
        # Check that CLASSIFIER_INPUT_MAX_CHARS env var is not set, so it uses default 300
        if "CLASSIFIER_INPUT_MAX_CHARS" in os.environ:
            del os.environ["CLASSIFIER_INPUT_MAX_CHARS"]

        decision, _, _, _ = await classify_request(long_prompt, bypass_cache=True)

        assert decision == "agent-medium-core"
        # Verify the client post payload content contains qwen system prompt template + truncated prompt (300 'a's)
        _called_args, called_kwargs = mock_client.post.call_args
        json_payload = called_kwargs["json"]
        sent_content = json_payload["messages"][0]["content"]
        assert sent_content.endswith("a" * 300)
        assert not sent_content.endswith("a" * 301)


@pytest.mark.asyncio
async def test_classify_request_truncation_custom_env():
    """Verify that classify_request respects CLASSIFIER_INPUT_MAX_CHARS environment variable."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "agent-complex-core"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch.dict(os.environ, {"CLASSIFIER_INPUT_MAX_CHARS": "10", "CLASSIFIER_PROTOCOL": "chat_logprobs"}),
    ):
        long_prompt = "a" * 500
        decision, _, _, _ = await classify_request(long_prompt, bypass_cache=True)

        assert decision == "agent-complex-core"
        # Verify the client post payload content contains qwen system prompt template + truncated prompt (10 'a's)
        _called_args, called_kwargs = mock_client.post.call_args
        json_payload = called_kwargs["json"]
        sent_content = json_payload["messages"][0]["content"]
        assert sent_content.endswith("a" * 10)
        assert not sent_content.endswith("a" * 11)


def test_session_id_synthesis_deterministic():
    """Verify Option C1: session ID is deterministically synthesized from initial messages."""
    client = TestClient(app)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "turn response"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        payload1 = {
            "model": "agent-simple-core",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Write a python script"},
            ],
        }
        resp1 = client.post("/v1/chat/completions", json=payload1, headers={"Authorization": "Bearer test-key"})
        sess1 = resp1.headers["x-session-id"]

        # Turn 2: same conversation root + continuation
        payload2 = {
            "model": "agent-simple-core",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Write a python script"},
                {"role": "assistant", "content": "Here is the code"},
                {"role": "user", "content": "Now add tests"},
            ],
        }
        resp2 = client.post("/v1/chat/completions", json=payload2, headers={"Authorization": "Bearer test-key"})
        sess2 = resp2.headers["x-session-id"]

        # Must have the exact same synthesized session ID across multi-turn conversation
        assert sess1 == sess2
        assert sess1.startswith("sess-")


def test_session_id_explicit_header_preserved():
    """Verify explicit x-session-id header is preserved and forwarded."""
    client = TestClient(app)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "turn response"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        payload = {
            "model": "agent-simple-core",
            "messages": [{"role": "user", "content": "ping"}],
        }
        resp = client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer test-key", "X-Session-ID": "hermes-session-custom-99"},
        )
        assert resp.headers["x-session-id"] == "hermes-session-custom-99"


def test_session_id_synthesized_without_system_prompt():
    """Verify session ID is stable across multi-turn turns when no system prompt is present."""
    client = TestClient(app)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "turn response"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        # Turn 1: Only user message
        payload1 = {
            "model": "agent-simple-core",
            "messages": [{"role": "user", "content": "Start conversation"}],
        }
        resp1 = client.post("/v1/chat/completions", json=payload1, headers={"Authorization": "Bearer test-key"})
        sess1 = resp1.headers["x-session-id"]

        # Turn 2: User + Assistant + User
        payload2 = {
            "model": "agent-simple-core",
            "messages": [
                {"role": "user", "content": "Start conversation"},
                {"role": "assistant", "content": "Sure, let's chat."},
                {"role": "user", "content": "Next message"},
            ],
        }
        resp2 = client.post("/v1/chat/completions", json=payload2, headers={"Authorization": "Bearer test-key"})
        sess2 = resp2.headers["x-session-id"]

        assert sess1 == sess2
        assert sess1.startswith("sess-")

        _called_args, called_kwargs = mock_client.post.call_args
        assert called_kwargs["headers"]["x-session-id"] == sess1
        assert called_kwargs["json"]["metadata"]["session_id"] == sess1


@pytest.mark.asyncio
async def test_classify_request_exception():
    mock_client = AsyncMock()
    mock_client.post.side_effect = Exception("Simulated connection error")

    with patch("router.main.get_http_client", return_value=mock_client), patch.dict(os.environ, {}, clear=False):
        decision, latency, was_cache_hit, raw_result = await classify_request("test prompt", bypass_cache=True)
        assert decision == "agent-advanced-core"
        assert raw_result == "advanced (exception)"
        assert was_cache_hit is False
        assert latency >= 0.0


@pytest.mark.asyncio
async def test_classify_request_value_error_max_chars():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "agent-medium-core"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch.dict(os.environ, {"CLASSIFIER_INPUT_MAX_CHARS": "invalid_int", "CLASSIFIER_PROTOCOL": "chat_logprobs"}),
    ):
        decision, latency, was_cache_hit, raw_result = await classify_request("test prompt", bypass_cache=True)
        assert decision == "agent-medium-core"


@pytest.mark.asyncio
async def test_classify_request_langfuse_exceptions():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "agent-medium-core"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    mock_lf = MagicMock()
    mock_lf.start_observation.side_effect = Exception("Langfuse start error")

    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch.dict(os.environ, {"CLASSIFIER_PROTOCOL": "chat_logprobs"}),
    ):
        decision, latency, was_cache_hit, raw_result = await classify_request(
            "test prompt", bypass_cache=True, langfuse_trace_id="test_trace"
        )
        assert decision == "agent-medium-core"

    mock_span = MagicMock()
    mock_span.end.side_effect = Exception("Langfuse end error")
    mock_lf.start_observation.side_effect = None
    mock_lf.start_observation.return_value = mock_span

    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch.dict(os.environ, {"CLASSIFIER_PROTOCOL": "chat_logprobs"}),
    ):
        decision, latency, was_cache_hit, raw_result = await classify_request(
            "test prompt", bypass_cache=True, langfuse_trace_id="test_trace"
        )
        assert decision == "agent-medium-core"
        mock_span.end.assert_called_once()

    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"
    mock_span.end.reset_mock()
    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch("router.main.get_langfuse", return_value=mock_lf),
        patch.dict(os.environ, {"CLASSIFIER_PROTOCOL": "chat_logprobs"}),
    ):
        decision, latency, was_cache_hit, raw_result = await classify_request(
            "test prompt", bypass_cache=True, langfuse_trace_id="test_trace"
        )
        assert decision == "agent-advanced-core"
        assert raw_result == "advanced (fallback)"
        mock_span.end.assert_called_once()


@pytest.mark.asyncio
async def test_classify_request_system_one_default():
    """Verify classify_request uses /v1/systemone natively by default and falls back on non-200."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"answers": {"tier": {"choice": "agent-reasoning-core"}}}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_classifier_client", return_value=mock_client),
        patch.dict(os.environ, {"CLASSIFIER_INPUT_MAX_CHARS": "12"}, clear=False) as env,
    ):
        env.pop("CLASSIFIER_PROTOCOL", None)
        decision, _, _, raw = await classify_request("x" * 50, bypass_cache=True)
        assert decision == "agent-reasoning-core"
        assert raw == "agent-reasoning-core"
        post_url = mock_client.post.call_args.args[0]
        assert post_url.endswith("/v1/systemone")
        sent = mock_client.post.call_args.kwargs["json"]
        assert sent["state"] == "x" * 12
        assert sent["questions"]["tier"]["type"] == "choice"


@pytest.mark.parametrize(
    "model_name",
    [
        "openrouter-pareto-code",
        "openrouter-auto-code",
        "openrouter-auto",
    ],
)
def test_direct_routing_openrouter_code_variants(model_name):
    """Verify that direct requests for openrouter code/auto models bypass the classifier and proxy to LiteLLM."""
    client = TestClient(app)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "openrouter completion"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": "hello"}],
        }
        response = client.post("/v1/chat/completions", json=payload, headers={"Authorization": "Bearer test-key"})
        assert response.status_code == 200
        assert response.json() == {"choices": [{"message": {"content": "openrouter completion"}}]}

        mock_client.post.assert_called_once()
        _called_args, called_kwargs = mock_client.post.call_args
        assert called_kwargs["json"]["model"] == model_name


def test_direct_routing_arbitrary_custom_db_model():
    """Verify that any custom in-DB model (not listed in static YAML) is directly forwarded to LiteLLM."""
    client = TestClient(app)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "custom db model completion"}}]}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    custom_model = "custom-arbitrary-db-model-v1"
    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        payload = {
            "model": custom_model,
            "messages": [{"role": "user", "content": "test payload"}],
        }
        response = client.post("/v1/chat/completions", json=payload, headers={"Authorization": "Bearer test-key"})
        assert response.status_code == 200
        assert response.json() == {"choices": [{"message": {"content": "custom db model completion"}}]}

        mock_client.post.assert_called_once()
        _called_args, called_kwargs = mock_client.post.call_args
        assert called_kwargs["json"]["model"] == custom_model


def test_chat_completions_missing_auth():
    """Verify that /v1/chat/completions rejects unauthenticated requests with 401."""
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions", json={"model": "test", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert response.status_code == 401
    assert "Missing or invalid Authorization header" in response.text


def test_chat_completions_invalid_auth():
    """Verify that /v1/chat/completions rejects invalid tokens with 401."""
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer invalid-token"},
    )
    assert response.status_code == 401
    assert "Invalid Authorization token" in response.text


def test_chat_completions_case_insensitive_auth():
    """Verify that /v1/chat/completions accepts case-insensitive 'bearer <token>'."""
    client = TestClient(app)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
            headers={"authorization": "bearer test-key"},
        )
        assert response.status_code == 200


def test_models_endpoint_includes_routing_models():
    """Verify that /v1/models lists injected llm-routing-* auto-routing entrypoints with dynamic defaults."""
    client = TestClient(app)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"data": []}
    mock_client = AsyncMock()
    mock_client.get.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        resp = client.get("/v1/models", headers={"Authorization": "Bearer test-key"})
        assert resp.status_code == 200
        models_by_id = {m["id"]: m for m in resp.json()["data"]}
        assert "llm-routing-auto-free" in models_by_id
        assert "llm-routing-auto-ollama" not in models_by_id
        assert "llm-routing-ollama" not in models_by_id
        assert "llm-routing-auto-agy" not in models_by_id
        assert "llm-routing-auto-agy-ollama" not in models_by_id
        assert models_by_id["llm-routing-auto-free"]["context_length"] == 262144
        assert models_by_id["llm-routing-auto-free"]["max_tokens"] == 262144
        assert models_by_id["llm-routing-auto-free"]["max_input_tokens"] == 262144


def test_extract_model_context_length_branches():
    """Verify extract_model_context_length handles all fields, model_info, and invalid values."""
    # Direct fields
    assert extract_model_context_length({"context_length": 131072}) == 131072
    assert extract_model_context_length({"max_input_tokens": 262144}) == 262144
    assert extract_model_context_length({"max_tokens": 65536}) == 65536

    # model_info nested dict
    assert extract_model_context_length({"model_info": {"max_input_tokens": 524288}}) == 524288
    assert extract_model_context_length({"model_info": {"max_tokens": 128000}}) == 128000
    assert extract_model_context_length({"model_info": {"context_length": 1048576}}) == 1048576

    # Invalid / empty / non-positive cases
    assert extract_model_context_length({}) is None
    assert extract_model_context_length({"context_length": 0}) is None
    assert extract_model_context_length({"context_length": -100}) is None
    assert extract_model_context_length({"context_length": "not-int"}) is None
    assert extract_model_context_length({"model_info": None}) is None
    assert extract_model_context_length({"model_info": {"max_tokens": -5}}) is None
    assert extract_model_context_length({"model_info": {"max_tokens": "abc"}}) is None


def test_models_endpoint_dynamic_context_normalization():
    """Verify that downstream models and routing models dynamically adopt context lengths."""
    client = TestClient(app)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            "not-a-dict",
            {"id": "strata-qwen", "max_input_tokens": 262144},
            {"id": "locallama-qwen", "max_input_tokens": 262144},
            {"id": "openrouter-pareto-code", "max_input_tokens": 2000000},
            {"id": "local-qwen-vl", "context_length": 65536},
            {"id": "custom-model", "max_tokens": 32768},
            {"id": "embedding-model", "mode": "embedding"},
            {"id": None, "max_input_tokens": 1000},
            {"max_input_tokens": 2000},
        ]
    }
    mock_client = AsyncMock()
    mock_client.get.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        resp = client.get("/v1/models", headers={"Authorization": "Bearer test-key"})
        assert resp.status_code == 200
        models_by_id = {m.get("id"): m for m in resp.json()["data"] if isinstance(m, dict)}

        # Downstream models dynamically normalized
        assert models_by_id["strata-qwen"]["context_length"] == 262144
        assert models_by_id["strata-qwen"]["max_tokens"] == 262144
        assert models_by_id["strata-qwen"]["max_input_tokens"] == 262144

        assert models_by_id["locallama-qwen"]["context_length"] == 262144
        assert models_by_id["locallama-qwen"]["max_tokens"] == 262144
        assert models_by_id["locallama-qwen"]["max_input_tokens"] == 262144

        assert models_by_id["openrouter-pareto-code"]["context_length"] == 2000000
        assert models_by_id["openrouter-pareto-code"]["max_tokens"] == 2000000

        assert models_by_id["local-qwen-vl"]["context_length"] == 65536
        assert models_by_id["local-qwen-vl"]["max_tokens"] == 65536

        assert models_by_id["custom-model"]["context_length"] == 32768
        assert models_by_id["custom-model"]["max_tokens"] == 32768

        # Embedding model with no context fields remains intact
        assert "context_length" not in models_by_id["embedding-model"]

        # Routing models inherit dynamically from local-llm
        assert models_by_id["llm-routing-auto-free"]["context_length"] == 262144
        assert models_by_id["llm-routing-auto-free"]["max_tokens"] == 262144
        assert "llm-routing-auto-agy" not in models_by_id
        assert "llm-routing-ollama" not in models_by_id
