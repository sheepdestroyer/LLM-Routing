import json
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import Response, HTTPException
from fastapi.responses import StreamingResponse

from router.main import responses_api, _validate_litellm_master_key


@pytest.mark.anyio
async def test_responses_api_direct_model_non_streaming():
    """Test POST /v1/responses with direct model (gpt-4o-mini) non-streaming."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(
        return_value={"model": "gpt-4o-mini", "input": "Hello from Home Assistant config flow!"}
    )
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    mock_lite_resp = MagicMock()
    mock_lite_resp.status_code = 200
    mock_lite_resp.content = json.dumps(
        {
            "id": "resp_test123",
            "object": "response",
            "model": "gpt-4o-mini",
            "status": "completed",
            "output": [
                {
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello there!"}],
                    "status": "completed",
                }
            ],
        }
    ).encode("utf-8")
    mock_lite_resp.headers = {"content-type": "application/json"}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_lite_resp

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        response = await responses_api(mock_request)
        assert isinstance(response, Response)
        assert response.status_code == 200
        data = json.loads(response.body)
        assert data["id"] == "resp_test123"
        assert data["model"] == "gpt-4o-mini"
        assert data["output"][0]["content"][0]["text"] == "Hello there!"


@pytest.mark.anyio
async def test_responses_api_omitted_model_defaults_to_local_llm():
    """Test POST /v1/responses defaults omitted model to local-llm."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(return_value={"input": "Fix typo in variable name x = 1"})
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    mock_lite_resp = MagicMock()
    mock_lite_resp.status_code = 200
    mock_lite_resp.content = json.dumps(
        {
            "id": "resp_default123",
            "object": "response",
            "model": "x570-llm",
            "status": "completed",
            "output": [],
        }
    ).encode("utf-8")
    mock_lite_resp.headers = {"content-type": "application/json"}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_lite_resp

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch("router.main.get_redis", return_value=None),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        response = await responses_api(mock_request)
        assert isinstance(response, Response)
        assert response.status_code == 200
        # Verify omitted model defaulted to local-llm (dispatched via Sticky QFN to x570-llm)
        called_args, called_kwargs = mock_client.post.call_args
        assert called_kwargs["json"]["model"] == "x570-llm"
        assert response.headers["x-llm-backend"] == "x570"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "model_alias",
    [
        "locallama-qwen-hass",
        "gpt-4o-mini",
        "gpt-4o",
    ],
)
async def test_responses_api_with_tools(model_alias):
    """Test POST /v1/responses with Home Assistant style tool definitions for all HA model aliases."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(
        return_value={
            "model": model_alias,
            "input": "Turn on living room light",
            "tools": [
                {
                    "type": "function",
                    "name": "HassTurnOn",
                    "parameters": {"type": "object", "properties": {"domain": {"type": "string"}}},
                },
                {"type": "code_interpreter"},
                {"type": "web_search"},
            ],
        }
    )
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    mock_lite_resp = MagicMock()
    mock_lite_resp.status_code = 200
    mock_lite_resp.content = json.dumps(
        {
            "id": "resp_tool123",
            "object": "response",
            "model": model_alias,
            "status": "completed",
            "output": [
                {
                    "id": "fc_123",
                    "type": "function_call",
                    "name": "HassTurnOn",
                    "arguments": '{"domain": "light"}',
                    "status": "completed",
                }
            ],
        }
    ).encode("utf-8")
    mock_lite_resp.headers = {"content-type": "application/json"}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_lite_resp

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        response = await responses_api(mock_request)
        assert isinstance(response, Response)
        assert response.status_code == 200
        data = json.loads(response.body)
        assert data["output"][0]["type"] == "function_call"
        assert data["output"][0]["name"] == "HassTurnOn"
        assert data["model"] == model_alias


@pytest.mark.anyio
@pytest.mark.parametrize(
    "model_alias",
    [
        "locallama-qwen-hass",
        "gpt-4o-mini",
        "gpt-4o",
    ],
)
async def test_responses_api_streaming_tool_calls(model_alias):
    """Test POST /v1/responses streaming SSE tool call event conversion for HA models."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(
        return_value={
            "model": model_alias,
            "input": "Turn on kitchen light",
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "name": "HassTurnOn",
                    "parameters": {"type": "object", "properties": {"domain": {"type": "string"}}},
                }
            ],
        }
    )
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    sse_data = json.dumps(
        {
            "type": "response.output_item.done",
            "item": {
                "id": "fc_stream999",
                "type": "function_call",
                "name": "HassTurnOn",
                "arguments": '{"domain": "light", "entity_id": "light.kitchen"}',
            },
        }
    )

    async def mock_aiter_bytes():
        yield f"data: {sse_data}\n\n".encode()
        yield b"data: [DONE]\n\n"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.aiter_bytes = mock_aiter_bytes
    mock_resp.aclose = AsyncMock(return_value=None)

    mock_client = MagicMock()
    mock_client.build_request.return_value = MagicMock()
    mock_client.send = AsyncMock(return_value=mock_resp)

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        response = await responses_api(mock_request)
        assert isinstance(response, StreamingResponse)

        # Collect streamed bytes
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)
        full_stream = "".join(chunks)

        # Verify delta and done tool call events were generated for Home Assistant
        assert "response.function_call_arguments.delta" in full_stream
        assert "response.function_call_arguments.done" in full_stream
        assert "fc_stream999" in full_stream
        assert "HassTurnOn" in full_stream


@pytest.mark.anyio
async def test_responses_api_invalid_json():
    """Test POST /v1/responses with malformed JSON body."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(side_effect=ValueError("Invalid JSON"))
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    with pytest.raises(HTTPException) as exc_info:
        await responses_api(mock_request)
    assert exc_info.value.status_code == 400
    assert "Invalid JSON payload" in exc_info.value.detail


@pytest.mark.anyio
async def test_responses_api_streaming():
    """Test POST /v1/responses with stream=True."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(return_value={"model": "gpt-4o-mini", "input": "Stream test", "stream": True})
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    async def mock_aiter_bytes():
        yield b'data: {"type":"response.created"}\n\n'
        yield b"data: [DONE]\n\n"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.aiter_bytes = mock_aiter_bytes
    mock_resp.aclose = AsyncMock()

    mock_client = AsyncMock()
    mock_client.build_request.return_value = MagicMock()
    mock_client.send.return_value = mock_resp

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        response = await responses_api(mock_request)
        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"
        chunks = [chunk async for chunk in response.body_iterator]
        assert len(chunks) == 4


@pytest.mark.anyio
async def test_responses_api_streaming_error():
    """Test POST /v1/responses streaming when upstream returns non-200 error status."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(return_value={"model": "gpt-4o-mini", "input": "Stream error test", "stream": True})
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.aread = AsyncMock(return_value=b'{"error": "Internal Server Error"}')
    mock_resp.aclose = AsyncMock(return_value=None)

    mock_client = MagicMock()
    mock_client.build_request.return_value = MagicMock()
    mock_client.send = AsyncMock(return_value=mock_resp)

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await responses_api(mock_request)
        assert exc_info.value.status_code == 500
        assert "Responses proxy failed" in exc_info.value.detail


@pytest.mark.anyio
async def test_responses_api_input_text_extraction():
    """Test last user message extraction with input_text content parts and reverse traversal."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(
        return_value={
            "model": "local-llm",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Old turn"}]},
                {"role": "assistant", "content": "Previous assistant answer"},
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}],
                },
            ],
        }
    )
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    mock_lite_resp = MagicMock()
    mock_lite_resp.status_code = 200
    mock_lite_resp.content = b"{}"
    mock_lite_resp.headers = {"content-type": "application/json"}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_lite_resp

    with (
        patch("router.main._start_request_trace", return_value=(None, None, None)) as trace_mock,
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key", "STICKY_QFN_ENABLED": "false"}),
    ):
        response = await responses_api(mock_request)
        assert isinstance(response, Response)
        # Verify extracted last user turn was passed to trace preview: "Part 1 Part 2"
        trace_mock.assert_called_once()
        assert trace_mock.call_args.kwargs["user_preview"] == "Part 1 Part 2"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "missing_or_invalid_auth",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Basic invalidtoken"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer invalid_secret_token_123"},
    ],
)
async def test_responses_api_enforces_client_auth(missing_or_invalid_auth):
    """Verify POST /v1/responses rejects requests missing valid Bearer authorization with 401."""
    mock_request = MagicMock()
    mock_request.headers = missing_or_invalid_auth

    with patch.dict(os.environ, {"ROUTER_API_KEY": "valid-key"}):
        with pytest.raises(HTTPException) as exc_info:
            await responses_api(mock_request)
        assert exc_info.value.status_code == 401


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid_master_key",
    [
        "",
        "DYNAMIC_LITELLM_MASTER_KEY_PLACEHOLDER",
        "LITELLM_MASTER_KEY_PLACEHOLDER",
        "os.environ/LITELLM_MASTER_KEY",
        "YOUR_LITELLM_MASTER_KEY",
    ],
)
async def test_responses_api_invalid_master_key_fail_fast(invalid_master_key):
    """Verify POST /v1/responses fails fast with 500 if server LITELLM_MASTER_KEY is unconfigured or placeholder."""
    mock_request = MagicMock()
    mock_request.json = AsyncMock(return_value={"model": "gpt-4o-mini", "input": "hi"})
    mock_request.headers = {"content-type": "application/json", "Authorization": "Bearer gateway-pass"}

    with (
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": invalid_master_key}),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await responses_api(mock_request)
        assert exc_info.value.status_code == 500
        assert "LiteLLM master key" in exc_info.value.detail


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid_master_key",
    [
        "",
        "DYNAMIC_LITELLM_MASTER_KEY_PLACEHOLDER",
        "LITELLM_MASTER_KEY_PLACEHOLDER",
    ],
)
def test_validate_litellm_master_key_raises_http_500(invalid_master_key):
    """Verify _validate_litellm_master_key helper raises 500 on invalid keys."""
    with patch.dict(os.environ, {"LITELLM_MASTER_KEY": invalid_master_key}):
        with pytest.raises(HTTPException) as exc_info:
            _validate_litellm_master_key()
        assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_authenticate_client_request_case_insensitive():
    """Verify _authenticate_client_request accepts case-insensitive 'bearer' prefix."""
    from router.main import _authenticate_client_request

    mock_request = MagicMock()
    mock_request.headers = {"Authorization": "bearer my-valid-key"}
    with patch.dict(os.environ, {"ROUTER_API_KEY": "my-valid-key"}):
        token = await _authenticate_client_request(mock_request)
        assert token == "my-valid-key"


@pytest.mark.asyncio
async def test_authenticate_client_request_fail_closed_when_empty_keys():
    """Verify _authenticate_client_request raises 401 when no valid server keys are configured."""
    from router.main import _authenticate_client_request
    import sys

    mock_request = MagicMock()
    mock_request.headers = {"Authorization": "Bearer any-token"}
    # Temporarily remove pytest from sys.modules during this test or mock empty valid_keys
    with (
        patch.dict(os.environ, {"ROUTER_API_KEY": "", "LITELLM_MASTER_KEY": "", "GATEWAY_KEY": ""}, clear=True),
        patch.dict(sys.modules, {"pytest": None}),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _authenticate_client_request(mock_request)
        assert exc_info.value.status_code == 401
        assert "Invalid Authorization token" in exc_info.value.detail


@pytest.mark.asyncio
async def test_authenticate_client_request_litellm_virtual_key_valid():
    """Verify _authenticate_client_request validates and caches LiteLLM virtual keys."""
    from router.main import _authenticate_client_request, _VIRTUAL_KEY_CACHE
    import sys

    _VIRTUAL_KEY_CACHE.clear()
    mock_request = MagicMock()
    mock_request.headers = {"Authorization": "Bearer sk-valid-vkey-123"}
    mock_request.state = MagicMock()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "info": {
            "key_alias": "hermes-agent-boy",
            "user_id": "boy-hermes",
            "models": ["all-team-models"],
            "metadata": {"app": "hermes"},
        }
    }

    mock_client = AsyncMock()
    mock_client.get.return_value = mock_resp

    with (
        patch.dict(os.environ, {"ROUTER_API_KEY": "router-secret", "LITELLM_MASTER_KEY": "sk-master"}, clear=True),
        patch.dict(sys.modules, {"pytest": None}),
        patch("router.main.get_http_client", return_value=mock_client),
    ):
        token = await _authenticate_client_request(mock_request)
        assert token == "sk-valid-vkey-123"
        assert mock_request.state.auth_user_id == "boy-hermes"
        assert mock_request.state.auth_key_alias == "hermes-agent-boy"
        assert "sk-valid-vkey-123" in _VIRTUAL_KEY_CACHE

        # Second call should hit the cache without calling LiteLLM again
        mock_client.get.reset_mock()
        token2 = await _authenticate_client_request(mock_request)
        assert token2 == "sk-valid-vkey-123"
        mock_client.get.assert_not_called()


@pytest.mark.asyncio
async def test_authenticate_client_request_litellm_virtual_key_invalid():
    """Verify _authenticate_client_request rejects invalid LiteLLM virtual keys with 401."""
    from router.main import _authenticate_client_request, _VIRTUAL_KEY_CACHE
    import sys

    _VIRTUAL_KEY_CACHE.clear()
    mock_request = MagicMock()
    mock_request.headers = {"Authorization": "Bearer sk-invalid-vkey-456"}
    mock_request.state = MagicMock()

    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.json.return_value = {"error": "Key not found"}

    mock_client = AsyncMock()
    mock_client.get.return_value = mock_resp

    with (
        patch.dict(os.environ, {"ROUTER_API_KEY": "router-secret", "LITELLM_MASTER_KEY": "sk-master"}, clear=True),
        patch.dict(sys.modules, {"pytest": None}),
        patch("router.main.get_http_client", return_value=mock_client),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _authenticate_client_request(mock_request)
        assert exc_info.value.status_code == 401
        assert "Invalid Authorization token" in exc_info.value.detail


@pytest.mark.anyio
async def test_responses_api_langfuse_edge_cases_and_stream_cancel():
    """Cover Langfuse non-fatal update/span errors, empty session, mid-stream error, and GeneratorExit."""
    import router.main as rm

    # 1. Parent update failure + child get_langfuse() returning None + empty session_id
    mock_parent = MagicMock()
    mock_parent.update.side_effect = RuntimeError("update boom")
    mock_lf = MagicMock()
    mock_lf.create_trace_id.return_value = "trace-edge-1"
    mock_lf.start_observation.return_value = mock_parent

    ok_resp = MagicMock(status_code=200, headers={"content-type": "application/json"}, content=b'{"id":"r1"}')
    mock_client = AsyncMock()
    mock_client.post.return_value = ok_resp

    req = MagicMock()
    req.json = AsyncMock(return_value={"model": "gpt-4o-mini", "input": "hello"})
    req.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    with (
        patch("router.main.extract_or_synthesize_session_id", return_value=""),
        patch("router.main.get_langfuse", side_effect=[mock_lf, None]),
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        resp = await responses_api(req)
        assert resp.status_code == 200
        assert "X-Session-ID" not in resp.headers

    # 2. Child start_observation fails + streaming GeneratorExit closes spans cleanly
    async def early_close_stream():
        yield b'data: {"type":"response.created"}\n\n'
        yield b'data: {"type":"response.output_text.delta"}\n\n'

    stream_resp = MagicMock(status_code=200)
    stream_resp.aiter_bytes = early_close_stream
    stream_resp.aclose = AsyncMock()

    mock_client_stream = MagicMock()
    mock_client_stream.build_request.return_value = MagicMock()
    mock_client_stream.send = AsyncMock(return_value=stream_resp)

    mock_lf2 = MagicMock()
    mock_lf2.create_trace_id.return_value = "trace-edge-2"
    mock_lf2.start_observation.side_effect = [mock_parent, RuntimeError("child span boom")]
    mock_parent.reset_mock()
    mock_parent.update.side_effect = None

    req_stream = MagicMock()
    req_stream.json = AsyncMock(return_value={"model": "gpt-4o-mini", "input": "hello", "stream": True})
    req_stream.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}

    with (
        patch("router.main.extract_or_synthesize_session_id", return_value=""),
        patch("router.main.get_langfuse", return_value=mock_lf2),
        patch("router.main.get_http_client", return_value=mock_client_stream),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        s_resp = await responses_api(req_stream)
        assert "X-Session-ID" not in s_resp.headers
        gen = s_resp.body_iterator
        await gen.__anext__()
        await gen.aclose()
        assert mock_parent.end.called

    # 3. Sticky QFN mid-stream exception invokes on_stream_error and cools down x570
    rm.sticky_qfn_router.reset()

    class _BrokenSSE:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("mid-stream boom")

    broken_resp = MagicMock(status_code=200)
    broken_resp.aiter_bytes = lambda: _BrokenSSE()
    broken_resp.aclose = AsyncMock()
    mock_client_broken = MagicMock()
    mock_client_broken.build_request.return_value = MagicMock()
    mock_client_broken.send = AsyncMock(return_value=broken_resp)

    req_broken = MagicMock()
    req_broken.json = AsyncMock(return_value={"model": "local-llm", "input": "hello", "stream": True})
    req_broken.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}
    req_broken.state = MagicMock(auth_key_alias=None, auth_user_id=None)

    with (
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_http_client", return_value=mock_client_broken),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        b_resp = await responses_api(req_broken)
        with pytest.raises(RuntimeError, match="mid-stream boom"):
            async for _ in b_resp.body_iterator:
                pass
    assert rm.sticky_qfn_router.is_cooled_down("x570") is True
    assert rm.sticky_qfn_router._inflight == {"x570": 0, "gx10": 0}
    rm.sticky_qfn_router.reset()


@pytest.mark.anyio
async def test_responses_api_forwards_local_session_extra_headers():
    """POST /v1/responses attaches extra_headers.x-session-id for local models only."""
    mock_lite_resp = MagicMock(
        status_code=200,
        content=b'{"id":"resp_s1","object":"response","status":"completed","output":[]}',
        headers={"content-type": "application/json"},
    )
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_lite_resp

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch("router.main.get_redis", return_value=None),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        req_local = MagicMock()
        req_local.json = AsyncMock(
            return_value={
                "model": "local-llm",
                "input": "Turn on light",
                "extra_headers": {"X-Existing": "yes"},
            }
        )
        req_local.headers = {
            "content-type": "application/json",
            "Authorization": "Bearer test-token",
            "x-session-id": "resp-dp2-sess",
        }
        req_local.state = MagicMock(auth_key_alias=None, auth_user_id=None)
        resp_local = await responses_api(req_local)
        assert resp_local.status_code == 200
        sent_local = mock_client.post.call_args.kwargs["json"]
        assert sent_local["extra_headers"] == {"X-Existing": "yes", "x-session-id": "resp-dp2-sess"}

        mock_client.post.reset_mock()
        req_cloud = MagicMock()
        req_cloud.json = AsyncMock(return_value={"model": "gpt-4o-mini", "input": "hello"})
        req_cloud.headers = {
            "content-type": "application/json",
            "Authorization": "Bearer test-token",
            "x-session-id": "resp-dp2-sess",
        }
        req_cloud.state = MagicMock(auth_key_alias=None, auth_user_id=None)
        resp_cloud = await responses_api(req_cloud)
        assert resp_cloud.status_code == 200
        assert "extra_headers" not in mock_client.post.call_args.kwargs["json"]


@pytest.mark.anyio
async def test_responses_api_lan_auto_switchyard_and_context_prescreen(monkeypatch):
    """POST /v1/responses resolves route/lan-auto + route/auto, pre-screens context, and routes >512K to gx10-llm."""
    from router import main as rm

    monkeypatch.setenv("X570_LLM_MAX_INPUT_TOKENS", "524288")
    rm.sticky_qfn_router.reset()

    # 1. Helper coverage for _responses_body_to_switchyard_payload
    p1 = rm._responses_body_to_switchyard_payload(
        {
            "model": "route/lan-auto",
            "instructions": "Be brief",
            "input": ["plain str", {"role": "user", "content": "structured"}, 42],
        },
        fallback_user_text="fb",
    )
    assert p1["messages"][0] == {"role": "system", "content": "Be brief"}
    assert p1["messages"][1] == {"role": "user", "content": "plain str"}
    assert p1["messages"][2] == {"role": "user", "content": "structured"}

    p2 = rm._responses_body_to_switchyard_payload(
        {"model": "route/lan-auto", "input": "only str"}, fallback_user_text="fb"
    )
    assert p2["messages"] == [{"role": "user", "content": "only str"}]

    p3 = rm._responses_body_to_switchyard_payload({"model": "route/lan-auto"}, fallback_user_text="fallback-msg")
    assert p3["messages"] == [{"role": "user", "content": "fallback-msg"}]

    mock_lite_resp = MagicMock(
        status_code=200,
        content=b'{"id":"resp_lan","object":"response","status":"completed","output":[]}',
        headers={"content-type": "application/json"},
    )
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_lite_resp
    mock_parent_obs = MagicMock()

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.sync_cooldowns_from_valkey", new=AsyncMock()),
        patch("router.main.get_redis", return_value=None),
        patch("router.main._start_request_trace", return_value=("tr-1", mock_parent_obs, None)),
        patch("router.main._evaluate_switchyard_decision", new=AsyncMock(return_value={"answers": {}})),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-master-key"}),
    ):
        # 2. route/lan-auto on /v1/responses sets X-Switchyard-Lan-Only: true and trace metadata
        req_lan = MagicMock()
        req_lan.json = AsyncMock(
            return_value={
                "model": "route/lan-auto",
                "input": "Quick local check",
                "max_output_tokens": 9999999,
            }
        )
        req_lan.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}
        req_lan.state = MagicMock(auth_key_alias=None, auth_user_id=None, auth_allowed_models=None, auth_metadata=None)
        resp_lan = await responses_api(req_lan)
        assert resp_lan.status_code == 200
        assert resp_lan.headers["X-Switchyard-Route"] == "route/lan-auto"
        assert resp_lan.headers["X-Switchyard-Lan-Only"] == "true"
        sent_lan = mock_client.post.call_args.kwargs["json"]
        assert sent_lan["model"] in ("x570-llm", "gx10-llm")
        assert sent_lan["max_output_tokens"] < 9999999
        parent_meta = mock_parent_obs.update.call_args_list[0].kwargs["metadata"]
        assert parent_meta["switchyard_route"] == "route/lan-auto"
        assert parent_meta["switchyard_lan_only"] is True

        # 3. route/auto on /v1/responses exercises decision capture callback
        req_auto = MagicMock()
        req_auto.json = AsyncMock(return_value={"model": "route/auto", "input": "Simple question"})
        req_auto.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}
        req_auto.state = MagicMock(auth_key_alias=None, auth_user_id=None, auth_allowed_models=None, auth_metadata=None)
        resp_auto = await responses_api(req_auto)
        assert resp_auto.status_code == 200
        assert resp_auto.headers["X-Switchyard-Route"] == "route/auto"

        # 4. >512K prompt on /v1/responses for local-llm routes directly to gx10-llm (1M)
        mock_client.post.reset_mock()
        req_large = MagicMock()
        req_large.json = AsyncMock(return_value={"model": "local-llm", "input": "big prompt"})
        req_large.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}
        req_large.state = MagicMock(
            auth_key_alias=None, auth_user_id=None, auth_allowed_models=None, auth_metadata=None
        )
        with patch("router.main.estimate_prompt_tokens", return_value=560_000):
            resp_large = await responses_api(req_large)
        assert resp_large.status_code == 200
        assert resp_large.headers["X-LLM-Backend"] == "gx10"
        assert resp_large.headers["X-LLM-Route-Reason"] == "context_overflow"
        assert mock_client.post.call_args.kwargs["json"]["model"] == "gx10-llm"

        # 5. Direct x570-llm prompt >512K on /v1/responses rejected by context pre-screen (HTTP 400)
        req_over = MagicMock()
        req_over.json = AsyncMock(return_value={"model": "x570-llm", "input": "too big for x570"})
        req_over.headers = {"content-type": "application/json", "Authorization": "Bearer test-token"}
        req_over.state = MagicMock(auth_key_alias=None, auth_user_id=None, auth_allowed_models=None, auth_metadata=None)
        with patch("router.main.estimate_prompt_tokens", return_value=560_000):
            with pytest.raises(HTTPException) as exc_info:
                await responses_api(req_over)
        assert exc_info.value.status_code == 400
        assert "Context window exceeded" in exc_info.value.detail
    rm.sticky_qfn_router.reset()
