import os
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient

os.environ.setdefault("CONFIG_PATH", "router/config.yaml")
os.environ.setdefault("ROUTER_API_KEY", "test-key")
os.environ.setdefault("ROUTER_API_BASE", "http://localhost:8080/v1")
os.environ.setdefault("ROUTER_MODEL_NAME", "qwen-test")
os.environ.setdefault("LITELLM_MASTER_KEY", "test-master-key")

from router.main import app, extract_model_context_length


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
            "model": "x570-llm",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Write a python script"},
            ],
        }
        resp1 = client.post("/v1/chat/completions", json=payload1, headers={"Authorization": "Bearer test-key"})
        sess1 = resp1.headers["x-session-id"]

        # Turn 2: same conversation root + continuation
        payload2 = {
            "model": "x570-llm",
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
            "model": "x570-llm",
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
            "model": "x570-llm",
            "messages": [{"role": "user", "content": "Start conversation"}],
        }
        resp1 = client.post("/v1/chat/completions", json=payload1, headers={"Authorization": "Bearer test-key"})
        sess1 = resp1.headers["x-session-id"]

        # Turn 2: User + Assistant + User
        payload2 = {
            "model": "x570-llm",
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


@pytest.mark.parametrize(
    "model_name",
    [
        "openrouter-auto-code",
        "openrouter-auto",
        "openrouter-muse-ember",
        "openrouter-gpt-6.2-sol",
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
        assert "route/auto" in models_by_id
        assert "llm-routing-auto-free" not in models_by_id
        assert "llm-routing-auto-ollama" not in models_by_id
        assert "llm-routing-ollama" not in models_by_id
        assert "llm-routing-auto-agy" not in models_by_id
        assert "llm-routing-auto-agy-ollama" not in models_by_id
        assert models_by_id["route/auto"]["context_length"] == 262144
        assert models_by_id["route/auto"]["max_tokens"] == 262144
        assert models_by_id["route/auto"]["max_input_tokens"] == 262144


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
            {"id": "openrouter-auto-code", "max_input_tokens": 2000000},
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

        assert models_by_id["openrouter-auto-code"]["context_length"] == 2000000
        assert models_by_id["openrouter-auto-code"]["max_tokens"] == 2000000

        assert models_by_id["local-qwen-vl"]["context_length"] == 65536
        assert models_by_id["local-qwen-vl"]["max_tokens"] == 65536

        assert models_by_id["custom-model"]["context_length"] == 32768
        assert models_by_id["custom-model"]["max_tokens"] == 32768

        # Embedding model with no context fields remains intact
        assert "context_length" not in models_by_id["embedding-model"]

        # Switchyard routing models inherit dynamically from local-llm
        assert models_by_id["route/auto"]["context_length"] == 262144
        assert models_by_id["route/auto"]["max_tokens"] == 262144
        assert "llm-routing-auto-free" not in models_by_id
        assert "llm-routing-auto-agy" not in models_by_id
        assert "llm-routing-ollama" not in models_by_id


@pytest.mark.parametrize(
    "vkey_models",
    [
        [],
        ["all-proxy-models"],
        ["all-team-models"],
        ["*"],
        ["  "],
        None,
    ],
)
def test_virtual_key_unrestricted_models_helper_and_catalog(vkey_models):
    """Unrestricted virtual keys keep full /v1/models catalog and model access."""
    client = TestClient(app)
    mock_response = MagicMock(status_code=200)
    mock_response.json.return_value = {
        "data": [
            {"id": "local-llm", "max_input_tokens": 262144},
            {"id": "local-llm-gx10", "max_input_tokens": 262144},
            {"id": "openrouter-auto", "max_input_tokens": 2000000},
        ]
    }
    mock_http = AsyncMock()
    mock_http.get.return_value = mock_response
    mock_http.post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"id": "c1", "choices": [{"message": {"content": "ok"}}]}),
        headers={},
    )
    vkey_info = {"user_id": "u-open", "key_alias": "open-key", "metadata": {}, "aliases": {}}
    if vkey_models is not None:
        vkey_info["models"] = vkey_models

    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main._validate_litellm_virtual_key", AsyncMock(return_value=vkey_info)),
        patch("router.main.sync_cooldowns_from_valkey", AsyncMock()),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.save_persisted_stats", AsyncMock()),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        models_resp = client.get("/v1/models", headers={"Authorization": "Bearer sk-open-vkey"})
        assert models_resp.status_code == 200
        ids = {m["id"] for m in models_resp.json()["data"]}
        assert {"route/auto", "local-llm", "local-llm-gx10", "openrouter-auto"} <= ids
        assert "llm-routing-auto-free" not in ids

        chat_resp = client.post(
            "/v1/chat/completions",
            json={"model": "openrouter-auto", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer sk-open-vkey"},
        )
        assert chat_resp.status_code == 200


def test_virtual_key_acl_enforced_across_endpoints_and_models():
    """Restricted virtual keys filter /v1/models and block disallowed models with 403 across endpoints."""
    client = TestClient(app)
    vkey_info = {
        "user_id": "florent",
        "key_alias": "florent",
        "models": ["local-llm", "local-llm-gx10"],
        "aliases": {"strata-qwen": "local-llm"},
        "metadata": {"local_llm_primary": "gx10"},
    }
    mock_models_resp = MagicMock(status_code=200)
    mock_models_resp.json.return_value = {
        "data": [
            {"id": "local-llm", "max_input_tokens": 262144},
            {"id": "local-llm-x570", "max_input_tokens": 262144},
            {"id": "local-llm-gx10", "max_input_tokens": 262144},
            {"id": "openrouter-auto", "max_input_tokens": 2000000},
        ]
    }
    mock_ok_chat = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"id": "c1", "choices": [{"message": {"content": "ok"}}]}),
        headers={},
    )
    mock_ok_resp = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"id": "resp-1", "output": []}),
        headers={"content-type": "application/json"},
    )
    mock_http = AsyncMock()
    mock_http.get.return_value = mock_models_resp
    mock_http.post.side_effect = [mock_ok_chat, mock_ok_chat, mock_ok_resp]
    validate_mock = AsyncMock(return_value=vkey_info)

    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main._validate_litellm_virtual_key", validate_mock),
        patch("router.main.sync_cooldowns_from_valkey", AsyncMock()),
        patch("router.main.get_redis", return_value=None),
        patch("router.main.get_langfuse", return_value=None),
        patch("router.main.save_persisted_stats", AsyncMock()),
        patch("router.main.sticky_qfn_router.reset"),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        headers = {"Authorization": "Bearer sk-restricted-florent"}

        # /v1/models filtered strictly to key's allowed models
        m_resp = client.get("/v1/models", headers=headers)
        assert m_resp.status_code == 200
        assert [m["id"] for m in m_resp.json()["data"]] == ["local-llm", "local-llm-gx10"]

        # Disallowed models -> 403 on chat/completions, responses, decisions
        for bad_model in ("openrouter-auto", "local-llm-x570"):
            r_bad_chat = client.post(
                "/v1/chat/completions",
                json={"model": bad_model, "messages": [{"role": "user", "content": "hi"}]},
                headers=headers,
            )
            assert r_bad_chat.status_code == 403
            assert bad_model in r_bad_chat.json()["detail"]

        r_bad_resp = client.post(
            "/v1/responses",
            json={"model": "openrouter-auto", "input": "hi"},
            headers=headers,
        )
        assert r_bad_resp.status_code == 403

        r_bad_dec = client.post("/v1/decisions", json={"questions": {}}, headers=headers)
        assert r_bad_dec.status_code == 403

        # Non-dict JSON body on /v1/decisions resolves to local-classifier -> 403 for restricted key
        r_bad_dec_list = client.post("/v1/decisions", json=[], headers=headers)
        assert r_bad_dec_list.status_code == 403

        # Allowed models (alias strata-qwen -> local-llm, direct local-llm-gx10, responses local-llm) -> 200
        r_alias = client.post(
            "/v1/chat/completions",
            json={"model": "strata-qwen", "messages": [{"role": "user", "content": "hi"}]},
            headers=headers,
        )
        assert r_alias.status_code == 200

        r_gx10 = client.post(
            "/v1/chat/completions",
            json={"model": "local-llm-gx10", "messages": [{"role": "user", "content": "hi"}]},
            headers=headers,
        )
        assert r_gx10.status_code == 200

        r_ok_resp = client.post(
            "/v1/responses",
            json={"model": "local-llm", "input": "hi"},
            headers=headers,
        )
        assert r_ok_resp.status_code == 200


def test_proxy_models_header_edge_cases():
    """Static keys, malformed/missing auth, and unknown sk- keys return unfiltered /v1/models without crashing."""
    client = TestClient(app)
    mock_models_resp = MagicMock(status_code=200)
    mock_models_resp.json.return_value = {"data": [{"id": "local-llm", "max_input_tokens": 262144}]}
    mock_http = AsyncMock()
    mock_http.get.return_value = mock_models_resp
    validate_mock = AsyncMock(return_value=None)

    with (
        patch("router.main.get_http_client", return_value=mock_http),
        patch("router.main._validate_litellm_virtual_key", validate_mock),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "sk-master-static"}),
    ):
        # Static sk-* key must NOT call _validate_litellm_virtual_key
        r_static = client.get("/v1/models", headers={"Authorization": "Bearer sk-master-static"})
        assert r_static.status_code == 200
        validate_mock.assert_not_called()

        # Unknown sk-* key calls _validate_litellm_virtual_key, gets None, returns full catalog
        r_unknown = client.get("/v1/models", headers={"Authorization": "Bearer sk-unknown-key"})
        assert r_unknown.status_code == 200
        assert validate_mock.await_count == 1
        assert len(r_unknown.json()["data"]) > 1

        # Missing / malformed auth header does not break /v1/models
        for hdrs in ({}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer   "}):
            r_hdr = client.get("/v1/models", headers=hdrs)
            assert r_hdr.status_code == 200


def test_local_session_extra_headers_forwarding_and_merging():
    """Local backends receive x-session-id via LiteLLM extra_headers; cloud models do not."""
    from router.main import _apply_local_session_extra_headers

    # Helper unit edge cases: non-local, empty/whitespace, CRLF/NUL injection, merge, case dedup, non-mapping
    body_cloud: dict = {"model": "openrouter-auto"}
    _apply_local_session_extra_headers(body_cloud, model_name="openrouter-auto", session_id="sess-1")
    assert "extra_headers" not in body_cloud

    body_empty: dict = {"model": "x570-llm"}
    _apply_local_session_extra_headers(body_empty, model_name="x570-llm", session_id="   ")
    assert "extra_headers" not in body_empty

    body_crlf: dict = {"model": "x570-llm"}
    _apply_local_session_extra_headers(body_crlf, model_name="x570-llm", session_id="bad\r\nInjected: 1")
    assert "extra_headers" not in body_crlf

    orig_extra = {"X-Custom": "keep", "X-Session-ID": "stale", 123: "non-str-key"}
    body_merge: dict = {"model": "x570-llm-vl", "extra_headers": orig_extra}
    _apply_local_session_extra_headers(body_merge, model_name="x570-llm-vl", session_id="  sess-fresh  ")
    assert body_merge["extra_headers"] == {"X-Custom": "keep", 123: "non-str-key", "x-session-id": "sess-fresh"}
    # Original caller dict is never mutated in place
    assert orig_extra["X-Session-ID"] == "stale"

    body_non_mapping: dict = {"model": "gx10-llm", "extra_headers": "not-a-dict"}
    _apply_local_session_extra_headers(body_non_mapping, model_name="gx10-llm", session_id="sess-gx10")
    assert body_non_mapping["extra_headers"] == {"x-session-id": "sess-gx10"}

    # End-to-end /v1/chat/completions forwarding for x570-llm, local-llm, gx10-llm vs openrouter-auto
    client = TestClient(app)
    mock_response = MagicMock(status_code=200)
    mock_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch("router.main.get_http_client", return_value=mock_client),
        patch("router.main.get_redis", return_value=None),
        patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}),
    ):
        for local_model in ("x570-llm", "local-llm", "gx10-llm"):
            mock_client.post.reset_mock()
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": local_model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "extra_headers": {"X-Trace": "t1"},
                },
                headers={"Authorization": "Bearer test-key", "X-Session-ID": "dp2-stick-42"},
            )
            assert resp.status_code == 200
            sent = mock_client.post.call_args.kwargs["json"]
            assert sent["extra_headers"] == {"X-Trace": "t1", "x-session-id": "dp2-stick-42"}

        mock_client.post.reset_mock()
        resp_cloud = client.post(
            "/v1/chat/completions",
            json={"model": "openrouter-auto", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer test-key", "X-Session-ID": "dp2-stick-42"},
        )
        assert resp_cloud.status_code == 200
        sent_cloud = mock_client.post.call_args.kwargs["json"]
        assert "extra_headers" not in sent_cloud
