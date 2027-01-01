"""Model Registry Synchronization Engine for LiteLLM DB Models.

Unifies model naming under clean generic & server-scoped conventions:
  - local-llm / local-llm-vl / local-llm-hass (pooled LAN routes, strictly LAN-only)
  - x570-llm* / gx10-llm* (direct single-host LAN endpoints, no cross-host fallback)
  - local-classifier / local-embed / local-stt (local utility backends)
  - ollama-* (Ollama cloud/local models)
  - openrouter-* (OpenRouter models)

Idempotent: inspects existing DB models, prunes duplicate deployments,
updates changed configurations, and registers new models.
Fails closed: if /model/info cannot be fetched, never blindly creates duplicates.

Write-only params: GET /model/info never returns api_key (and masks any other credential-like
param), so those cannot be compared with what was written. An HMAC of their desired values,
keyed with the master key, is stored on the deployment (model_info.llm_routing_write_only_digest)
and compared instead: an unchanged deployment is not PATCHed, a changed key still is.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger("model_sync")

DEPRECATED_MODEL_NAMES = [
    "ollama/GPT-5.6 Luna (max)",
    "ollama/gpt-5.6-luna",
    "gpt-5.6-luna",
    "gpt-4o-mini-tts",
    "tts-1",
    "ollama-gpt-5.6-luna",
    "ollama-gpt-5.6-luna-max",
    "openrouter-tts",
    "strata-qwen",
    "locallama-strata",
    "gb10-strata",
    "strata-qwen-hass",
    "strata-qwen-vl",
    "locallama-qwen",
    "local-qwen",
    "locallama-qwen-hass",
    "local-qwen-hass",
    "locallama-qwen-vl",
    "local-qwen-vl",
    "locallama-qwen-routing",
    "local-qwen-routing",
    "locallama-nomic-embed",
    "local-nomic-embed",
    "locallama-whisper",
    "whisper-1",
    "gpt-4o",
    "gpt-4o-mini",
    "agy-gemini",
    "agy-gemini-sse",
    "agy-opus",
    "agy-opus-sse",
    "agy-sonnet",
    "agy-sonnet-sse",
    "agy-gptoss",
    "agy-gptoss-sse",
    "llm-routing-agy",
    "llm-routing-agy-sse",
    "agy-sse",
    "openrouter-gpt-5.6-luna",
    "openrouter-gpt-5.6-luna-max",
    "openrouter-deepseek-v4-flash",
    "ollama-deepseek-v4-pro",
    "ollama-deepseek-v4-flash",
    "llm-routing-ollama",
    "llm-routing-auto-ollama",
    "agent-simple-core",
    "agent-medium-core",
    "agent-complex-core",
    "agent-reasoning-core",
    "agent-advanced-core",
    "llm-routing-auto-free",
    "openrouter-pareto-code",
    "openrouter-deepseek-flash-latest",
]


# Heterogeneous per-host L1 sampling defaults (AGENTS.md L1):
# - x570 (Muse Glimmer 1.5 UD-Q4_K_XL on stock llama.cpp): temp 1.0, top_p 0.95, top_k 64.
# - gx10 (Mistral 5 Nano 95B-A7B MXFP4 on Basalt v0.10.0): temp 1.0, top_p 1.0, min_p 0.005, top_k 0.
# - *-hass and *-vl aliases add reasoning_effort="low" (never "none", which stock llama.cpp drops
#   to xhigh). Must match the deployments in litellm/config.yaml identically.
X570_SAMPLING: dict[str, Any] = {"temperature": 1.0, "top_p": 0.95}
X570_EXTRA_BODY: dict[str, Any] = {"top_k": 64}
GX10_SAMPLING: dict[str, Any] = {"temperature": 1.0, "top_p": 1.0}
GX10_EXTRA_BODY: dict[str, Any] = {"min_p": 0.005, "top_k": 0}
DEFAULT_GX10_VL_REASONING_BUDGET_TOKENS = 128
DEFAULT_GX10_HASS_REASONING_BUDGET_TOKENS = 128
DEFAULT_X570_MAX_INPUT_TOKENS = 1048576
X570_MAX_INPUT_TOKEN_MODELS: frozenset[str] = frozenset({"x570-llm", "x570-llm-hass", "x570-llm-vl", "local-llm-x570"})
GX10_VL_EXTRA_BODY: dict[str, Any] = {
    **GX10_EXTRA_BODY,
    "reasoning_budget_tokens": DEFAULT_GX10_VL_REASONING_BUDGET_TOKENS,
}
GX10_HASS_EXTRA_BODY: dict[str, Any] = {
    **GX10_EXTRA_BODY,
    "reasoning_budget_tokens": DEFAULT_GX10_HASS_REASONING_BUDGET_TOKENS,
}
LOW_REASONING_EFFORT: dict[str, Any] = {"reasoning_effort": "low"}
OPENROUTER_COOLDOWN_POLICY: dict[str, Any] = {
    "allowed_fails_policy": {
        "TimeoutErrorAllowedFails": 2,
        "InternalServerErrorAllowedFails": 2,
        "RateLimitErrorAllowedFails": 2,
    },
    "cooldown_time": 30,
}


def _env_pos_int(env_name: str, default: int) -> int:
    """Parse a positive integer from the environment, falling back to default."""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        if val > 0:
            return val
    except ValueError:
        pass
    logger.warning("Invalid %s=%r; defaulting to %d", env_name, raw, default)
    return default


def resolve_x570_max_input_tokens() -> int:
    """Resolve optional positive-integer X570_LLM_MAX_INPUT_TOKENS override (default 1048576)."""
    return _env_pos_int("X570_LLM_MAX_INPUT_TOKENS", DEFAULT_X570_MAX_INPUT_TOKENS)


def _openrouter_cooldown_model_info() -> dict[str, Any]:
    """Return a fresh model_info dict with public visibility and OpenRouter cooldown overrides."""
    return {
        "is_public_model_group": True,
        "allowed_fails_policy": dict(OPENROUTER_COOLDOWN_POLICY["allowed_fails_policy"]),
        "cooldown_time": OPENROUTER_COOLDOWN_POLICY["cooldown_time"],
    }


# LiteLLM's GET /model/info (remove_sensitive_info_from_deployment, checked on v1.108.0) pops these
# litellm_params and masks every other key, at any depth, with one of _MASKED_SEGMENTS as an
# underscore/hyphen segment unless a segment is "cost" (SensitiveDataMasker). Compared as plain
# values they always differ: every deployment with an api_key was re-PATCHed on every run.
_POPPED_PARAMS = frozenset(
    {
        "api_key",
        "client_secret",
        "vertex_credentials",
        "vertex_ai_credentials",
        "aws_access_key_id",
        "aws_secret_access_key",
    }
)
_MASKED_SEGMENTS = frozenset(
    {
        "password",
        "secret",
        "key",
        "token",
        "auth",
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "access",
        "private",
        "certificate",
        "fingerprint",
        "tenancy",
    }
)
WRITE_ONLY_DIGEST_KEY = "llm_routing_write_only_digest"


def _masked_name(name: Any) -> bool:
    segments = str(name).lower().replace("-", "_").split("_")
    return "cost" not in segments and any(segment in _MASKED_SEGMENTS for segment in segments)


def _contains_masked(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_masked_name(k) or _contains_masked(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_contains_masked(item) for item in value)
    return False


def is_write_only_param(name: str, value: Any) -> bool:
    """True when GET /model/info cannot show this litellm_param as it was written."""
    return name in _POPPED_PARAMS or _masked_name(name) or _contains_masked(value)


class ModelInfoFetchError(Exception):
    """Raised when /model/info cannot be fetched reliably from LiteLLM."""


class ModelRegistrySync:
    """Manages idempotent synchronization of models in LiteLLM's PostgreSQL database."""

    def __init__(
        self,
        litellm_url: str,
        master_key: str,
        llama_server_url: str = "http://127.0.0.1:8083",
        whisper_server_url: str = "http://127.0.0.1:8084",
        classifier_url: str = "http://127.0.0.1:8086",
        gx10_llm_url: str = "http://192.168.0.31:8080",
        x570_llm_url: str = "http://127.0.0.1:8087",
        ollama_api_base: str = "https://api.ollama.com",
        openrouter_api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.litellm_url = litellm_url.rstrip("/")
        self.master_key = master_key
        self.llama_server_url = llama_server_url.rstrip("/")
        self.whisper_server_url = whisper_server_url.rstrip("/")
        self.classifier_url = classifier_url.rstrip("/")
        self.gx10_llm_url = gx10_llm_url.rstrip("/")
        self.x570_llm_url = x570_llm_url.rstrip("/")
        self.ollama_api_base = ollama_api_base.rstrip("/")
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.ollama_api_key = os.getenv("OLLAMA_API_KEY", "")
        self._external_client = client
        self._owned_client: httpx.AsyncClient | None = None

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.master_key}",
            "Content-Type": "application/json",
        }

    async def __aenter__(self) -> ModelRegistrySync:
        if self._external_client is None and self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=15.0)
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close owned HTTP client if one was created."""
        if self._owned_client is not None:
            try:
                await self._owned_client.aclose()
            except Exception as e:
                logger.debug(f"Error closing owned client: {e}")
            finally:
                self._owned_client = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=15.0)
        return self._owned_client

    async def get_existing_models(self) -> dict[str, list[dict[str, Any]]]:
        """Fetch all models from LiteLLM and group them by model_name.

        Fails closed by raising ModelInfoFetchError on network/HTTP errors.
        """
        client = await self._get_client()
        try:
            resp = await client.get(
                f"{self.litellm_url}/model/info",
                headers=self.headers,
                timeout=10.0,
            )
            if resp.status_code != 200:
                logger.error(f"Failed to fetch /model/info: HTTP {resp.status_code}")
                raise ModelInfoFetchError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json().get("data", [])
            grouped: dict[str, list[dict[str, Any]]] = {}
            for item in data:
                name = item.get("model_name")
                if not name:
                    continue
                grouped.setdefault(name, []).append(item)
            return grouped
        except ModelInfoFetchError:
            raise
        except Exception as e:
            logger.error(f"Error fetching existing models from LiteLLM: {e}")
            raise ModelInfoFetchError(str(e)) from e

    async def prune_duplicates(
        self,
        grouped_models: dict[str, list[dict[str, Any]]],
        managed_names: set[str] | None = None,
    ) -> int:
        """Prune duplicate deployments for managed models in LiteLLM DB, keeping the latest."""
        client = await self._get_client()
        pruned = 0
        for model_name, deployments in grouped_models.items():
            if managed_names is not None and model_name not in managed_names:
                continue

            if len(deployments) <= 1:
                continue

            # Sort deployments by updated_at or created_at if present
            sorted_deps = sorted(
                deployments,
                key=lambda d: str(
                    (d.get("model_info") or {}).get("updated_at") or (d.get("model_info") or {}).get("created_at") or ""
                ),
            )

            # Keep the last deployment, delete preceding duplicates
            to_delete = sorted_deps[:-1]
            for dep in to_delete:
                model_info = dep.get("model_info") or {}
                model_id = model_info.get("id")
                if not model_id or not model_info.get("db_model"):
                    continue
                try:
                    resp = await client.post(
                        f"{self.litellm_url}/model/delete",
                        headers=self.headers,
                        json={"id": model_id},
                        timeout=10.0,
                    )
                    if resp.status_code == 200:
                        pruned += 1
                        logger.info(f"Pruned duplicate deployment {model_id} for '{model_name}'")
                    else:
                        logger.warning(
                            f"Failed to delete duplicate {model_id} for '{model_name}': HTTP {resp.status_code}"
                        )
                except Exception as e:
                    logger.warning(f"Exception deleting duplicate {model_id} for '{model_name}': {e}")
        return pruned

    async def remove_stale_models(
        self,
        grouped_models: dict[str, list[dict[str, Any]]],
        stale_names: list[str] | None = None,
    ) -> int:
        """Remove deprecated / non-standard models from LiteLLM DB."""
        if stale_names is None:
            stale_names = DEPRECATED_MODEL_NAMES

        client = await self._get_client()
        removed = 0
        for name in stale_names:
            deployments = grouped_models.get(name, [])
            for dep in deployments:
                model_info = dep.get("model_info") or {}
                model_id = model_info.get("id")
                if not model_id or not model_info.get("db_model"):
                    continue
                try:
                    resp = await client.post(
                        f"{self.litellm_url}/model/delete",
                        headers=self.headers,
                        json={"id": model_id},
                        timeout=10.0,
                    )
                    if resp.status_code == 200:
                        removed += 1
                        logger.info(f"Removed deprecated model '{name}' (id: {model_id})")
                except Exception as e:
                    logger.warning(f"Exception deleting deprecated model '{name}': {e}")
        return removed

    def build_x570_models(self) -> list[dict[str, Any]]:
        """Build model definitions for the x570 inference server (Muse Glimmer 1.5 on llama.cpp)."""
        x570_base = self.x570_llm_url if self.x570_llm_url.endswith("/v1") else f"{self.x570_llm_url}/v1"
        x570_max_input = resolve_x570_max_input_tokens()
        return [
            {
                "model_name": "local-llm",
                "litellm_params": {
                    "model": "openai/x570-llm",
                    "api_base": x570_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    "stream_timeout": 120,
                    **X570_SAMPLING,
                    "extra_body": dict(X570_EXTRA_BODY),
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": DEFAULT_X570_MAX_INPUT_TOKENS,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "local-llm-x570",
                "litellm_params": {
                    "model": "openai/x570-llm",
                    "api_base": x570_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    "stream_timeout": 120,
                    **X570_SAMPLING,
                    "extra_body": dict(X570_EXTRA_BODY),
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": x570_max_input,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "x570-llm",
                "litellm_params": {
                    "model": "openai/x570-llm",
                    "api_base": x570_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    **X570_SAMPLING,
                    "extra_body": dict(X570_EXTRA_BODY),
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": x570_max_input,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "x570-llm-hass",
                "litellm_params": {
                    "model": "openai/x570-llm",
                    "api_base": x570_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    **X570_SAMPLING,
                    "extra_body": dict(X570_EXTRA_BODY),
                    **LOW_REASONING_EFFORT,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": x570_max_input,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "x570-llm-vl",
                "litellm_params": {
                    "model": "openai/x570-llm",
                    "api_base": x570_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    **X570_SAMPLING,
                    "extra_body": dict(X570_EXTRA_BODY),
                    **LOW_REASONING_EFFORT,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": x570_max_input,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                # Pooled Home Assistant Assist route: x570 primary (0.39s TTFT, 8 slots);
                # LAN-only fallback (gx10-llm-hass) and deployment cooldown live in litellm/config.yaml.
                "model_name": "local-llm-hass",
                "litellm_params": {
                    "model": "openai/x570-llm",
                    "api_base": x570_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    **X570_SAMPLING,
                    "extra_body": dict(X570_EXTRA_BODY),
                    **LOW_REASONING_EFFORT,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": DEFAULT_X570_MAX_INPUT_TOKENS,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
        ]

    def build_gx10_models(self) -> list[dict[str, Any]]:
        """Build model definitions for the GX10 inference server (Mistral 5 Nano on Basalt)."""
        gx10_base = self.gx10_llm_url if self.gx10_llm_url.endswith("/v1") else f"{self.gx10_llm_url}/v1"
        vl_budget = _env_pos_int("GX10_VL_REASONING_BUDGET_TOKENS", DEFAULT_GX10_VL_REASONING_BUDGET_TOKENS)
        hass_budget = _env_pos_int("GX10_HASS_REASONING_BUDGET_TOKENS", DEFAULT_GX10_HASS_REASONING_BUDGET_TOKENS)
        return [
            {
                "model_name": "gx10-llm",
                "litellm_params": {
                    # Every GX10 deployment sends the single served model ID (Basalt accepts one alias).
                    "model": "openai/gx10-llm",
                    "api_base": gx10_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    **GX10_SAMPLING,
                    "extra_body": dict(GX10_EXTRA_BODY),
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": 1048576,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "local-llm-gx10",
                "litellm_params": {
                    "model": "openai/gx10-llm",
                    "api_base": gx10_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    "stream_timeout": 120,
                    **GX10_SAMPLING,
                    "extra_body": dict(GX10_EXTRA_BODY),
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": 1048576,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "gx10-llm-hass",
                "litellm_params": {
                    "model": "openai/gx10-llm",
                    "api_base": gx10_base,
                    "api_key": "local-token",
                    "request_timeout": 600,
                    **GX10_SAMPLING,
                    "extra_body": {**GX10_EXTRA_BODY, "reasoning_budget_tokens": hass_budget},
                    **LOW_REASONING_EFFORT,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": 1048576,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "gx10-llm-vl",
                "litellm_params": {
                    "model": "openai/gx10-llm",
                    "api_base": gx10_base,
                    "api_key": "local-token",
                    "request_timeout": 500,
                    **GX10_SAMPLING,
                    "extra_body": {**GX10_EXTRA_BODY, "reasoning_budget_tokens": vl_budget},
                    **LOW_REASONING_EFFORT,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": 1048576,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
            {
                # Canonical vision/OCR route (TASK-353): GX10 first; LAN-only fallback (x570-llm-vl)
                # and deployment cooldown live in litellm/config.yaml.
                "model_name": "local-llm-vl",
                "litellm_params": {
                    "model": "openai/gx10-llm",
                    "api_base": gx10_base,
                    "api_key": "local-token",
                    "request_timeout": 500,
                    **GX10_SAMPLING,
                    "extra_body": {**GX10_EXTRA_BODY, "reasoning_budget_tokens": vl_budget},
                    **LOW_REASONING_EFFORT,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 262144,
                    "max_input_tokens": 1048576,
                    "supports_vision": True,
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "is_public_model_group": True,
                },
            },
        ]

    def build_local_utility_models(self) -> list[dict[str, Any]]:
        """Build model definitions for local host utility services (classifier, embeddings, STT)."""
        llama_base = self.llama_server_url if self.llama_server_url.endswith("/v1") else f"{self.llama_server_url}/v1"
        whisper_base = (
            self.whisper_server_url if self.whisper_server_url.endswith("/v1") else f"{self.whisper_server_url}/v1"
        )
        return [
            {
                "model_name": "local-classifier",
                "litellm_params": {
                    "model": "openai/local-classifier",
                    "api_base": self.classifier_url,
                    "api_key": "local-token",
                    "request_timeout": 60,
                },
                "model_info": {
                    "mode": "chat",
                    "max_tokens": 8192,
                    "max_input_tokens": 8192,
                    "supports_vision": False,
                    "supports_reasoning": False,
                    "supports_function_calling": False,
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "local-embed",
                "litellm_params": {
                    "model": "openai/local-embed",
                    "api_base": llama_base,
                    "api_key": "local-token",
                    "request_timeout": 30,
                },
                "model_info": {
                    "mode": "embedding",
                    "is_public_model_group": True,
                },
            },
            {
                "model_name": "local-stt",
                "litellm_params": {
                    "model": "openai/local-stt",
                    "api_base": whisper_base,
                    "api_key": "local-token",
                    "request_timeout": 60,
                },
                "model_info": {
                    "mode": "audio_transcription",
                    "is_public_model_group": True,
                },
            },
        ]

    def build_ollama_models(self) -> list[dict[str, Any]]:
        """Return Ollama Cloud models (retired; pruned via DEPRECATED_MODEL_NAMES)."""
        return []

    def build_openrouter_models(self) -> list[dict[str, Any]]:
        """Register routing only; provider metadata belongs to the reconciler.

        Existing explicit fields are preserved as overrides/adoption-needed, not
        silently claimed or removed. New deployments omit invented limits,
        prices, capabilities and mode so the exact catalog can populate them.
        """
        return [
            {
                "model_name": "openrouter-auto",
                "litellm_params": {
                    "model": "openrouter/openrouter/auto",
                    "request_timeout": 120,
                },
                "model_info": _openrouter_cooldown_model_info(),
            },
            {
                "model_name": "openrouter-auto-code",
                "litellm_params": {
                    "model": "openrouter/openrouter/auto-code",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                    "drop_params": True,
                    "request_timeout": 120,
                },
                "model_info": _openrouter_cooldown_model_info(),
            },
            {
                "model_name": "openrouter-muse-ember",
                "litellm_params": {
                    "model": "openrouter/meta/muse-ember-1.1",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                    "drop_params": True,
                    "request_timeout": 120,
                },
                "model_info": _openrouter_cooldown_model_info(),
            },
            {
                "model_name": "openrouter-gpt-6.2-sol",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-6.2-sol",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                    "drop_params": True,
                    "request_timeout": 120,
                },
                "model_info": {"is_public_model_group": True},
            },
        ]

    def build_legacy_aliases(self) -> list[dict[str, Any]]:
        """Legacy aliases removed: all clients use canonical provider-model names."""
        return []

    def write_only_digest(self, litellm_params: dict[str, Any]) -> str | None:
        """HMAC-SHA256 of the write-only params of a desired spec, or None when it has none.

        Keyed with the master key, so the stored value reveals nothing about the credentials it
        covers. Rotating the master key changes every digest: one re-PATCH per deployment.
        """
        hidden = {k: v for k, v in litellm_params.items() if is_write_only_param(k, v)}
        if not hidden:
            return None
        canonical = json.dumps(hidden, sort_keys=True, separators=(",", ":"), default=str)
        mac = hmac.new(self.master_key.encode(), canonical.encode(), hashlib.sha256).hexdigest()
        return f"hmac-sha256:{mac}"

    async def upsert_model(
        self,
        payload: dict[str, Any],
        existing_grouped: dict[str, list[dict[str, Any]]],
    ) -> tuple[str, bool]:
        """Idempotently register or update a model in LiteLLM DB."""
        client = await self._get_client()
        name = payload["model_name"]
        deployments = existing_grouped.get(name, [])
        new_params = payload.get("litellm_params") or {}
        new_info = payload.get("model_info") or {}
        digest = self.write_only_digest(new_params)

        if not deployments:
            new_payload = payload
            if digest is not None:
                new_payload = {**payload, "model_info": {**new_info, WRITE_ONLY_DIGEST_KEY: digest}}
            try:
                resp = await client.post(
                    f"{self.litellm_url}/model/new",
                    headers=self.headers,
                    json=new_payload,
                    timeout=10.0,
                )
                if resp.status_code in (200, 201):
                    logger.info(f"Registered new DB model: {name}")
                    return ("created", True)
                logger.warning(f"Failed to register model '{name}': HTTP {resp.status_code} - {resp.text[:200]}")
                return ("failed", False)
            except Exception as e:
                logger.warning(f"Exception registering model '{name}': {e}")
                return ("error", False)

        # Model already exists. Compare config to determine if update is necessary.
        existing_dep = deployments[-1]
        model_info = existing_dep.get("model_info") or {}
        model_id = model_info.get("id")

        if not model_id or not model_info.get("db_model"):
            # Static yaml model or missing ID - register DB override if needed
            return ("unchanged", False)

        current_params = existing_dep.get("litellm_params") or {}

        # Compare the litellm_params /model/info shows. The write-only ones never come back, so
        # the digest of what was last written stands in for them: a changed key is still applied.
        params_drift = any(current_params.get(k) != v for k, v in new_params.items() if not is_write_only_param(k, v))
        digest_drift = digest is not None and model_info.get(WRITE_ONLY_DIGEST_KEY) != digest

        # Compare every configured field, excluding identity and volatile server fields.
        volatile_info = {"id", "db_model", "created_at", "updated_at"}
        info_changes = {k: v for k, v in new_info.items() if k not in volatile_info and model_info.get(k) != v}
        info_drift = bool(info_changes)

        if not params_drift and not digest_drift and not info_drift:
            return ("unchanged", False)

        # Supported partial PATCH merges metadata without replacing provenance or
        # unrelated fields. Never send existing secrets back from /model/info: the
        # params sent are the desired spec, write-only ones included.
        update_info: dict[str, Any] = {"id": model_id, **info_changes}
        if digest is not None:
            update_info[WRITE_ONLY_DIGEST_KEY] = digest
        update_payload = {
            "litellm_params": new_params,
            "model_info": update_info,
        }

        try:
            resp = await client.patch(
                f"{self.litellm_url}/model/{quote(str(model_id), safe='')}/update",
                headers=self.headers,
                json=update_payload,
                timeout=10.0,
            )
            if resp.status_code == 200:
                logger.info(f"Updated DB model '{name}' (id: {model_id}) with new parameters")
                return ("updated", True)
            logger.warning(f"Failed to update model '{name}': HTTP {resp.status_code} - {resp.text[:200]}")
            return ("failed", False)
        except Exception as e:
            logger.warning(f"Exception updating model '{name}': {e}")
            return ("error", False)

    async def sync_all_models(self) -> dict[str, int]:
        """Run full synchronization pass: deduplicate, clean stale, discover, and upsert.

        Fails closed: if existing models cannot be fetched, aborts immediately.
        """
        results = {
            "pruned_duplicates": 0,
            "removed_stale": 0,
            "created": 0,
            "updated": 0,
            "unchanged": 0,
            "failed": 0,
        }

        try:
            existing = await self.get_existing_models()
        except ModelInfoFetchError as e:
            logger.error(f"Aborting model sync: unable to retrieve existing models ({e})")
            results["failed"] += 1
            return results

        # Step 1: Assemble target models to know our managed set
        all_targets: list[dict[str, Any]] = []
        all_targets.extend(self.build_x570_models())
        all_targets.extend(self.build_gx10_models())
        all_targets.extend(self.build_local_utility_models())
        all_targets.extend(self.build_ollama_models())
        all_targets.extend(self.build_openrouter_models())

        managed_names = {t["model_name"] for t in all_targets}

        # Step 2: Prune duplicates only for managed models
        results["pruned_duplicates"] = await self.prune_duplicates(existing, managed_names=managed_names)

        # Refresh existing list after pruning
        try:
            existing = await self.get_existing_models()
        except ModelInfoFetchError:
            # Use previously retrieved map if refresh fails
            pass

        # Step 3: Remove deprecated models
        results["removed_stale"] = await self.remove_stale_models(existing)

        # Refresh existing list after stale removal
        try:
            existing = await self.get_existing_models()
        except ModelInfoFetchError:
            pass

        # Step 4: Upsert each target model
        for target in all_targets:
            action, success = await self.upsert_model(target, existing)
            if action in results:
                results[action] += 1
            elif not success:
                results["failed"] += 1

        logger.info(f"Sync complete: {results}")
        return results
