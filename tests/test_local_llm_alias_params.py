"""Contract for heterogeneous per-host L1 sampling defaults across x570 and GX10 deployments.

Each host serves a single generic model ID (x570-llm / gx10-llm):
- x570 (Muse Glimmer 1.5 UD-Q4_K_XL on stock llama.cpp): temp 1.0, top_p 0.95, top_k 64.
- gx10 (Mistral 5 Nano 95B-A7B MXFP4 on Basalt v0.10.0): temp 1.0, top_p 1.0, min_p 0.005, top_k 0.
- *-hass and *-vl aliases enforce reasoning_effort="low" (never "none", which stock llama.cpp drops
  to xhigh).
- local-llm-hass is x570-primary with gx10-llm-hass failover; local-llm-vl is gx10-primary with
  x570-llm-vl failover (request_timeout=500).
litellm/config.yaml and router/model_sync.py must agree identically on every local deployment.
"""

from pathlib import Path
from unittest.mock import MagicMock

import yaml

from router.model_sync import (
    DEFAULT_GX10_HASS_REASONING_BUDGET_TOKENS,
    DEFAULT_GX10_VL_REASONING_BUDGET_TOKENS,
    DEFAULT_X570_MAX_INPUT_TOKENS,
    GX10_EXTRA_BODY,
    GX10_HASS_EXTRA_BODY,
    GX10_SAMPLING,
    GX10_VL_EXTRA_BODY,
    LOW_REASONING_EFFORT,
    X570_EXTRA_BODY,
    X570_MAX_INPUT_TOKEN_MODELS,
    X570_SAMPLING,
    ModelRegistrySync,
    resolve_x570_max_input_tokens,
)

# (sampling, extra_body, reasoning_effort | None, supports_reasoning, expected_timeout)
EXPECTED: dict[str, tuple[dict, dict, str | None, bool, int]] = {
    # x570 (Muse Glimmer 1.5)
    "local-llm": (X570_SAMPLING, X570_EXTRA_BODY, None, True, 600),
    "local-llm-x570": (X570_SAMPLING, X570_EXTRA_BODY, None, True, 600),
    "x570-llm": (X570_SAMPLING, X570_EXTRA_BODY, None, True, 600),
    "x570-llm-hass": (X570_SAMPLING, X570_EXTRA_BODY, "low", True, 600),
    "x570-llm-vl": (X570_SAMPLING, X570_EXTRA_BODY, "low", True, 600),
    "local-llm-hass": (X570_SAMPLING, X570_EXTRA_BODY, "low", True, 600),
    # gx10 (Mistral 5 Nano)
    "gx10-llm": (GX10_SAMPLING, GX10_EXTRA_BODY, None, True, 600),
    "local-llm-gx10": (GX10_SAMPLING, GX10_EXTRA_BODY, None, True, 600),
    "gx10-llm-hass": (GX10_SAMPLING, GX10_HASS_EXTRA_BODY, "low", True, 600),
    "gx10-llm-vl": (GX10_SAMPLING, GX10_VL_EXTRA_BODY, "low", True, 500),
    "local-llm-vl": (GX10_SAMPLING, GX10_VL_EXTRA_BODY, "low", True, 500),
}
FORBIDDEN_LEGACY_KEYS = {"presence_penalty", "repeat_penalty", "seed", "top_k", "min_p"}
CONFIG = Path(__file__).resolve().parents[1] / "litellm/config.yaml"


def _check(
    name: str,
    deployment: dict,
    sampling: dict,
    extra_body: dict,
    reasoning_effort: str | None,
    supports_reasoning: bool,
    timeout: int,
) -> None:
    params = deployment["litellm_params"]
    assert params["extra_body"] == extra_body, name
    assert "chat_template_kwargs" not in params["extra_body"], name
    for key, value in sampling.items():
        assert params[key] == value, (name, key)
    if reasoning_effort is None:
        assert "reasoning_effort" not in params, name
    else:
        assert params["reasoning_effort"] == reasoning_effort, name
        assert params["reasoning_effort"] != "none", name
    assert not (FORBIDDEN_LEGACY_KEYS & set(params)), (name, set(params) & FORBIDDEN_LEGACY_KEYS)
    assert params["request_timeout"] == timeout, name
    assert deployment["model_info"]["supports_reasoning"] is supports_reasoning, name
    assert deployment["model_info"]["max_input_tokens"] == 1048576, name
    assert deployment["model_info"]["max_tokens"] == 262144, name


def test_profiles():
    assert X570_SAMPLING == {"temperature": 1.0, "top_p": 0.95}
    assert X570_EXTRA_BODY == {"top_k": 64}
    assert GX10_SAMPLING == {"temperature": 1.0, "top_p": 1.0}
    assert GX10_EXTRA_BODY == {"min_p": 0.005, "top_k": 0}
    assert GX10_VL_EXTRA_BODY == {"min_p": 0.005, "top_k": 0, "reasoning_budget_tokens": 128}
    assert GX10_HASS_EXTRA_BODY == {"min_p": 0.005, "top_k": 0, "reasoning_budget_tokens": 128}
    assert DEFAULT_GX10_VL_REASONING_BUDGET_TOKENS == 128
    assert DEFAULT_GX10_HASS_REASONING_BUDGET_TOKENS == 128
    assert LOW_REASONING_EFFORT == {"reasoning_effort": "low"}


def test_gx10_reasoning_budget_env_overrides(monkeypatch):
    sync = ModelRegistrySync(litellm_url="http://test-litellm:4000", master_key="sk-test", client=MagicMock())

    monkeypatch.setenv("GX10_VL_REASONING_BUDGET_TOKENS", "512")
    monkeypatch.setenv("GX10_HASS_REASONING_BUDGET_TOKENS", "64")
    by_name = {m["model_name"]: m for m in sync.build_gx10_models()}
    assert by_name["local-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 512
    assert by_name["gx10-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 512
    assert by_name["gx10-llm-hass"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 64
    assert "reasoning_budget_tokens" not in by_name["gx10-llm"]["litellm_params"]["extra_body"]

    # Non-positive or non-integer values fall back cleanly to defaults
    monkeypatch.setenv("GX10_VL_REASONING_BUDGET_TOKENS", "0")
    monkeypatch.setenv("GX10_HASS_REASONING_BUDGET_TOKENS", "bad")
    by_name_fallback = {m["model_name"]: m for m in sync.build_gx10_models()}
    assert by_name_fallback["local-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 128
    assert by_name_fallback["gx10-llm-hass"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 128


def test_config_yaml_alias_params():
    config = yaml.safe_load(CONFIG.read_text())
    deployments = {m["model_name"]: m for m in config["model_list"]}
    for name, expected in EXPECTED.items():
        _check(name, deployments[name], *expected)
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    assert fallbacks["local-llm-hass"] == ["gx10-llm-hass"]
    assert fallbacks["local-llm-vl"] == ["x570-llm-vl"]
    assert fallbacks["local-llm"] == ["gx10-llm"]


def test_model_sync_alias_params_match_config_yaml():
    config = yaml.safe_load(CONFIG.read_text())
    yaml_deployments = {m["model_name"]: m for m in config["model_list"]}

    sync = ModelRegistrySync(
        litellm_url="http://test-litellm:4000",
        master_key="sk-test-key",
        llama_server_url="http://test-llama:8083",
        whisper_server_url="http://test-whisper:8084",
        classifier_url="http://test-classifier:8086",
        client=MagicMock(),
    )
    sync_deployments = {m["model_name"]: m for m in (sync.build_x570_models() + sync.build_gx10_models())}
    assert set(sync_deployments) == set(EXPECTED)

    for name, expected in EXPECTED.items():
        _check(name, sync_deployments[name], *expected)
        # Verify exact sampling & routing param parity with litellm/config.yaml (excluding api_base placeholder)
        yaml_p = {k: v for k, v in yaml_deployments[name]["litellm_params"].items() if k != "api_base"}
        sync_p = {k: v for k, v in sync_deployments[name]["litellm_params"].items() if k != "api_base"}
        assert sync_p == yaml_p, name

    bodies = [sync_deployments[name]["litellm_params"]["extra_body"] for name in EXPECTED]
    assert len({id(body) for body in bodies}) == len(bodies)


def test_render_litellm_config_applies_gx10_budget_overrides(tmp_path):
    """start-stack.sh render_litellm_config() applies GX10_*_REASONING_BUDGET_TOKENS overrides to static YAML."""
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    script = (repo / "start-stack.sh").read_text(encoding="utf-8")
    derive_block = script[script.index("derive_external_service_urls()") : script.index("env_var_source()")]
    render_block = script[script.index("render_litellm_config()") : script.index("render_router_config()")]
    driver = f"""set -euo pipefail
WORKDIR={str(repo)!r}
DATA_ROOT={str(tmp_path)!r}
VALKEY_CACHE_PORT=6379
ROUTER_PORT=5000
PUBLIC_BASE_URL=https://llm-routing.vendeuvre.lan
ROUTING_DOMAIN=vendeuvre.lan
LLAMA_SERVER_URL=http://127.0.0.1:8083
LLAMA_CLASSIFIER_URL=http://127.0.0.1:8086/v1
GX10_LLM_URL=http://192.168.0.31:8080
X570_LLM_URL=http://127.0.0.1:8087
FREELLMAPI_URL=http://127.0.0.1:3015/v1
{derive_block}
{render_block}
render_litellm_config
"""
    env = {
        **os.environ,
        "GX10_VL_REASONING_BUDGET_TOKENS": "512",
        "GX10_HASS_REASONING_BUDGET_TOKENS": "64",
    }
    res = subprocess.run(["bash", "-c", driver], env=env, capture_output=True, text=True, check=True)
    assert "LiteLLM config rendered" in res.stdout
    rendered = yaml.safe_load((tmp_path / "litellm-rendered" / "config.yaml").read_text(encoding="utf-8"))
    deps = {m["model_name"]: m for m in rendered["model_list"]}
    assert deps["local-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 512
    assert deps["gx10-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 512
    assert deps["gx10-llm-hass"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 64

    # Invalid / non-positive values preserve config.yaml defaults (128)
    env_bad = {
        **os.environ,
        "GX10_VL_REASONING_BUDGET_TOKENS": "0",
        "GX10_HASS_REASONING_BUDGET_TOKENS": "bad",
    }
    subprocess.run(["bash", "-c", driver], env=env_bad, capture_output=True, text=True, check=True)
    rendered_bad = yaml.safe_load((tmp_path / "litellm-rendered" / "config.yaml").read_text(encoding="utf-8"))
    deps_bad = {m["model_name"]: m for m in rendered_bad["model_list"]}
    assert deps_bad["local-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 128
    assert deps_bad["gx10-llm-vl"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 128
    assert deps_bad["gx10-llm-hass"]["litellm_params"]["extra_body"]["reasoning_budget_tokens"] == 128


def test_x570_max_input_tokens_env_override_model_sync_and_render(monkeypatch, tmp_path):
    """X570_LLM_MAX_INPUT_TOKENS overrides x570-llm* & local-llm-x570 while keeping gx10-llm* & pooled local-llm at 1M."""
    import os
    import subprocess

    sync = ModelRegistrySync(litellm_url="http://test-litellm:4000", master_key="sk-test", client=MagicMock())

    monkeypatch.delenv("X570_LLM_MAX_INPUT_TOKENS", raising=False)
    assert resolve_x570_max_input_tokens() == DEFAULT_X570_MAX_INPUT_TOKENS == 1048576

    monkeypatch.setenv("X570_LLM_MAX_INPUT_TOKENS", "524288")
    assert resolve_x570_max_input_tokens() == 524288
    by_name = {m["model_name"]: m for m in (sync.build_x570_models() + sync.build_gx10_models())}
    for name in X570_MAX_INPUT_TOKEN_MODELS:
        assert by_name[name]["model_info"]["max_input_tokens"] == 524288, name
    for pooled_or_gx10 in (
        "local-llm",
        "local-llm-hass",
        "local-llm-gx10",
        "local-llm-vl",
        "gx10-llm",
        "gx10-llm-hass",
        "gx10-llm-vl",
    ):
        assert by_name[pooled_or_gx10]["model_info"]["max_input_tokens"] == 1048576, pooled_or_gx10

    # Non-positive or invalid values fall back to 1M default
    for bad in ("0", "-10", "not-an-int"):
        monkeypatch.setenv("X570_LLM_MAX_INPUT_TOKENS", bad)
        assert resolve_x570_max_input_tokens() == 1048576

    # Verify start-stack.sh render_litellm_config() & APPLICATION_ENV wiring
    repo = Path(__file__).resolve().parents[1]
    script = (repo / "start-stack.sh").read_text(encoding="utf-8")
    allowlist = script.split("APPLICATION_ENV = {", 1)[1].split("}", 1)[0]
    assert '"X570_LLM_REPLICA_URLS"' in allowlist
    assert '"X570_LLM_MAX_INPUT_TOKENS"' in allowlist

    derive_block = script[script.index("derive_external_service_urls()") : script.index("env_var_source()")]
    render_block = script[script.index("render_litellm_config()") : script.index("render_router_config()")]
    driver = f"""set -euo pipefail
WORKDIR={str(repo)!r}
DATA_ROOT={str(tmp_path)!r}
VALKEY_CACHE_PORT=6379
ROUTER_PORT=5000
PUBLIC_BASE_URL=https://llm-routing.vendeuvre.lan
ROUTING_DOMAIN=vendeuvre.lan
LLAMA_SERVER_URL=http://127.0.0.1:8083
LLAMA_CLASSIFIER_URL=http://127.0.0.1:8086/v1
GX10_LLM_URL=http://192.168.0.31:8080
X570_LLM_URL=http://127.0.0.1:8087
FREELLMAPI_URL=http://127.0.0.1:3015/v1
{derive_block}
{render_block}
render_litellm_config
"""
    env_dp2 = {**os.environ, "X570_LLM_MAX_INPUT_TOKENS": "524288"}
    subprocess.run(["bash", "-c", driver], env=env_dp2, capture_output=True, text=True, check=True)
    rendered = yaml.safe_load((tmp_path / "litellm-rendered" / "config.yaml").read_text(encoding="utf-8"))
    deps = {m["model_name"]: m for m in rendered["model_list"]}
    for name in X570_MAX_INPUT_TOKEN_MODELS:
        assert deps[name]["model_info"]["max_input_tokens"] == 524288, name
    for keep_1m in (
        "local-llm",
        "local-llm-hass",
        "local-llm-gx10",
        "local-llm-vl",
        "gx10-llm",
        "gx10-llm-hass",
        "gx10-llm-vl",
    ):
        assert deps[keep_1m]["model_info"]["max_input_tokens"] == 1048576, keep_1m

    env_invalid = {**os.environ, "X570_LLM_MAX_INPUT_TOKENS": "0"}
    subprocess.run(["bash", "-c", driver], env=env_invalid, capture_output=True, text=True, check=True)
    rendered_inv = yaml.safe_load((tmp_path / "litellm-rendered" / "config.yaml").read_text(encoding="utf-8"))
    deps_inv = {m["model_name"]: m for m in rendered_inv["model_list"]}
    for name in X570_MAX_INPUT_TOKEN_MODELS:
        assert deps_inv[name]["model_info"]["max_input_tokens"] == 1048576, name
