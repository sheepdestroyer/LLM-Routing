"""Regression contract for local-only LAN LLM and Gemini delegation fallback policies."""

from pathlib import Path

import yaml

LOCAL_API_BASES = {"LLAMA_SERVER_URL_PLACEHOLDER", "X570_LLM_URL_PLACEHOLDER", "GX10_LLM_URL_PLACEHOLDER"}


def _fallback_closure(config, start):
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    seen, todo = set(), [start]
    while todo:
        group = todo.pop()
        if group in seen:
            continue
        seen.add(group)
        todo.extend(fallbacks.get(group, []))
    return seen


RETIRED_AGY_MODELS = {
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
}


def test_agy_models_retired_and_agent_tiers_avoid_x570_slot():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    public = set(config["litellm_settings"]["public_model_groups"])
    assert not (RETIRED_AGY_MODELS & public)
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    assert not (RETIRED_AGY_MODELS & set(fallbacks))
    assert not (RETIRED_AGY_MODELS & {d["model_name"] for d in config["model_list"]})
    assert {"local-llm", "x570-llm", "gx10-llm"} <= public
    assert fallbacks["local-llm"] == ["gx10-llm"]
    assert "gx10-llm" not in fallbacks
    assert "x570-llm" not in fallbacks

    # Legacy agent-*-core and retired OpenRouter models must be absent from config.yaml
    retired_legacy = {
        "agent-simple-core",
        "agent-medium-core",
        "agent-complex-core",
        "agent-reasoning-core",
        "agent-advanced-core",
        "llm-routing-auto-free",
        "openrouter-pareto-code",
        "openrouter-deepseek-flash-latest",
    }
    assert not (retired_legacy & public)
    assert not (retired_legacy & set(fallbacks))
    assert not (retired_legacy & {d["model_name"] for d in config["model_list"]})


def test_local_llm_fallback_closure_stays_local():
    """Every model group reachable from local-llm through (nested) fallbacks is LAN/local."""
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    assert not config["litellm_settings"].get("default_fallbacks")
    assert not config["router_settings"].get("default_fallbacks")
    seen = _fallback_closure(config, "local-llm")
    assert seen == {"local-llm", "gx10-llm"}
    assert _fallback_closure(config, "local-llm-x570") == {"local-llm-x570", "gx10-llm"}
    assert _fallback_closure(config, "local-llm-gx10") == {"local-llm-gx10", "x570-llm"}
    assert _fallback_closure(config, "local-llm-hass") == {"local-llm-hass", "gx10-llm-hass"}
    assert "free-cloud-auto" not in seen
    assert "openrouter-auto" not in seen
    for group in ("local-llm", "local-llm-x570", "local-llm-gx10", "local-llm-hass"):
        for dep in config["model_list"]:
            if dep["model_name"] in _fallback_closure(config, group):
                assert dep["litellm_params"]["api_base"] in LOCAL_API_BASES
    assert "free-cloud-auto" in config["litellm_settings"]["public_model_groups"]
    assert "free-cloud-auto" not in _fallback_closure(config, "local-llm-vl")
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    assert fallbacks["openrouter-auto"] == ["local-llm"]
    assert fallbacks["openrouter-muse-ember"] == ["local-llm"]
    assert fallbacks["openrouter-auto-code"] == ["openrouter-auto", "local-llm"]


def test_local_llm_retry_and_cooldown_policy():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    policy = config["router_settings"]["model_group_retry_policy"]["local-llm"]
    assert policy["InternalServerErrorRetries"] >= 1 and policy["TimeoutErrorRetries"] >= 1
    assert policy["BadRequestErrorRetries"] == 0 and policy["AuthenticationErrorRetries"] == 0
    (dep,) = [d for d in config["model_list"] if d["model_name"] == "local-llm"]
    assert dep["model_info"]["allowed_fails_policy"]["InternalServerErrorAllowedFails"] >= 1
    assert dep["model_info"]["cooldown_time"] < config["router_settings"]["cooldown_time"]
    assert dep["litellm_params"]["temperature"] == 1.0
    assert dep["litellm_params"]["top_p"] == 0.95
    assert dep["litellm_params"]["extra_body"] == {"top_k": 64}
    assert "reasoning_effort" not in dep["litellm_params"]
    assert not {"presence_penalty", "repeat_penalty", "seed"} & set(dep["litellm_params"])


def test_local_llm_vl_vision_route_stays_on_the_lan():
    """TASK-353: case page images go to GX10 first, then only to x570-llm-vl."""
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    assert not config["litellm_settings"].get("default_fallbacks")
    assert not config["router_settings"].get("default_fallbacks")
    assert _fallback_closure(config, "local-llm-vl") == {"local-llm-vl", "x570-llm-vl"}
    # No-fallback direct groups (two-reader comparisons and single-host targets).
    for group in ("x570-llm-vl", "gx10-llm-vl", "gx10-llm", "x570-llm"):
        assert _fallback_closure(config, group) == {group}
    deployments = {d["model_name"]: d for d in config["model_list"]}
    assert deployments["local-llm-vl"]["litellm_params"]["api_base"] == "GX10_LLM_URL_PLACEHOLDER"
    assert deployments["gx10-llm-vl"]["litellm_params"]["api_base"] == "GX10_LLM_URL_PLACEHOLDER"
    assert deployments["x570-llm-vl"]["litellm_params"]["api_base"] == "X570_LLM_URL_PLACEHOLDER"
    for group in ("local-llm-vl", "x570-llm-vl", "gx10-llm-vl", "gx10-llm", "x570-llm"):
        assert deployments[group]["model_info"]["supports_vision"] is True
    assert "local-llm-vl" in config["litellm_settings"]["public_model_groups"]


def test_local_llm_vl_has_no_other_fallback_path():
    """No LiteLLM fallback mechanism other than `fallbacks` can move a vision request off the LAN."""
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    for section in ("litellm_settings", "router_settings"):
        for key in ("default_fallbacks", "context_window_fallbacks", "content_policy_fallbacks"):
            assert not config[section].get(key), (section, key)
    keys = [name for entry in config["litellm_settings"]["fallbacks"] for name in entry]
    assert "*" not in keys
    assert all("*" not in d["model_name"] for d in config["model_list"])
    closure = _fallback_closure(config, "local-llm-vl")
    in_closure = [d for d in config["model_list"] if d["model_name"] in closure]
    assert {d["model_name"] for d in in_closure} == closure
    for dep in in_closure:
        assert dep["litellm_params"]["api_base"] in LOCAL_API_BASES, dep["model_name"]
        assert "order" not in dep["litellm_params"], dep["model_name"]


LOCAL_VL_THINKING_MAX_S = 90


def test_local_llm_vl_retry_timeout_and_cooldown_policy():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    policy = config["router_settings"]["model_group_retry_policy"]["local-llm-vl"]
    assert policy["InternalServerErrorRetries"] >= 1
    assert policy["TimeoutErrorRetries"] == 0
    assert policy["BadRequestErrorRetries"] == 0 and policy["AuthenticationErrorRetries"] == 0
    (dep,) = [d for d in config["model_list"] if d["model_name"] == "local-llm-vl"]
    assert dep["litellm_params"]["request_timeout"] + LOCAL_VL_THINKING_MAX_S <= 600
    assert dep["model_info"]["allowed_fails_policy"]["InternalServerErrorAllowedFails"] >= 1
    assert dep["model_info"]["cooldown_time"] < config["router_settings"]["cooldown_time"]
    assert dep["litellm_params"]["temperature"] == 1.0
    assert dep["litellm_params"]["top_p"] == 1.0
    assert dep["litellm_params"]["extra_body"] == {
        "min_p": 0.005,
        "top_k": 0,
        "reasoning_budget_tokens": 256,
    }
    assert dep["litellm_params"]["reasoning_effort"] == "low"
    assert not {"presence_penalty", "repeat_penalty", "seed"} & set(dep["litellm_params"])


def test_free_cloud_auto_never_falls_back_to_paid_openrouter():
    """free-cloud-auto must fail over locally, never silently spending paid OpenRouter credits."""
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    public = set(config["litellm_settings"]["public_model_groups"])
    assert "openrouter-gpt-6.2-sol" in public
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    assert fallbacks["free-cloud-auto"] == ["local-llm"]
    closure = _fallback_closure(config, "free-cloud-auto")
    assert closure == {"free-cloud-auto", "local-llm", "gx10-llm"}
    assert not any(m.startswith("openrouter-") for m in closure)
