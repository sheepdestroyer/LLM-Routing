"""TASK-353: a timed-out vision request is never retried, on GX10 or on the x570 fallback."""

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "litellm/config.yaml"
VISION_GROUPS = ("local-llm-vl", "x570-llm-vl", "gx10-llm-vl")
FOUR_XX = ("BadRequestErrorRetries", "AuthenticationErrorRetries", "ContentPolicyViolationErrorRetries")
INTERACTIVE_TIMEOUT_S = 100
INTERACTIVE_CLIENT_WAIT_S = 210


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def _fallback_chain(config: dict, start: str) -> list[str]:
    """Model groups a request to ``start`` can reach, in the order LiteLLM tries them."""
    fallbacks = {name: targets for entry in config["litellm_settings"]["fallbacks"] for name, targets in entry.items()}
    chain, todo = [], [start]
    while todo:
        group = todo.pop(0)
        if group not in chain:
            chain.append(group)
            todo.extend(fallbacks.get(group, []))
    return chain


def _timeout_retries(config: dict, group: str) -> int:
    """Retries LiteLLM grants a ``litellm.Timeout`` in ``group``."""
    router = config["router_settings"]
    policy = (router.get("model_group_retry_policy") or {}).get(group) or router.get("retry_policy")
    for field in ("TimeoutErrorRetries", "DefaultRetries"):
        if policy and policy.get(field) is not None:
            return policy[field]
    return router["num_retries"]


def _timed_out_attempts(config: dict, group: str) -> int:
    """Attempts one request makes when every attempt hits its per-request timeout."""
    return sum(1 + _timeout_retries(config, hop) for hop in _fallback_chain(config, group))


def test_every_vision_group_never_retries_a_timeout():
    policies = _config()["router_settings"]["model_group_retry_policy"]
    for group in VISION_GROUPS:
        assert policies[group]["TimeoutErrorRetries"] == 0, group


def test_transient_errors_are_still_retried_once_and_mapped_4xx_never():
    policies = _config()["router_settings"]["model_group_retry_policy"]
    for group in VISION_GROUPS:
        policy = policies[group]
        assert policy["InternalServerErrorRetries"] == 1, group
        assert policy["ServiceUnavailableErrorRetries"] == 1, group
        assert policy["DefaultRetries"] == 1, group
        assert policy["NotFoundErrorRetries"] == 0, group
        for field in FOUR_XX:
            assert policy[field] == 0, (group, field)


def test_the_vision_route_has_one_policy():
    policies = _config()["router_settings"]["model_group_retry_policy"]
    assert policies["x570-llm-vl"] == policies["local-llm-vl"]
    assert policies["gx10-llm-vl"] == policies["local-llm-vl"]


def test_worst_case_is_two_timeouts_on_the_route_and_one_on_direct_profiles():
    config = _config()
    assert _fallback_chain(config, "local-llm-vl") == ["local-llm-vl", "x570-llm-vl"]
    assert _timed_out_attempts(config, "local-llm-vl") == 2
    assert _timed_out_attempts(config, "x570-llm-vl") == 1
    assert _timed_out_attempts(config, "gx10-llm-vl") == 1
    assert _timed_out_attempts(config, "local-llm-vl") * INTERACTIVE_TIMEOUT_S <= INTERACTIVE_CLIENT_WAIT_S


def test_scope_is_the_vision_route_only():
    """The router-wide retry settings are unchanged: other groups keep retrying a timeout once."""
    config = _config()
    router = config["router_settings"]
    assert router["num_retries"] == 1
    assert "retry_policy" not in router
    assert _timeout_retries(config, "local-llm") == 1
    assert _timeout_retries(config, "x570-llm") == 1
    openrouter_groups = ("openrouter-auto", "openrouter-auto-code", "openrouter-muse-ember")
    assert set(router["model_group_retry_policy"]) == {
        "local-llm",
        "local-llm-x570",
        "local-llm-gx10",
        *VISION_GROUPS,
        *openrouter_groups,
    }
    for group in openrouter_groups:
        policy = router["model_group_retry_policy"][group]
        assert policy["InternalServerErrorRetries"] == 2, group
        assert policy["ServiceUnavailableErrorRetries"] == 2, group
        assert policy["RateLimitErrorRetries"] == 2, group
        assert policy["TimeoutErrorRetries"] == 1, group
        assert policy["NotFoundErrorRetries"] == 0, group
        for field in FOUR_XX:
            assert policy[field] == 0, (group, field)
