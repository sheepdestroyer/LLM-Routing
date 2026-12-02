"""Contract for per-profile sampling defaults across x570 and GX10 deployments.

Each host serves a single generic model ID (x570-llm / gx10-llm), so the hass (thinking off)
and vision (thinking on + VL sampling) profiles live as LiteLLM request defaults.
config.yaml and model_sync.py must agree.
"""

from pathlib import Path
from unittest.mock import MagicMock

import yaml

from router.model_sync import HASS_SAMPLING, VL_SAMPLING, ModelRegistrySync

THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
THINKING_ON = {"chat_template_kwargs": {"enable_thinking": True}}
EXPECTED = {
    "local-llm-hass": (HASS_SAMPLING, THINKING_OFF, False),
    "x570-llm-hass": (HASS_SAMPLING, THINKING_OFF, False),
    "gx10-llm-hass": (HASS_SAMPLING, THINKING_OFF, False),
    "x570-llm-vl": (VL_SAMPLING, THINKING_ON, True),
}
CONFIG = Path(__file__).resolve().parents[1] / "litellm/config.yaml"


def _check(deployment: dict, sampling: dict, thinking: dict, reasoning: bool) -> None:
    params = deployment["litellm_params"]
    assert params["extra_body"] == thinking
    for key, value in sampling.items():
        assert params[key] == value, key
    assert not ({"presence_penalty", "top_k", "min_p", "repeat_penalty"} - sampling.keys()) & params.keys()
    assert deployment["model_info"]["supports_reasoning"] is reasoning


def test_profiles():
    assert HASS_SAMPLING == {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
    assert VL_SAMPLING == {"temperature": 1.0, "top_p": 0.95, "seed": 3407}


def test_config_yaml_alias_params():
    config = yaml.safe_load(CONFIG.read_text())
    deployments = {m["model_name"]: m for m in config["model_list"]}
    for name, expected in EXPECTED.items():
        _check(deployments[name], *expected)
    assert "temperature" not in deployments["local-llm"]["litellm_params"]


def test_model_sync_alias_params():
    sync = ModelRegistrySync(
        litellm_url="http://test-litellm:4000",
        master_key="sk-test-key",
        agy_daemon_url="http://test-agy:5005",
        llama_server_url="http://test-llama:8083",
        whisper_server_url="http://test-whisper:8084",
        classifier_url="http://test-classifier:8086",
        client=MagicMock(),
    )
    deployments = {m["model_name"]: m for m in (sync.build_x570_models() + sync.build_gx10_models())}
    for name, expected in EXPECTED.items():
        _check(deployments[name], *expected)
    bodies = [deployments[name]["litellm_params"]["extra_body"] for name in EXPECTED]
    assert len({id(body) for body in bodies}) == len(bodies)
