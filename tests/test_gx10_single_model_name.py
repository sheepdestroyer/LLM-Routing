"""Contract: every GX10 deployment asks the engine for one served name (gx10-llm),
and every x570 deployment asks the engine for one served name (x570-llm).

Basalt accepts a single --alias, and keeping a single generic ID per server lets either host
upgrade models or swap inference engines without changing any client or LiteLLM alias.
config.yaml and model_sync.py must agree.
"""

from pathlib import Path
from unittest.mock import MagicMock

import yaml

from router.model_sync import ModelRegistrySync

GX10_GROUPS = {"gx10-llm", "gx10-llm-hass", "gx10-llm-vl", "local-llm-hass", "local-llm-vl"}
X570_GROUPS = {"local-llm", "x570-llm", "x570-llm-hass", "x570-llm-vl"}
GX10_SERVED = "openai/gx10-llm"
X570_SERVED = "openai/x570-llm"


def test_config_yaml_gx10_and_x570_deployments_send_one_name_each():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "litellm/config.yaml").read_text())
    gx10 = [m for m in config["model_list"] if m["litellm_params"].get("api_base") == "GX10_LLM_URL_PLACEHOLDER"]
    assert {m["model_name"] for m in gx10} == GX10_GROUPS
    assert {m["litellm_params"]["model"] for m in gx10} == {GX10_SERVED}

    x570 = [
        m
        for m in config["model_list"]
        if m["litellm_params"].get("api_base") == "X570_LLM_URL_PLACEHOLDER"
        and not m["model_name"].startswith("agent-")
    ]
    assert {m["model_name"] for m in x570} == X570_GROUPS
    assert {m["litellm_params"]["model"] for m in x570} == {X570_SERVED}


def test_model_sync_gx10_and_x570_deployments_send_one_name_each():
    sync = ModelRegistrySync(
        litellm_url="http://test-litellm:4000",
        master_key="sk-test-key",
        agy_daemon_url="http://test-agy:5005",
        llama_server_url="http://test-llama:8083",
        whisper_server_url="http://test-whisper:8084",
        classifier_url="http://test-classifier:8086",
        gx10_llm_url="http://test-gx10:8080",
        x570_llm_url="http://test-x570:8087",
        client=MagicMock(),
    )
    gx10 = sync.build_gx10_models()
    assert {m["model_name"] for m in gx10} == GX10_GROUPS
    assert {m["litellm_params"]["model"] for m in gx10} == {GX10_SERVED}
    assert {m["litellm_params"]["api_base"] for m in gx10} == {"http://test-gx10:8080/v1"}

    x570 = sync.build_x570_models()
    assert {m["model_name"] for m in x570} == X570_GROUPS
    assert {m["litellm_params"]["model"] for m in x570} == {X570_SERVED}
    assert {m["litellm_params"]["api_base"] for m in x570} == {"http://test-x570:8087/v1"}
