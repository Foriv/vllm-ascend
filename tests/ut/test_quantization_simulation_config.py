# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import ascend_config
from vllm_ascend.ascend_config import QuantizationSimulationConfig


def _runtime():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, enforce_eager=True, hf_config=SimpleNamespace(model_type="kimi_k31")
        ),
        lora_config=None,
        attention_config=SimpleNamespace(indexer_kv_dtype="auto"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )


def test_simulation_defaults_do_not_constrain_existing_runtime():
    QuantizationSimulationConfig().validate_runtime(SimpleNamespace())


def test_simulation_typed_options_and_main_cache_independence(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    config = QuantizationSimulationConfig(hif4_weights=True, indexer_hif4=True)
    runtime = _runtime()
    runtime.cache_config = SimpleNamespace(cache_dtype="fp8")
    config.validate_runtime(runtime)
    assert runtime.cache_config.cache_dtype == "fp8"
    with pytest.raises(ValueError):
        QuantizationSimulationConfig(indexer_hif4="bad-bool")
    with pytest.raises(ValueError):
        QuantizationSimulationConfig(unknown_key=True)


@pytest.mark.parametrize("dtype", ["fp8", "int8", "mxfp4"])
def test_simulation_rejects_conflicting_native_indexer_cache(monkeypatch, dtype):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    runtime.attention_config.indexer_kv_dtype = dtype
    with pytest.raises(ValueError, match="indexer_kv_dtype=auto"):
        QuantizationSimulationConfig(indexer_hif4=True).validate_runtime(runtime)


def test_simulation_rejects_graph_and_context_parallelism(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    runtime.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="enforce-eager"):
        QuantizationSimulationConfig(indexer_hif4=True).validate_runtime(runtime)
    runtime.model_config.enforce_eager = True
    runtime.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="context parallelism"):
        QuantizationSimulationConfig(indexer_hif4=True).validate_runtime(runtime)


@pytest.mark.parametrize("option", ["hif4_weights", "indexer_hif4"])
@pytest.mark.parametrize("invalid", ["hardware", "dtype", "lora"])
def test_each_opt_in_rejects_unsupported_runtime(monkeypatch, option, invalid):
    monkeypatch.setattr(ascend_config, "is_950", lambda: invalid != "hardware")
    runtime = _runtime()
    if invalid == "dtype":
        runtime.model_config.dtype = torch.float16
    if invalid == "lora":
        runtime.lora_config = object()
    with pytest.raises(ValueError, match="LoRA" if invalid == "lora" else "Ascend 950"):
        QuantizationSimulationConfig(**{option: True}).validate_runtime(runtime)


def test_weight_only_opt_in_does_not_claim_to_enable_indexer_simulation(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    runtime.attention_config.indexer_kv_dtype = "fp8"
    runtime.model_config.hf_config.model_type = "another_model"
    config = QuantizationSimulationConfig(hif4_weights=True)
    config.validate_runtime(runtime)
    assert not config.indexer_hif4 and runtime.attention_config.indexer_kv_dtype == "fp8"


def test_indexer_rejects_non_k31_model_and_prefill_parallelism(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    runtime.model_config.hf_config.model_type = "kimi_k3"
    with pytest.raises(ValueError, match="Kimi K3.1 only"):
        QuantizationSimulationConfig(indexer_hif4=True).validate_runtime(runtime)
    runtime.model_config.hf_config.model_type = "kimi_k31"
    runtime.parallel_config.prefill_context_parallel_size = 2
    with pytest.raises(ValueError, match="context parallelism"):
        QuantizationSimulationConfig(indexer_hif4=True).validate_runtime(runtime)
