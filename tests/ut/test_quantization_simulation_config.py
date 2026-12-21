# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CompilationMode, CUDAGraphMode

from vllm_ascend import ascend_config
from vllm_ascend.ascend_config import QuantizationSimulationConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


def _runtime():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, enforce_eager=True, hf_config=SimpleNamespace(model_type="kimi_k31")
        ),
        lora_config=None,
        attention_config=SimpleNamespace(indexer_kv_dtype="auto"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
    )


def test_dsa_fp8_kv_requires_a3_and_local_bf16_cache(monkeypatch):
    runtime = _runtime()
    runtime.model_config.quantization = "ascend"
    runtime.parallel_config.tensor_parallel_size = 1
    runtime.cache_config = SimpleNamespace(cache_dtype="auto")
    assert not QuantizationSimulationConfig().dsa_fp8_kv
    with pytest.raises(ValueError, match="mxfp8_linear"):
        QuantizationSimulationConfig(dsa_fp8_kv=True).validate_runtime(runtime)
    config = QuantizationSimulationConfig(mxfp8_linear=True, dsa_fp8_kv=True)
    for device in (AscendDeviceType.A5, AscendDeviceType.A3):
        profile = get_hardware_profile(device)
        monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda p=profile: p)
        if device == AscendDeviceType.A5:
            with pytest.raises(ValueError, match="Ascend A3"):
                config.validate_runtime(runtime)
        else:
            config.validate_runtime(runtime)
    for dtype in ("int8", "fp8", "turboquant"):
        runtime.cache_config.cache_dtype = dtype
        with pytest.raises(ValueError, match="kv-cache-dtype auto"):
            config.validate_runtime(runtime)
    runtime.cache_config.cache_dtype = "auto"
    runtime.kv_transfer_config = object()
    with pytest.raises(ValueError, match="local KV"):
        config.validate_runtime(runtime)


@pytest.mark.parametrize("hif4", [True, False])
def test_mxfp8_linear_is_opt_in_k31_a3(monkeypatch, hif4):
    config = QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=hif4)
    runtime = _runtime()
    runtime.model_config.quantization = "ascend"
    runtime.parallel_config.tensor_parallel_size = 1
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    with pytest.raises(ValueError, match="Ascend A3"):
        config.validate_runtime(runtime)
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    config.validate_runtime(runtime)
    for obj, field, invalid in (
        (runtime.model_config, "enforce_eager", False),
        (runtime.model_config, "dtype", torch.float16),
        (runtime.model_config.hf_config, "model_type", "other"),
        (runtime.model_config, "quantization", "compressed-tensors"),
        (runtime.parallel_config, "tensor_parallel_size", 4),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, field, invalid)
            with pytest.raises(ValueError, match="Kimi K3.1"):
                config.validate_runtime(runtime)
    combined = QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=hif4, indexer_hif4=True)
    combined.validate_runtime(runtime)
    runtime.attention_config.indexer_kv_dtype = "int8"
    with pytest.raises(ValueError, match="indexer_kv_dtype=auto"):
        combined.validate_runtime(runtime)


@pytest.mark.parametrize("tp,eager", [(2, True), (2, False), (16, True)])
def test_a3_tp_requires_full_simulation_and_single_replica(monkeypatch, tp, eager):
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    runtime = _runtime()
    runtime.model_config.quantization = "ascend"
    runtime.model_config.enforce_eager = eager
    runtime.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    pc = runtime.parallel_config
    pc.tensor_parallel_size = tp
    pc.enable_expert_parallel = False
    pc.data_parallel_size = pc.pipeline_parallel_size = 1
    options = QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=True, indexer_hif4=True)
    options.validate_runtime(runtime)
    for weights, indexer in ((False, False), (False, True), (True, False)):
        with pytest.raises(ValueError, match=f"A3 TP{tp} "):
            QuantizationSimulationConfig(
                mxfp8_linear=True, hif4_weights=weights, indexer_hif4=indexer
            ).validate_runtime(runtime)
    for obj, field, value in (
        (pc, "enable_expert_parallel", True),
        (pc, "data_parallel_size", 2),
        (pc, "pipeline_parallel_size", 2),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, field, value)
            with pytest.raises(ValueError, match=f"A3 TP{tp} "):
                options.validate_runtime(runtime)


def test_a3_pp4_requires_tp16_four_layer_e256_eager(monkeypatch):
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    runtime = _runtime()
    model = runtime.model_config
    model.quantization = "ascend"
    model.hf_text_config = SimpleNamespace(num_hidden_layers=4, num_experts=256)
    pc = runtime.parallel_config
    pc.tensor_parallel_size = 16
    pc.pipeline_parallel_size = 4
    pc.data_parallel_size = 1
    pc.enable_expert_parallel = False
    options = QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=True, indexer_hif4=True)
    options.validate_runtime(runtime)
    for obj, field, value in (
        (pc, "tensor_parallel_size", 2),
        (pc, "pipeline_parallel_size", 2),
        (pc, "enable_expert_parallel", True),
        (pc, "data_parallel_size", 2),
        (model, "enforce_eager", False),
        (model.hf_text_config, "num_hidden_layers", 93),
        (model.hf_text_config, "num_experts", 896),
    ):
        with monkeypatch.context() as change:
            change.setattr(obj, field, value)
            with pytest.raises(ValueError, match="A3 TP"):
                options.validate_runtime(runtime)
    for weights, indexer in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="A3 TP16"):
            QuantizationSimulationConfig(
                mxfp8_linear=True, hif4_weights=weights, indexer_hif4=indexer
            ).validate_runtime(runtime)


@pytest.mark.parametrize("tp", [4, 8, 16, 32, 64])
def test_a3_tp16_only_extends_eager(monkeypatch, tp):
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    runtime = _runtime()
    runtime.model_config.quantization = "ascend"
    runtime.model_config.enforce_eager = tp != 16
    runtime.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    pc = runtime.parallel_config
    pc.tensor_parallel_size = tp
    pc.enable_expert_parallel = False
    pc.data_parallel_size = pc.pipeline_parallel_size = 1
    options = QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=True, indexer_hif4=True)
    with pytest.raises(
        ValueError, match="TP16 simulation requires --enforce-eager" if tp == 16 else "TP1, TP2 or TP16"
    ):
        options.validate_runtime(runtime)


def test_tp16_eager_requirement_does_not_apply_to_a5(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    runtime = _runtime()
    runtime.model_config.enforce_eager = False
    runtime.parallel_config.tensor_parallel_size = 16
    runtime.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    QuantizationSimulationConfig(hif4_weights=True, indexer_hif4=True).validate_runtime(runtime)
    with pytest.raises(ValueError, match="Ascend A3"):
        QuantizationSimulationConfig(hif4_weights=True, indexer_hif4=True, mxfp8_linear=True).validate_runtime(runtime)


def test_simulation_defaults_do_not_constrain_existing_runtime():
    QuantizationSimulationConfig().validate_runtime(SimpleNamespace())
    # Layerwise reuse is the HiF4 weight implementation, not another mode.
    with pytest.raises(ValueError):
        QuantizationSimulationConfig(hif4_weights_layerwise=True)


@pytest.mark.parametrize("sizes", [[1, 2, 4, 8], [2, 4, 8, 16, 32]])
@pytest.mark.parametrize("tp", [1, 2])
def test_a3_batched_decode_graph_requires_full_simulation(monkeypatch, sizes, tp):
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    runtime = _runtime()
    runtime.model_config.quantization = "ascend"
    runtime.model_config.enforce_eager = False
    pc = runtime.parallel_config
    pc.tensor_parallel_size = tp
    pc.enable_expert_parallel = False
    pc.data_parallel_size = pc.pipeline_parallel_size = 1
    runtime.scheduler_config = SimpleNamespace(max_num_seqs=max(sizes))
    runtime.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, cudagraph_capture_sizes=sizes
    )
    options = QuantizationSimulationConfig(mxfp8_linear=True, hif4_weights=True, indexer_hif4=True)
    options.validate_runtime(runtime)
    for weights, indexer in [(False, True), (True, False), (False, False)]:
        with pytest.raises(ValueError, match="A3 decode graphs|A3 TP2"):
            QuantizationSimulationConfig(
                mxfp8_linear=True, hif4_weights=weights, indexer_hif4=indexer
            ).validate_runtime(runtime)
    for obj, field, invalid in (
        (runtime.compilation_config, "mode", CompilationMode.VLLM_COMPILE),
        (runtime.compilation_config, "cudagraph_mode", CUDAGraphMode.PIECEWISE),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, field, invalid)
            with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
                options.validate_runtime(runtime)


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


def test_simulation_rejects_context_parallelism(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    runtime.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="context parallelism"):
        QuantizationSimulationConfig(indexer_hif4=True).validate_runtime(runtime)


@pytest.mark.parametrize("graph_mode", list(CUDAGraphMode))
@pytest.mark.parametrize("weights,indexer", [(True, False), (False, True), (True, True)])
def test_simulation_graph_requires_full_decode_without_compile(monkeypatch, graph_mode, weights, indexer):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    runtime.model_config.enforce_eager = False
    runtime.compilation_config = SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=graph_mode)
    config = QuantizationSimulationConfig(hif4_weights=weights, indexer_hif4=indexer)
    if graph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
        config.validate_runtime(runtime)
        runtime.compilation_config.mode = CompilationMode.VLLM_COMPILE
    with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
        config.validate_runtime(runtime)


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


@pytest.mark.parametrize("feature", ["enable_dbo", "enable_eplb", "cpu_offload", "prefetch", "sleep", "speculative"])
def test_weight_simulation_rejects_unsupported_buffer_lifetimes(monkeypatch, feature):
    monkeypatch.setattr(ascend_config, "is_950", lambda: True)
    runtime = _runtime()
    if feature in ("enable_dbo", "enable_eplb"):
        setattr(runtime.parallel_config, feature, True)
    elif feature == "cpu_offload":
        runtime.offload_config.uva.cpu_offload_gb = 1
    elif feature == "prefetch":
        runtime.offload_config.prefetch.offload_group_size = 1
    elif feature == "sleep":
        runtime.model_config.enable_sleep_mode = True
    else:
        runtime.speculative_config = object()
    with pytest.raises(ValueError, match="Layerwise HiF4"):
        QuantizationSimulationConfig(hif4_weights=True).validate_runtime(runtime)


@pytest.mark.parametrize(
    "feature",
    [
        "enable_fused_mc2",
        "multistream_overlap_shared_expert",
        "enable_force_eplb",
        "mix_placement",
        "weight_nz_mode",
        "expert_offload",
        "rl",
    ],
)
def test_weight_simulation_rejects_fused_or_nz_weight_ownership(feature):
    config = SimpleNamespace(
        enable_fused_mc2=0,
        multistream_overlap_shared_expert=False,
        enable_force_eplb=False,
        mix_placement=False,
        weight_nz_mode=1,
        expert_offload_config=SimpleNamespace(enabled=False),
        rl_config=SimpleNamespace(enabled=False),
    )
    ascend_config.AscendConfig.validate_hif4_layerwise(config)
    if feature == "weight_nz_mode":
        config.weight_nz_mode = 2
    elif feature == "expert_offload":
        config.expert_offload_config.enabled = True
    elif feature == "rl":
        config.rl_config.enabled = True
    else:
        setattr(config, feature, True)
    with pytest.raises(ValueError, match="Layerwise HiF4"):
        ascend_config.AscendConfig.validate_hif4_layerwise(config)
