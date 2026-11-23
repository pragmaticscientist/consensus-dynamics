"""Pinned vLLM runtime contracts for every registered open-weight model."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .open_weight_sampling import OPEN_WEIGHT_MODEL_ID_BY_KEY


INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE = (
    "single leading system message refreshed and resent with full chat history"
)
INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE = "instruction merged into first user message"
INSTRUCTION_TRANSPORTS = frozenset(
    {INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE, INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE}
)


@dataclass(frozen=True)
class VLLMModelSpec:
    """Model facts shared by the launcher, campaign runner, and activation worker."""

    model_key: str
    served_model: str
    model_dir: str
    architecture: str
    num_hidden_layers: int
    hidden_size: int
    tensor_parallel_size: int
    use_v2_model_runner: bool
    layer_path: str
    layer_class_name: str | tuple[str, ...]
    max_output_tokens: int
    gpu_memory_utilization: float
    thinking: bool
    thinking_interface: str
    thinking_token_budget: int | None
    reasoning_effort: str | None
    reasoning_history_mode: str
    instruction_transport: str = INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE
    reasoning_template_source: str | None = None
    reasoning_template_source_kind: str = "raw"
    reasoning_template_patch_key: str | None = None
    reasoning_template_output_sha256: str | None = None
    checkpoint_revision: str | None = None
    trust_remote_code: bool = False
    reasoning_parser: str | None = None
    mamba_ssm_cache_dtype: str | None = None
    weight_format: str = "bfloat16"
    quantization_method: str | None = None

    @property
    def activation_shape(self) -> tuple[int, int]:
        return self.num_hidden_layers, self.hidden_size


def _spec(
    model_key: str,
    *,
    model_dir: str,
    architecture: str,
    num_hidden_layers: int,
    hidden_size: int,
    tensor_parallel_size: int = 1,
    use_v2_model_runner: bool = False,
    layer_path: str,
    layer_class_name: str | tuple[str, ...],
    max_output_tokens: int = 8192,
    gpu_memory_utilization: float = 0.90,
    thinking: bool = False,
    thinking_interface: str = "legacy",
    thinking_token_budget: int | None = None,
    reasoning_effort: str | None = None,
    reasoning_history_mode: str = "actions_only",
    instruction_transport: str = INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
    reasoning_template_source: str | None = None,
    reasoning_template_source_kind: str = "raw",
    reasoning_template_patch_key: str | None = None,
    reasoning_template_output_sha256: str | None = None,
    checkpoint_revision: str | None = None,
    trust_remote_code: bool = False,
    reasoning_parser: str | None = None,
    mamba_ssm_cache_dtype: str | None = None,
    weight_format: str = "bfloat16",
    quantization_method: str | None = None,
) -> VLLMModelSpec:
    if model_key not in OPEN_WEIGHT_MODEL_ID_BY_KEY:
        raise ValueError(f"model is not in the open-weight registry: {model_key}")
    if thinking != (reasoning_history_mode == "all_turns"):
        raise ValueError(f"thinking/history mismatch for {model_key}")
    if instruction_transport not in INSTRUCTION_TRANSPORTS:
        raise ValueError(f"unsupported instruction transport for {model_key}")
    return VLLMModelSpec(
        model_key=model_key,
        served_model=OPEN_WEIGHT_MODEL_ID_BY_KEY[model_key],
        model_dir=model_dir,
        architecture=architecture,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        tensor_parallel_size=tensor_parallel_size,
        use_v2_model_runner=use_v2_model_runner,
        layer_path=layer_path,
        layer_class_name=layer_class_name,
        max_output_tokens=max_output_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        thinking=thinking,
        thinking_interface=thinking_interface,
        thinking_token_budget=thinking_token_budget,
        reasoning_effort=reasoning_effort,
        reasoning_history_mode=reasoning_history_mode,
        instruction_transport=instruction_transport,
        reasoning_template_source=reasoning_template_source,
        reasoning_template_source_kind=reasoning_template_source_kind,
        reasoning_template_patch_key=reasoning_template_patch_key,
        reasoning_template_output_sha256=reasoning_template_output_sha256,
        checkpoint_revision=checkpoint_revision,
        trust_remote_code=trust_remote_code,
        reasoning_parser=reasoning_parser,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        weight_format=weight_format,
        quantization_method=quantization_method,
    )


VLLM_MODEL_SPECS: Mapping[str, VLLMModelSpec] = MappingProxyType(
    {
        "gemma4-31b": _spec(
            "gemma4-31b", model_dir="gemma-4-31B-it",
            architecture="Gemma4ForConditionalGeneration", num_hidden_layers=60,
            hidden_size=5376, tensor_parallel_size=1,
            layer_path="language_model.model.layers",
            layer_class_name="Gemma4DecoderLayer", max_output_tokens=4096,
            thinking=True, thinking_interface="legacy", thinking_token_budget=2048,
            reasoning_effort="medium", reasoning_history_mode="all_turns",
            reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="gemma4-31b",
            reasoning_template_output_sha256=(
                "0aca37ec0d573b7478115a50a38d24cab3db73956841f86c454869a0be92dc33"
            ),
        ),
        "qwen3.5-4b": _spec(
            "qwen3.5-4b", model_dir="Qwen3.5-4B",
            architecture="Qwen3_5ForConditionalGeneration", num_hidden_layers=32,
            hidden_size=2560, layer_path="language_model.model.layers",
            layer_class_name="Qwen3_5DecoderLayer", thinking=True,
            thinking_interface="qwen", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="qwen3.5-4b",
            reasoning_template_output_sha256=(
                "7041241d8b8a1041c732375d64e323bf7007f20967c9d9eba0056d37f675ba4c"
            ),
        ),
        "qwen3.6-27b": _spec(
            "qwen3.6-27b", model_dir="Qwen3.6-27B",
            architecture="Qwen3_5ForConditionalGeneration", num_hidden_layers=64,
            hidden_size=5120, layer_path="language_model.model.layers",
            layer_class_name="Qwen3_5DecoderLayer", thinking=True,
            thinking_interface="qwen", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="qwen3.6-27b",
            reasoning_template_output_sha256=(
                "94674d8728d20bb387793508ebab6f44699acd377dd116901c364833a4d3b86f"
            ),
        ),
        "llama3.1-70b": _spec(
            "llama3.1-70b", model_dir="Llama-3.1-70B-Instruct",
            architecture="LlamaForCausalLM", num_hidden_layers=80,
            hidden_size=8192, tensor_parallel_size=2, use_v2_model_runner=True,
            layer_path="model.layers", layer_class_name="LlamaDecoderLayer",
            max_output_tokens=2048, gpu_memory_utilization=0.88,
        ),
        "qwen3.6-35b-a3b": _spec(
            "qwen3.6-35b-a3b", model_dir="Qwen3.6-35B-A3B",
            architecture="Qwen3_5MoeForConditionalGeneration", num_hidden_layers=40,
            hidden_size=2048, layer_path="language_model.model.layers",
            layer_class_name="Qwen3_5DecoderLayer", thinking=True,
            thinking_interface="qwen", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="qwen3.6-35b-a3b",
            reasoning_template_output_sha256=(
                "94674d8728d20bb387793508ebab6f44699acd377dd116901c364833a4d3b86f"
            ),
        ),
        "gpt-oss-120b": _spec(
            "gpt-oss-120b", model_dir="gpt-oss-120b",
            architecture="GptOssForCausalLM", num_hidden_layers=36,
            hidden_size=2880, layer_path="model.layers",
            layer_class_name="TransformerBlock", gpu_memory_utilization=0.88,
            thinking=True, thinking_interface="gpt-oss", thinking_token_budget=2048,
            reasoning_effort="medium", reasoning_history_mode="all_turns",
            reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="gpt-oss-120b",
            reasoning_template_output_sha256=(
                "6ee0d58575da288b1a6b3584add7073f46f0c320f3b52a34eff980cfdad926be"
            ),
        ),
        "qwen3.8-27b": _spec(
            "qwen3.8-27b", model_dir="Qwen3.8-27B",
            architecture="Qwen3_5ForConditionalGeneration", num_hidden_layers=64,
            hidden_size=5120, layer_path="language_model.model.layers",
            layer_class_name="Qwen3_5DecoderLayer", thinking=True,
            thinking_interface="qwen", thinking_token_budget=2048,
            reasoning_effort="medium", reasoning_history_mode="all_turns",
            reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="qwen3.8-27b",
            reasoning_template_output_sha256=(
                "92112442e8d70cd3aca2fd5d0d34d627b2d4daf85dacb0ec3b3933f59ae26ef2"
            ),
        ),
        "gemma2-27b": _spec(
            "gemma2-27b", model_dir="gemma-2-27b-it",
            architecture="Gemma2ForCausalLM", num_hidden_layers=46,
            hidden_size=4608, tensor_parallel_size=1, layer_path="model.layers",
            layer_class_name="Gemma2DecoderLayer", max_output_tokens=2048,
            instruction_transport=INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE,
        ),
        "qwen2.5-32b": _spec(
            "qwen2.5-32b", model_dir="Qwen2.5-32B-Instruct",
            architecture="Qwen2ForCausalLM", num_hidden_layers=64,
            hidden_size=5120, tensor_parallel_size=1, layer_path="model.layers",
            layer_class_name="Qwen2DecoderLayer",
        ),
        "llama3.3-70b": _spec(
            "llama3.3-70b", model_dir="Llama-3.3-70B-Instruct",
            architecture="LlamaForCausalLM", num_hidden_layers=80,
            hidden_size=8192, tensor_parallel_size=2, use_v2_model_runner=True,
            layer_path="model.layers", layer_class_name="LlamaDecoderLayer",
            max_output_tokens=2048, gpu_memory_utilization=0.88,
        ),
        "gemma3-27b": _spec(
            "gemma3-27b", model_dir="gemma-3-27b-it",
            architecture="Gemma3ForConditionalGeneration", num_hidden_layers=62,
            hidden_size=5376, layer_path="language_model.model.layers",
            layer_class_name="Gemma3DecoderLayer",
        ),
        "gpt-oss-20b": _spec(
            "gpt-oss-20b", model_dir="gpt-oss-20b",
            architecture="GptOssForCausalLM", num_hidden_layers=24,
            hidden_size=2880, layer_path="model.layers",
            layer_class_name="TransformerBlock", thinking=True,
            thinking_interface="gpt-oss", thinking_token_budget=2048,
            reasoning_effort="medium", reasoning_history_mode="all_turns",
            reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="gpt-oss-20b",
            reasoning_template_output_sha256=(
                "6ee0d58575da288b1a6b3584add7073f46f0c320f3b52a34eff980cfdad926be"
            ),
        ),
        "qwen3-vl-32b": _spec(
            "qwen3-vl-32b", model_dir="Qwen3-VL-32B-Instruct",
            architecture="Qwen3VLForConditionalGeneration", num_hidden_layers=64,
            hidden_size=5120, tensor_parallel_size=1,
            layer_path="language_model.model.layers",
            layer_class_name="Qwen3DecoderLayer",
        ),
        "qwen3.5-27b": _spec(
            "qwen3.5-27b", model_dir="Qwen3.5-27B",
            architecture="Qwen3_5ForConditionalGeneration", num_hidden_layers=64,
            hidden_size=5120, layer_path="language_model.model.layers",
            layer_class_name="Qwen3_5DecoderLayer", thinking=True,
            thinking_interface="qwen", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="qwen3.5-27b",
            reasoning_template_output_sha256=(
                "7041241d8b8a1041c732375d64e323bf7007f20967c9d9eba0056d37f675ba4c"
            ),
        ),
        "gemma2-9b": _spec(
            "gemma2-9b", model_dir="gemma-2-9b-it",
            architecture="Gemma2ForCausalLM", num_hidden_layers=42,
            hidden_size=3584, layer_path="model.layers",
            layer_class_name="Gemma2DecoderLayer", max_output_tokens=2048,
            instruction_transport=INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE,
        ),
        "llama3.1-8b": _spec(
            "llama3.1-8b", model_dir="meta-llama--Llama-3.1-8B-Instruct",
            architecture="LlamaForCausalLM", num_hidden_layers=32,
            hidden_size=4096, layer_path="model.layers",
            layer_class_name="LlamaDecoderLayer",
        ),
        "qwen2.5-7b": _spec(
            "qwen2.5-7b", model_dir="Qwen2.5-7B-Instruct",
            architecture="Qwen2ForCausalLM", num_hidden_layers=28,
            hidden_size=3584, layer_path="model.layers",
            layer_class_name="Qwen2DecoderLayer",
        ),
        "qwen3-8b": _spec(
            "qwen3-8b", model_dir="Qwen3-8B",
            architecture="Qwen3ForCausalLM", num_hidden_layers=36,
            hidden_size=4096, layer_path="model.layers",
            layer_class_name="Qwen3DecoderLayer", thinking=True,
            thinking_interface="qwen", thinking_token_budget=2048,
            reasoning_history_mode="all_turns",
            reasoning_template_source="tokenizer_config.json",
            reasoning_template_source_kind="tokenizer_config",
            reasoning_template_patch_key="qwen3-8b",
            reasoning_template_output_sha256=(
                "31742ff257613d853f000381a5edd1b123568400fd4720caa19be508373d0b3b"
            ),
        ),
        "qwen3-vl-8b": _spec(
            "qwen3-vl-8b", model_dir="Qwen3-VL-8B-Instruct",
            architecture="Qwen3VLForConditionalGeneration", num_hidden_layers=36,
            hidden_size=4096, layer_path="language_model.model.layers",
            layer_class_name="Qwen3DecoderLayer",
        ),
        "gemma4-e4b": _spec(
            "gemma4-e4b", model_dir="gemma-4-E4B-it",
            architecture="Gemma4ForConditionalGeneration", num_hidden_layers=42,
            hidden_size=2560, layer_path="language_model.model.layers",
            layer_class_name="Gemma4DecoderLayer", thinking=True,
            thinking_interface="legacy", thinking_token_budget=2048,
            reasoning_effort="medium", reasoning_history_mode="all_turns",
            reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="gemma4-e4b",
            reasoning_template_output_sha256=(
                "13c22bbd6bdc80a99d1ed60f535343fd2f4d82b3f1fdb07d3ca41307b26bc8a2"
            ),
        ),
        "nemotron-nano-9b-v2": _spec(
            "nemotron-nano-9b-v2", model_dir="NVIDIA-Nemotron-Nano-9B-v2",
            architecture="NemotronHForCausalLM", num_hidden_layers=56,
            hidden_size=4480, layer_path="model.layers",
            layer_class_name=("NemotronHMambaDecoderLayer", "NemotronHMLPDecoderLayer", "NemotronHAttentionDecoderLayer"),
            thinking=True, thinking_interface="legacy", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="tokenizer_config.json",
            reasoning_template_source_kind="tokenizer_config",
            reasoning_template_patch_key="nemotron-nano-9b-v2",
            checkpoint_revision="6533e8de2c68e4536bf7c411d7a3ce5734111476",
            trust_remote_code=True, reasoning_parser="nemotron_v3",
            mamba_ssm_cache_dtype="float32",
        ),
        "nemotron-super-49b-v1-5-fp8": _spec(
            "nemotron-super-49b-v1-5-fp8", model_dir="Llama-3_3-Nemotron-Super-49B-v1_5-FP8",
            architecture="DeciLMForCausalLM", num_hidden_layers=80,
            hidden_size=8192, layer_path="model.layers",
            layer_class_name="DeciLMDecoderLayer", thinking=True,
            thinking_interface="legacy", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="tokenizer_config.json",
            reasoning_template_source_kind="tokenizer_config",
            reasoning_template_patch_key="nemotron-super-49b-v1-5-fp8",
            checkpoint_revision="04822723e77e036ddf2d24e83c6d469d3b009252",
            trust_remote_code=True, reasoning_parser="nemotron_v3",
            weight_format="modelopt_fp8", quantization_method="modelopt",
        ),
        "nemotron-cascade-2-30b-a3b": _spec(
            "nemotron-cascade-2-30b-a3b", model_dir="Nemotron-Cascade-2-30B-A3B",
            architecture="NemotronHForCausalLM", num_hidden_layers=52,
            hidden_size=2688, layer_path="model.layers",
            layer_class_name=("NemotronHMambaDecoderLayer", "NemotronHMoEDecoderLayer", "NemotronHAttentionDecoderLayer"),
            thinking=True, thinking_interface="legacy", thinking_token_budget=2048,
            reasoning_history_mode="all_turns", reasoning_template_source="chat_template.jinja",
            reasoning_template_patch_key="nemotron-cascade-2-30b-a3b",
            checkpoint_revision="6327cdbcf907e1c7cec9cb29fb6e6cebdf8feaf7",
            trust_remote_code=True, reasoning_parser="nemotron_v3",
            mamba_ssm_cache_dtype="float32",
        ),
    }
)

MODEL_KEYS = tuple(VLLM_MODEL_SPECS)
MODEL_BY_KEY = MappingProxyType(
    {key: spec.served_model for key, spec in VLLM_MODEL_SPECS.items()}
)
ACTIVATION_MODEL_SHAPE_BY_KEY = MappingProxyType(
    {key: spec.activation_shape for key, spec in VLLM_MODEL_SPECS.items()}
)
ACTIVATION_MODEL_RUNNER_BY_KEY = MappingProxyType(
    {
        key: ("v2" if spec.use_v2_model_runner else "v1")
        for key, spec in VLLM_MODEL_SPECS.items()
    }
)
ACTIVATION_TENSOR_PARALLEL_SIZE_BY_KEY = MappingProxyType(
    {key: spec.tensor_parallel_size for key, spec in VLLM_MODEL_SPECS.items()}
)
ACTIVATION_MODEL_ARCHITECTURE_BY_KEY = MappingProxyType(
    {key: spec.architecture for key, spec in VLLM_MODEL_SPECS.items()}
)
ACTIVATION_LAYER_PATH_BY_KEY = MappingProxyType(
    {key: spec.layer_path for key, spec in VLLM_MODEL_SPECS.items()}
)
MAX_OUTPUT_TOKENS_BY_MODEL_KEY = MappingProxyType(
    {key: spec.max_output_tokens for key, spec in VLLM_MODEL_SPECS.items()}
)
REASONING_HISTORY_MODE_BY_MODEL_KEY = MappingProxyType(
    {key: spec.reasoning_history_mode for key, spec in VLLM_MODEL_SPECS.items()}
)
INSTRUCTION_TRANSPORT_BY_MODEL_KEY = MappingProxyType(
    {key: spec.instruction_transport for key, spec in VLLM_MODEL_SPECS.items()}
)
REASONING_HISTORY_TEMPLATE_SOURCE_BY_MODEL_KEY = MappingProxyType(
    {
        key: spec.reasoning_template_source
        for key, spec in VLLM_MODEL_SPECS.items()
        if spec.reasoning_template_source is not None
    }
)
REASONING_HISTORY_TEMPLATE_SOURCE_KIND_BY_MODEL_KEY = MappingProxyType(
    {
        key: spec.reasoning_template_source_kind
        for key, spec in VLLM_MODEL_SPECS.items()
        if spec.reasoning_template_source is not None
    }
)
REASONING_HISTORY_TEMPLATE_PATCH_KEY_BY_MODEL_KEY = MappingProxyType(
    {
        key: spec.reasoning_template_patch_key
        for key, spec in VLLM_MODEL_SPECS.items()
        if spec.reasoning_template_patch_key is not None
    }
)
REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY = MappingProxyType(
    {
        key: spec.reasoning_template_output_sha256
        for key, spec in VLLM_MODEL_SPECS.items()
        if spec.reasoning_template_output_sha256 is not None
        and spec.reasoning_template_output_sha256 != "?"
    }
)
DYNAMIC_REASONING_HISTORY_TEMPLATE_HASH_MODEL_KEYS = frozenset(
    key
    for key, spec in VLLM_MODEL_SPECS.items()
    if spec.reasoning_template_patch_key is not None
    and spec.reasoning_template_output_sha256 is None
)


__all__ = [
    "ACTIVATION_LAYER_PATH_BY_KEY",
    "ACTIVATION_MODEL_ARCHITECTURE_BY_KEY",
    "ACTIVATION_MODEL_RUNNER_BY_KEY",
    "ACTIVATION_MODEL_SHAPE_BY_KEY",
    "ACTIVATION_TENSOR_PARALLEL_SIZE_BY_KEY",
    "INSTRUCTION_TRANSPORT_BY_MODEL_KEY",
    "DYNAMIC_REASONING_HISTORY_TEMPLATE_HASH_MODEL_KEYS",
    "INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE",
    "INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE",
    "MAX_OUTPUT_TOKENS_BY_MODEL_KEY",
    "MODEL_BY_KEY",
    "MODEL_KEYS",
    "REASONING_HISTORY_MODE_BY_MODEL_KEY",
    "REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY",
    "REASONING_HISTORY_TEMPLATE_PATCH_KEY_BY_MODEL_KEY",
    "REASONING_HISTORY_TEMPLATE_SOURCE_BY_MODEL_KEY",
    "REASONING_HISTORY_TEMPLATE_SOURCE_KIND_BY_MODEL_KEY",
    "VLLMModelSpec",
    "VLLM_MODEL_SPECS",
]
