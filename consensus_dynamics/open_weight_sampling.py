"""Frozen sampling modes for the registered open-weight experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Mapping


SAMPLING_MODE_MODEL_RECOMMENDED = "model_recommended"
SAMPLING_MODE_UNIFORM = "uniform"
SAMPLING_MODES = (
    SAMPLING_MODE_MODEL_RECOMMENDED,
    SAMPLING_MODE_UNIFORM,
)
DEFAULT_SAMPLING_MODE = SAMPLING_MODE_MODEL_RECOMMENDED
SAMPLING_REGISTRY_REVISION = "2026-09-06"
INDIVIDUAL_JZ_SAMPLING_REGISTRY_REVISION = "2026-09-18"
SMALL_PSEUDOCODE_SAMPLING_REGISTRY_REVISION = "2026-09-20"
SMALL_PSEUDOCODE_MODEL_KEYS = frozenset({
    "gemma2-9b", "llama3.1-8b", "qwen2.5-7b", "qwen3-8b",
    "qwen3-vl-8b", "gemma4-e4b",
})
INDIVIDUAL_JZ_MODEL_REVISIONS: Mapping[str, str] = MappingProxyType({
    "gemma2-27b": "aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0",
    "qwen2.5-32b": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
    "llama3.3-70b": "6f6073b423013f6a7d4d9f39144961bfbfbc386b",
    "gemma3-27b": "005ad3404e59d6023443cb575daa05336842228a",
    "gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "qwen3-vl-32b": "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "qwen3.5-27b": "fc05daec18b0a78c049392ed2e771dde82bdf654",
})

OPEN_WEIGHT_MODEL_ID_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "gemma4-31b": "google/gemma-4-31B-it",
        "qwen3.5-4b": "Qwen/Qwen3.5-4B",
        "qwen3.6-27b": "Qwen/Qwen3.6-27B",
        "llama3.1-70b": "meta-llama/Llama-3.1-70B-Instruct",
        "qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B",
        "gpt-oss-120b": "openai/gpt-oss-120b",
        "qwen3.8-27b": "Qwen/Qwen3.8-27B",
        "gemma2-27b": "google/gemma-2-27b-it",
        "qwen2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
        "llama3.3-70b": "meta-llama/Llama-3.3-70B-Instruct",
        "gemma3-27b": "google/gemma-3-27b-it",
        "gpt-oss-20b": "openai/gpt-oss-20b",
        "qwen3-vl-32b": "Qwen/Qwen3-VL-32B-Instruct",
        "qwen3.5-27b": "Qwen/Qwen3.5-27B",
        "gemma2-9b": "google/gemma-2-9b-it",
        "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
        "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
        "qwen3-8b": "Qwen/Qwen3-8B",
        "qwen3-vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
        "gemma4-e4b": "google/gemma-4-E4B-it",
        "nemotron-nano-9b-v2": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "nemotron-super-49b-v1-5-fp8": "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5-FP8",
        "nemotron-cascade-2-30b-a3b": "nvidia/Nemotron-Cascade-2-30B-A3B",
    }
)


@dataclass(frozen=True)
class SamplingParameters:
    """JSON-safe sampling values sent to vLLM.

    The three optional values are omitted for the historical uniform mode so
    that its request shape remains identical to the original campaigns.
    """

    temperature: float
    top_p: float
    top_k: int
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None

    def __post_init__(self) -> None:
        if type(self.temperature) not in {int, float} or self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if type(self.top_p) not in {int, float} or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(self.top_k) is not int or self.top_k < -1:
            raise ValueError("top_k must be -1, 0, or a positive integer")
        if self.min_p is not None and (
            type(self.min_p) not in {int, float} or not 0 <= self.min_p <= 1
        ):
            raise ValueError("min_p must be in [0, 1]")
        if self.presence_penalty is not None and (
            type(self.presence_penalty) not in {int, float}
            or not -2 <= self.presence_penalty <= 2
        ):
            raise ValueError("presence_penalty must be in [-2, 2]")
        if self.repetition_penalty is not None and (
            type(self.repetition_penalty) not in {int, float}
            or self.repetition_penalty <= 0
        ):
            raise ValueError("repetition_penalty must be positive")

    def request_parameters(self) -> dict[str, float | int]:
        """Return only the values that must be present in the HTTP request."""

        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None
        }


@dataclass(frozen=True)
class RecommendationSource:
    """Pinned maker evidence for one recommended sampling preset."""

    preset: str
    document: str
    revision: str
    sha256: str | None

    def as_dict(self) -> dict[str, str | None]:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedSampling:
    """One model's closed sampling condition and its provenance."""

    mode: str
    parameters: SamplingParameters
    recommendation_source: RecommendationSource | None
    registry_revision: str = SAMPLING_REGISTRY_REVISION

    def metadata(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "mode": self.mode,
            "registry_revision": self.registry_revision,
            **self.parameters.request_parameters(),
            "per_call_seed": "sha256(experiment seed, agent index, round index)",
        }
        if self.recommendation_source is not None:
            value["recommendation_source"] = self.recommendation_source.as_dict()
        if self.mode == SAMPLING_MODE_MODEL_RECOMMENDED and self.parameters.top_k == -1:
            value["publisher_top_k"] = "unspecified; no top-k cutoff"
        return value


UNIFORM_PARAMETERS = SamplingParameters(
    temperature=0.6,
    top_p=0.95,
    top_k=-1,
)

MODEL_RECOMMENDED_SAMPLING_REGISTRY: Mapping[
    str, tuple[SamplingParameters, RecommendationSource]
] = MappingProxyType(
    {
        "gemma4-31b": (
            SamplingParameters(1.0, 0.95, 64, 0.0, 0.0, 1.0),
            RecommendationSource(
                preset="standardized sampling configuration",
                document=(
                    "https://huggingface.co/google/gemma-4-31B-it/blob/"
                    "842da3794eaa0b77d5f08bae87a17459d91ff475/README.md"
                ),
                revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
                sha256="e209f5c435b1e66055bd6d7c29185103ae8d2027a03a96b359335154f206b82b",
            ),
        ),
        "qwen3.5-4b": (
            SamplingParameters(1.0, 0.95, 20, 0.0, 1.5, 1.0),
            RecommendationSource(
                preset="thinking mode for general tasks",
                document=(
                    "https://huggingface.co/Qwen/Qwen3.5-4B/blob/"
                    "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md"
                ),
                revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                sha256="1406be1b6b8fd8a6545870da516912804756593628a1d0fb0a7965211e82a7bb",
            ),
        ),
        "qwen3.6-27b": (
            SamplingParameters(1.0, 0.95, 20, 0.0, 0.0, 1.0),
            RecommendationSource(
                preset="thinking mode for general tasks",
                document=(
                    "https://huggingface.co/Qwen/Qwen3.6-27B/blob/"
                    "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9/README.md"
                ),
                revision="6a9e13bd6fc8f0983b9b99948120bc37f49c13e9",
                sha256="bb936d6da51014f1edc9aa4cf9abf28d98695b7616ad56adfeeebfa752051d3d",
            ),
        ),
        "llama3.1-70b": (
            SamplingParameters(0.6, 0.9, 0, 0.0, 0.0, 1.0),
            RecommendationSource(
                preset="checkpoint generation configuration",
                document=(
                    "https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct/"
                    "blob/1605565b47bb9346c5515c34102e054115b4f98b/"
                    "generation_config.json"
                ),
                revision="1605565b47bb9346c5515c34102e054115b4f98b",
                sha256="ececd938ce5442fbe86264ad158056f14df3501f3eabf89a12fc8ae8a82a21f1",
            ),
        ),
        "qwen3.6-35b-a3b": (
            SamplingParameters(1.0, 0.95, 20, 0.0, 1.5, 1.0),
            RecommendationSource(
                preset="thinking mode for general tasks",
                document=(
                    "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/"
                    "995ad96eacd98c81ed38be0c5b274b04031597b0/README.md"
                ),
                revision="995ad96eacd98c81ed38be0c5b274b04031597b0",
                sha256="c4ddaa065649ff6352648f64747a16eda31726f3e34add94ce04abb461c77b75",
            ),
        ),
        "gpt-oss-120b": (
            SamplingParameters(1.0, 1.0, 0, 0.0, 0.0, 1.0),
            RecommendationSource(
                preset="recommended sampling parameters",
                document=(
                    "https://github.com/openai/gpt-oss/blob/"
                    "599476783c6f88508dab8577808b5ead5cbee8d2/README.md"
                ),
                revision="599476783c6f88508dab8577808b5ead5cbee8d2",
                sha256="d4ba8a9cfda709b49e794911278c5a663b8fec1e2bbd86d8f9dc99d8371293e4",
            ),
        ),
        "qwen3.8-27b": (
            SamplingParameters(1.0, 0.95, 20, 0.0, 0.0, 1.0),
            RecommendationSource(
                preset="thinking mode for general tasks",
                document=(
                    "https://huggingface.co/Qwen/Qwen3.8-27B/blob/"
                    "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/README.md"
                ),
                revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                sha256="57e4bdb258ee1a7d2635c5174ebd4e56abe392505cdb5f8bbb356b0dc4293641",
            ),
        ),
        "gemma2-27b": (
            SamplingParameters(1.0, 0.95, 64),
            RecommendationSource(
                preset="Google Gemma reference inference defaults; exact checkpoint configuration must be checked",
                document="https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/model.py",
                revision="014acb7ac4563a5f77c76d7ff98f31b568c16508",
                sha256="0a8d3617867caad99adf5428b3e68242b5c067c9666e5efa578837d34db9b089",
            ),
        ),
        "qwen2.5-32b": (
            SamplingParameters(0.7, 0.8, 20, repetition_penalty=1.05),
            RecommendationSource(
                preset="checkpoint generation configuration",
                document="https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd/generation_config.json",
                revision="5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
                sha256="ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
            ),
        ),
        "llama3.3-70b": (
            SamplingParameters(0.6, 0.9, -1),
            RecommendationSource(
                preset="checkpoint generation configuration; gated source hash must be authenticated before launch",
                document="https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/6f6073b423013f6a7d4d9f39144961bfbfbc386b/generation_config.json",
                revision="6f6073b423013f6a7d4d9f39144961bfbfbc386b",
                sha256="2fff3b8b523fc0b5aeb23d62d093f31c4576a7282b74179d864da0653eef4ffa",
            ),
        ),
        "gemma3-27b": (
            SamplingParameters(1.0, 0.95, 64),
            RecommendationSource(
                preset="Google Gemma reference inference defaults; exact checkpoint configuration must be checked",
                document="https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/model.py",
                revision="014acb7ac4563a5f77c76d7ff98f31b568c16508",
                sha256="0a8d3617867caad99adf5428b3e68242b5c067c9666e5efa578837d34db9b089",
            ),
        ),
        "gpt-oss-20b": (
            SamplingParameters(1.0, 1.0, -1),
            RecommendationSource(
                preset="recommended sampling parameters; top-k unspecified",
                document="https://github.com/openai/gpt-oss/blob/7b583341fe16729127f6d5b94a7b09ccae97e1a1/README.md",
                revision="7b583341fe16729127f6d5b94a7b09ccae97e1a1",
                sha256="578ad0f82c1d823229f9bf2b52b3f1c55ce82772ac57f634f0ca4eb46a6370aa",
            ),
        ),
        "qwen3-vl-32b": (
            SamplingParameters(1.0, 1.0, 40, presence_penalty=2.0, repetition_penalty=1.0),
            RecommendationSource(
                preset="text generation hyperparameters for Instruct",
                document="https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/blob/0cfaf48183f594c314753d30a4c4974bc75f3ccb/README.md",
                revision="0cfaf48183f594c314753d30a4c4974bc75f3ccb",
                sha256="edd67474bf6940a2f0a1204842faa8541ce75b1461f355acc1cc7572dd297ea8",
            ),
        ),
        "gemma2-9b": (
            SamplingParameters(1.0, 0.95, 64),
            RecommendationSource(
                preset="Google Gemma reference inference defaults",
                document="https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/model.py",
                revision="014acb7ac4563a5f77c76d7ff98f31b568c16508",
                sha256="0a8d3617867caad99adf5428b3e68242b5c067c9666e5efa578837d34db9b089",
            ),
        ),
        "llama3.1-8b": (
            SamplingParameters(0.6, 0.9, -1),
            RecommendationSource(
                preset="checkpoint generation configuration",
                document="https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct/blob/1605565b47bb9346c5515c34102e054115b4f98b/generation_config.json",
                revision="1605565b47bb9346c5515c34102e054115b4f98b",
                sha256="ececd938ce5442fbe86264ad158056f14df3501f3eabf89a12fc8ae8a82a21f1",
            ),
        ),
        "qwen2.5-7b": (
            SamplingParameters(0.7, 0.8, 20, repetition_penalty=1.05),
            RecommendationSource(
                preset="checkpoint generation configuration",
                document="https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd/generation_config.json",
                revision="5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
                sha256="ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
            ),
        ),
        "qwen3-8b": (
            SamplingParameters(0.6, 0.95, 20, min_p=0.0),
            RecommendationSource(
                preset="thinking mode for general tasks",
                document="https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/README.md",
                revision="b968826d9c46dd6066d109eabc6255188de91218",
                sha256=None,
            ),
        ),
        "qwen3-vl-8b": (
            SamplingParameters(1.0, 1.0, 40, presence_penalty=2.0, repetition_penalty=1.0),
            RecommendationSource(
                preset="text generation hyperparameters for Instruct",
                document="https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/blob/0cfaf48183f594c314753d30a4c4974bc75f3ccb/README.md",
                revision="0cfaf48183f594c314753d30a4c4974bc75f3ccb",
                sha256="edd67474bf6940a2f0a1204842faa8541ce75b1461f355acc1cc7572dd297ea8",
            ),
        ),
        "gemma4-e4b": (
            SamplingParameters(1.0, 0.95, 64),
            RecommendationSource(
                preset="standardized sampling configuration",
                document="https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/README.md",
                revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
                sha256="e209f5c435b1e66055bd6d7c29185103ae8d2027a03a96b359335154f206b82b",
            ),
        ),
        "nemotron-nano-9b-v2": (
            SamplingParameters(0.6, 0.95, -1),
            RecommendationSource(
                preset="NVIDIA Nemotron Nano v2 recommended generation settings",
                document=(
                    "https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/blob/"
                    "6533e8de2c68e4536bf7c411d7a3ce5734111476/README.md"
                ),
                revision="6533e8de2c68e4536bf7c411d7a3ce5734111476",
                sha256="626593b2bdc0f473e2870d0f5e478d63348e53137c4e22f3fca3557234541042",
            ),
        ),
        "nemotron-super-49b-v1-5-fp8": (
            SamplingParameters(0.6, 0.95, -1),
            RecommendationSource(
                preset="NVIDIA Nemotron Super v1.5 recommended generation settings",
                document=(
                    "https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1_5-FP8/blob/"
                    "04822723e77e036ddf2d24e83c6d469d3b009252/README.md"
                ),
                revision="04822723e77e036ddf2d24e83c6d469d3b009252",
                sha256="5210ffbe202b63a42e093fa6ebd877b9b69f1f5249dd6a573ef94ddfc5f82bad",
            ),
        ),
        "nemotron-cascade-2-30b-a3b": (
            SamplingParameters(1.0, 0.95, -1),
            RecommendationSource(
                preset="NVIDIA Nemotron Cascade 2 recommended generation settings",
                document=(
                    "https://huggingface.co/nvidia/Nemotron-Cascade-2-30B-A3B/blob/"
                    "6327cdbcf907e1c7cec9cb29fb6e6cebdf8feaf7/README.md"
                ),
                revision="6327cdbcf907e1c7cec9cb29fb6e6cebdf8feaf7",
                sha256="1f851362773139e33c0e1c04c8a5749c070b4a8d2e3e6245a84a7379ec71942e",
            ),
        ),
        "qwen3.5-27b": (
            SamplingParameters(1.0, 0.95, 20, 0.0, 1.5, 1.0),
            RecommendationSource(
                preset="thinking mode for general tasks",
                document="https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/README.md",
                revision="fc05daec18b0a78c049392ed2e771dde82bdf654",
                sha256="8c6303cd5e89dc378d11fb4b70a0ff9c3cccb55a031133c69d9cbde9481f1a8c",
            ),
        ),
    }
)


def resolve_sampling(model_key: str, mode: str) -> ResolvedSampling:
    """Resolve one registered model and sampling mode without runtime drift."""

    if model_key not in OPEN_WEIGHT_MODEL_ID_BY_KEY:
        raise ValueError(f"unknown open-weight model key: {model_key}")
    if mode == SAMPLING_MODE_UNIFORM:
        return ResolvedSampling(mode, UNIFORM_PARAMETERS, None)
    if mode == SAMPLING_MODE_MODEL_RECOMMENDED:
        parameters, source = MODEL_RECOMMENDED_SAMPLING_REGISTRY[model_key]
        revision = (
            SMALL_PSEUDOCODE_SAMPLING_REGISTRY_REVISION
            if model_key in SMALL_PSEUDOCODE_MODEL_KEYS
            else INDIVIDUAL_JZ_SAMPLING_REGISTRY_REVISION
            if model_key in INDIVIDUAL_JZ_MODEL_REVISIONS
            else SAMPLING_REGISTRY_REVISION
        )
        return ResolvedSampling(mode, parameters, source, revision)
    raise ValueError(f"unsupported sampling mode: {mode!r}")


def sampling_metadata(model_key: str, mode: str) -> dict[str, Any]:
    """Return the frozen artifact metadata for one sampling condition."""

    return resolve_sampling(model_key, mode).metadata()


def metadata_matches_sampling(
    recorded: Any,
    *,
    model_key: str,
    expected_mode: str,
) -> bool:
    """Accept exact current metadata plus the historical uniform shape."""

    if type(recorded) is not dict:
        return False
    expected = sampling_metadata(model_key, expected_mode)
    if recorded == expected:
        return True
    if expected_mode != SAMPLING_MODE_UNIFORM:
        return False
    legacy = {
        "temperature": UNIFORM_PARAMETERS.temperature,
        "top_p": UNIFORM_PARAMETERS.top_p,
        "top_k": UNIFORM_PARAMETERS.top_k,
        "per_call_seed": "sha256(experiment seed, agent index, round index)",
    }
    return recorded == legacy
