"""Super-only vLLM 0.26 handoff for JSON bytes merged into ``</think>``."""
from __future__ import annotations

import hashlib
import inspect
import textwrap
from pathlib import Path
from typing import Any

from .nemotron_thinking_compat import END

EXECUTION_PROFILE = "nemotron_thinking_boundary_budget_2048_v4"
MODEL_KEY = "nemotron-super-49b-v1-5-fp8"
VLLM_VERSION = "0.26.0"
SOURCE_FILES = (
    "consensus_dynamics/nemotron_thinking_compat.py",
    "consensus_dynamics/nemotron_thinking_worker.py",
    "consensus_dynamics/nemotron_thinking_eos_guard.py",
    "consensus_dynamics/nemotron_thinking_eos_guard_worker.py",
    "consensus_dynamics/nemotron_thinking_handoff.py",
    "vllm/nemotron_thinking_handoff_plugin.py",
)
STRUCTURED_MANAGER_SOURCE_SHA256 = {
    "should_advance": "97bd3d6899677251d23c011cea447f588c7af7f3b85f0a5a80c89b43b522260f",
    "trim_reasoning_for_advance": "d844fda3f874ac68e317de1b58454941ad66430b1f3631d1fc10b61b5701b478",
}
_PATCH_MARKER = "_amos_nemotron_super_handoff_v4"


def source_sha256(obj: Any) -> str:
    return hashlib.sha256(
        textwrap.dedent(inspect.getsource(obj)).strip().encode()
    ).hexdigest()


def require_runtime() -> None:
    import vllm

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"Nemotron handoff requires vLLM {VLLM_VERSION}")


def _require_manager_sources(manager_class: type) -> None:
    for name, expected in STRUCTURED_MANAGER_SOURCE_SHA256.items():
        method = getattr(manager_class, name)
        if source_sha256(method) != expected:
            raise RuntimeError(
                f"Nemotron handoff: pinned StructuredOutputManager.{name} differs"
            )


def split_reasoning_handoff(tokenizer: Any, token_ids: list[int]) -> tuple[int, str]:
    """Return the closing-token offset and text after END in that token.

    The tokenizer is decoded from the beginning of the current completion so
    context-dependent BPE pieces are handled the same way as the parser.
    """
    decode = lambda ids: tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    for offset in range(len(token_ids)):
        text = decode(token_ids[: offset + 1])
        marker = text.find(END)
        if marker >= 0:
            return offset, text[marker + len(END) :]
    raise RuntimeError("Nemotron parser detected a close absent from completion text")


def install_handoff_compatibility() -> None:
    """Patch only pinned vLLM's JSON transition and trim methods."""
    require_runtime()
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm.v1.structured_output.backend_types import StructuredOutputOptions

    if getattr(StructuredOutputManager, _PATCH_MARKER, False):
        return
    _require_manager_sources(StructuredOutputManager)
    original_advance = StructuredOutputManager.should_advance
    original_trim = StructuredOutputManager.trim_reasoning_for_advance

    def is_super(manager: Any) -> bool:
        model = getattr(getattr(manager.vllm_config, "model_config", None), "model", "")
        return Path(str(model)).name == "Llama-3_3-Nemotron-Super-49B-v1_5-FP8"

    def should_advance(manager: Any, request: Any) -> bool:
        if not is_super(manager):
            return original_advance(manager, request)
        structured = getattr(request, "structured_output_request", None)
        was_ended = getattr(structured, "reasoning_ended", None)
        result = original_advance(manager, request)
        if structured is None or was_ended is True or structured.reasoning_ended is not True:
            return result

        if (
            manager.enable_in_reasoning
            or manager.vllm_config.speculative_config is not None
            or structured.structured_output_key[0] != StructuredOutputOptions.JSON
        ):
            raise RuntimeError("Nemotron handoff requires non-speculative JSON output")
        reasoner = manager._get_reasoner(request)
        if reasoner is None:
            raise RuntimeError("Nemotron handoff has no native reasoning parser")
        prompt_ids = list(request.prompt_token_ids or [])
        all_ids = list(request.all_token_ids)
        if len(all_ids) < len(prompt_ids):
            raise RuntimeError("Nemotron request token history is shorter than its prompt")
        completion_ids = all_ids[len(prompt_ids) :]
        offset, suffix = split_reasoning_handoff(
            reasoner.model_tokenizer, completion_ids
        )
        structured.reasoning_end_token_index = len(prompt_ids) + offset
        structured._amos_handoff_boundary_index = structured.reasoning_end_token_index

        # JSON whitespace after the boundary is valid response text but is not
        # part of xgrammar's registered no-whitespace token constraint.
        json_prefix = suffix.lstrip()
        structured._amos_handoff_invalid_prefix = False
        if json_prefix:
            grammar = structured.grammar
            if (
                grammar is None
                or isinstance(grammar, Exception)
                or not hasattr(grammar, "matcher")
                or not hasattr(grammar, "ctx")
                or not hasattr(grammar, "num_processed_tokens")
            ):
                raise RuntimeError("Nemotron handoff requires a ready xgrammar matcher")
            import xgrammar

            candidate = xgrammar.GrammarMatcher(grammar.ctx)
            if candidate.accept_string(json_prefix):
                grammar.matcher = candidate
                grammar.num_processed_tokens += 1
                grammar._is_terminated = candidate.is_terminated()
                structured._amos_handoff_prefix_consumed = True
            else:
                # Leave the live matcher untouched. The scheduler will receive
                # the boundary token and mark this request as a grammar error.
                structured._amos_handoff_invalid_prefix = True
        else:
            structured._amos_handoff_prefix_consumed = False
        return True

    def trim_reasoning_for_advance(manager: Any, request: Any, new_token_ids: list[int]) -> list[int]:
        structured = getattr(request, "structured_output_request", None)
        boundary = getattr(structured, "_amos_handoff_boundary_index", None)
        if is_super(manager) and boundary is not None and getattr(
            structured, "_amos_handoff_invalid_prefix", False
        ):
            # Preserve the first offending token so vLLM's ordinary grammar
            # rejection path terminates the request and records the evidence.
            first_index = len(request.all_token_ids) - len(new_token_ids)
            return new_token_ids[max(0, boundary - first_index) :]
        return original_trim(manager, request, new_token_ids)

    should_advance._amos_nemotron_handoff_v4 = True  # type: ignore[attr-defined]
    trim_reasoning_for_advance._amos_nemotron_handoff_v4 = True  # type: ignore[attr-defined]
    StructuredOutputManager.should_advance = should_advance
    StructuredOutputManager.trim_reasoning_for_advance = trim_reasoning_for_advance
    setattr(StructuredOutputManager, _PATCH_MARKER, True)
