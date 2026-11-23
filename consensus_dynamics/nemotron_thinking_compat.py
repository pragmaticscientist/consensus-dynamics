"""Opt-in, pinned Nemotron boundary/budget compatibility (no model execution).

Nano/Super use ordinary, context-dependent BPE pieces for think markers. Keep
their native templates and 2048-token budget: decode boundaries, count only
this completion, and reuse vLLM's batch lifecycle and forced-token sampler.
Legacy v1 compatibility files deliberately remain unchanged for provenance.
"""
from __future__ import annotations

import hashlib
import inspect
import textwrap
from typing import Any

EXECUTION_PROFILE = "nemotron_thinking_boundary_budget_2048_v2"
MODEL_KEYS = frozenset({"nemotron-nano-9b-v2", "nemotron-super-49b-v1-5-fp8"})
WORKER_CLASS = "consensus_dynamics.nemotron_thinking_worker.NemotronThinkingWorker"
SOURCE_FILES = (
    "consensus_dynamics/nemotron_thinking_compat.py",
    "consensus_dynamics/nemotron_thinking_worker.py",
    "vllm/nemotron_thinking_compat_plugin.py",
)
VLLM_VERSION = "0.26.0"
PARSER_METHOD_SHA256 = "27b19db9ad4a2a43b3421074216211f3ce3fef00401b3b15070e737f1b942744"
BUDGET_CLASS_SHA256 = "e2ea6bdd6ec2776efd56602bf2f1d45b3c8b7404cef92e2a64f72a629d9376c2"
START, END = "<think>", "</think>"
_MARKER = "_amos_nemotron_thinking_v2"


def source_sha256(obj: Any) -> str:
    return hashlib.sha256(textwrap.dedent(inspect.getsource(obj)).strip().encode()).hexdigest()


def require_source(obj: Any, expected: str) -> None:
    if source_sha256(obj) != expected:
        raise RuntimeError("Nemotron compatibility: pinned vLLM source differs")


def require_runtime() -> None:
    import vllm
    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"Nemotron compatibility requires vLLM {VLLM_VERSION}")


def decode(tokenizer: Any, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def opening_token_count(tokenizer: Any, ids: list[int]) -> int | None:
    """Exclude an optional generated opener, never a replayed history marker.

    None means the small first chunk is still a partial opening marker. Nano's
    opener is prefilled; Super's native template leaves it to the model.
    """
    for count in range(1, min(len(ids), 16) + 1):
        text = decode(tokenizer, ids[:count]).lstrip()
        if text.startswith(START):
            return count
        if text and not START.startswith(text):
            return 0
    return None if len(ids) < 16 else 0


def update_budget_state(state: dict[str, Any], tokenizer: Any, end_ids: list[int]) -> None:
    """Non-speculative, per-request budget state, consumed by vLLM's sampler."""
    if state.get("in_spec_mode") or state.get("spec_token_ids"):
        raise RuntimeError("Nemotron compatibility does not support speculative decoding")
    ids = state["output_tok_ids"]
    seen = state.get("amos_seen", 0)
    if len(ids) < seen:
        raise RuntimeError("Nemotron committed output unexpectedly shrank")
    state["force_index"] = []
    if state.get("amos_closed"):
        return
    # Scan all newly committed tokens plus enough overlap for a split marker.
    if END in decode(tokenizer, ids[max(0, seen - 16):]):
        state.update(amos_closed=True, in_think=False, in_end=False, end_count=0)
        return
    state["amos_seen"] = len(ids)
    if state.get("amos_open_tokens") is None:
        state["amos_open_tokens"] = opening_token_count(tokenizer, ids)
    count = len(ids) - (state["amos_open_tokens"] or 0)
    state["think_count"] = count
    budget = state["thinking_token_budget"]
    if ids and state["amos_open_tokens"] is None and budget > 0:
        return  # Wait for an optional split opener (bounded to 16 tokens).
    if budget < 0 or (count < budget and not state["in_end"]):
        return
    # If a natural close has already started at the cap, finish it rather than
    # injecting a second opener. Forced tokens never count as reasoning tokens.
    matched = 0
    for size in range(1, min(len(end_ids), len(ids) + 1)):
        if ids[-size:] == end_ids[:size]:
            matched = size
    state.update(in_think=False, in_end=True, end_count=matched,
                 force_index=[0], bonus_token_forced=False)


def make_budget_holder_class() -> type:
    """Keep stock request moves/removals and logits forcing; repair only tracking."""
    require_runtime()
    from vllm.v1.sample.thinking_budget_state import ThinkingBudgetStateHolder
    require_source(ThinkingBudgetStateHolder, BUDGET_CLASS_SHA256)

    class NemotronBudgetHolder(ThinkingBudgetStateHolder):
        def __init__(self, *args: Any, tokenizer: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            if self.in_spec_mode:
                raise RuntimeError("Nemotron compatibility requires non-speculative decoding")
            self.tokenizer = tokenizer
            if decode(tokenizer, self.think_end_token_ids) != END:
                raise RuntimeError("Nemotron compatibility requires the native </think> boundary")

        def _init_state_entry(self, prompt_tok_ids: Any, thinking_token_budget: int) -> dict[str, Any]:
            state = super()._init_state_entry(prompt_tok_ids, thinking_token_budget)
            # Both native templates start the new assistant turn in thinking
            # mode. History is not generated reasoning and consumes no budget.
            state.update(in_think=True, in_end=False, think_count=0, end_count=0,
                         amos_closed=False, amos_seen=0, amos_open_tokens=None)
            return state

        def _update_think_state(self, state: dict[str, Any]) -> None:
            update_budget_state(state, self.tokenizer, self.think_end_token_ids)

    return NemotronBudgetHolder


def install_parser_compatibility() -> None:
    """Patch only the registered Nemotron engine gate, not reasoning extraction."""
    require_runtime()
    from vllm.parser.nemotron_v3 import NemotronV3Parser
    if getattr(NemotronV3Parser.is_reasoning_end, _MARKER, False):
        return
    require_source(NemotronV3Parser.is_reasoning_end, PARSER_METHOD_SHA256)

    def initial(self: Any, input_ids: list[int]) -> bool:
        if hasattr(self, _MARKER + "_prompt_len"):
            # The pinned ReasoningAdapter's streaming default delegates here.
            return streaming(self, input_ids, None)
        # vLLM calls this once with the prompt to initialize a request's gate.
        # Neither native thinking template closes the current assistant turn.
        setattr(self, _MARKER + "_prompt_len", len(input_ids))
        setattr(self, _MARKER + "_seen", len(input_ids))
        setattr(self, _MARKER + "_closed", False)
        return False

    def streaming(self: Any, input_ids: list[int], delta_ids: Any) -> bool:
        if getattr(self, _MARKER + "_closed", False):
            return True
        prompt_len = getattr(self, _MARKER + "_prompt_len", None)
        if prompt_len is None:
            raise RuntimeError("Nemotron grammar gate was not initialized from the prompt")
        seen = getattr(self, _MARKER + "_seen")
        start = max(prompt_len, seen - 16)
        ended = END in decode(self.model_tokenizer, list(input_ids[start:]))
        setattr(self, _MARKER + "_seen", len(input_ids))
        setattr(self, _MARKER + "_closed", ended)
        return ended

    setattr(initial, _MARKER, True)
    NemotronV3Parser.is_reasoning_end = initial
    NemotronV3Parser.is_reasoning_end_streaming = streaming


def validate_worker_config(config: Any) -> str:
    """Fail closed if explicitly selected for another checkpoint or interface."""
    from pathlib import Path
    from .vllm_model_registry import VLLM_MODEL_SPECS
    matches = [key for key in MODEL_KEYS
               if Path(config.model_config.model).name == VLLM_MODEL_SPECS[key].model_dir]
    if len(matches) != 1:
        raise RuntimeError("Nemotron thinking worker requires the pinned Nano or Super checkpoint")
    spec = VLLM_MODEL_SPECS[matches[0]]
    if spec.architecture not in config.model_config.hf_config.architectures:
        raise RuntimeError("Nemotron thinking worker architecture mismatch")
    structured = config.structured_outputs_config
    if structured.enable_in_reasoning or structured.reasoning_parser != "nemotron_v3":
        raise RuntimeError("Nemotron requires native reasoning followed by constrained content")
    if structured.backend != "xgrammar" or structured.disable_any_whitespace is not True:
        raise RuntimeError("Nemotron structured-output serving settings changed")
    reasoning = config.reasoning_config
    if reasoning is None or (reasoning.reasoning_start_str, reasoning.reasoning_end_str) != (START, END):
        raise RuntimeError("Nemotron reasoning boundary configuration changed")
    if config.speculative_config is not None:
        raise RuntimeError("Nemotron compatibility requires non-speculative decoding")
    return matches[0]
