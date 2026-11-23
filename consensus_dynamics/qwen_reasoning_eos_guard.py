"""Qwen reasoning-phase EOS guard for vLLM 0.26.

Qwen reasoning models can emit one of their chat-turn stop tokens before they emit
``</think>``.  With vLLM's default stopping behaviour that ends the request
before its deferred JSON-schema grammar is activated, leaving no action.

This server-side logits processor masks only those stop tokens while the
current assistant turn is still in private reasoning.  Once ``</think>`` has
been generated, it becomes inactive: vLLM's normal JSON grammar and normal
EOS handling determine the final visible action.  It does not alter the
agent-facing protocol, prompt, schema, sampling seed, or action parsing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def has_reasoning_end(
    output_token_ids: Sequence[int], reasoning_end_token_ids: Sequence[int]
) -> bool:
    """Return whether the generated assistant turn contains ``</think>``."""
    width = len(reasoning_end_token_ids)
    if width == 0 or len(output_token_ids) < width:
        return False
    return any(
        tuple(output_token_ids[index : index + width])
        == tuple(reasoning_end_token_ids)
        for index in range(len(output_token_ids) - width + 1)
    )


class QwenReasoningEosGuard(AdapterLogitsProcessor):
    """Mask request stop tokens only until Qwen has closed private reasoning."""

    def __init__(
        self, vllm_config: "VllmConfig", device: torch.device, is_pin_memory: bool
    ) -> None:
        super().__init__(vllm_config, device, is_pin_memory)
        reasoning_config = vllm_config.reasoning_config
        if reasoning_config is None or not reasoning_config.reasoning_end_token_ids:
            raise ValueError(
                "QwenReasoningEosGuard requires a reasoning config with an end token"
            )
        self.reasoning_end_token_ids = tuple(reasoning_config.reasoning_end_token_ids)

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if sampling_params.thinking_token_budget is not None and sampling_params.ignore_eos:
            raise ValueError("QwenReasoningEosGuard requires ignore_eos=False")

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: SamplingParams):
        if params.thinking_token_budget is None:
            return None
        stop_token_ids = tuple(sorted(params.all_stop_token_ids))
        if not stop_token_ids:
            raise ValueError("QwenReasoningEosGuard found no model stop token ids")
        reasoning_end_token_ids = self.reasoning_end_token_ids

        def mask_during_reasoning(
            output_token_ids: list[int], logits: torch.Tensor
        ) -> torch.Tensor:
            if not has_reasoning_end(output_token_ids, reasoning_end_token_ids):
                logits[list(stop_token_ids)] = -float("inf")
            return logits

        return mask_during_reasoning
