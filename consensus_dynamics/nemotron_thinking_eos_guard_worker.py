"""Opt-in stock worker that lets Nemotron's existing thinking cap close turns."""
from __future__ import annotations

from vllm.v1.worker.gpu_worker import Worker

from .nemotron_thinking_compat import validate_worker_config
from .nemotron_thinking_eos_guard import make_budget_holder_class


class NemotronThinkingEOSGuardWorker(Worker):
    def __init__(self, vllm_config, *args, **kwargs):
        model_key = validate_worker_config(vllm_config)
        raw_eos_ids = vllm_config.model_config.hf_config.eos_token_id
        eos_token_ids = tuple(
            raw_eos_ids if isinstance(raw_eos_ids, (list, tuple)) else [raw_eos_ids]
        )
        if not eos_token_ids or any(type(token_id) is not int for token_id in eos_token_ids):
            raise RuntimeError("Nemotron checkpoint must declare its EOS token ids")

        from vllm.tokenizers import cached_tokenizer_from_config
        from vllm.v1.worker import gpu_input_batch

        tokenizer = cached_tokenizer_from_config(model_config=vllm_config.model_config)
        if max(eos_token_ids) >= len(tokenizer):
            raise RuntimeError("Nemotron EOS id lies outside the checkpoint tokenizer")
        holder_class = make_budget_holder_class()

        def scoped_budget_holder(reasoning_config, max_num_seqs, num_spec_tokens,
                                 device, is_pin_memory):
            if reasoning_config is None:
                return None
            return holder_class(
                reasoning_config, max_num_seqs, num_spec_tokens, device, is_pin_memory,
                tokenizer=tokenizer, eos_token_ids=eos_token_ids,
            )

        # This binding exists only in the explicitly selected worker process.
        gpu_input_batch.maybe_create_thinking_budget_state_holder = scoped_budget_holder
        super().__init__(vllm_config, *args, **kwargs)
        from vllm.logger import init_logger
        init_logger(__name__).info(
            "AMOS Nemotron thinking-budget v3 active: %s eos=%s",
            model_key, eos_token_ids,
        )
