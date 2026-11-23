"""Opt-in stock GPU worker with a scoped Nemotron thinking-budget adapter."""
from __future__ import annotations

from vllm.v1.worker.gpu_worker import Worker

from .nemotron_thinking_compat import make_budget_holder_class, validate_worker_config


class NemotronThinkingWorker(Worker):
    def __init__(self, vllm_config, *args, **kwargs):
        model_key = validate_worker_config(vllm_config)
        from vllm.tokenizers import cached_tokenizer_from_config
        from vllm.v1.worker import gpu_input_batch
        tokenizer = cached_tokenizer_from_config(model_config=vllm_config.model_config)
        holder_class = make_budget_holder_class()

        def scoped_budget_holder(reasoning_config, max_num_seqs, num_spec_tokens,
                                 device, is_pin_memory):
            if reasoning_config is None:
                return None
            return holder_class(reasoning_config, max_num_seqs, num_spec_tokens,
                                device, is_pin_memory, tokenizer=tokenizer)

        # This factory binding is local to this dedicated model worker process.
        # No site-packages files, stock classes, or other model servers change.
        gpu_input_batch.maybe_create_thinking_budget_state_holder = scoped_budget_holder
        super().__init__(vllm_config, *args, **kwargs)
        from vllm.logger import init_logger
        init_logger(__name__).info("AMOS Nemotron thinking-budget v2 active: %s", model_key)
