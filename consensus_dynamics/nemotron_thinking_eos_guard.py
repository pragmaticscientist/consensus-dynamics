"""Versioned EOS guard for thinking-enabled Nemotron JSON generation v3."""
from __future__ import annotations

from typing import Any

from . import nemotron_thinking_compat as v2

EXECUTION_PROFILE = "nemotron_thinking_boundary_budget_2048_v3"
MODEL_KEYS = v2.MODEL_KEYS
WORKER_CLASS = "consensus_dynamics.nemotron_thinking_eos_guard_worker.NemotronThinkingEOSGuardWorker"
SOURCE_FILES = (
    "consensus_dynamics/nemotron_thinking_compat.py",
    "consensus_dynamics/nemotron_thinking_worker.py",
    "consensus_dynamics/nemotron_thinking_eos_guard.py",
    "consensus_dynamics/nemotron_thinking_eos_guard_worker.py",
    "vllm/nemotron_thinking_compat_plugin.py",
)


def make_budget_holder_class() -> type:
    """Mask checkpoint EOS ids until the native thinking close is reached."""
    base_class = v2.make_budget_holder_class()

    class NemotronEOSGuardBudgetHolder(base_class):
        def __init__(self, *args: Any, eos_token_ids: tuple[int, ...], **kwargs: Any):
            if not eos_token_ids or any(type(token_id) is not int or token_id < 0
                                        for token_id in eos_token_ids):
                raise RuntimeError("Nemotron EOS guard requires valid checkpoint EOS ids")
            super().__init__(*args, **kwargs)
            self.eos_token_ids = eos_token_ids
            if set(self.eos_token_ids) & set(self.think_end_token_ids):
                raise RuntimeError("Nemotron EOS ids overlap the native reasoning boundary")

        def apply_to_logits(self, logits: Any, predict_bonus_token: bool,
                            spec_token_ids: list[list[int]] | None) -> Any:
            logits = super().apply_to_logits(logits, predict_bonus_token, spec_token_ids)
            for index, state in self._state.items():
                budget = state.get("thinking_token_budget", -1)
                if (index >= logits.shape[0] or budget <= 0
                        or state.get("amos_closed") or not state.get("in_think")
                        or state.get("in_end") or state.get("force_index")
                        or state.get("think_count", 0) >= budget):
                    continue
                logits[index, list(self.eos_token_ids)] = float("-inf")
            return logits

    return NemotronEOSGuardBudgetHolder
