"""Tools for the assigned-state, stay/switch consensus experiments."""

from .core import NUM_AGENTS

__all__ = ["NUM_AGENTS", "PROTOCOL", "run_stay_switch_experiment"]


def __getattr__(name: str):
    """Load experiment exports lazily so ``python -m`` starts warning-free."""

    if name in {"PROTOCOL", "run_stay_switch_experiment"}:
        from . import experiment

        return getattr(experiment, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
