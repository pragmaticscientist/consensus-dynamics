"""Repository paths and compatibility lookup for immutable result artifacts."""

from __future__ import annotations

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPOSITORY_ROOT / "results"
MODEL_RESULTS_ROOT = RESULTS_ROOT / "model"
FIGURES_ROOT = REPOSITORY_ROOT / "figures"
NOTES_ROOT = REPOSITORY_ROOT / "notes"
OLD_ROOT = REPOSITORY_ROOT / "old"
LEGACY_RAW_RESULTS_ROOT = OLD_ROOT / "results" / "raw"
LEGACY_DERIVED_RESULTS_ROOT = OLD_ROOT / "results" / "derived"


def resolve_result(relative_path: str | Path) -> Path:
    """Find an active or archived result without rewriting immutable artifacts."""
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("result paths must be repository-relative")
    candidates = (
        RESULTS_ROOT / relative,
        LEGACY_RAW_RESULTS_ROOT / relative,
        LEGACY_DERIVED_RESULTS_ROOT / relative,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"result artifact not found; searched: {searched}")
