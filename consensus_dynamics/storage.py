"""Filesystem-safe naming helpers for experiment artifacts."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path


FILESYSTEM_COMPONENT_MAX_BYTES = 255
FILESYSTEM_LABEL_MAX_BYTES = 64


def component_fits(
    name: str,
    *,
    max_bytes: int = FILESYSTEM_COMPONENT_MAX_BYTES,
) -> bool:
    """Return whether *name* fits a conservative filesystem component limit."""

    return len(os.fsencode(name)) <= max_bytes


def bounded_filesystem_label(
    value: str,
    *,
    max_bytes: int = FILESYSTEM_LABEL_MAX_BYTES,
) -> str:
    """Preserve a simple short label or replace it with a stable digest."""

    encoded = os.fsencode(value)
    if (
        1 <= len(encoded) <= max_bytes
        and value[0].isalnum()
        and all(character.isalnum() or character in "._-" for character in value)
    ):
        return value
    return f"sha256-{hashlib.sha256(encoded).hexdigest()}"


def temporary_sibling(path: Path, *, suffix: str = ".tmp") -> Path:
    """Return a short unique sibling suitable for an atomic write.

    The temporary component deliberately does not include ``path.name`` because
    a valid destination may already be at the filesystem's component limit.
    """

    return path.with_name(f".tmp-{uuid.uuid4().hex}{suffix}")
