"""Credential-file checks required before API-backed experiment calls."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path


def enclosing_checkout_with_env(start: Path) -> Path:
    """Find an enclosing checkout with ``.env``, then fall back to Git's primary checkout."""
    current = start.resolve(strict=True)
    if not current.is_dir():
        raise NotADirectoryError(f"credential search path is not a directory: {current}")
    for candidate in (current, *current.parents):
        git_marker = candidate / ".git"
        env_path = candidate / ".env"
        # Treat symlinks and malformed paths as candidates too. The caller's
        # secure_ignored_env_file check will reject them rather than silently
        # falling through to a different checkout's credentials.
        is_checkout = git_marker.is_symlink() or git_marker.exists()
        has_env_path = env_path.is_symlink() or env_path.exists()
        if is_checkout and has_env_path:
            return candidate

    # A clean isolated clone may be nested in an owner worktree. Resolve
    # each enclosing checkout's common Git directory, without copying secrets
    # into the clone or weakening ignored/untracked/0600 validation.
    checkouts = [candidate for candidate in (current, *current.parents)
                 if (candidate / ".git").exists()]
    for candidate in checkouts:
        common_result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=candidate, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=False, text=True,
        )
        if common_result.returncode != 0:
            continue
        primary_root = Path(common_result.stdout.strip()).resolve(strict=True).parent
        primary_env = primary_root / ".env"
        if primary_env.is_symlink() or primary_env.exists():
            return primary_root
    raise FileNotFoundError("no enclosing owner checkout contains a .env file")


def preflight_credentials_file(start: Path) -> Path:
    """Validate credentials-file metadata without reading its contents."""
    repository_root = enclosing_checkout_with_env(start)
    env_path = repository_root / ".env"
    secure_ignored_env_file(env_path, repository_root, validate_only=True)
    return env_path


def secure_ignored_env_file(
    path: Path,
    repository_root: Path,
    *,
    validate_only: bool = False,
) -> None:
    """Require an ignored, untracked repository .env and enforce or validate 0600."""
    root = repository_root.resolve(strict=True)
    if path.is_symlink():
        raise ValueError("API credentials must not be loaded through a symlink")
    resolved = path.resolve(strict=True)
    if resolved != root / ".env" or not resolved.is_file():
        raise ValueError("API credentials must come from the repository's regular .env file")
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--", ".env"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if ignored.returncode != 0:
        raise ValueError("repository .env must be ignored by Git before API calls")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", ".env"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if tracked.returncode == 0:
        raise ValueError("repository .env is tracked by Git; refusing API calls")
    mode = stat.S_IMODE(resolved.stat().st_mode)
    if mode != 0o600 and validate_only:
        raise ValueError("repository .env permissions must already be 0600")
    if mode != 0o600:
        os.chmod(resolved, 0o600)
    if stat.S_IMODE(resolved.stat().st_mode) != 0o600:
        raise ValueError("repository .env permissions must be 0600 before API calls")
