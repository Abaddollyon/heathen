# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Path validation, strict JSON parsing, and atomic writes shared by serializers."""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

FileWriter = Callable[[Path], object]


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` for ``json.loads`` that rejects duplicate keys."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in JSON object")
    return result


def validate_safe_path(path: Path) -> None:
    """Reject paths containing null bytes and paths that are symbolic links."""
    if "\x00" in str(path):
        raise ValueError("Path must not contain null bytes")
    if path.is_symlink():
        raise ValueError(f"Refusing to operate on symbolic link {path}")


def validate_relative_child(filename: str, base_dir: Path) -> Path:
    """Resolve an untrusted file name to a direct, non-symlinked child of ``base_dir``."""
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError(f"Invalid filename {filename!r}")
    if "\\" in filename:
        raise ValueError(f"Filename {filename!r} must not contain backslashes")
    rel = PurePosixPath(filename)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1:
        raise ValueError(f"Unsafe relative path {filename!r}")
    target = base_dir / rel.name
    if target.is_symlink():
        raise ValueError(f"Refusing to follow symbolic link {target}")
    if not target.resolve().is_relative_to(base_dir.resolve()):
        raise ValueError(f"Path {filename!r} escapes directory {base_dir}")
    return target


@contextmanager
def staged_directory(out_dir: Path) -> Generator[Path, None, None]:
    """Yield a sibling staging directory that becomes ``out_dir`` only on success.

    ``out_dir`` must not exist, or be an empty directory.
    """
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir.parent / f".{out_dir.name}.tmp-{uuid.uuid4().hex}"
    # Not using tempfile.mkdtemp here because its restrictive permissions
    # would carry over to the final directory.
    staging_dir.mkdir()
    try:
        yield staging_dir
        if out_dir.exists():
            # Fails if something was written there in the meantime.
            out_dir.rmdir()
        staging_dir.rename(out_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def atomic_replace_files(writers: Mapping[Path, FileWriter]) -> None:
    """Write every file to a temporary sibling, then move all of them into place."""
    staged = {
        target: target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
        for target in writers
    }
    try:
        for target, write in writers.items():
            write(staged[target])
        for target, temporary in staged.items():
            os.replace(temporary, target)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def atomic_write_bundle(out_dir: Path, writers: Mapping[str, FileWriter]) -> Path:
    """Atomically write a set of files, given as file name -> writer, into ``out_dir``.

    A new or empty directory appears complete or not at all. In a directory that
    already has contents, only the named files are replaced.
    """
    validate_safe_path(out_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise FileExistsError(f"Output path {out_dir} exists and is not a directory")
    targets = {
        validate_relative_child(name, out_dir): write for name, write in writers.items()
    }
    if out_dir.exists() and any(out_dir.iterdir()):
        atomic_replace_files(targets)
    else:
        with staged_directory(out_dir) as staging_dir:
            for target, write in targets.items():
                write(staging_dir / target.name)
    return out_dir
