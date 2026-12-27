# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Thread-safe Rich progress coordinator and tqdm compatibility shim."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import tqdm
import tqdm.auto
from rich.progress import Progress, TaskID


def _default_progress_factory() -> Progress:
    return Progress(transient=True)


class ProgressCoordinator:
    """Thread-safe singleton coordinator owning a single Rich Progress Live display.

    Starts the shared ``Progress(transient=True)`` instance when the active task
    count transitions ``0 -> 1`` and stops it when the count transitions ``1 -> 0``.
    """

    def __init__(
        self,
        progress_factory: Callable[[], Progress] = _default_progress_factory,
    ) -> None:
        self._lock = threading.RLock()
        self._progress_factory = progress_factory
        self._progress: Progress | None = None
        self._active_tasks: set[TaskID] = set()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active_tasks)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._progress is not None

    @property
    def progress(self) -> Progress | None:
        with self._lock:
            return self._progress

    def add_task(self, description: str, total: float | None = None) -> TaskID:
        with self._lock:
            created_now = self._progress is None
            if created_now:
                progress = self._progress_factory()
                progress.start()
                self._progress = progress
            assert self._progress is not None
            try:
                task_id = self._progress.add_task(description, total=total)
            except BaseException:
                if created_now and not self._active_tasks:
                    failed_progress = self._progress
                    self._progress = None
                    with suppress(Exception):
                        failed_progress.stop()
                raise
            self._active_tasks.add(task_id)
            return task_id

    def update_task(
        self,
        task_id: TaskID,
        *,
        description: str,
        total: float | None,
        completed: float,
    ) -> None:
        with self._lock:
            if self._progress is None or task_id not in self._active_tasks:
                return
            self._progress.update(
                task_id,
                description=description,
                total=total,
                completed=completed,
            )

    def remove_task(self, task_id: TaskID) -> bool:
        with self._lock:
            if task_id not in self._active_tasks:
                return False
            self._active_tasks.remove(task_id)
            progress = self._progress
            if progress is not None:
                with suppress(KeyError):
                    progress.remove_task(task_id)
                if not self._active_tasks:
                    self._progress = None
                    with suppress(Exception):
                        progress.stop()
            return True

    def reset(self) -> None:
        """Stop any active display and clear all tracked tasks (intended for recovery/tests)."""
        with self._lock:
            progress = self._progress
            self._active_tasks.clear()
            self._progress = None
            if progress is not None:
                with suppress(Exception):
                    progress.stop()


_coordinator = ProgressCoordinator()


def get_progress_coordinator() -> ProgressCoordinator:
    """Return the process-wide thread-safe Rich progress coordinator."""
    return _coordinator


class TqdmShim(tqdm.tqdm):
    """Drop-in ``tqdm`` replacement backed by the thread-safe Rich progress coordinator."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._coordinator = _coordinator
        disabled = bool(kwargs.get("disable", False))
        self._closed = disabled
        self.rich_task_id: TaskID | None = None

        if not disabled:
            raw_desc = kwargs.get("desc")
            desc = "" if raw_desc is None else str(raw_desc)
            total = kwargs.get("total", None)
            self.rich_task_id = self._coordinator.add_task(desc, total=total)

        try:
            # Chain up to the parent constructor so internal tqdm attributes
            # (total, n, desc, disable, etc.) are initialized for inherited methods.
            super().__init__(*args, **kwargs)
        except BaseException:
            self.close()
            raise

        if getattr(self, "disable", False) and self.rich_task_id is not None:
            self.close()

    @property
    def rich_progress(self) -> Progress | None:
        return self._coordinator.progress

    def display(self, msg: str | None = None, pos: int | None = None) -> bool | None:
        with self._coordinator.lock:
            task_id = getattr(self, "rich_task_id", None)
            if task_id is None or getattr(self, "_closed", True):
                return True
            desc = "" if self.desc is None else str(self.desc)
            self._coordinator.update_task(
                task_id,
                description=desc,
                total=self.total,
                completed=self.n,
            )
            return True

    def close(self) -> None:
        coordinator = getattr(self, "_coordinator", None)
        if coordinator is not None:
            with coordinator.lock:
                task_id = getattr(self, "rich_task_id", None)
                self._closed = True
                self.rich_task_id = None
                if task_id is not None:
                    coordinator.remove_task(task_id)
        else:
            self._closed = True
            self.rich_task_id = None

        if not getattr(self, "disable", True):
            self.disable = True
            with suppress(Exception):
                self._decr_instances(self)


def patch_tqdm() -> None:
    tqdm.tqdm = TqdmShim  # ty:ignore[invalid-assignment]
    tqdm.auto.tqdm = TqdmShim  # ty:ignore[invalid-assignment]
