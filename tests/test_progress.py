# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Tests for thread-safe singleton Rich progress coordinator and TqdmShim."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any, cast

import tqdm
import tqdm.auto
from rich.progress import Progress, TaskID

import heretic.progress as progress_module
from heretic.progress import (
    ProgressCoordinator,
    TqdmShim,
    get_progress_coordinator,
    patch_tqdm,
)


class _FakeRichProgress:
    """Deterministic test double for rich.progress.Progress."""

    def __init__(self, tracker: dict[str, int]) -> None:
        self._tracker = tracker
        self._next_id = 0
        self.started = False
        self.stopped = False
        self.tasks: dict[TaskID, dict[str, Any]] = {}

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Progress.start() called twice on same instance")
        self.started = True
        self._tracker["starts"] += 1

    def stop(self) -> None:
        if self.stopped:
            raise RuntimeError("Progress.stop() called twice on same instance")
        self.stopped = True
        self._tracker["stops"] += 1

    def add_task(self, description: str, total: float | None = None) -> TaskID:
        tid = cast(TaskID, self._next_id)
        self._next_id += 1
        self.tasks[tid] = {"description": description, "total": total, "completed": 0.0}
        return tid

    def update(
        self,
        task_id: TaskID,
        *,
        description: str,
        total: float | None,
        completed: float,
    ) -> None:
        if task_id not in self.tasks:
            raise KeyError(task_id)
        self.tasks[task_id] = {
            "description": description,
            "total": total,
            "completed": completed,
        }

    def remove_task(self, task_id: TaskID) -> None:
        del self.tasks[task_id]


class ProgressCoordinatorTests(unittest.TestCase):
    def tearDown(self) -> None:
        get_progress_coordinator().reset()

    def test_singleton_lifecycle_transitions_0_to_1_and_1_to_0(self) -> None:
        tracker = {"starts": 0, "stops": 0}
        coord = ProgressCoordinator(
            progress_factory=lambda: cast(Progress, _FakeRichProgress(tracker))
        )

        self.assertFalse(coord.is_running)
        self.assertEqual(coord.active_count, 0)

        t1 = coord.add_task("download 1", total=100)
        self.assertTrue(coord.is_running)
        self.assertEqual(coord.active_count, 1)
        self.assertEqual(tracker, {"starts": 1, "stops": 0})
        first_progress = coord.progress

        # Second concurrent task shares the exact same Progress instance.
        t2 = coord.add_task("download 2", total=50)
        self.assertIs(coord.progress, first_progress)
        self.assertEqual(coord.active_count, 2)
        self.assertEqual(tracker, {"starts": 1, "stops": 0})

        coord.update_task(t1, description="download 1", total=100, completed=40)
        coord.update_task(t2, description="download 2", total=50, completed=25)

        # Removing first task does NOT stop shared Progress while t2 is active.
        self.assertTrue(coord.remove_task(t1))
        self.assertTrue(coord.is_running)
        self.assertEqual(coord.active_count, 1)
        self.assertEqual(tracker, {"starts": 1, "stops": 0})

        # Double remove is idempotent and returns False.
        self.assertFalse(coord.remove_task(t1))
        self.assertEqual(coord.active_count, 1)

        # Removing last task stops shared Progress (1 -> 0).
        self.assertTrue(coord.remove_task(t2))
        self.assertFalse(coord.is_running)
        self.assertEqual(coord.active_count, 0)
        self.assertEqual(tracker, {"starts": 1, "stops": 1})

        # Updating removed task is a safe no-op.
        coord.update_task(t2, description="late", total=50, completed=50)

        # New task starts a fresh Progress instance (0 -> 1 again).
        t3 = coord.add_task("download 3", total=10)
        self.assertTrue(coord.is_running)
        self.assertEqual(tracker, {"starts": 2, "stops": 1})
        self.assertTrue(coord.remove_task(t3))
        self.assertEqual(tracker, {"starts": 2, "stops": 2})

    def test_double_close_disabled_and_cross_thread_close(self) -> None:
        coord = get_progress_coordinator()
        coord.reset()

        # Disabled bar never registers a task.
        disabled_bar = TqdmShim(total=10, desc="disabled", disable=True)
        self.assertEqual(coord.active_count, 0)
        disabled_bar.update(5)
        disabled_bar.close()
        disabled_bar.close()
        self.assertEqual(coord.active_count, 0)

        # Cross-thread close + double-close + late display never throws.
        bar = TqdmShim(total=10, desc=None)
        self.assertEqual(coord.active_count, 1)
        bar.update(3)

        errors: list[BaseException] = []

        def _closer() -> None:
            try:
                bar.close()
                bar.close()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=_closer)
        thread.start()
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

        # Calling display and close again from creator thread is completely safe.
        bar.display()
        bar.close()
        self.assertEqual(coord.active_count, 0)
        self.assertFalse(coord.is_running)

    def test_iterator_and_context_manager_usage(self) -> None:
        coord = get_progress_coordinator()
        coord.reset()

        seen = list(TqdmShim(range(5), desc="iterating"))
        self.assertEqual(seen, [0, 1, 2, 3, 4])
        self.assertEqual(coord.active_count, 0)
        self.assertFalse(coord.is_running)

        with TqdmShim(total=4, desc="ctx") as bar:
            self.assertEqual(coord.active_count, 1)
            bar.set_description("ctx-updated")
            bar.update(2)
            bar.update(2)

        self.assertEqual(coord.active_count, 0)
        self.assertFalse(coord.is_running)

    def test_eight_thread_concurrent_stress_real_rich_progress(self) -> None:
        coord = get_progress_coordinator()
        coord.reset()

        n_threads = 8
        waves = 4
        steps_per_bar = 15
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []
        errors_lock = threading.Lock()

        def _worker(worker_id: int) -> None:
            try:
                for wave in range(waves):
                    barrier.wait(timeout=5.0)
                    bar = TqdmShim(
                        total=steps_per_bar,
                        desc=f"worker-{worker_id}-wave-{wave}",
                    )
                    try:
                        for step in range(steps_per_bar):
                            bar.update(1)
                            if step % 5 == 0:
                                bar.set_description(
                                    f"worker-{worker_id}-wave-{wave}-step-{step}"
                                )
                            if step == 7:
                                time.sleep(0.001)
                    finally:
                        bar.close()
                        # Exercise idempotent double-close under concurrency.
                        bar.close()
            except BaseException as exc:
                with errors_lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(i,), name=f"tqdm-stress-{i}")
            for i in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive(), f"Thread {t.name} hung")

        self.assertEqual(errors, [], f"Concurrent TqdmShim raised errors: {errors!r}")
        self.assertEqual(coord.active_count, 0)
        self.assertFalse(coord.is_running)

    def test_patch_tqdm_installs_shim_cleanly(self) -> None:
        orig_tqdm = tqdm.tqdm
        orig_auto = tqdm.auto.tqdm
        try:
            patch_tqdm()
            self.assertIs(tqdm.tqdm, progress_module.TqdmShim)
            self.assertIs(tqdm.auto.tqdm, progress_module.TqdmShim)
        finally:
            tqdm.tqdm = orig_tqdm
            tqdm.auto.tqdm = orig_auto


if __name__ == "__main__":
    unittest.main()
