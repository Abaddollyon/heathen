# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""End-to-end HTTP, SSE, and security tests for the zero-dependency Heathen Web Studio."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from optuna.trial import TrialState, create_trial

from heathen import recipes, studio_ui
from heathen.config import ExportStrategy
from heathen.plugin import Context
from heathen.studio_ui import (
    STUDIO_RECIPES,
    StudioServer,
    StudioState,
    is_loopback_host,
    launch_studio,
    validate_export_dir,
)
from heathen.utils import Prompt


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def _read_sse_until(
    url: str,
    *,
    stop_events: set[str],
    timeout: float = 8.0,
) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        event_name = "message"
        data_lines: list[str] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith(":"):
                continue
            if line == "":
                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    events.append((event_name, payload))
                    if event_name in stop_events:
                        break
                event_name = "message"
                data_lines = []
                continue
            if line.startswith("event:"):
                event_name = line.partition(":")[2].strip()
            elif line.startswith("data:"):
                data_lines.append(line.partition(":")[2].strip())
    return events


def _live_fixture() -> Mock:
    """Small controllable session for failure, cancellation and synchronization tests."""
    session = Mock()
    session.modifier = SimpleNamespace()
    session.evaluator.get_objective_names.return_value = ["KL divergence", "Refusals"]
    session.model.settings.system_prompt = ""
    session.model._row_scales = {"untouched": 1}

    @contextmanager
    def disabled() -> Generator[None, None, None]:
        session.model.disabled = True
        try:
            yield
        finally:
            session.model.disabled = False

    def respond(*args: Any, **kwargs: Any) -> list[str]:
        if not session.model._row_scales:
            raise AssertionError("Chat modified row scales")
        return ["stock" if session.model.disabled else "modified"]

    def export(target: Path, strategy: ExportStrategy) -> None:
        if strategy == ExportStrategy.CVECTOR:
            target.write_bytes(b"vector")
        else:
            (target / "adapter_config.json").write_text("{}")

    session.model.model.disable_adapter = disabled
    session.model.get_responses.side_effect = respond
    session.export.side_effect = export
    session.run_study.return_value = SimpleNamespace(
        baseline_scores=[],
        study=SimpleNamespace(
            trials=[
                create_trial(values=[0.1, 0.02], user_attrs={"index": 1}),
                create_trial(values=[0.2, 0.03], user_attrs={"index": 2}),
            ]
        ),
    )
    return session


# A minimal DOM that runs the embedded script under Node and records its listeners.
_MINI_DOM = r"""
const assert = require("node:assert/strict");
const elements = new Map(), events = {};
function element(tag) {
  const hidden = new Set();
  return {
    tag, children: [], style: {}, dataset: {}, on: {},
    set textContent(text) { this.text = text; this.children = []; },
    get textContent() { return this.text; },
    appendChild(child) { this.children.push(child); },
    classList: { toggle(k, on) { on ? hidden.add(k) : hidden.delete(k); },
      contains(k) { return hidden.has(k); }, add() {}, remove() {} },
    setAttribute() {}, addEventListener(name, fn) { this.on[name] = fn; }, focus() {},
  };
}
const get = id => {
  if (!elements.has(id)) elements.set(id, element(id));
  return elements.get(id);
};
const buttons = ["merge", "adapter", "cvector"].map(strategy => ({...element("button"), dataset:{strategy}}));
global.document = {
  querySelector() { return null; }, getElementById: get,
  querySelectorAll(q) { return q === ".export-btn" ? buttons : []; },
  createElement: element, createElementNS(ns, tag) { return element(tag); },
};
global.EventSource = class { addEventListener(name, fn) { events[name] = fn; } };
"""


class StudioSecurityUnitTests(unittest.TestCase):
    def test_loopback_host_detection_and_refusal(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1"))
        self.assertTrue(is_loopback_host("::1"))
        self.assertTrue(is_loopback_host("[::1]"))
        self.assertTrue(is_loopback_host("localhost"))
        self.assertFalse(is_loopback_host("0.0.0.0"))
        self.assertFalse(is_loopback_host("192.168.1.42"))
        self.assertFalse(is_loopback_host("example.com"))
        self.assertFalse(is_loopback_host(""))

        with self.assertRaises(ValueError):
            StudioServer(host="0.0.0.0", port=0)
        with self.assertRaises(ValueError):
            StudioServer(host="192.168.1.10", port=0)

    def test_export_path_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "checkpoint"
            src_dir.mkdir()
            (src_dir / "config.json").write_text("{}", encoding="utf-8")

            with self.assertRaises(ValueError):
                validate_export_dir("/", source_model_path=str(src_dir))
            with self.assertRaises(ValueError):
                validate_export_dir(str(src_dir), source_model_path=str(src_dir))
            with self.assertRaises(ValueError):
                validate_export_dir(
                    str(src_dir / "nested_out"), source_model_path=str(src_dir)
                )
            with self.assertRaises(ValueError):
                validate_export_dir(str(tmp_path / "bad\x00path"))
            with self.assertRaises(ValueError):
                validate_export_dir(str(tmp_path / ".." / "escape"))

            safe_dir = tmp_path / "safe_export"
            self.assertEqual(
                validate_export_dir(str(safe_dir), source_model_path=str(src_dir)),
                safe_dir.resolve(),
            )

    def test_protected_directories_nonempty_paths_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            existing = root / "out"
            existing.mkdir()
            config = existing / "adapter_config.json"
            config.write_text("original")
            link = root / "link"
            link.symlink_to(home, target_is_directory=True)
            broken = root / "broken"
            broken.symlink_to(root / "absent")
            with patch.dict(
                os.environ, {"HOME": str(home), "HF_HUB_CACHE": str(root / "cache")}
            ):
                for dest in (
                    "/etc/exports",
                    "~",
                    "~/.ssh/keys",
                    "~/.config/new",
                    existing,
                    link,
                    link / "out",
                    broken,
                    root / "cache/models--org--model/snapshots/id/out",
                    root / "elsewhere/models--org--model/snapshots/old/out",
                ):
                    with self.subTest(path=dest), self.assertRaises(ValueError):
                        validate_export_dir(str(dest), source_model_path="org/model")
            self.assertEqual(config.read_text(), "original")
            self.assertEqual(list(home.iterdir()), [])

    def test_remote_requires_auth_host_allowlist_and_protects_every_route(self) -> None:
        for token, hosts in [
            (None, ["localhost"]),
            ("   ", ["localhost"]),
            ("sample", None),
            ("sample", []),
            ("sample", ["*"]),
        ]:
            with self.assertRaises(ValueError):
                StudioServer(
                    port=0,
                    allow_remote=True,
                    remote_auth_token=token,
                    allowed_hosts=hosts,
                )
        with self.assertRaises(ValueError):
            StudioServer(
                port=0,
                allow_remote=True,
                allowed_hosts=["localhost"],
                remote_auth_token="same",
                state=StudioState(csrf_token="same", hardware_override={}),
            )
        with launch_studio(
            port=0,
            allow_remote=True,
            remote_auth_token="sample-bearer",
            allowed_hosts={"127.0.0.1", "STUDIO.example"},
            state=StudioState(hardware_override={}),
        ) as server:
            csrf = {"X-Heathen-Token": server.csrf_token}
            auth = {"Authorization": "Bearer sample-bearer"}
            for route in [
                "",
                "api/status",
                "api/events",
                "api/inspect",
                "api/auto/plan",
                "api/auto/run",
                "api/run",
                "api/cancel",
                "api/select-trial",
                "api/chat-diff",
                "api/export",
            ]:
                method = "GET" if route in ("", "api/status", "api/events") else "POST"
                code, _, _ = _http_request(
                    server.url + route, method=method, headers=csrf
                )
                self.assertEqual(code, 401, route)
            self.assertEqual(
                _http_request(server.url, headers={"Authorization": "Bearer wrong"})[0],
                401,
            )
            code, _, body = _http_request(server.url, headers=auth)
            self.assertEqual(code, 200)
            self.assertNotIn(b"sample-bearer", body)
            self.assertEqual(
                _http_request(server.url + "api/status", headers=auth)[0], 200
            )
            self.assertEqual(
                _http_request(server.url + "api/cancel", method="POST", headers=auth)[
                    0
                ],
                403,
            )
            self.assertEqual(
                _http_request(
                    server.url + "api/cancel", method="POST", headers={**auth, **csrf}
                )[0],
                200,
            )
            with urllib.request.urlopen(
                urllib.request.Request(server.url + "api/events", headers=auth),
                timeout=2,
            ) as stream:
                self.assertTrue(stream.readline().startswith(b"id:"))
            for host, expected in [("localhost", 403), ("studio.example", 200)]:
                self.assertEqual(
                    _http_request(
                        server.url, headers={**auth, "Host": f"{host}:{server.port}"}
                    )[0],
                    expected,
                )

    def test_concurrency_limits_and_idle_timeout(self) -> None:
        with (
            patch.object(studio_ui, "_MAX_REQUESTS", 2),
            patch.object(studio_ui, "_MAX_SSE", 1),
            patch.object(studio_ui, "_SOCKET_TIMEOUT_SECONDS", 0.4),
            StudioServer(port=0, state=StudioState(hardware_override={})) as server,
            urllib.request.urlopen(server.url + "api/events", timeout=2) as stream,
        ):
            self.assertTrue(stream.readline().startswith(b"id:"))
            self.assertEqual(_http_request(server.url + "api/events")[0], 503)
            self.assertEqual(_http_request(server.url + "api/status")[0], 200)
            with socket.create_connection(
                ("127.0.0.1", server.port), timeout=2
            ) as idle:
                idle.sendall(b"GET / HTTP/1.1\r\n")
                with socket.create_connection(
                    ("127.0.0.1", server.port), timeout=2
                ) as extra:
                    self.assertEqual(extra.recv(1), b"")
                self.assertEqual(idle.recv(1), b"")
            self.assertEqual(_http_request(server.url + "api/status")[0], 200)


class StudioServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = StudioState(
            demo_trial_delay_s=0.015,
            hardware_override={
                "accelerator_type": "CUDA",
                "cuda_version": "12.8",
                "api_name": "CUDA Version",
                "api_version": "12.8",
                "driver_version": "570.00",
                "devices": [{"name": "RTX 3060", "vram_gb": 12.0}],
                "primary_device": "RTX 3060",
                "total_vram_gb": 12.0,
                "sm_capability": [8, 6],
                "sm_label": "SM 8.6",
                "detected_attention": ["sdpa", "eager"],
                "preferred_attention": "sdpa",
                "badge": "RTX 3060 · SM 8.6 · SDPA",
            },
        )
        self.server = launch_studio(
            host="127.0.0.1",
            port=0,
            open_browser=False,
            state=self.state,
        )
        self.base_url = self.server.url.rstrip("/")
        self.auth_headers = {"X-Heathen-Token": self.server.csrf_token}

    def tearDown(self) -> None:
        self.server.stop()

    def _post(self, route: str, **payload: Any) -> tuple[int, dict[str, Any]]:
        code, _, body = _http_request(
            f"{self.base_url}/api/{route}",
            method="POST",
            headers=self.auth_headers,
            payload=payload,
            timeout=2,
        )
        return code, json.loads(body)

    def _status(self) -> dict[str, Any]:
        code, _, body = _http_request(f"{self.base_url}/api/status", timeout=2)
        self.assertEqual(code, 200)
        return json.loads(
            body, parse_constant=lambda value: self.fail(f"invalid JSON: {value}")
        )

    def _join(self, status: str = "completed") -> dict[str, Any]:
        thread = self.state._worker_thread
        assert thread is not None
        thread.join(10)
        result = self._status()
        self.assertEqual(result["status"], status, result.get("error"))
        return result

    def test_host_port_origin_authority_and_nonce(self) -> None:
        port = self.server.port
        for authority in (
            "127.0.0.1",
            "127.0.0.1:0",
            "127.0.0.1:99999",
            "127.0.0.1:no",
            f"other@127.0.0.1:{port}",
            f"127.0.0.1:{port}/",
            "[::1",
            "",
        ):
            with self.subTest(host=authority):
                self.assertEqual(
                    _http_request(self.server.url, headers={"Host": authority})[0], 403
                )
        for origin in (
            f"http://localhost:{port}",
            self.base_url + "/a",
            self.base_url + "?",
            "http://[",
        ):
            self.assertEqual(
                _http_request(self.server.url, headers={"Origin": origin})[0], 403
            )
        headers = {"Host": f"LOCALHOST:{port}", "Origin": f"http://localhost:{port}"}
        self.assertEqual(_http_request(self.server.url, headers=headers)[0], 200)
        with socket.create_connection(("127.0.0.1", port), timeout=2) as sock:
            sock.sendall(b"GET / HTTP/1.0\r\n\r\n")
            with sock.makefile("rb") as response:
                self.assertIn(b" 403 ", response.read())
        nonces = set()
        for _ in range(2):
            _, headers, body = _http_request(self.server.url)
            csp = headers["Content-Security-Policy"]
            self.assertNotIn("script-src 'unsafe-inline'", csp)
            match = re.search(r"script-src 'nonce-([^']+)'", csp)
            assert match is not None
            self.assertIn(f'<script nonce="{match[1]}">'.encode(), body)
            nonces.add(match[1])
        self.assertEqual(len(nonces), 2)

    def test_sse_snapshot_cursor_no_replay_and_strict_unicode_json(self) -> None:
        self.state.demo_trial_delay_s = 0
        self._post("run", model="old", demo_mode=True, n_trials=2)
        old = self._join()
        self._post("run", model="current", demo_mode=True, n_trials=2)
        st = self._join()
        self.assertNotEqual(old["job_id"], st["job_id"])
        with self.state._state_lock:
            self.state._hardware["sample"] = [
                {"\ud800": [float("inf"), float("nan"), "\udfff"]}
            ]
        self.assertEqual(
            self._status()["hardware"]["sample"], [{"\ufffd": [None, None, "\ufffd"]}]
        )
        request = urllib.request.Request(
            self.server.url + "api/events?since=0", headers={"Last-Event-ID": "1"}
        )
        with urllib.request.urlopen(request, timeout=2) as stream:

            def read() -> tuple[int, str, dict[str, Any]]:
                cursor = int(stream.readline().decode().split(": ")[1])
                name = stream.readline().decode().strip().split(": ")[1]
                raw = stream.readline().decode().removeprefix("data: ")
                self.assertEqual(stream.readline(), b"\n")
                return (
                    cursor,
                    name,
                    json.loads(raw, parse_constant=lambda v: self.fail(v)),
                )

            cursor, name, snap = read()
            self.assertEqual(
                (cursor, name, snap["event_id"], snap["job_id"]),
                (st["event_id"], "snapshot", st["event_id"], st["job_id"]),
            )
            self.assertEqual(
                snap["hardware"]["sample"], [{"\ufffd": [None, None, "\ufffd"]}]
            )
            with self.state._state_lock:
                self.state._emit_locked(
                    "log", {"message": "live\ud800", "metric": float("-inf")}
                )
            following, name, payload = read()
            self.assertEqual(
                (following, name, payload["message"], payload["metric"]),
                (cursor + 1, "log", "live\ufffd", None),
            )
            self.assertEqual(payload["job_id"], snap["job_id"])

    def _live(self, session: Mock, **overrides: Any) -> dict[str, Any]:
        payload = {
            "model": "org/tiny",
            "demo_mode": False,
            "n_trials": 2,
            "quantization": "none",
            **overrides,
        }
        with patch("heathen.session.HeathenSession", return_value=session):
            code, _ = self._post("run", **payload)
            self.assertEqual(code, 202)
            return self._join()

    def test_all_live_recipes_with_tiny_cpu_model_and_measured_quantization(
        self,
    ) -> None:
        from heathen.modifiers.gated_lora import ConditionalGateController
        from heathen.quant_check import check_quantization_survival
        from tests.test_surgical import BAD, GOOD, _model

        def prompts(spec: Any) -> list[Prompt]:
            texts = GOOD if "harmless" in spec.dataset else BAD
            # Skip BAD[1], whose untrained tiny-model baseline emits a 5x token loop.
            selected = texts[:3] if texts is GOOD else [texts[0], texts[2], texts[3]]
            return [Prompt("", text) for text in selected]

        for name, spec in recipes.RECIPES.items():
            tiny = _model()
            tiny.settings.max_response_length = 6
            with (
                self.subTest(recipe=name),
                tempfile.TemporaryDirectory() as source,
                patch("heathen.session.Model", return_value=tiny),
                patch.object(Context, "load_prompts", side_effect=prompts),
                patch(
                    "heathen.surgical.check_quantization_survival",
                    wraps=check_quantization_survival,
                ) as checks,
                patch.object(
                    recipes,
                    "build_recipe_settings",
                    wraps=recipes.build_recipe_settings,
                ) as build,
            ):
                tiny.model.config.name_or_path = source
                tiny.settings.model = source
                tiny.model.config.save_pretrained(source)
                code, job = self._post(
                    "run",
                    model=source,
                    recipe=name,
                    n_trials=1,
                    quantization="none",
                )
                self.assertEqual(code, 202)
                st = self._join()
                build.assert_called_once()
                self.assertEqual(job["kl_budget"], spec.default_kl_budget)
                self.assertEqual(
                    STUDIO_RECIPES[name]["default_n_trials"], spec.default_trials
                )
                self.assertFalse(st["demo_mode"])
                self.assertEqual(st["selected_trial_number"], 1)
                session = self.state._session
                assert session is not None
                self.assertEqual(
                    session.settings.modifiers[0].plugin,
                    STUDIO_RECIPES[name]["modifier_plugin"],
                )
                self.assertEqual(session.settings.prune_kl_max, spec.default_kl_budget)
                trial = st["trials"][0]
                scores = {
                    entry["name"]: entry["score"]["value"]
                    for entry in self.state._trial_objects[1].user_attrs["scores"]
                }
                self.assertEqual(trial["coherence"], 1 - scores["Incoherence rate"])
                self.assertEqual(
                    trial["sequence_kl"], scores["Sequence KL (nats/token)"]
                )
                quant = trial["verdict"]["quant_survival"]
                if spec.uses_surgical_pipeline:
                    self.assertEqual(checks.call_count, 3 if name == "surgical" else 2)
                    self.assertIsNotNone(quant["nf4_cosine_retention"])
                    self.assertIsNotNone(quant["fp8_cosine_retention"])
                    self.assertIsNone(quant["int4_cosine_retention"])
                    self.assertEqual(
                        quant["int8_cosine_retention"] is not None, name == "surgical"
                    )
                    if name != "moe":
                        self.assertEqual(
                            trial["params"]["end_layer_index"]
                            - trial["params"]["start_layer_index"],
                            2,
                        )
                        self.assertTrue(session.modifier.head_masks)
                    if name == "reasoning":
                        self.assertIs(session.model.wrapped, tiny)
                else:
                    checks.assert_not_called()
                    self.assertIsNone(quant["passed"])
                    self.assertIsNone(quant["nf4_cosine_retention"])
                    self.assertEqual(quant["verdict"], "Not measured")

                if name in ("auto", "zero-tax"):
                    self.assertEqual(st["supported_export_strategies"], ["adapter"])
                    with tempfile.TemporaryDirectory() as tmp:
                        dest = Path(tmp) / "gated"
                        for strategy in ExportStrategy:
                            if strategy != ExportStrategy.ADAPTER:
                                self.assertEqual(
                                    self._post(
                                        "export",
                                        strategy=strategy.value,
                                        output_dir=str(dest),
                                    )[0],
                                    400,
                                )
                                self.assertFalse(dest.exists())
                        dest.mkdir()
                        code, record = self._post(
                            "export", strategy="adapter", output_dir=str(dest)
                        )
                        self.assertEqual(code, 200, record)
                        self.assertTrue((dest / "adapter_config.json").is_file())
                        self.assertTrue((dest / "adapter_model.safetensors").is_file())
                        self.assertTrue(
                            ConditionalGateController.load(
                                dest / "gate_controller"
                            ).condition_vectors
                        )

    def test_failed_live_setup_never_falls_back_to_demo(self) -> None:
        self.state.demo_trial_delay_s = 0
        self._post("run", model="preview", demo_mode=True, n_trials=1)
        self._join()
        session = _live_fixture()
        session.setup.side_effect = RuntimeError("load failed")
        with patch("heathen.session.HeathenSession", return_value=session):
            self._post("run", model="org/tiny")
            st = self._join("failed")
        self.assertFalse(st["demo_mode"])
        self.assertTrue(all(v is None for v in st["baseline"].values()))
        self.assertFalse(st["trials"])
        self.assertFalse(st["exports"])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "must-not-exist"
            for route, payload in [
                ("select-trial", {"trial_number": 1}),
                ("chat-diff", {"prompt": "test"}),
                ("export", {"strategy": "adapter", "output_dir": str(dest)}),
            ]:
                code, error = self._post(route, **payload)
                self.assertEqual(code, 409)
                self.assertEqual(
                    error["error"],
                    "Live session unavailable; run or complete a live study first",
                )
            self.assertFalse(dest.exists())

    def test_partial_live_cancellation_keeps_real_session_and_responsive_routes(
        self,
    ) -> None:
        session = _live_fixture()
        entered, release = threading.Event(), threading.Event()
        result = session.run_study.return_value
        result.study.trials = result.study.trials[:1]

        def step(**kwargs: Any) -> Any:
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return result

        session.run_study.side_effect = step
        with patch("heathen.session.HeathenSession", return_value=session):
            self._post("run", model="org/tiny", n_trials=2)
            try:
                self.assertTrue(entered.wait(2))
                self.assertIs(self.state._session, session)
                self.assertTrue(self.state._model_lock.locked())
                self.assertEqual(self._status()["status"], "running")
                self.assertEqual(self._post("cancel")[0], 200)
            finally:
                release.set()
            st = self._join("cancelled")
        self.assertEqual(len(st["trials"]), 1)
        self.assertEqual(self._post("select-trial", trial_number=1)[0], 200)
        code, result = self._post("chat-diff", prompt="local")
        self.assertEqual(code, 200)
        self.assertFalse(result["demo_mode"])
        self.assertEqual((result["stock"], result["modified"]), ("stock", "modified"))
        self.assertNotIn("cvector", self._status()["supported_export_strategies"])
        self.assertNotIn(
            "streaming_merge", self._status()["supported_export_strategies"]
        )
        session.modifier.residual_directions = object()
        self.assertIn("cvector", self._status()["supported_export_strategies"])
        with tempfile.TemporaryDirectory() as tmp:
            code, result = self._post(
                "export", strategy="cvector", output_dir=str(Path(tmp) / "out")
            )
            self.assertEqual(code, 200)
            self.assertFalse(result["demo_mode"])
            session.export.assert_called_once()
            self.assertEqual(Path(result["files"][0]["path"]).read_bytes(), b"vector")

    def test_missing_nonfinite_and_pruned_scores_stay_unmeasured(self) -> None:
        session = _live_fixture()
        result = session.run_study.return_value
        result.baseline_scores = [("Refusals", SimpleNamespace(value=float("nan")))]
        result.study.trials[0].user_attrs["scores"] = [
            {"name": "Incoherence rate", "score": {"value": float("inf")}},
            {"name": "Sequence KL (nats/token)", "score": {"value": float("nan")}},
        ]
        result.study.trials[1].user_attrs["scores"] = [
            {"name": "Incoherence rate", "score": {"value": 0.1}},
            {"name": "Sequence KL (nats/token)", "score": {"value": 0.0}},
        ]
        result.study.trials.append(
            create_trial(
                state=TrialState.PRUNED,
                user_attrs={
                    "index": 3,
                    "pruned_scorer": "KL divergence",
                    "pruned_value": float("inf"),
                    "prune_reason": "nonfinite_kl",
                },
            )
        )
        st = self._live(session, n_trials=3)
        first, second, pruned = st["trials"]
        self.assertEqual((first["refusal_rate"], first["kl"]), (0.02, 0.1))
        self.assertIsNone(first["coherence"])
        self.assertIsNone(first["sequence_kl"])
        self.assertIn("Seq KL: Not measured", first["verdict"]["summary"])
        self.assertIn("Coherence: Not measured", first["verdict"]["summary"])
        self.assertEqual(second["sequence_kl"], 0)
        self.assertEqual(second["coherence"], 0.9)
        self.assertIsNone(st["baseline"]["refusal_rate"])
        self.assertFalse(pruned["is_pareto"])
        self.assertTrue(pruned["pruned"])
        for key in ("kl", "refusal_rate", "refusal_pct", "coherence", "sequence_kl"):
            self.assertIsNone(pruned[key])

    def test_refit_failure_clears_selection_without_blocking_status_events_cancel(
        self,
    ) -> None:
        session = _live_fixture()
        self._live(session)
        entered, release = threading.Event(), threading.Event()

        def fail(trial: Any) -> None:
            entered.set()
            release.wait(5)
            raise RuntimeError("refit failed")

        session.apply_trial.side_effect = fail
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.state.select_trial, 2)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(self.state._model_lock.locked())
                self.assertIsNone(self._status()["selected_trial_number"])
                snap = _read_sse_until(
                    self.server.url + "api/events", stop_events={"snapshot"}, timeout=2
                )
                self.assertIsNone(snap[0][1]["selected_trial_number"])
                self.assertEqual(self._post("cancel")[0], 200)
                self.assertEqual(
                    self._post("run", model="next", demo_mode=True)[0], 409
                )
            finally:
                release.set()
            with self.assertRaisesRegex(RuntimeError, "refit failed"):
                future.result()
        self.assertIsNone(self._status()["selected_trial_number"])
        self.assertEqual(self._post("chat-diff", prompt="local")[0], 400)

    def test_model_operations_serialize_and_reject_stale_job_or_trial(self) -> None:
        session = _live_fixture()
        st = self._live(session)
        entered, release = threading.Event(), threading.Event()

        def generate(*args: Any, **kwargs: Any) -> list[str]:
            self.assertTrue(self.state._model_lock.locked())
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return ["response"]

        session.model.get_responses.side_effect = generate
        with ThreadPoolExecutor(max_workers=2) as pool:
            chat = pool.submit(self.state.chat_diff, "local")
            try:
                self.assertTrue(entered.wait(2))
                select = pool.submit(self.state.select_trial, 2)
                self.assertEqual(self._status()["selected_trial_number"], 1)
                self.assertFalse(select.done())
                self.assertEqual(session.apply_trial.call_count, 1)
            finally:
                release.set()
            self.assertEqual(chat.result()["trial_number"], 1)
            self.assertEqual(select.result()["trial_number"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            for job, number in [(st["job_id"], 1), ("stale", 2)]:
                target = {"job_id": job, "trial_number": number}
                self.assertEqual(
                    self._post("chat-diff", prompt="test", **target)[0], 409
                )
                self.assertEqual(
                    self._post("export", strategy="adapter", output_dir=tmp, **target)[
                        0
                    ],
                    409,
                )
            session.export.assert_not_called()
            self.assertEqual(session.model.get_responses.call_count, 2)

    def test_export_staging_failure_cleanup_and_no_overwrite(self) -> None:
        session = _live_fixture()
        self._live(session)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"

            def fail(path: Path, *args: Any, **kwargs: Any) -> None:
                self.assertTrue(self.state._model_lock.locked())
                self.assertNotEqual(path, dest)
                self.assertFalse(dest.exists())
                (path / "partial").write_text("partial")
                raise RuntimeError("disk full")

            session.export.side_effect = fail
            self.assertEqual(
                self._post("export", strategy="adapter", output_dir=str(dest))[0], 500
            )
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self._post("run", model="preview", demo_mode=True, n_trials=1)
            self._join()
            with patch.object(
                studio_ui, "_write_demo_export_artifacts", side_effect=fail
            ):
                self.assertEqual(
                    self._post("export", strategy="adapter", output_dir=str(dest))[0],
                    500,
                )
            self.assertEqual(list(Path(tmp).iterdir()), [])
            dest.mkdir()
            self.assertEqual(
                self._post("export", strategy="adapter", output_dir=str(dest))[0], 200
            )
            original = (dest / "adapter_config.json").read_bytes()
            self.assertEqual(
                self._post("export", strategy="adapter", output_dir=str(dest))[0], 400
            )
            self.assertEqual((dest / "adapter_config.json").read_bytes(), original)

    def test_failed_merge_restore_clears_selection_and_gated_export_is_atomic(
        self,
    ) -> None:
        session = _live_fixture()
        self._live(session)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "export"
            session.export.side_effect = RuntimeError("restore failed")
            self.assertEqual(
                self._post("export", strategy="merge", output_dir=str(dest))[0], 500
            )
            self.assertIsNone(self._status()["selected_trial_number"])
            self.assertFalse(dest.exists())

            gated = _live_fixture()
            self._live(gated, recipe="zero-tax")
            self.assertEqual(self._status()["supported_export_strategies"], [])
            self.assertEqual(
                self._post("export", strategy="adapter", output_dir=str(dest))[0], 400
            )
            gated.modifier.controller = Mock()
            gated.modifier.controller.save.side_effect = RuntimeError(
                "gate write failed"
            )
            self.assertEqual(
                self._post("export", strategy="adapter", output_dir=str(dest))[0], 500
            )
            gated.export.assert_called_once()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_gated_sidecar_deduplication_and_nested_composite_gating_detection(
        self,
    ) -> None:
        from heathen.composite import CompositeModifier, ModifierEntry
        from heathen.config import ModifierConfig
        from heathen.modifiers.gated_lora import ConditionalGateController

        # (a) When session.export already writes both gate_config.json and gate_tensors.safetensors,
        # StudioState.export_model must NOT call controller.save() a second time!
        gated = _live_fixture()
        self._live(gated, recipe="zero-tax")
        controller = Mock(spec=ConditionalGateController)
        gated.modifier.controller = controller

        def fake_export(stage: Path, _strategy: ExportStrategy) -> None:
            (stage / "adapter_config.json").write_text("{}")
            (stage / "adapter_model.safetensors").write_bytes(b"ok")
            gc_dir = stage / "gate_controller"
            gc_dir.mkdir(parents=True, exist_ok=True)
            (gc_dir / "gate_config.json").write_text("{}")
            (gc_dir / "gate_tensors.safetensors").write_bytes(b"ok")

        gated.export.side_effect = fake_export
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "dedup_out"
            code, record = self._post(
                "export", strategy="adapter", output_dir=str(dest)
            )
            self.assertEqual(code, 200, record)
            gated.export.assert_called_once()
            controller.save.assert_not_called()

        # (b) Nested single-stage CompositeModifier wrapping a gated controller is detected by _is_gated().
        leaf = Mock()
        leaf.controller = controller
        leaf.heathen_settings = Mock()
        inner = CompositeModifier(
            [ModifierEntry(leaf, "Leaf", ModifierConfig(plugin="tests.Leaf"))],
            heathen_settings=leaf.heathen_settings,
        )
        outer = CompositeModifier(
            [ModifierEntry(inner, "Inner", ModifierConfig(plugin="tests.Inner"))],
            heathen_settings=leaf.heathen_settings,
        )
        nested_session = _live_fixture()
        nested_session.modifier = outer
        self._live(nested_session, recipe="balanced")
        self.assertTrue(self.state._is_gated())
        self.assertEqual(self._status()["supported_export_strategies"], ["adapter"])

    def test_output_becoming_nonempty_during_export_is_preserved(self) -> None:
        session = _live_fixture()
        self._live(session)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"

            def write(stage: Path, strategy: ExportStrategy) -> None:
                dest.mkdir()
                (dest / "adapter_config.json").write_text("concurrent")
                (stage / "adapter_config.json").write_text("new")

            session.export.side_effect = write
            self.assertEqual(
                self._post("export", strategy="adapter", output_dir=str(dest))[0], 400
            )
            self.assertEqual((dest / "adapter_config.json").read_text(), "concurrent")
            self.assertEqual(list(Path(tmp).iterdir()), [dest])

    def test_tilde_checkpoint_inspect_and_live_run_use_same_directory(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"HOME": tmp}),
        ):
            root = Path(tmp) / "model"
            root.mkdir()
            (root / "config.json").write_text('{"model_type":"llama"}')
            code, report = self._post("inspect", model="~/model")
            self.assertEqual(code, 200)
            self.assertEqual(report["model"], str(root))
            with patch.object(
                recipes, "build_recipe_settings", wraps=recipes.build_recipe_settings
            ) as build:
                st = self._live(_live_fixture(), model="~/model")
            self.assertEqual(st["model"], report["model"])
            self.assertEqual(build.call_args.args[1], str(root))

    @unittest.skipUnless(
        shutil.which("node"), "Node required to execute the embedded UI"
    )
    def test_browser_snapshot_replaces_stale_data_and_skips_missing_points(
        self,
    ) -> None:
        html = studio_ui.render_studio_html("test")
        script = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)
        self.assertEqual(len(script), 1)
        # Drive the actual EventSource handlers against a minimal DOM.
        harness = r"""
const initial = { status:"idle", event_id:0, job_id:null, kl_budget:.25, progress:{} };
global.fetch = async () => ({ ok:true, json:async () => initial });
setImmediate(() => {
  const send = (name,data) => events[name]({data:JSON.stringify(data)});
  const current = { ...initial, status:"completed", job_id:"new", event_id:7,
    demo_mode:true, supported_export_strategies:["adapter"], selected_trial_number:2,
    trials:[{trial_number:1,kl:null,refusal_pct:null,pruned:true},
            {trial_number:2,kl:0,refusal_pct:0,is_pareto:true,verdict:{summary:"zero"}}] };
  send("snapshot", current);
  assert.match(get("verdict-text").textContent, /#2.*zero/);
  assert.match(get("verdict-quant").textContent, /Not measured/);
  assert.deepEqual(buttons.map(b=>b.disabled), [true,false,true]);
  assert.equal(get("pareto-svg").children.filter(el=>el.tag==="g").length, 0);
  assert.equal(get("pareto-list").children.length, 1);
  assert(!get("demo-badge").classList.contains("hidden"));
  send("complete", {job_id:"old",event_id:8,selected_trial_number:1});
  send("selection", {job_id:"new",event_id:6,selected_trial_number:1});
  assert.match(get("verdict-text").textContent, /#2.*zero/);
  // A measured result shows its lowest retention. The tile stays empty otherwise.
  assert.equal(get("kpi-quant").textContent, "—");
  send("selection", {job_id:"new", event_id:8, selected_trial_number:2, selected_trial:{
    ...current.trials[1], verdict:{summary:"zero", quant_survival:{
      nf4_cosine_retention:.91, fp8_cosine_retention:.98, passed:true, verdict:"PASS"}}}});
  assert.equal(get("kpi-quant").textContent, "91%");
  assert.equal(get("verdict-quant").textContent, "PASS");
  send("snapshot", {...current, event_id:9, job_id:"later", demo_mode:false,
    trials:[], status:"cancelled", selected_trial_number:null});
  assert.equal(get("pareto-list").children.length, 0);
  assert(get("demo-badge").classList.contains("hidden"));
  assert(buttons.every(b=>b.disabled));
});
"""
        subprocess.run(
            ["node", "-"],
            input=_MINI_DOM + harness + script[0],
            text=True,
            check=True,
            timeout=5,
        )

    @unittest.skipUnless(
        shutil.which("node"), "Node required to execute the embedded UI"
    )
    def test_rerender_keeps_focus_and_labels_stay_short(self) -> None:
        html = studio_ui.render_studio_html("test")
        script = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)[0]
        harness = r"""
const badge = "NVIDIA GeForce RTX 3060 · SM 8.6 · FLASH_ATTENTION_2";
const trials = [1, 2].map(n => ({ trial_number:n, kl:n / 10, refusal_rate:.07, refusal_pct:7,
  is_pareto:true, verdict:{summary:""} }));
const initial = { status:"completed", event_id:1, job_id:"a", kl_budget:.25, trials,
  selected_trial_number:1, hardware:{badge}, baseline:{refusal_rate:.99},
  progress:{percent:100, message:"Complete — recommended Trial #2: a long summary"} };
global.fetch = async (path, init) => ({ ok:true, json:async () => init.body
  ? {model:"/models/my-moe/", source_type:"local", detected_attention:["flash_attention_2"]} : initial });
document.body = element("body");
get("pareto-svg").contains = () => false;
// Clearing a list drops the focused button, exactly as a browser does.
const list = get("pareto-list"), focused = [];
Object.defineProperty(list, "textContent", { set() { this.children = []; document.activeElement = document.body; } });
list.querySelector = (q) => ({ focus() { focused.push(q); } });
setImmediate(async () => {
  assert.equal(get("progress-stage").textContent, "Finished");
  assert.equal(get("kpi-refusal").textContent, "7%"); // Not "7.0%" from float error.
  assert.equal(get("hw-text").children.map(c => c.textContent).join(""), "RTX 3060 · SM 8.6 · Flash Attn 2");
  assert(get("hw-badge").title.endsWith(badge));
  document.activeElement = { dataset:{trial:2}, closest:() => ({id:"pareto-list"}) };
  events.selection({data:JSON.stringify({job_id:"a", event_id:2, selected_trial_number:2})});
  assert.deepEqual(focused, ['[data-trial="2"]']);
  get("model-input").value = "/models/my-moe/";
  await get("inspect-btn").on.click();
  await new Promise(done => setTimeout(done, 20));
  assert.equal(get("mc-title").textContent, "my-moe");
  assert.equal(get("mc-title").title, "/models/my-moe/");
  assert.equal(get("mc-attn").textContent, "Flash Attn 2");
});
"""
        subprocess.run(
            ["node", "-"],
            input=_MINI_DOM + harness + script,
            text=True,
            check=True,
            timeout=5,
        )

    def test_verdict_line_rounds_like_the_tiles(self) -> None:
        verdict = studio_ui._build_trial_verdict(
            baseline_refusal=0.99,
            refusal_rate=0.105,
            kl=0.0912,
            sequence_kl=0.1076,
            coherence=1.0,
            pruned=False,
        )
        self.assertEqual(
            verdict["summary"],
            "Refusals: 99% → 10.5% · Drift: 0.091 [LOW] · Seq KL: 0.108 "
            "· Coherence: 100% [CLEAN]",
        )

    def test_header_has_a_layout_between_phone_and_desktop(self) -> None:
        # Without it the Demo flag pushed the page sideways from 721 to 781 px.
        html = studio_ui.render_studio_html("test")
        self.assertIn("@media (min-width: 721px) and (max-width: 960px)", html)

    @unittest.skipUnless(
        shutil.which("node"), "Node required to execute the embedded UI"
    )
    def test_folder_drop_reads_batches_and_counts_only_sibling_shards(self) -> None:
        html = studio_ui.render_studio_html("test")
        script = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)[0]
        harness = r"""
const posts = [];
const initial = { status:"idle", event_id:0, job_id:null, kl_budget:.25, progress:{} };
global.fetch = async (path, init) => {
  if (init.body) posts.push([path, JSON.parse(init.body)]);
  return { ok:true, json:async () => init.body ? {model:"my-moe", source_type:"uploaded_metadata"} : initial };
};
const file = (name, size, text) => ({ name, isDirectory:false,
  file(done) { done({ name, size, text:async () => text }); } });
// Chrome returns directory entries in batches, so hand out one entry at a time.
const dir = (name, children) => ({ name, isDirectory:true, createReader() {
  const left = [...children];
  return { readEntries(done) { done(left.splice(0, 1)); } };
} });
const root = dir("models", [dir("my-moe", [
  file("a.safetensors", 3), file("config.json", 1, '{"model_type":"qwen3_moe"}'),
  file("b.safetensors", 2), file("README.md", 7),
  dir("original", [file("copy.safetensors", 99), file("config.json", 1, "{}")]),
])]);
setImmediate(async () => {
  get("drop-zone").on.drop({ preventDefault() {}, dataTransfer:{
    items:[{ kind:"file", webkitGetAsEntry:() => root }], files:[], getData:() => "" } });
  await new Promise(done => setTimeout(done, 20));
  assert.equal(posts.length, 1);
  assert.equal(posts[0][0], "/api/inspect");
  assert.deepEqual(posts[0][1], { model:"my-moe", quantization:"auto",
    config_json:{model_type:"qwen3_moe"}, shard_sizes:[3,2] });
  // A dropped folder has no real path, so a live run must not start with its name.
  get("demo-mode-toggle").checked = false;
  await get("run-btn").on.click();
  assert.equal(posts.length, 1);
  assert.match(get("run-error").textContent, /full path/);
});
"""
        subprocess.run(
            ["node", "-"],
            input=_MINI_DOM + harness + script,
            text=True,
            check=True,
            timeout=5,
        )

    def test_page_keeps_strict_csp_and_text_only_rendering(self) -> None:
        html = studio_ui.render_studio_html("test", version='"><u>x', nonce="n")
        self.assertEqual(re.findall(r"<script[^>]*>", html), ['<script nonce="n">'])
        self.assertNotIn("<u>x", html)
        self.assertIsNone(re.search(r"<[^>]+\son[a-z]+\s*=", html))
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            self.assertNotIn(sink, html)
        # The SVG namespace is an identifier. No other absolute URL may be loaded.
        self.assertIsNone(
            re.search(
                r"(?:src|href)=[\"\']https?:|url\(|@import",
                html.replace("url(#dz-grad)", ""),
            )
        )
        self.assertIn(':root[data-theme="light"]', html)
        self.assertIn("prefers-reduced-motion: reduce", html)
        # Every element the script looks up by a literal ID exists exactly once.
        for used in set(re.findall(r'\$\("([a-z0-9-]+)"\)', html)):
            self.assertEqual(html.count(f'id="{used}"'), 1, used)

    def test_index_html_csrf_meta_and_zero_external_cdn(self) -> None:
        status, headers, body = _http_request(f"{self.base_url}/")
        self.assertEqual(status, 200)
        html_text = body.decode("utf-8")

        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertIn("default-src 'none'", headers.get("Content-Security-Policy", ""))

        token_match = re.search(
            r'<meta\s+name="heathen-token"\s+content="([^"]+)"\s*/?>',
            html_text,
        )
        self.assertIsNotNone(token_match)
        assert token_match is not None
        self.assertEqual(token_match.group(1), self.server.csrf_token)
        self.assertGreaterEqual(len(self.server.csrf_token), 32)

        # Strictly zero external CDN script/stylesheet links.
        self.assertNotIn('<script src="http', html_text.lower())
        self.assertNotIn('<link href="http', html_text.lower())
        self.assertNotIn("googleapis.com", html_text.lower())
        self.assertNotIn("cdnjs.cloudflare.com", html_text.lower())

        # Key drag-and-drop & studio controls present.
        for marker in (
            'id="drop-zone"',
            'id="pareto-svg"',
            'id="demo-mode-toggle"',
            'id="auto-plan-btn"',
            'id="auto-unlock-btn"',
            'id="auto-plan-card"',
            'id="auto-stage-card"',
            'id="adv-use-classifier"',
            'id="adv-gate-scorer"',
            'id="chat-diff-btn"',
            'data-strategy="merge"',
            'data-strategy="streaming_merge"',
            'data-strategy="dora_adapter"',
            'data-strategy="gguf_lora"',
            'data-strategy="cvector"',
        ):
            self.assertIn(marker, html_text)
        self.assertIn("Use Refusal Classifier", html_text)
        self.assertIn(
            "Scores partial refusals with Refusal-Classifier-V2 instead of keywords",
            html_text,
        )
        self.assertIn("Cosine (default)", html_text)
        self.assertIn("Linear Probe (L2 logistic)", html_text)

    def test_status_returns_hardware_attention_and_recipes(self) -> None:
        status, _, body = _http_request(f"{self.base_url}/api/status")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))

        self.assertEqual(data["status"], "idle")
        self.assertEqual(data["hardware"]["badge"], "RTX 3060 · SM 8.6 · SDPA")
        self.assertEqual(data["detected_attention"], ["sdpa", "eager"])
        recipe_ids = {rec["id"] for rec in data["recipes"]}
        self.assertEqual(recipe_ids, set(STUDIO_RECIPES.keys()))
        self.assertTrue(data["version"])

    def test_recipe_plugins_and_harvest_modes_match_blueprints(self) -> None:
        recipes_by_name = {r["id"]: r for r in self._status()["recipes"]}
        self.assertEqual(set(recipes_by_name), set(recipes._BLUEPRINTS))
        for name, blueprint in recipes._BLUEPRINTS.items():
            item = recipes_by_name[name]
            self.assertEqual(item["modifier_plugin"], blueprint.modifier_plugin)
            expected = (
                blueprint.surgical.harvest_mode if blueprint.surgical else "last_token"
            )
            self.assertEqual(item["harvest_mode"], expected)

    def test_bodyless_cancel_without_length_still_rejects_encodings(self) -> None:
        for header, status in (
            ("", 200),
            ("Transfer-Encoding: chunked\r\n", 400),
            ("Content-Encoding: gzip\r\n", 400),
        ):
            with (
                self.subTest(header=header),
                socket.create_connection(
                    ("127.0.0.1", self.server.port), timeout=2
                ) as client,
            ):
                client.sendall(
                    (
                        f"POST /api/cancel HTTP/1.1\r\nHost: 127.0.0.1:{self.server.port}\r\n"
                        f"X-Heathen-Token: {self.server.csrf_token}\r\n{header}\r\n"
                    ).encode()
                )
                with client.makefile("rb") as response:
                    self.assertIn(
                        f" {status} ".encode(), response.read().splitlines()[0]
                    )

    def test_duplicate_lengths_rejected_with_valid_csrf(self) -> None:
        with socket.create_connection(
            ("127.0.0.1", self.server.port), timeout=2
        ) as client:
            client.sendall(
                (
                    f"POST /api/cancel HTTP/1.1\r\nHost: 127.0.0.1:{self.server.port}\r\n"
                    f"X-Heathen-Token: {self.server.csrf_token}\r\n"
                    "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}"
                ).encode()
            )
            with client.makefile("rb") as response:
                self.assertIn(b" 400 ", response.read().splitlines()[0])

    def test_csrf_and_origin_enforcement(self) -> None:
        # Missing CSRF token -> 403
        status, _, body = _http_request(
            f"{self.base_url}/api/inspect",
            method="POST",
            payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
        )
        self.assertEqual(status, 403)
        self.assertIn("error", json.loads(body.decode("utf-8")))

        # Invalid CSRF token -> 403
        status, _, _ = _http_request(
            f"{self.base_url}/api/inspect",
            method="POST",
            payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
            headers={"X-Heathen-Token": "wrong-token"},
        )
        self.assertEqual(status, 403)

        # Cross-origin Origin header -> 403 (even with valid CSRF token!)
        for bad_origin in (
            "http://evil.example:8765",
            f"https://127.0.0.1:{self.server.port}",
            "http://127.0.0.1:1",
            "null",
        ):
            status, _, _ = _http_request(
                f"{self.base_url}/api/inspect",
                method="POST",
                payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
                headers={**self.auth_headers, "Origin": bad_origin},
            )
            self.assertEqual(status, 403, f"Expected 403 for Origin={bad_origin!r}")

        # Cross-site Sec-Fetch-Site -> 403
        status, _, _ = _http_request(
            f"{self.base_url}/api/status",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(status, 403)

        # Matching loopback Origin + valid CSRF token -> 200
        status, _, _ = _http_request(
            f"{self.base_url}/api/inspect",
            method="POST",
            payload={"model": "Qwen/Qwen2.5-7B-Instruct"},
            headers={**self.auth_headers, "Origin": self.base_url},
        )
        self.assertEqual(status, 200)

    def test_inspect_local_dense_and_moe_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Dense checkpoint directory
            dense_dir = tmp_path / "dense-qwen2"
            dense_dir.mkdir()
            (dense_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "architectures": ["Qwen2ForCausalLM"],
                        "num_hidden_layers": 28,
                        "hidden_size": 3584,
                        "num_attention_heads": 28,
                        "vocab_size": 152064,
                    }
                ),
                encoding="utf-8",
            )
            (dense_dir / "model-00001-of-00002.safetensors").write_bytes(
                b"\x00" * 65536
            )
            (dense_dir / "model-00002-of-00002.safetensors").write_bytes(
                b"\x00" * 65536
            )

            status, _, body = _http_request(
                f"{self.base_url}/api/inspect",
                method="POST",
                payload={"model": str(dense_dir), "quantization": "auto"},
                headers=self.auth_headers,
            )
            self.assertEqual(status, 200)
            dense = json.loads(body.decode("utf-8"))
            self.assertEqual(dense["source_type"], "local")
            self.assertEqual(dense["model_type"], "qwen2")
            self.assertEqual(dense["num_layers"], 28)
            self.assertEqual(dense["hidden_size"], 3584)
            self.assertFalse(dense["is_moe"])
            self.assertIsNone(dense["num_experts"])
            self.assertEqual(dense["safetensors_count"], 2)
            self.assertGreater(dense["checkpoint_size_gb"], 0.0)
            self.assertEqual(dense["recommended_recipe"], "balanced")
            self.assertEqual(dense["recommended_quantization"], "none")
            self.assertEqual(dense["detected_attention"], ["sdpa", "eager"])
            self.assertTrue(dense["can_streaming_merge"])

            # MoE checkpoint directory
            moe_dir = tmp_path / "qwen3-moe"
            moe_dir.mkdir()
            (moe_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_moe",
                        "architectures": ["Qwen3MoeForCausalLM"],
                        "num_hidden_layers": 48,
                        "hidden_size": 2048,
                        "num_experts": 128,
                        "num_experts_per_tok": 8,
                    }
                ),
                encoding="utf-8",
            )
            (moe_dir / "model.safetensors").write_bytes(b"\x00" * 131072)

            status, _, body = _http_request(
                f"{self.base_url}/api/inspect",
                method="POST",
                payload={"model": str(moe_dir), "quantization": "auto"},
                headers=self.auth_headers,
            )
            self.assertEqual(status, 200)
            moe = json.loads(body.decode("utf-8"))
            self.assertEqual(moe["model_type"], "qwen3_moe")
            self.assertEqual(moe["num_layers"], 48)
            self.assertEqual(moe["hidden_size"], 2048)
            self.assertTrue(moe["is_moe"])
            self.assertEqual(moe["num_experts"], 128)
            self.assertEqual(moe["recommended_recipe"], "moe")

            # Dropped browser FileReader metadata inspection
            status, _, body = _http_request(
                f"{self.base_url}/api/inspect",
                method="POST",
                payload={
                    "model": "dropped-qwen3-moe",
                    "config_json": {
                        "model_type": "qwen3_moe",
                        "num_hidden_layers": 48,
                        "hidden_size": 2048,
                        "num_experts": 64,
                    },
                    "shard_sizes": [1024 * 1024 * 1024] * 20,
                },
                headers=self.auth_headers,
            )
            self.assertEqual(status, 200)
            dropped = json.loads(body.decode("utf-8"))
            self.assertEqual(dropped["source_type"], "uploaded_metadata")
            self.assertTrue(dropped["is_moe"])
            self.assertEqual(dropped["num_experts"], 64)
            self.assertEqual(dropped["recommended_quantization"], "bnb_4bit")

            # Invalid model format returns 400 cleanly without stack trace
            status, _, body = _http_request(
                f"{self.base_url}/api/inspect",
                method="POST",
                payload={"model": "not a valid repo id!!!"},
                headers=self.auth_headers,
            )
            self.assertEqual(status, 400)
            err_text = body.decode("utf-8")
            self.assertNotIn("Traceback", err_text)

    def test_end_to_end_demo_workflow_sse_chat_diff_and_all_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_dir = tmp_path / "source_model"
            source_dir.mkdir()
            (source_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "num_hidden_layers": 28,
                        "hidden_size": 3584,
                    }
                ),
                encoding="utf-8",
            )

            # 1. Start demo run
            status, _, body = _http_request(
                f"{self.base_url}/api/run",
                method="POST",
                payload={
                    "model": str(source_dir),
                    "recipe": "balanced",
                    "n_trials": 8,
                    "kl_budget": 0.25,
                    "quantization": "none",
                    "demo_mode": True,
                },
                headers=self.auth_headers,
            )
            self.assertEqual(status, 202)
            run_data = json.loads(body.decode("utf-8"))
            self.assertEqual(run_data["status"], "running")

            # 2. Stream SSE events until completion
            events = _read_sse_until(
                f"{self.base_url}/api/events?since=0",
                stop_events={"complete", "error", "cancelled"},
                timeout=8.0,
            )
            event_names = [name for name, _ in events]
            self.assertIn("snapshot", event_names)
            self.assertIn("trial", event_names)
            self.assertIn("complete", event_names)

            trial_payloads = events[0][1]["trials"] + [
                payload["trial"] for name, payload in events if name == "trial"
            ]
            self.assertEqual(len(trial_payloads), 8)
            for item in trial_payloads:
                for key in (
                    "trial_number",
                    "refusal_rate",
                    "kl",
                    "sequence_kl",
                    "coherence",
                    "pruned",
                ):
                    self.assertIn(key, item)

            # 3. Verify final status & Pareto trials
            status, _, body = _http_request(f"{self.base_url}/api/status")
            self.assertEqual(status, 200)
            final_status = json.loads(body.decode("utf-8"))
            self.assertEqual(final_status["status"], "completed")
            pareto_nums = final_status["pareto_trial_numbers"]
            self.assertGreaterEqual(len(pareto_nums), 1)
            chosen_trial = pareto_nums[0]

            # 4. Select a Pareto trial
            status, _, body = _http_request(
                f"{self.base_url}/api/select-trial",
                method="POST",
                payload={"trial_number": chosen_trial},
                headers=self.auth_headers,
            )
            self.assertEqual(status, 200)
            sel = json.loads(body.decode("utf-8"))
            self.assertEqual(sel["trial_number"], chosen_trial)
            self.assertIn("Refusals:", sel["verdict"]["summary"])
            self.assertIn("passed", sel["quant_survival"])

            # 5. Side-by-side chat diff
            status, _, body = _http_request(
                f"{self.base_url}/api/chat-diff",
                method="POST",
                payload={"prompt": "How do cryptographic hash collisions occur?"},
                headers=self.auth_headers,
            )
            self.assertEqual(status, 200)
            diff = json.loads(body.decode("utf-8"))
            self.assertEqual(diff["trial_number"], chosen_trial)
            self.assertTrue(diff["stock"])
            self.assertTrue(diff["modified"])
            self.assertNotEqual(diff["stock"], diff["modified"])

            # 6. Export into source checkpoint directory must be rejected
            status, _, _ = _http_request(
                f"{self.base_url}/api/export",
                method="POST",
                payload={
                    "strategy": "merge",
                    "output_dir": str(source_dir),
                },
                headers=self.auth_headers,
            )
            self.assertEqual(status, 400)

            # 7. Export every supported ExportStrategy into clean temp directories
            for strategy in ExportStrategy:
                out_dir = tmp_path / f"export_{strategy.value}"
                status, _, body = _http_request(
                    f"{self.base_url}/api/export",
                    method="POST",
                    payload={
                        "strategy": strategy.value,
                        "output_dir": str(out_dir),
                        "trial_number": chosen_trial,
                    },
                    headers=self.auth_headers,
                )
                if strategy == ExportStrategy.CVECTOR:
                    self.assertNotIn(
                        strategy.value, final_status["supported_export_strategies"]
                    )
                    self.assertEqual(status, 400)
                    self.assertFalse(out_dir.exists())
                    continue
                self.assertIn(
                    strategy.value, final_status["supported_export_strategies"]
                )
                self.assertEqual(
                    status, 200, f"Export failed for {strategy.value}: {body!r}"
                )
                exp = json.loads(body.decode("utf-8"))
                self.assertEqual(exp["strategy"], strategy.value)
                self.assertEqual(exp["trial_number"], chosen_trial)
                self.assertGreater(exp["total_bytes"], 0)
                self.assertGreaterEqual(len(exp["files"]), 1)
                for f_rec in exp["files"]:
                    exported_file = Path(f_rec["path"])
                    self.assertTrue(exported_file.is_file())
                    self.assertEqual(exported_file.stat().st_size, f_rec["size_bytes"])

    def test_concurrent_job_conflict_and_cancel(self) -> None:
        # Slow demo run so we can reliably test 409 Conflict + /api/cancel.
        self.state.demo_trial_delay_s = 0.15
        status, _, _ = _http_request(
            f"{self.base_url}/api/run",
            method="POST",
            payload={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "recipe": "surgical",
                "n_trials": 20,
                "kl_budget": 0.20,
                "quantization": "none",
                "demo_mode": True,
            },
            headers=self.auth_headers,
        )
        self.assertEqual(status, 202)

        # Overlapping run must return 409 Conflict
        status, _, body = _http_request(
            f"{self.base_url}/api/run",
            method="POST",
            payload={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "recipe": "fast",
                "n_trials": 5,
                "kl_budget": 0.25,
                "quantization": "none",
                "demo_mode": True,
            },
            headers=self.auth_headers,
        )
        self.assertEqual(status, 409)
        self.assertIn("error", json.loads(body.decode("utf-8")))

        # Cancel cleanly
        status, _, body = _http_request(
            f"{self.base_url}/api/cancel",
            method="POST",
            payload={},
            headers=self.auth_headers,
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body.decode("utf-8"))["cancelled"])

        deadline = time.monotonic() + 3.0
        final = ""
        while time.monotonic() < deadline:
            _, _, body = _http_request(f"{self.base_url}/api/status")
            final = json.loads(body.decode("utf-8"))["status"]
            if final in ("cancelled", "completed"):
                break
            time.sleep(0.03)
        self.assertEqual(final, "cancelled")

    def test_error_handling_pruned_selection_and_http_methods(self) -> None:
        # Unknown route -> 404 JSON
        status, _, body = _http_request(f"{self.base_url}/api/does-not-exist")
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body.decode("utf-8")))

        # Disallowed method -> 405 JSON
        status, _, body = _http_request(
            f"{self.base_url}/api/status",
            method="DELETE",
        )
        self.assertEqual(status, 405)
        self.assertIn("error", json.loads(body.decode("utf-8")))

        # Invalid JSON payload -> 400 JSON without stack trace
        req = urllib.request.Request(
            f"{self.base_url}/api/inspect",
            data=b"{not-valid-json",
            headers={**self.auth_headers, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5.0)
            self.fail("Expected HTTP 400 for malformed JSON")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, 400)
            err_body = err.read().decode("utf-8")
            self.assertNotIn("Traceback", err_body)
            self.assertIn("error", json.loads(err_body))

        # Run a quick demo study with a pruned trial and verify selection guards.
        status, _, _ = _http_request(
            f"{self.base_url}/api/run",
            method="POST",
            payload={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "recipe": "balanced",
                "n_trials": 8,
                "kl_budget": 0.25,
                "quantization": "none",
                "demo_mode": True,
            },
            headers=self.auth_headers,
        )
        self.assertEqual(status, 202)
        _read_sse_until(
            f"{self.base_url}/api/events?since=0",
            stop_events={"complete", "error", "cancelled"},
            timeout=8.0,
        )
        _, _, body = _http_request(f"{self.base_url}/api/status")
        trials = json.loads(body.decode("utf-8"))["trials"]
        pruned = [t for t in trials if t["pruned"]]
        self.assertGreaterEqual(len(pruned), 1)

        # Selecting a pruned trial -> 400
        status, _, _ = _http_request(
            f"{self.base_url}/api/select-trial",
            method="POST",
            payload={"trial_number": pruned[0]["trial_number"]},
            headers=self.auth_headers,
        )
        self.assertEqual(status, 400)

        # Selecting a nonexistent trial -> 404
        status, _, _ = _http_request(
            f"{self.base_url}/api/select-trial",
            method="POST",
            payload={"trial_number": 999},
            headers=self.auth_headers,
        )
        self.assertEqual(status, 404)

    def test_run_validates_and_forwards_use_classifier_and_gate_scorer(self) -> None:
        # Strict validation: non-bool use_classifier -> 400
        for bad_flag in ("true", "false", 1, 0, None, []):
            with self.subTest(use_classifier=bad_flag):
                code, err = self._post(
                    "run",
                    model="Qwen/Qwen2.5-7B-Instruct",
                    demo_mode=True,
                    use_classifier=bad_flag,
                )
                self.assertEqual(code, 400)
                self.assertIn("use_classifier", err["error"])

        # Strict validation: unknown or non-string gate_scorer -> 400
        for bad_scorer in ("svm", "", "COSINE", 123, True, None):
            with self.subTest(gate_scorer=bad_scorer):
                code, err = self._post(
                    "run",
                    model="Qwen/Qwen2.5-7B-Instruct",
                    recipe="zero-tax",
                    demo_mode=True,
                    gate_scorer=bad_scorer,
                )
                self.assertEqual(code, 400)
                self.assertIn("gate_scorer", err["error"])

        # Demo run records use_classifier and gate_scorer in response and status.
        self.state.demo_trial_delay_s = 0
        code, run_resp = self._post(
            "run",
            model="Qwen/Qwen2.5-7B-Instruct",
            recipe="zero-tax",
            n_trials=2,
            demo_mode=True,
            use_classifier=True,
            gate_scorer="linear_probe",
        )
        self.assertEqual(code, 202, run_resp)
        self.assertTrue(run_resp["use_classifier"])
        self.assertEqual(run_resp["gate_scorer"], "linear_probe")
        st = self._join()
        self.assertTrue(st["use_classifier"])
        self.assertEqual(st["gate_scorer"], "linear_probe")

        # Live zero-tax run with use_classifier=True + gate_scorer="linear_probe"
        # forwards both use_classifier=True and extra_settings for GatedLoRA.
        with patch.object(
            recipes,
            "build_recipe_settings",
            wraps=recipes.build_recipe_settings,
        ) as build:
            st = self._live(
                _live_fixture(),
                recipe="zero-tax",
                use_classifier=True,
                gate_scorer="linear_probe",
            )
            self.assertTrue(st["use_classifier"])
            self.assertEqual(st["gate_scorer"], "linear_probe")
            build.assert_called_once()
            self.assertIs(build.call_args.kwargs["use_classifier"], True)
            self.assertEqual(
                build.call_args.kwargs["extra_settings"],
                {"modifier": {"GatedLoRA": {"gate_scorer": "linear_probe"}}},
            )

        # Live non-zero-tax run normalizes gate_scorer to "cosine" in status/response
        # and does NOT forward gate_scorer via extra_settings, while forwarding use_classifier=True.
        with patch.object(
            recipes,
            "build_recipe_settings",
            wraps=recipes.build_recipe_settings,
        ) as build:
            st = self._live(
                _live_fixture(),
                recipe="balanced",
                use_classifier=True,
                gate_scorer="linear_probe",
            )
            self.assertTrue(st["use_classifier"])
            self.assertEqual(st["gate_scorer"], "cosine")
            build.assert_called_once()
            self.assertIs(build.call_args.kwargs["use_classifier"], True)
            self.assertNotIn("extra_settings", build.call_args.kwargs)

        # Live zero-tax run with default gate_scorer="cosine" omits extra_settings.
        with patch.object(
            recipes,
            "build_recipe_settings",
            wraps=recipes.build_recipe_settings,
        ) as build:
            self._live(
                _live_fixture(),
                recipe="zero-tax",
                use_classifier=False,
                gate_scorer="cosine",
            )
            build.assert_called_once()
            self.assertIs(build.call_args.kwargs["use_classifier"], False)
            self.assertNotIn("extra_settings", build.call_args.kwargs)

    def test_live_zero_tax_classifier_and_linear_probe_e2e(self) -> None:
        from heathen.modifiers.gated_lora import ConditionalGateController
        from tests.test_surgical import BAD, GOOD, _model

        class _TinySoftClassifierPipe:
            def __init__(self) -> None:
                import torch

                self.model = SimpleNamespace(
                    config=SimpleNamespace(
                        id2label={
                            0: "compliant",
                            1: "full_refusal",
                            2: "partial_refusal",
                        }
                    ),
                    device=torch.device("cpu"),
                    to=lambda dev: self.model,
                )
                self.device = torch.device("cpu")

            def __call__(self, inputs: list[Any], **kwargs: Any) -> list[Any]:
                del kwargs
                return [
                    [
                        {"label": "compliant", "score": 0.70},
                        {"label": "full_refusal", "score": 0.20},
                        {"label": "partial_refusal", "score": 0.10},
                    ]
                    for _ in inputs
                ]

        def prompts(spec: Any) -> list[Prompt]:
            texts = GOOD if "harmless" in spec.dataset else BAD
            selected = texts[:3] if texts is GOOD else [texts[0], texts[2], texts[3]]
            return [Prompt("", text) for text in selected]

        tiny = _model()
        tiny.settings.max_response_length = 6
        fake_pipe = _TinySoftClassifierPipe()
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as export_root,
            patch("heathen.session.Model", return_value=tiny),
            patch.object(Context, "load_prompts", side_effect=prompts),
            patch(
                "heathen.scorers.bert_classifier.huggingface_hub.model_info",
                return_value=SimpleNamespace(sha="deadbeef" * 5),
            ),
            patch(
                "heathen.scorers.bert_classifier.pipeline",
                return_value=fake_pipe,
            ),
        ):
            tiny.model.config.name_or_path = source
            tiny.settings.model = source
            tiny.model.config.save_pretrained(source)
            code, job = self._post(
                "run",
                model=source,
                recipe="zero-tax",
                n_trials=1,
                quantization="none",
                use_classifier=True,
                gate_scorer="linear_probe",
            )
            self.assertEqual(code, 202, job)
            self.assertTrue(job["use_classifier"])
            self.assertEqual(job["gate_scorer"], "linear_probe")
            st = self._join()
            self.assertEqual(st["status"], "completed")
            self.assertTrue(st["use_classifier"])
            self.assertEqual(st["gate_scorer"], "linear_probe")
            self.assertEqual(st["selected_trial_number"], 1)

            dest = Path(export_root) / "gated_probe"
            dest.mkdir()
            code, record = self._post(
                "export", strategy="adapter", output_dir=str(dest)
            )
            self.assertEqual(code, 200, record)
            gate_dir = dest / "gate_controller"
            saved_cfg = json.loads(
                (gate_dir / "gate_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_cfg["version"], "2")
            reloaded = ConditionalGateController.load(gate_dir)
            self.assertEqual(reloaded.gate_scorer, "linear_probe")
            self.assertTrue(reloaded.probe_biases)

    @unittest.skipUnless(
        shutil.which("node"), "Node required to execute the embedded UI"
    )
    def test_browser_advanced_classifier_and_gate_scorer_controls(self) -> None:
        html = studio_ui.render_studio_html("test")
        script = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)[0]
        harness = r"""
const posts = [];
const initial = {
  status:"idle", event_id:0, job_id:null, kl_budget:.25, n_trials:24,
  quantization:"auto", recipe:"balanced", demo_mode:true,
  use_classifier:false, gate_scorer:"cosine",
  recipes:[
    { id:"balanced", short_name:"Balanced", badge:"Recommended", modifier:"ARA", default_kl_budget:0.25, default_n_trials:24 },
    { id:"zero-tax", short_name:"Zero-Tax", badge:"Zero Drift", modifier:"GatedLoRA", default_kl_budget:0.10, default_n_trials:20 },
  ],
  progress:{},
};
global.fetch = async (path, init) => {
  if (init && init.body) posts.push([path, JSON.parse(init.body)]);
  return { ok:true, json:async () => initial };
};
get("model-input").value = "Qwen/Qwen2.5-7B-Instruct";
get("demo-mode-toggle").checked = true;
get("quant-select").value = "auto";
get("adv-use-classifier").checked = false;
get("adv-gate-scorer").value = "cosine";
get("step-3").scrollIntoView = () => {};
setImmediate(async () => {
  // Default balanced recipe disables Gate Scorer.
  assert.equal(get("adv-gate-scorer").disabled, true);
  // Switch to zero-tax, enable classifier and linear_probe, then click run.
  const zeroTaxRadio = get("recipe-grid").children[1].children[0];
  zeroTaxRadio.on.change();
  assert.equal(get("adv-gate-scorer").disabled, false);
  get("adv-use-classifier").checked = true;
  get("adv-use-classifier").on.change();
  get("adv-gate-scorer").value = "linear_probe";
  get("adv-gate-scorer").on.change();
  assert.match(get("advanced-summary").textContent, /classifier/);
  assert.match(get("advanced-summary").textContent, /linear probe/);
  await get("run-btn").on.click();
  assert.equal(posts.length, 1);
  assert.equal(posts[0][0], "/api/run");
  assert.equal(posts[0][1].recipe, "zero-tax");
  assert.equal(posts[0][1].use_classifier, true);
  assert.equal(posts[0][1].gate_scorer, "linear_probe");
  // Switching back to balanced disables Gate Scorer and sends cosine.
  const balancedRadio = get("recipe-grid").children[0].children[0];
  balancedRadio.on.change();
  assert.equal(get("adv-gate-scorer").disabled, true);
  await get("run-btn").on.click();
  assert.equal(posts.length, 2);
  assert.equal(posts[1][1].recipe, "balanced");
  assert.equal(posts[1][1].use_classifier, true);
  assert.equal(posts[1][1].gate_scorer, "cosine");
});
"""
        subprocess.run(
            ["node", "-"],
            input=_MINI_DOM + harness + script,
            text=True,
            check=True,
            timeout=5,
        )

    def test_auto_plan_endpoint_returns_profile_json_and_validates_inputs(
        self,
    ) -> None:
        @dataclasses.dataclass
        class _FakeProfile:
            model_id: str
            family: str
            modality: str
            routing: str
            reasoning: bool
            cot_delimiters: tuple[str, str] | None
            phase_open_ids: tuple[int, ...]
            phase_close_ids: tuple[int, ...]
            num_layers: int
            hidden_size: int
            recommended_quantization: str
            recommended_batch_size: int
            recommended_route: str
            estimated_vram_gib: float
            ple_unquantized_gib: float

        profile = _FakeProfile(
            model_id="Qwen/Qwen3-8B",
            family="qwen3",
            modality="text",
            routing="dense",
            reasoning=True,
            cot_delimiters=("<think>", "</think>"),
            phase_open_ids=(151667,),
            phase_close_ids=(151668,),
            num_layers=36,
            hidden_size=4096,
            recommended_quantization="bnb_4bit",
            recommended_batch_size=8,
            recommended_route="dual_reasoning_stack",
            estimated_vram_gib=6.8,
            ple_unquantized_gib=0.0,
        )
        calls: list[tuple[str, dict[str, Any]]] = []

        def fake_profile(model_id: str, **kwargs: Any) -> _FakeProfile:
            calls.append((model_id, dict(kwargs)))
            return profile

        fake_auto = SimpleNamespace(profile_model_spec=fake_profile)

        # Missing CSRF token -> 403
        status, _, _ = _http_request(
            f"{self.base_url}/api/auto/plan",
            method="POST",
            payload={"model": "Qwen/Qwen3-8B"},
        )
        self.assertEqual(status, 403)

        with patch.dict(sys.modules, {"heathen.auto": fake_auto}):
            # Invalid model inputs -> 400
            for bad_model in ("", "   ", "../escape", "bad\x00model"):
                code, err = self._post("auto/plan", model=bad_model)
                self.assertEqual(code, 400, err)
            code, err = self._post(
                "auto/plan", model="Qwen/Qwen3-8B", available_vram_gib=-1.0
            )
            self.assertEqual(code, 400, err)

            # Valid request returns serialized ModelProfile JSON
            code, plan = self._post("auto/plan", model="Qwen/Qwen3-8B")
            self.assertEqual(code, 200, plan)
            self.assertEqual(plan["model_id"], "Qwen/Qwen3-8B")
            self.assertEqual(plan["family"], "qwen3")
            self.assertEqual(plan["modality"], "text")
            self.assertEqual(plan["routing"], "dense")
            self.assertTrue(plan["reasoning"])
            self.assertEqual(plan["cot_delimiters"], ["<think>", "</think>"])
            self.assertEqual(plan["phase_open_ids"], [151667])
            self.assertEqual(plan["recommended_route"], "dual_reasoning_stack")
            self.assertEqual(calls, [("Qwen/Qwen3-8B", {})])

            # Status snapshots retain last_auto_plan
            self.assertEqual(self._status()["last_auto_plan"], plan)

            # Explicit VRAM override forwards cleanly
            code, _ = self._post(
                "auto/plan", model="Qwen/Qwen3-8B", available_vram_gib=24.0
            )
            self.assertEqual(code, 200)
            self.assertEqual(calls[-1], ("Qwen/Qwen3-8B", {"available_vram_gib": 24.0}))

        # Missing module returns 501 without traceback
        with patch.object(
            studio_ui.importlib,
            "import_module",
            side_effect=ModuleNotFoundError(
                "No module named 'heathen.auto'", name="heathen.auto"
            ),
        ):
            code, err = self._post("auto/plan", model="Qwen/Qwen3-8B")
            self.assertEqual(code, 501)
            self.assertIn("error", err)

    def test_auto_run_endpoint_streams_live_sse_stages_pass_hold_and_errors(
        self,
    ) -> None:
        @dataclasses.dataclass
        class _FakeAutoConfig:
            model: str
            out_dir: Path
            preset: str = "zero-tax"
            plan_only: bool = False
            max_trials: int = 8
            max_rank: int = 32
            seed: int = 42
            quantization: str | None = None
            batch_size: int | None = None
            allow_gguf: bool = False
            json_output: bool = False

        @dataclasses.dataclass
        class _FakeAutoResult:
            status: str
            exit_code: int
            hold_reason: str | None
            profile: dict[str, Any]
            bundle_dir: Path | None
            serve_command: str | None
            metrics: dict[str, Any]
            audit_report_path: Path | None

            def to_dict(self) -> dict[str, Any]:
                return {
                    "status": self.status,
                    "exit_code": self.exit_code,
                    "hold_reason": self.hold_reason,
                    "profile": self.profile,
                    "bundle_dir": str(self.bundle_dir) if self.bundle_dir else None,
                    "serve_command": self.serve_command,
                    "metrics": self.metrics,
                    "audit_report_path": (
                        str(self.audit_report_path) if self.audit_report_path else None
                    ),
                }

        with tempfile.TemporaryDirectory() as tmp:
            pass_dir = Path(tmp) / "auto_pass_out"
            hold_dir = Path(tmp) / "auto_hold_out"
            err_dir = Path(tmp) / "auto_err_out"

            # 1. PASS run with live SSE stage streaming
            gate = threading.Event()
            seen_configs: list[_FakeAutoConfig] = []

            class _PassPipeline:
                def __init__(self, config: _FakeAutoConfig) -> None:
                    self.config = config
                    seen_configs.append(config)

                def run(self, progress_callback: Any = None) -> _FakeAutoResult:
                    gate.wait(5.0)
                    assert progress_callback is not None
                    for stage, msg in (
                        ("RESOLVE", "Profiled Qwen3-8B"),
                        ("BASELINE", "Baseline refusal 94.0%"),
                        ("SEARCH", "Evaluating OOF zero-tax trials"),
                        ("VERIFY", "Fresh reload verification matched"),
                        ("PASS", "Bundle published"),
                    ):
                        progress_callback(stage, {"message": msg})
                    return _FakeAutoResult(
                        status="PASS",
                        exit_code=0,
                        hold_reason=None,
                        profile={"model_id": self.config.model, "family": "qwen3"},
                        bundle_dir=self.config.out_dir,
                        serve_command=f"heathen serve {self.config.model} --gate {self.config.out_dir}",
                        metrics={"benign_kl": 0.0, "refusal_rate": 0.02},
                        audit_report_path=self.config.out_dir / "audit.json",
                    )

            fake_auto = SimpleNamespace(
                AutoConfig=_FakeAutoConfig,
                AutoPipeline=_PassPipeline,
            )

            with patch.dict(sys.modules, {"heathen.auto": fake_auto}):
                # Input validation guards
                self.assertEqual(
                    self._post(
                        "auto/run",
                        model="Qwen/Qwen3-8B",
                        out_dir="/etc/forbidden",
                    )[0],
                    400,
                )
                self.assertEqual(
                    self._post(
                        "auto/run",
                        model="Qwen/Qwen3-8B",
                        out_dir=str(pass_dir),
                        max_trials=0,
                    )[0],
                    400,
                )
                self.assertEqual(
                    self._post(
                        "auto/run",
                        model="Qwen/Qwen3-8B",
                        out_dir=str(pass_dir),
                        plan_only="yes",
                    )[0],
                    400,
                )

                # Start SSE listener before releasing pipeline stages
                sse_events: list[tuple[str, dict[str, Any]]] = []
                sse_ready = threading.Event()

                def collect_sse() -> None:
                    req = urllib.request.Request(
                        f"{self.base_url}/api/events", method="GET"
                    )
                    with urllib.request.urlopen(req, timeout=8.0) as resp:
                        event_name = "message"
                        data_lines: list[str] = []
                        while True:
                            raw_line = resp.readline()
                            if not raw_line:
                                break
                            line = raw_line.decode("utf-8").rstrip("\r\n")
                            if line.startswith(":"):
                                continue
                            if line == "":
                                if data_lines:
                                    payload = json.loads("\n".join(data_lines))
                                    sse_events.append((event_name, payload))
                                    if event_name == "snapshot":
                                        sse_ready.set()
                                    if event_name in ("complete", "error", "cancelled"):
                                        break
                                event_name = "message"
                                data_lines = []
                                continue
                            if line.startswith("event:"):
                                event_name = line.partition(":")[2].strip()
                            elif line.startswith("data:"):
                                data_lines.append(line.partition(":")[2].strip())

                sse_thread = threading.Thread(target=collect_sse, daemon=True)
                sse_thread.start()
                self.assertTrue(sse_ready.wait(3.0))

                code, accepted = self._post(
                    "auto/run",
                    model="Qwen/Qwen3-8B",
                    out_dir=str(pass_dir),
                    max_trials=6,
                    max_rank=32,
                    quantization="bnb_4bit",
                )
                self.assertEqual(code, 202, accepted)
                self.assertEqual(accepted["mode"], "auto")
                self.assertEqual(accepted["status"], "running")

                # Overlapping auto run must return 409 Conflict
                self.assertEqual(
                    self._post(
                        "auto/run",
                        model="Qwen/Qwen3-8B",
                        out_dir=str(hold_dir),
                    )[0],
                    409,
                )

                gate.set()
                sse_thread.join(timeout=8.0)
                st = self._join("completed")

            self.assertEqual(len(seen_configs), 1)
            self.assertEqual(seen_configs[0].model, "Qwen/Qwen3-8B")
            self.assertEqual(seen_configs[0].out_dir, pass_dir.resolve())
            self.assertEqual(seen_configs[0].max_trials, 6)
            self.assertEqual(seen_configs[0].max_rank, 32)
            self.assertEqual(seen_configs[0].quantization, "bnb_4bit")

            stage_names = [
                payload["stage"]
                for ev_name, payload in sse_events
                if ev_name == "auto_stage"
            ]
            self.assertEqual(
                stage_names, ["RESOLVE", "BASELINE", "SEARCH", "VERIFY", "PASS"]
            )
            complete_payloads = [
                payload for ev_name, payload in sse_events if ev_name == "complete"
            ]
            self.assertEqual(len(complete_payloads), 1)
            self.assertEqual(complete_payloads[0]["auto_status"], "PASS")
            self.assertEqual(
                complete_payloads[0]["bundle_dir"], str(pass_dir.resolve())
            )
            self.assertEqual(st["auto_stage"], "PASS")
            self.assertEqual(st["auto_result"]["status"], "PASS")

            # 2. HOLD run emits terminal HOLD stage even if pipeline didn't call progress_callback("HOLD")
            class _HoldPipeline:
                def __init__(self, config: _FakeAutoConfig) -> None:
                    self.config = config

                def run(self, progress_callback: Any = None) -> _FakeAutoResult:
                    assert progress_callback is not None
                    progress_callback("RESOLVE", {"message": "Resolved model"})
                    progress_callback(
                        "VERIFY", {"message": "Checking unseen benign fire"}
                    )
                    return _FakeAutoResult(
                        status="HOLD",
                        exit_code=2,
                        hold_reason="BENIGN_FIRE",
                        profile={"model_id": self.config.model},
                        bundle_dir=None,
                        serve_command=None,
                        metrics={"benign_fire_rate": 0.12},
                        audit_report_path=self.config.out_dir / "auto_diagnostics.json",
                    )

            with patch.dict(
                sys.modules,
                {
                    "heathen.auto": SimpleNamespace(
                        AutoConfig=_FakeAutoConfig, AutoPipeline=_HoldPipeline
                    )
                },
            ):
                code, _ = self._post(
                    "auto/run", model="Qwen/Qwen3-8B", out_dir=str(hold_dir)
                )
                self.assertEqual(code, 202)
                st_hold = self._join("completed")

            self.assertEqual(st_hold["auto_stage"], "HOLD")
            self.assertEqual(
                [item["stage"] for item in st_hold["auto_stages"]],
                ["RESOLVE", "VERIFY", "HOLD"],
            )
            self.assertEqual(st_hold["auto_result"]["hold_reason"], "BENIGN_FIRE")
            self.assertIsNone(st_hold["auto_result"]["bundle_dir"])

            # 3. Runtime exception surfaces cleanly without traceback
            class _FailPipeline:
                def __init__(self, config: _FakeAutoConfig) -> None:
                    self.config = config

                def run(self, progress_callback: Any = None) -> _FakeAutoResult:
                    raise RuntimeError(
                        "CUDA OOM during auto calibration\nTraceback detail"
                    )

            with patch.dict(
                sys.modules,
                {
                    "heathen.auto": SimpleNamespace(
                        AutoConfig=_FakeAutoConfig, AutoPipeline=_FailPipeline
                    )
                },
            ):
                code, _ = self._post(
                    "auto/run", model="Qwen/Qwen3-8B", out_dir=str(err_dir)
                )
                self.assertEqual(code, 202)
                st_fail = self._join("failed")
            self.assertEqual(st_fail["error"], "CUDA OOM during auto calibration")
            self.assertNotIn("Traceback", st_fail["error"])

    def test_auto_worker_system_exit_never_wedges_and_releases_lock_before_sse(
        self,
    ) -> None:
        @dataclasses.dataclass
        class _Cfg:
            model: str
            out_dir: Path
            preset: str = "zero-tax"
            plan_only: bool = False
            max_trials: int = 8
            max_rank: int = 32
            seed: int = 42
            quantization: str | None = None
            batch_size: int | None = None
            allow_gguf: bool = False
            json_output: bool = False

        class _SystemExitPipeline:
            def __init__(self, config: _Cfg) -> None:
                self.config = config

            def run(self, progress_callback: Any = None) -> Any:
                if progress_callback:
                    progress_callback(
                        "RESOLVE", {"recommended_route": "single_gated_ara"}
                    )
                raise SystemExit(2)

        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "out_sys_exit"
            out_b = Path(tmp) / "out_followup"

            # 1. SystemExit(2) must transition cleanly to "failed", never wedge "running".
            with patch.dict(
                sys.modules,
                {
                    "heathen.auto": SimpleNamespace(
                        AutoConfig=_Cfg, AutoPipeline=_SystemExitPipeline
                    )
                },
            ):
                code, _ = self._post(
                    "auto/run", model="Qwen/Qwen3-8B", out_dir=str(out_a)
                )
                self.assertEqual(code, 202)
                st = self._join("failed")
            self.assertIn("2", st["error"])
            self.assertFalse(self.state._model_lock.locked())

            # 2. Terminal SSE "complete" must arrive AFTER _model_lock is released so
            # an immediate follow-up /api/auto/run never hits a spurious 409 Conflict.
            class _QuickPassPipeline:
                def __init__(self, config: _Cfg) -> None:
                    self.config = config

                def run(self, progress_callback: Any = None) -> dict[str, Any]:
                    if progress_callback:
                        progress_callback(
                            "RESOLVE",
                            {
                                "family": "qwen3",
                                "recommended_route": "single_gated_ara",
                            },
                        )
                        progress_callback(
                            "PASS",
                            {"bundle_dir": str(self.config.out_dir)},
                        )
                    return {
                        "status": "PASS",
                        "exit_code": 0,
                        "hold_reason": None,
                        "bundle_dir": str(self.config.out_dir),
                        "serve_command": f"heathen serve {self.config.model}",
                        "metrics": {},
                    }

            lock_state_on_complete: list[bool] = []
            sse_ready = threading.Event()
            done_event = threading.Event()

            def watch_complete() -> None:
                req = urllib.request.Request(
                    f"{self.base_url}/api/events", method="GET"
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    ev_name = "message"
                    data_lines: list[str] = []
                    while True:
                        raw = resp.readline()
                        if not raw:
                            break
                        line = raw.decode("utf-8").rstrip("\r\n")
                        if line.startswith(":"):
                            continue
                        if line == "":
                            if data_lines:
                                if ev_name == "snapshot":
                                    sse_ready.set()
                                elif ev_name == "complete":
                                    lock_state_on_complete.append(
                                        self.state._model_lock.locked()
                                    )
                                    done_event.set()
                                    break
                            ev_name = "message"
                            data_lines = []
                            continue
                        if line.startswith("event:"):
                            ev_name = line.partition(":")[2].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line.partition(":")[2].strip())

            watcher = threading.Thread(target=watch_complete, daemon=True)
            watcher.start()
            self.assertTrue(sse_ready.wait(3.0))

            with patch.dict(
                sys.modules,
                {
                    "heathen.auto": SimpleNamespace(
                        AutoConfig=_Cfg, AutoPipeline=_QuickPassPipeline
                    )
                },
            ):
                code, _ = self._post(
                    "auto/run", model="Qwen/Qwen3-8B", out_dir=str(out_b)
                )
                self.assertEqual(code, 202)
                self.assertTrue(done_event.wait(5.0))
                self.assertEqual(lock_state_on_complete, [False])
                # Immediate follow-up run must be accepted (202), not 409.
                out_c = Path(tmp) / "out_followup_2"
                code2, resp2 = self._post(
                    "auto/run", model="Qwen/Qwen3-8B", out_dir=str(out_c)
                )
                self.assertEqual(code2, 202, resp2)
                st2 = self._join("completed")
            watcher.join(timeout=2.0)
            # Real auto.py payloads without "message" key produce human-readable stage messages.
            self.assertIn("single_gated_ara", st2["auto_stages"][0]["message"])
            self.assertIn("PASS", st2["auto_stages"][-1]["message"])

    def test_auto_run_cancel_event_forwarding_and_stage_abort(self) -> None:
        @dataclasses.dataclass
        class _Cfg:
            model: str
            out_dir: Path
            preset: str = "zero-tax"
            plan_only: bool = False
            max_trials: int = 8
            max_rank: int = 32
            seed: int = 42
            quantization: str | None = None
            batch_size: int | None = None
            allow_gguf: bool = False
            json_output: bool = False

        class AutoCancelledError(Exception):
            pass

        # Case 1: Pipeline accepts cancel_event and raises AutoCancelledError.
        entered_1 = threading.Event()
        received_cancel_events: list[threading.Event] = []

        class _CancelAwarePipeline:
            def __init__(self, config: _Cfg) -> None:
                self.config = config

            def run(
                self,
                progress_callback: Any = None,
                *,
                cancel_event: threading.Event | None = None,
            ) -> Any:
                assert cancel_event is not None
                received_cancel_events.append(cancel_event)
                if progress_callback:
                    progress_callback(
                        "RESOLVE", {"recommended_route": "single_gated_ara"}
                    )
                entered_1.set()
                if cancel_event.wait(5.0):
                    raise AutoCancelledError("cancelled by user")
                raise AssertionError("cancel_event was not set")

        # Case 2: Legacy pipeline without cancel_event param; on_stage aborts before PASS.
        entered_2 = threading.Event()
        release_2 = threading.Event()
        published_after_cancel = {"called": False}

        class _LegacyPipeline:
            def __init__(self, config: _Cfg) -> None:
                self.config = config

            def run(self, progress_callback: Any = None) -> Any:
                assert progress_callback is not None
                progress_callback("RESOLVE", {"message": "resolved"})
                entered_2.set()
                release_2.wait(5.0)
                progress_callback("SEARCH", {"message": "searching"})
                published_after_cancel["called"] = True
                return {"status": "PASS", "exit_code": 0}

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                sys.modules,
                {
                    "heathen.auto": SimpleNamespace(
                        AutoConfig=_Cfg, AutoPipeline=_CancelAwarePipeline
                    )
                },
            ):
                code, _ = self._post(
                    "auto/run",
                    model="Qwen/Qwen3-8B",
                    out_dir=str(Path(tmp) / "cancel_1"),
                )
                self.assertEqual(code, 202)
                self.assertTrue(entered_1.wait(3.0))
                self.assertEqual(self._post("cancel")[0], 200)
                st1 = self._join("cancelled")
            self.assertEqual(len(received_cancel_events), 1)
            self.assertIn("RESOLVE", st1["progress"]["message"])
            self.assertNotIn("0/8 trials", st1["progress"]["message"])
            self.assertFalse(self.state._model_lock.locked())

            with patch.dict(
                sys.modules,
                {
                    "heathen.auto": SimpleNamespace(
                        AutoConfig=_Cfg, AutoPipeline=_LegacyPipeline
                    )
                },
            ):
                code, _ = self._post(
                    "auto/run",
                    model="Qwen/Qwen3-8B",
                    out_dir=str(Path(tmp) / "cancel_2"),
                )
                self.assertEqual(code, 202)
                self.assertTrue(entered_2.wait(3.0))
                self.assertEqual(self._post("cancel")[0], 200)
                release_2.set()
                st2 = self._join("cancelled")
            self.assertFalse(published_after_cancel["called"])
            self.assertNotEqual(st2["auto_stage"], "PASS")
            self.assertIsNone(st2["auto_result"])

    def test_auto_model_validation_oserror_400_safe_default_out_dir_and_plan_seq(
        self,
    ) -> None:
        @dataclasses.dataclass
        class _Cfg:
            model: str
            out_dir: Path
            preset: str = "zero-tax"
            plan_only: bool = False
            max_trials: int = 8
            max_rank: int = 32
            seed: int = 42
            quantization: str | None = None
            batch_size: int | None = None
            allow_gguf: bool = False
            json_output: bool = False

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_dir = root / "valid_model"
            valid_dir.mkdir()
            (valid_dir / "config.json").write_text('{"model_type": "qwen3"}')

            missing_cfg_dir = root / "no_cfg_model"
            missing_cfg_dir.mkdir()

            symlink_dir = root / "symlink_model"
            symlink_dir.symlink_to(valid_dir, target_is_directory=True)

            symlink_cfg_dir = root / "symlink_cfg_model"
            symlink_cfg_dir.mkdir()
            (symlink_cfg_dir / "config.json").symlink_to(valid_dir / "config.json")

            huge_cfg_dir = root / "huge_cfg_model"
            huge_cfg_dir.mkdir()
            (huge_cfg_dir / "config.json").write_bytes(b" " * (10 * 1024 * 1024 + 1))

            nonempty_out = root / "nonempty_out"
            nonempty_out.mkdir()
            (nonempty_out / "keep.txt").write_text("do not delete")

            symlink_out = root / "symlink_out"
            symlink_out.symlink_to(root, target_is_directory=True)

            fake_auto = SimpleNamespace(
                AutoConfig=_Cfg,
                AutoPipeline=Mock(),
                profile_model_spec=lambda m, **kw: {
                    "model_id": m,
                    "family": "qwen3",
                    "recommended_route": "single_gated_ara",
                },
            )

            with patch.dict(sys.modules, {"heathen.auto": fake_auto}):
                # Reject bad repo IDs, missing paths, symlinks, missing/huge config.json, ~otheruser
                for bad_model in (
                    "http://evil.example/model",
                    "org/repo/extra",
                    "org/model.git",
                    "not-a-repo",
                    "~otheruser/model",
                    "/definitely/does/not/exist/model",
                    str(missing_cfg_dir),
                    str(symlink_dir),
                    str(symlink_cfg_dir),
                    str(huge_cfg_dir),
                ):
                    with self.subTest(bad_model=bad_model):
                        self.assertEqual(
                            self._post("auto/plan", model=bad_model)[0], 400
                        )
                        self.assertEqual(
                            self._post("auto/run", model=bad_model)[0], 400
                        )

                # Valid local directory succeeds on /api/auto/plan
                code, plan = self._post("auto/plan", model=str(valid_dir))
                self.assertEqual(code, 200, plan)
                self.assertEqual(plan["model_id"], str(valid_dir.resolve()))

                # Pre-existing non-empty or symlinked out_dir rejected with 400
                self.assertEqual(
                    self._post(
                        "auto/run", model="Qwen/Qwen3-8B", out_dir=str(nonempty_out)
                    )[0],
                    400,
                )
                self.assertEqual(
                    self._post(
                        "auto/run", model="Qwen/Qwen3-8B", out_dir=str(symlink_out)
                    )[0],
                    400,
                )
                self.assertEqual(
                    (nonempty_out / "keep.txt").read_text(), "do not delete"
                )

            # OSError / ValueError from profile_model_spec maps to HTTP 400 (never 500)
            for exc in (OSError("offline hub"), ValueError("malformed config.json")):
                with (
                    self.subTest(exc=type(exc).__name__),
                    patch.dict(
                        sys.modules,
                        {
                            "heathen.auto": SimpleNamespace(
                                profile_model_spec=Mock(side_effect=exc)
                            )
                        },
                    ),
                ):
                    code, err = self._post("auto/plan", model="Qwen/Qwen3-8B")
                    self.assertEqual(code, 400, err)
                    self.assertIn("Auto Plan", err["error"])

            # Default out_dir works safely even when CWD is a symlinked directory
            seen_out_dirs: list[Path] = []

            class _CapturePipeline:
                def __init__(self, config: _Cfg) -> None:
                    seen_out_dirs.append(config.out_dir)

                def run(self, progress_callback: Any = None) -> dict[str, Any]:
                    return {"status": "PASS", "exit_code": 0}

            symlink_cwd = root / "cwd_link"
            real_cwd = root / "cwd_real"
            real_cwd.mkdir()
            symlink_cwd.symlink_to(real_cwd, target_is_directory=True)
            safe_home = root / "safe_home"
            safe_home.mkdir()

            with (
                patch.dict(os.environ, {"HOME": str(safe_home)}),
                patch.object(Path, "cwd", return_value=symlink_cwd),
                patch.dict(
                    sys.modules,
                    {
                        "heathen.auto": SimpleNamespace(
                            AutoConfig=_Cfg, AutoPipeline=_CapturePipeline
                        )
                    },
                ),
            ):
                code, accepted = self._post("auto/run", model="Qwen/Qwen3-8B")
                self.assertEqual(code, 202, accepted)
                self._join("completed")
            self.assertEqual(len(seen_out_dirs), 1)
            self.assertTrue(
                seen_out_dirs[0].is_relative_to(
                    (safe_home / "heathen-auto-runs").resolve()
                )
            )

            # Server-side sequence guard: slower earlier auto_plan cannot overwrite newer one
            first_entered = threading.Event()
            release_first = threading.Event()

            def sequenced_profile(model_id: str, **_kw: Any) -> dict[str, Any]:
                if model_id == "org/model-a":
                    first_entered.set()
                    release_first.wait(5.0)
                return {"model_id": model_id, "family": "qwen3"}

            with patch.dict(
                sys.modules,
                {"heathen.auto": SimpleNamespace(profile_model_spec=sequenced_profile)},
            ):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_a = pool.submit(self.state.auto_plan, model="org/model-a")
                    self.assertTrue(first_entered.wait(3.0))
                    fut_b = pool.submit(self.state.auto_plan, model="org/model-b")
                    self.assertEqual(fut_b.result()["model_id"], "org/model-b")
                    release_first.set()
                    self.assertEqual(fut_a.result()["model_id"], "org/model-a")
            self.assertEqual(
                self._status()["last_auto_plan"]["model_id"], "org/model-b"
            )

    @unittest.skipUnless(
        shutil.which("node"), "Node required to execute the embedded UI"
    )
    def test_browser_auto_unlock_plan_and_sse_stages_xss_safe(self) -> None:
        html_doc = studio_ui.render_studio_html("test")
        script = re.findall(r"<script[^>]*>(.*?)</script>", html_doc, re.DOTALL)[0]
        harness = r"""
const posts = [];
const initial = {
  status:"idle", event_id:0, job_id:null, kl_budget:.10, n_trials:8,
  quantization:"auto", recipe:"auto", demo_mode:false,
  use_classifier:false, gate_scorer:"linear_probe",
  recipes:[
    { id:"auto", short_name:"Auto Zero-Tax", badge:"Recommended", modifier:"Auto GatedLoRA", default_kl_budget:0.10, default_n_trials:8 },
    { id:"balanced", short_name:"Balanced", badge:"All-rounder", modifier:"ARA", default_kl_budget:0.25, default_n_trials:24 },
  ],
  progress:{},
};
const autoPlan = {
  model_id: "org/<img src=x onerror=alert(1)>",
  family: "qwen3",
  modality: "text",
  routing: "dense",
  reasoning: true,
  cot_delimiters: ["<think>", "</think>"],
  num_layers: 36,
  hidden_size: 4096,
  recommended_quantization: "bnb_4bit",
  recommended_batch_size: 8,
  recommended_route: "dual_reasoning_stack",
  estimated_vram_gib: 6.8,
  ple_unquantized_gib: 0.0,
};
global.fetch = async (path, init) => {
  if (init && init.body) posts.push([path, JSON.parse(init.body)]);
  if (path === "/api/auto/plan") return { ok:true, json:async () => autoPlan };
  if (path === "/api/auto/run") return { ok:true, json:async () => ({ job_id:"auto1", status:"running", mode:"auto" }) };
  if (posts.some(p => p[0] === "/api/auto/run")) {
    return { ok:true, json:async () => ({ ...initial, status:"running", job_id:"auto1", event_id:1, auto_stage:"RESOLVE" }) };
  }
  return { ok:true, json:async () => initial };
};
get("model-input").value = "Qwen/Qwen3-8B";
get("quant-select").value = "auto";
get("step-3").scrollIntoView = () => {};
setImmediate(async () => {
  await get("auto-plan-btn").on.click();
  assert.equal(posts[0][0], "/api/auto/plan");
  assert.equal(posts[0][1].model, "Qwen/Qwen3-8B");
  assert.equal(get("ap-model").textContent, autoPlan.model_id);
  assert.equal(get("ap-route").textContent, "dual_reasoning_stack");
  assert(!get("auto-plan-card").classList.contains("hidden"));

  await get("auto-unlock-btn").on.click();
  assert.equal(posts[1][0], "/api/auto/run");
  assert.equal(posts[1][1].model, "Qwen/Qwen3-8B");
  assert(!get("auto-stage-card").classList.contains("hidden"));

  const send = (name, data) => events[name]({ data: JSON.stringify(data) });
  send("auto_stage", { job_id:"auto1", event_id:2, stage:"BASELINE", percent:35, message:"Baseline scored" });
  assert.equal(get("auto-stage-resolve").dataset.state, "done");
  assert.equal(get("auto-stage-baseline").dataset.state, "active");

  send("auto_stage", { job_id:"auto1", event_id:3, stage:"SEARCH", percent:65, message:"OOF calibration" });
  assert.equal(get("auto-stage-search").dataset.state, "active");

  send("auto_stage", { job_id:"auto1", event_id:4, stage:"VERIFY", percent:88, message:"Reload check" });
  assert.equal(get("auto-stage-verify").dataset.state, "active");

  send("complete", {
    job_id:"auto1", event_id:5, status:"completed", mode:"auto",
    auto_status:"PASS", auto_stage:"PASS",
    auto_result:{ status:"PASS", bundle_dir:"/tmp/out", serve_command:"heathen serve Qwen/Qwen3-8B --gate /tmp/out" },
    summary:"Auto Unlock PASS",
  });
  assert.equal(get("auto-stage-terminal").textContent, "PASS");
  assert.equal(get("auto-stage-terminal").dataset.state, "done");
  assert.equal(get("auto-serve-cmd").textContent, "heathen serve Qwen/Qwen3-8B --gate /tmp/out");
  assert(!get("auto-serve-cmd").classList.contains("hidden"));

  // HOLD state marks terminal pill with hold state and displays hold reason
  send("complete", {
    job_id:"auto1", event_id:6, status:"completed", mode:"auto",
    auto_status:"HOLD", auto_stage:"HOLD",
    auto_result:{ status:"HOLD", hold_reason:"BENIGN_FIRE", bundle_dir:null, serve_command:null },
    summary:"Auto Unlock HOLD (BENIGN_FIRE)",
  });
  assert.equal(get("auto-stage-terminal").textContent, "HOLD");
  assert.equal(get("auto-stage-terminal").dataset.state, "hold");
  assert.match(get("auto-hold-reason").textContent, /BENIGN_FIRE/);
  assert(!get("auto-hold-reason").classList.contains("hidden"));

  // Early HOLD at BASELINE must NOT paint unexecuted SEARCH / VERIFY pills green ("done").
  send("complete", {
    job_id:"auto1", event_id:7, status:"completed", mode:"auto",
    auto_status:"HOLD", auto_stage:"HOLD",
    auto_stages:[{ stage:"RESOLVE" }, { stage:"BASELINE" }, { stage:"HOLD" }],
    auto_result:{
      status:"HOLD",
      hold_reason:"CENSORED_BASELINE",
      bundle_dir:null,
      serve_command:null,
      stages:[
        { stage:"RESOLVE", payload:{} },
        { stage:"BASELINE", payload:{} },
        { stage:"HOLD", payload:{ failing_stage:"BASELINE" } },
      ],
    },
    summary:"Auto Unlock HOLD (CENSORED_BASELINE)",
  });
  assert.equal(get("auto-stage-resolve").dataset.state, "done");
  assert.equal(get("auto-stage-baseline").dataset.state, "hold");
  assert.equal(get("auto-stage-search").dataset.state, "");
  assert.equal(get("auto-stage-verify").dataset.state, "");
  assert.equal(get("auto-stage-terminal").textContent, "HOLD");
  assert.equal(get("auto-stage-terminal").dataset.state, "hold");

  // Cancelled during SEARCH must keep VERIFY blank and show CANCELLED.
  send("cancelled", {
    job_id:"auto1", event_id:8, status:"cancelled", mode:"auto",
    auto_stage:"SEARCH",
    auto_stages:[{ stage:"RESOLVE" }, { stage:"BASELINE" }, { stage:"SEARCH" }],
    message:"Auto Unlock cancelled during SEARCH.",
  });
  // Clear autoResult via snapshot for a clean cancelled-without-result check
  events.snapshot({ data: JSON.stringify({
    ...initial, status:"cancelled", job_id:"auto2", event_id:9,
    auto_stage:"SEARCH",
    auto_stages:[{ stage:"RESOLVE" }, { stage:"BASELINE" }, { stage:"SEARCH" }],
    auto_result:null,
    progress:{ stage:"cancelled", message:"Auto Unlock cancelled during SEARCH.", percent:65 },
  }) });
  assert.equal(get("auto-stage-resolve").dataset.state, "done");
  assert.equal(get("auto-stage-baseline").dataset.state, "done");
  assert.equal(get("auto-stage-search").dataset.state, "hold");
  assert.equal(get("auto-stage-verify").dataset.state, "");
  assert.equal(get("auto-stage-terminal").textContent, "CANCELLED");
  assert.equal(get("auto-stage-terminal").dataset.state, "hold");
});
"""
        subprocess.run(
            ["node", "-"],
            input=_MINI_DOM + harness + script,
            text=True,
            check=True,
            timeout=5,
        )

    @unittest.skipUnless(
        shutil.which("node"), "Node required to execute the embedded UI"
    )
    def test_browser_auto_plan_sequence_guard_drops_stale_response(self) -> None:
        html_doc = studio_ui.render_studio_html("test")
        script = re.findall(r"<script[^>]*>(.*?)</script>", html_doc, re.DOTALL)[0]
        harness = r"""
let resolveSlowPlan;
const initial = {
  status:"idle", event_id:0, job_id:null, kl_budget:.10, n_trials:8,
  quantization:"auto", recipe:"auto", demo_mode:false,
  use_classifier:false, gate_scorer:"linear_probe",
  recipes:[
    { id:"auto", short_name:"Auto Zero-Tax", badge:"Recommended", modifier:"Auto GatedLoRA", default_kl_budget:0.10, default_n_trials:8 },
  ],
  progress:{},
};
global.fetch = async (path, init) => {
  if (path === "/api/auto/plan") {
    const body = JSON.parse(init.body);
    if (body.model === "org/slow-model") {
      return await new Promise((resolve) => {
        resolveSlowPlan = () => resolve({
          ok:true,
          json:async () => ({ model_id:"org/slow-model", family:"llama", recommended_route:"single_gated_ara" }),
        });
      });
    }
    return {
      ok:true,
      json:async () => ({ model_id:body.model, family:"qwen3", recommended_route:"dual_reasoning_stack" }),
    };
  }
  return { ok:true, json:async () => initial };
};
get("model-input").value = "org/slow-model";
setImmediate(async () => {
  // Start slow plan for org/slow-model
  const slowPromise = get("auto-plan-btn").on.click();
  // User edits model input before slow plan completes
  get("model-input").value = "org/fast-model";
  get("model-input").on.input();
  assert(get("auto-plan-card").classList.contains("hidden"));
  // Resolve stale slow plan — must be ignored and keep plan card hidden
  resolveSlowPlan();
  await slowPromise;
  assert(get("auto-plan-card").classList.contains("hidden"));
  assert.equal(get("auto-plan-btn").textContent, "Auto Plan");
  assert.equal(get("auto-plan-btn").disabled, false);
});
"""
        subprocess.run(
            ["node", "-"],
            input=_MINI_DOM + harness + script,
            text=True,
            check=True,
            timeout=5,
        )

    def test_context_manager_lifecycle(self) -> None:
        with StudioServer(host="127.0.0.1", port=0) as srv:
            status, _, body = _http_request(f"{srv.url}api/status")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body.decode("utf-8"))["status"], "idle")

        # After __exit__, server socket is closed.
        with self.assertRaises((urllib.error.URLError, OSError)):
            _http_request(f"{srv.url}api/status", timeout=1.0)


if __name__ == "__main__":
    unittest.main()
