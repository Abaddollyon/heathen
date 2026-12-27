# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""End-to-end HTTP, SSE, and security tests for the zero-dependency Heathen Web Studio."""

from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from heathen.config import ExportStrategy
from heathen.studio_ui import (
    STUDIO_RECIPES,
    StudioServer,
    StudioState,
    is_loopback_host,
    launch_studio,
    validate_export_dir,
)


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
            'id="chat-diff-btn"',
            'data-strategy="merge"',
            'data-strategy="streaming_merge"',
            'data-strategy="dora_adapter"',
            'data-strategy="gguf_lora"',
            'data-strategy="cvector"',
        ):
            self.assertIn(marker, html_text)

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

            trial_payloads = [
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
