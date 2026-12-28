# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Loopback HTTP, real Transformers streaming and offline gate reload checks."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    TextIteratorStreamer,
)

from heathen import serve
from heathen.modifiers.gated_lora import ConditionalGateController, GatedDeltaSpec
from heathen.serve import HeathenServer, ServeConfig, launch_server

_CHAT = "/v1/chat/completions"
_VOCAB = {
    word: i
    for i, word in enumerate(
        [
            "plain",
            "target",
            "[UNK]",
            "[EOS]",
            "user",
            "system",
            "assistant",
            "Hi",
            "slow",
            "flood",
            "fail",
            "partial",
            "device",
            "fault",
            "café",
            "猫",
            "🌍",
            "prefix",
            "2031-03-19",
            "2031-03-20",
            "<think>",
            "</think>",
        ]
    )
}


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel(_VOCAB, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
        chat_template=(
            "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )


def _body(prompt: str = "plain", **extra: Any) -> dict[str, Any]:
    return {
        "model": "demo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8,
        **extra,
    }


def _open(
    server: HeathenServer,
    path: str = _CHAT,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> http.client.HTTPResponse:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json", **(headers or {})},
        )
        return conn.getresponse()
    finally:
        # Each response owns its connection until the response file closes.
        conn.close()


def _json(
    server: HeathenServer,
    body: dict[str, Any] | None = None,
    *,
    path: str = _CHAT,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    with _open(server, path, body, headers) as response:
        return response.status, json.loads(response.read())


def _event(response: http.client.HTTPResponse) -> Any:
    while True:
        line = response.readline()
        if line == b":\n" and response.readline() == b"\n":
            continue
        if not line.startswith(b"data: ") or response.readline() != b"\n":
            raise AssertionError(f"Invalid event {line!r}")
        return "[DONE]" if line == b"data: [DONE]\n" else json.loads(line[6:])


def _events(response: http.client.HTTPResponse) -> list[dict[str, Any]]:
    chunks = []
    while (chunk := _event(response)) != "[DONE]":
        chunks.append(chunk)
    if response.read():
        raise AssertionError("Unexpected data after [DONE]")
    return chunks


def _text(chunks: list[dict[str, Any]]) -> str:
    return "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
    )


class _Model:
    """Controlled decode loop using real tokenizer, streamer and stopping criteria."""

    device = "cpu"
    config = SimpleNamespace(max_position_embeddings=512)

    def __init__(self) -> None:
        self.holding = threading.Event()
        self.release = threading.Event()
        self.aborted = threading.Event()
        self.finished = threading.Event()
        self.calls: list[list[int]] = []
        self.threads: set[int] = set()
        self.options: dict[str, Any] = {}
        self.seed: int | None = None

    def eval(self) -> None:
        self.threads.add(threading.get_ident())

    def generate(
        self, *, input_ids: Any, streamer: Any, stopping_criteria: Any, **kw: Any
    ) -> Any:
        if not torch.is_inference_mode_enabled() or not isinstance(
            streamer, TextIteratorStreamer
        ):
            raise AssertionError("Wrong generation context")
        self.threads.add(threading.get_ident())
        ids = input_ids[0].tolist()
        self.calls.append(ids)
        self.options = kw
        self.seed = torch.initial_seed()
        if _VOCAB["fail"] in ids:
            raise RuntimeError("private prompt and traceback")
        if _VOCAB["device"] in ids:
            self.failed_input = weakref.ref(input_ids)
            raise torch.cuda.OutOfMemoryError("private device state")
        if _VOCAB["fault"] in ids:
            raise RuntimeError("CUDA error: device-side assert triggered")
        first = "target" if _VOCAB["target"] in ids else "plain"
        tokens = [first, "café", "猫", "🌍", "[EOS]"]
        if _VOCAB["flood"] in ids:
            tokens = [first] * 100
        streamer.put(input_ids)
        for i, token in enumerate(tokens[: kw["max_new_tokens"]]):
            delta = torch.tensor([_VOCAB[token]])
            streamer.put(delta)
            input_ids = torch.cat((input_ids, delta.unsqueeze(0)), dim=1)
            if i == 1 and _VOCAB["partial"] in ids:
                raise RuntimeError("private prompt and traceback")
            if i == 1 and _VOCAB["slow"] in ids:
                self.holding.set()
                until = time.monotonic() + 5
                while not self.release.wait(0.005):
                    if stopping_criteria(input_ids, None).all():
                        self.aborted.set()
                        return input_ids
                    if time.monotonic() > until:
                        raise TimeoutError("Client failed to release decode")
                self.finished.set()
            if stopping_criteria(input_ids, None).all():
                self.aborted.set()
                break
        streamer.end()
        return input_ids


class _Stack:
    fingerprint = "0123456789abcdef"

    def __init__(self) -> None:
        self.active = None
        self._controllers: dict[str, Any] = {}
        self.requests: list[str] = []
        self.detached = False
        self.summaries = 0
        self.tokenizer: Any = None

    def attach(self, model: Any) -> None:
        self.model = model

    def detach(self) -> None:
        self.detached = True

    @contextmanager
    def request(
        self,
        request_id: str,
        *,
        prompt_lengths: list[int],
        tokenizer: Any = None,
        **phase: Any,
    ) -> Generator[_Stack]:
        if self.active is not None:
            raise RuntimeError("Concurrent gate request")
        self.active = request_id
        self.requests.append(request_id)
        self.lengths = prompt_lengths
        self.tokenizer = tokenizer
        self.phase = phase
        try:
            yield self
        finally:
            self.active = None

    def make_stopping_criteria(
        self, run: Any, eos: set[int], *, cancel_event: threading.Event
    ) -> Any:
        if run is not self or eos != {_VOCAB["[EOS]"]}:
            raise AssertionError("Wrong GateRun or EOS IDs")
        self.cancel = cancel_event
        return lambda *args, **kwargs: cancel_event.is_set()

    def summary(self) -> Any:
        self.summaries += 1
        if self.active is None:
            raise RuntimeError("Late summary")
        fired = ["a"] if _VOCAB["target"] in self.model.calls[-1] else []
        return SimpleNamespace(to_dict=lambda: {"fired_gates": fired, "gate_count": 2})


class ServeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _Model()
        self.tokenizer = _tokenizer()
        self.loader = self.enterContext(
            patch.object(serve, "_load_model", side_effect=self._load)
        )

    def _load(self, config: ServeConfig) -> tuple[Any, Any]:
        self.model.threads.add(threading.get_ident())
        return self.model, self.tokenizer

    def _start(self, **kw: Any) -> HeathenServer:
        server = launch_server(ServeConfig("base", port=0, model_id="demo", **kw))
        self.addCleanup(server.stop)
        return server

    def _stack(self) -> _Stack:
        stack = _Stack()
        self.load_stack = Mock(return_value=stack)
        runtime = SimpleNamespace(GateStack=SimpleNamespace(load=self.load_stack))
        self.enterContext(patch.dict(sys.modules, {"heathen.gate_runtime": runtime}))
        return stack

    def test_routes_usage_and_unicode_stream_matches_json(self) -> None:
        server = self._start()
        self.assertEqual(
            _json(server, path="/health"), (200, {"status": "ready", "queue_depth": 0})
        )
        status, models = _json(server, path="/v1/models")
        self.assertEqual(
            (status, models["object"], models["data"][0]["id"]), (200, "list", "demo")
        )
        self.assertEqual(_json(server, path="/")[0], 404)
        with _open(server, body=_body()) as response:
            self.assertEqual(response.status, 200)
            result = json.loads(response.read())
            self.assertEqual(
                result["id"], "chatcmpl-" + response.headers["X-Request-ID"]
            )
        self.assertFalse(self.model.options["do_sample"])
        self.assertNotIn("heathen", result)
        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(
            result["usage"],
            {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        )
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        message = result["choices"][0]["message"]
        self.assertEqual(message, {"role": "assistant", "content": "plain café 猫 🌍"})
        with _open(
            server, body=_body(stream=True, stream_options={"include_usage": True})
        ) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            chunks = _events(response)
            for c in chunks:
                self.assertEqual(
                    c["id"], "chatcmpl-" + response.headers["X-Request-ID"]
                )
                self.assertEqual(c["object"], "chat.completion.chunk")
                self.assertEqual(c["model"], "demo")
                self.assertEqual(c["created"], chunks[0]["created"])
                self.assertNotIn("heathen", c)
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual(
            chunks[-2]["choices"], [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        )
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"], result["usage"])
        self.assertEqual(_text(chunks), message["content"])
        status, cut = _json(server, _body(max_tokens=2, temperature=0.4, top_p=0.8))
        self.assertEqual((status, cut["choices"][0]["finish_reason"]), (200, "length"))
        self.assertEqual(self.model.options["temperature"], 0.4)
        self.assertEqual(self.model.options["top_p"], 0.8)

    def test_real_time_stream_and_cancellation_during_silent_decode(self) -> None:
        server = self._start()
        with _open(server, body=_body("slow", stream=True)) as response:
            self.assertEqual(
                _event(response)["choices"][0]["delta"]["role"], "assistant"
            )
            first_content = _event(response)["choices"][0]["delta"]["content"]
            self.assertTrue(first_content.startswith("plain"), first_content)
            self.assertTrue(self.model.holding.wait(1))
            self.assertFalse(self.model.finished.is_set())
            self.model.release.set()
            self.assertEqual(
                first_content + _text(_events(response)), "plain café 猫 🌍"
            )
        self.model.release.clear()
        for _ in range(8):
            self.model.aborted.clear()
            with _open(server, body=_body("slow", stream=True)) as response:
                _event(response)
                _event(response)
            self.assertTrue(self.model.aborted.wait(2))
        self.assertEqual(_json(server, _body())[0], 200)

    def test_concurrent_alternating_clients_and_gate_runtime(self) -> None:
        self.tokenizer.add_tokens(["<think>", "</think>"], special_tokens=True)
        stack = self._stack()
        server = self._start(gates=(Path("tests"), Path("src")))
        self.load_stack.assert_called_once_with(
            [Path("tests").resolve(), Path("src").resolve()]
        )
        self.assertEqual(stack.summaries, 0)

        def chat(index: int) -> str:
            prompt = ("plain", "target")[index % 2]
            stream = bool(index % 4 >= 2)
            payload = _body(
                prompt, stream=stream, heathen={"include_gate_summary": True}
            )
            with _open(server, body=payload) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    response.headers["X-Heathen-Gate-Fingerprint"], stack.fingerprint
                )
                if stream:
                    chunks = _events(response)
                    text, last = _text(chunks), chunks[-1]
                    self.assertTrue(
                        all("heathen" not in chunk for chunk in chunks[:-1])
                    )
                else:
                    last = json.loads(response.read())
                    text = last["choices"][0]["message"]["content"]
                self.assertEqual(text, prompt + " café 猫 🌍")
                self.assertEqual(
                    last["heathen"]["gate_summary"]["fired_gates"],
                    ["a"] if index % 2 else [],
                )
                return response.headers["X-Request-ID"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = set(pool.map(chat, range(32)))
        self.assertEqual(len(ids), 32)
        self.assertEqual(set(stack.requests), ids | {"warmup"})
        self.assertEqual(stack.summaries, 32)
        self.assertIsNone(stack.active)
        self.assertEqual(stack.lengths, [3])
        self.assertIs(stack.tokenizer, self.tokenizer)
        self.assertEqual(
            stack.phase,
            {
                "phase_open_ids": [_VOCAB["<think>"]],
                "phase_close_ids": [_VOCAB["</think>"]],
            },
        )
        self.loader.assert_called_once()
        self.assertEqual(self.model.threads, {server._worker.ident})
        server.stop()
        self.assertTrue(stack.detached)

    def test_saved_phase_markers_win_even_with_added_think_tags(self) -> None:
        self.tokenizer.add_tokens(["<think>", "</think>"], special_tokens=True)
        stack = self._stack()
        stack._controllers = {
            "other": SimpleNamespace(metadata={}),
            "channel": SimpleNamespace(
                metadata={"phase_open_ids": [1, 2], "phase_close_ids": [3, 4]}
            ),
        }
        server = self._start(gates=(Path("tests"),))
        self.assertEqual(stack.phase, {})
        self.assertEqual(_json(server, _body())[0], 200)
        self.assertEqual(stack.phase, {})

    def test_no_phase_override_for_ordinary_split_or_aliased_tokens(self) -> None:
        stack = self._stack()
        config = ServeConfig("base", gates=(Path("tests"),))
        with closing(serve._Inference(config)) as engine:
            # The tags exist in the ordinary vocabulary but are not added tokens.
            self.assertEqual(engine.phase, {})
        self.tokenizer.add_tokens(["<think>", "</think>"], special_tokens=True)
        opening, closing_id = _VOCAB["<think>"], _VOCAB["</think>"]
        for ids in (
            ([opening, 1], [closing_id]),
            ([opening], [opening]),
            ([opening], [2]),
        ):
            with (
                self.subTest(ids=ids),
                patch.object(self.tokenizer, "encode", side_effect=ids),
                closing(serve._Inference(config)) as engine,
            ):
                self.assertEqual(engine.phase, {})
        self.assertTrue(stack.detached)

    def _wait_depth(self, server: HeathenServer, depth: int) -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if _json(server, path="/health")[1]["queue_depth"] == depth:
                return
            time.sleep(0.01)
        self.fail("Queue depth did not settle")

    def test_bounded_fifo_and_responsive_health(self) -> None:
        server = self._start(queue_size=2)
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(_json, server, _body("slow"))
            self.assertTrue(self.model.holding.wait(2))
            second = pool.submit(_json, server, _body("target"))
            self._wait_depth(server, 1)
            third = pool.submit(_json, server, _body())
            self._wait_depth(server, 2)
            try:
                status, error = _json(server, _body(stream=True))
                self.assertEqual(
                    (status, error["error"]["type"]), (429, "rate_limit_error")
                )
            finally:
                self.model.release.set()
            self.assertEqual([x.result()[0] for x in (first, second, third)], [200] * 3)
        self.assertEqual(
            [call[1] for call in self.model.calls[1:]],
            [_VOCAB[t] for t in ("slow", "target", "plain")],
        )

    def test_pending_disconnect_releases_queue_slot_before_active_job_finishes(
        self,
    ) -> None:
        server = self._start(queue_size=1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(_json, server, _body("slow"))
            self.assertTrue(self.model.holding.wait(2))
            try:
                with closing(
                    http.client.HTTPConnection("127.0.0.1", server.port, timeout=2)
                ) as conn:
                    conn.request(
                        "POST",
                        _CHAT,
                        json.dumps(_body("target")),
                        {"Content-Type": "application/json"},
                    )
                    self._wait_depth(server, 1)
                self._wait_depth(server, 0)
                self.assertFalse(self.model.finished.is_set())
            finally:
                self.model.release.set()
            self.assertEqual(first.result()[0], 200)
        self.assertEqual(len(self.model.calls), 2)

    def test_shutdown_cancels_active_and_pending(self) -> None:
        server = self._start()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(_json, server, _body("slow"))
            self.assertTrue(self.model.holding.wait(2))
            pending = pool.submit(_json, server, _body())
            self._wait_depth(server, 1)
            server.stop()
            self.assertEqual((first.result()[0], pending.result()[0]), (503, 503))
        self.assertTrue(self.model.aborted.is_set())
        self.assertFalse(server._worker.is_alive())
        self.assertFalse(server._listener.is_alive())
        self.assertEqual(len(self.model.calls), 2)

    def test_worker_recovers_and_midstream_failure_has_no_done(self) -> None:
        stack = self._stack()
        server = self._start(gates=(Path("tests"),))
        status, error = _json(server, _body("fail"))
        self.assertEqual(status, 500)
        self.assertNotIn("private", str(error))
        with _open(server, body=_body("partial", stream=True)) as response:
            self.assertEqual(response.status, 200)
            first = _event(response)
            self.assertEqual(first["choices"][0]["delta"], {"role": "assistant"})
            content_chunks: list[dict[str, Any]] = []
            failure: Any = None
            for _ in range(8):
                ev = _event(response)
                self.assertNotEqual(ev, "[DONE]")
                if isinstance(ev, dict) and "error" in ev:
                    failure = ev
                    break
                content_chunks.append(ev)
            self.assertGreaterEqual(len(content_chunks), 1)
            self.assertIsNotNone(failure)
            self.assertIn("error", failure)
            self.assertNotIn("private", str(failure))
            self.assertEqual(response.read(), b"")
        self.assertIsNone(stack.active)
        self.assertEqual(_json(server, _body())[0], 200)
        self.assertEqual(stack.summaries, 0)
        self.assertEqual(_json(server, _body("fault"))[0], 503)
        self.assertEqual(
            _json(server, path="/health"),
            (503, {"status": "faulted", "queue_depth": 0}),
        )
        self.assertEqual(_json(server, _body())[0], 503)

    def test_oom_releases_failed_inputs_and_only_fails_one_request(self) -> None:
        stack = self._stack()
        server = self._start(gates=(Path("tests"),))
        freed = []
        with patch.object(
            torch.cuda,
            "empty_cache",
            side_effect=lambda: freed.append(self.model.failed_input() is None),
        ):
            status, error = _json(server, _body("device", stream=True))
            self.assertEqual(status, 503)
            self.assertNotIn("private", str(error))
            self.assertIsNone(stack.active)
            self.assertEqual(freed, [True])
            self.assertEqual(_json(server, path="/health")[1]["status"], "ready")
            self.assertEqual(_json(server, _body())[0], 200)
            self.assertTrue(server._worker.is_alive())

    def test_stalled_stream_writer_cannot_hold_worker_or_block_teardown(self) -> None:
        server = self._start(request_timeout=1.5)
        resume = threading.Event()
        send = serve._Handler._event

        def stalled(handler: Any, event: Any) -> None:
            # Force deterministic backpressure independent of the OS socket buffer.
            resume.wait(5)
            send(handler, event)

        with (
            patch.object(serve._Handler, "_event", stalled),
            _open(server, body=_body("flood", max_tokens=100, stream=True)) as response,
        ):
            try:
                self.assertTrue(self.model.aborted.wait(3))
                self.assertEqual(_json(server, _body())[0], 200)
            finally:
                resume.set()
            wire = response.read()
            self.assertIn(b'"error"', wire)
            self.assertNotIn(b"[DONE]", wire)

    def test_slow_reader_can_resume_after_more_than_one_second(self) -> None:
        server = self._start()
        resume = threading.Event()
        send = serve._Handler._event

        def delayed(handler: Any, event: Any) -> None:
            resume.wait(3)
            send(handler, event)

        with (
            patch.object(serve._Handler, "_event", delayed),
            _open(server, body=_body("flood", max_tokens=100, stream=True)) as response,
        ):
            try:
                self.assertFalse(self.model.aborted.wait(1.2))
            finally:
                resume.set()
            self.assertEqual(_text(_events(response)).split(), ["plain"] * 100)

    def test_implicit_completion_limit_fits_remaining_context(self) -> None:
        self.tokenizer.model_max_length = 5
        server = self._start()
        body = _body()
        del body["max_tokens"]
        status, result = _json(server, body)
        self.assertEqual((status, result["usage"]["completion_tokens"]), (200, 2))
        self.assertEqual(self.model.options["max_new_tokens"], 2)

    def test_text_parts_no_op_fields_limit_and_request_local_seed(self) -> None:
        server = self._start(max_tokens=4)
        previous_seed = torch.initial_seed()
        parts = [{"type": "text", "text": t} for t in ("tar", "get")]
        body = _body(
            messages=[{"role": "user", "content": parts}],
            user="session",
            presence_penalty=0,
            frequency_penalty=0.0,
            logit_bias=None,
            temperature=0.8,
            seed=0,
            stop=None,
            max_tokens=9999,
        )
        status, result = _json(server, body)
        self.assertEqual(status, 200, result)
        self.assertEqual(
            result["choices"][0]["message"]["content"], "target café 猫 🌍"
        )
        self.assertEqual(self.model.options["max_new_tokens"], 4)
        self.assertEqual(self.model.seed, 0)
        self.assertEqual(torch.initial_seed(), previous_seed)
        status, result = _json(
            server, _body(max_tokens=None, seed=None, presence_penalty=None)
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(self.model.options["max_new_tokens"], 4)
        self.assertEqual(self.model.seed, previous_seed)

    def test_stop_trims_cross_chunk_matches_and_stops_decode(self) -> None:
        server = self._start()
        for stop, expected, count, reason in (
            ("ain ca", "pl", 2, "stop"),
            (["猫", "fé 猫"], "plain ca", 3, "stop"),
            ("café", "plain ", 2, "stop"),
            ("plain", "", 1, "stop"),
            ("🌍!", "plain café 猫 🌍", 4, "length"),
            ("🌍", "plain café 猫 ", 4, "stop"),
            ("assistant", "plain café 猫 🌍", 4, "length"),
        ):
            with self.subTest(stop=stop):
                body = _body(stop=stop, max_tokens=4)
                status, result = _json(server, body)
                self.assertEqual(status, 200, result)
                choice = result["choices"][0]
                self.assertEqual(choice["message"]["content"], expected)
                self.assertEqual(choice["finish_reason"], reason)
                self.assertEqual(result["usage"]["completion_tokens"], count)
                with _open(server, body={**body, "stream": True}) as response:
                    self.assertEqual(response.status, 200)
                    chunks = _events(response)
                self.assertEqual(_text(chunks), expected)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], reason)

    def test_deadline_releases_worker(self) -> None:
        server = self._start(request_timeout=0.2)
        self.assertEqual(_json(server, _body("slow"))[0], 503)
        self.assertTrue(self.model.aborted.wait(1))
        self.assertEqual(_json(server, _body())[0], 200)

    def test_calibration_template_system_fallback_and_context_limit(self) -> None:
        today = datetime.now(UTC).astimezone().strftime("%Y-%m-%d")
        self.tokenizer.add_tokens([today])
        today_id = self.tokenizer.convert_tokens_to_ids(today)
        assert isinstance(today_id, int)
        self.tokenizer.chat_template = (
            "{{ strftime_now('%Y-%m-%d') }} {% for m in messages if m.role != 'system' %}{{ m.role }} {{ m.content }} {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        )
        server = self._start(response_prefix=" prefix", max_prompt_tokens=8)
        body = _body(
            messages=[
                {"role": "system", "content": "plain"},
                {"role": "user", "content": "target"},
            ]
        )
        self.assertEqual(_json(server, body)[0], 200)
        self.assertNotEqual(today, "2026-01-01")
        self.assertEqual(
            self.model.calls[-1],
            [
                today_id,
                *(
                    _VOCAB[t]
                    for t in (
                        "user",
                        "plain",
                        "target",
                        "assistant",
                        "prefix",
                    )
                ),
            ],
        )
        for payload in (
            _body("plain " * 9, stream=True),
            _body(max_tokens=510, stream=True),
        ):
            self.assertEqual(_json(server, payload)[0], 413)
        self.assertEqual(len(self.model.calls), 2)

    def test_strict_chat_schema_before_stream_headers(self) -> None:
        server = self._start()
        for fields in (
            {"n": 2},
            {"n": True},
            {"stream": 1},
            {"stream_options": {"include_usage": 1}},
            {"heathen": {"path": "x"}},
            {"temperature": -1},
            {"top_p": 0},
            {"max_tokens": 0},
            {"stop": [""]},
            {"stop": [1]},
            {"stop": 1},
            {"seed": True},
            {"seed": 2**64},
            {"logit_bias": {"1": 10}},
            {"presence_penalty": 1},
            {"frequency_penalty": -1},
            {"max_tokens": True},
            {"max_completion_tokens": 3},
            {"tools": []},
            {"gate": "/tmp"},
            {"messages": []},
            {"messages": [{"role": "tool", "content": "x"}]},
            {"messages": [{"role": "user", "content": []}]},
            {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
        ):
            with self.subTest(fields=fields):
                status, error = _json(server, {**_body(stream=True), **fields})
                self.assertEqual(status, 400)
                self.assertEqual(error["error"]["type"], "invalid_request_error")
        self.assertEqual(_json(server, _body(model="other"))[0], 404)
        self.assertEqual(len(self.model.calls), 1)
        body = _body(max_completion_tokens=2)
        del body["max_tokens"]
        self.assertEqual(_json(server, body)[1]["usage"]["completion_tokens"], 2)

    def test_bounded_unambiguous_json_and_origin(self) -> None:
        server = self._start()
        host = f"127.0.0.1:{server.port}"
        for headers in (
            {"Host": f"evil.example:{server.port}"},
            {"Host": "127.0.0.1:0"},
            {"Origin": "http://evil.example"},
            {"Origin": "null"},
            {"Origin": f"https://{host}"},
            {"Origin": f"http://localhost:{server.port}"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            self.assertEqual(_json(server, _body(), headers=headers)[0], 403)
        self.assertEqual(
            _json(server, _body(), headers={"Origin": f"http://{host}"})[0], 200
        )

        def post(data: bytes, headers: list[str]) -> int:
            lines = [
                f"POST {_CHAT} HTTP/1.1",
                f"Host: {host}",
                "Content-Type: application/json",
                *headers,
                "",
                "",
            ]
            with socket.create_connection(
                ("127.0.0.1", server.port), timeout=2
            ) as client:
                client.sendall("\r\n".join(lines).encode() + data)
                with http.client.HTTPResponse(client) as response:
                    response.begin()
                    self.assertIn("X-Request-ID", response.headers)
                    self.assertIn("error", json.loads(response.read()))
                    return response.status

        for data in (
            b"[]",
            b"{",
            b'{"a":NaN}',
            b'{"a":1e999}',
            b'{"x":0,"x":1}',
            b'{"a":"\\ud800"}',
            b'{"x":"\xff"}',
        ):
            with self.subTest(data=data):
                self.assertEqual(post(data, [f"Content-Length: {len(data)}"]), 400)
        for headers in (
            [],
            ["Content-Length: +2"],
            ["Content-Length: 2"] * 2,
            ["Content-Length: 2", "Transfer-Encoding: chunked"],
        ):
            self.assertEqual(post(b"{}", headers), 400)
        self.assertEqual(post(b"", ["Content-Length: 3000000"]), 413)
        self.assertEqual(post(b"{}", ["Content-Length: 2", f"Host: {host}"]), 403)
        self.assertEqual(post(b"{}", [f"Origin: http://{host}"] * 2), 403)

    def test_half_closed_client_receives_complete_response(self) -> None:
        server = self._start()
        for stream in (False, True):
            with (
                self.subTest(stream=stream),
                socket.create_connection(
                    ("127.0.0.1", server.port), timeout=3
                ) as client,
            ):
                body = json.dumps(_body(stream=stream)).encode()
                client.sendall(
                    (
                        f"POST {_CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n"
                        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                    ).encode()
                    + body
                )
                client.shutdown(socket.SHUT_WR)
                with http.client.HTTPResponse(client) as response:
                    response.begin()
                    self.assertEqual(response.status, 200)
                    if stream:
                        text = _text(_events(response))
                    else:
                        text = json.loads(response.read())["choices"][0]["message"][
                            "content"
                        ]
                    self.assertEqual(text, "plain café 猫 🌍")

    @unittest.skipUnless(os.name == "posix", "requires POSIX descriptor duplication")
    def test_high_socket_descriptor_does_not_break_delivery(self) -> None:
        import fcntl
        import resource

        if resource.getrlimit(resource.RLIMIT_NOFILE)[0] <= 1024:
            self.skipTest("descriptor limit too low")
        job = serve._Job("id", [], 1, time.monotonic() + 2)
        job.emit("answer")
        job.finish()
        sock, peer = socket.socketpair()
        with sock, peer:
            fd = fcntl.fcntl(sock, fcntl.F_DUPFD, 1024)
            with socket.socket(fileno=fd) as connection:
                handler = object.__new__(serve._Handler)
                handler.connection = connection
                self.assertEqual(list(handler._deltas(job)), ["answer"])

    def test_remote_proxy_authorities_and_wildcard_localhost(self) -> None:
        with patch.dict(os.environ, {"HEATHEN_TEST_KEY": "test-key"}):
            server = self._start(
                host="0.0.0.0",
                allow_remote=True,
                api_key_env="HEATHEN_TEST_KEY",
                allowed_hosts=("LLM.example", "myhost.lan:8443", "[2001:db8::4]:443"),
            )
        for host, origin, expected in (
            (f"localhost:{server.port}", None, 200),
            ("llm.example", "https://llm.example", 200),
            (f"llm.example:{server.port}", None, 200),
            ("myhost.lan:8443", "https://myhost.lan:8443", 200),
            ("myhost.lan:8443", "https://myhost.lan", 403),
            ("myhost.lan:8443", "https://llm.example:8443", 403),
            ("myhost.lan:8000", None, 403),
            ("[2001:db8::4]:443", None, 200),
            (f"[::ffff:127.0.0.1]:{server.port}", None, 200),
            (f"evil.example:{server.port}", None, 403),
        ):
            with self.subTest(host=host, origin=origin):
                headers = {"Host": host, "Authorization": "Bearer test-key"}
                if origin:
                    headers["Origin"] = origin
                self.assertEqual(
                    _json(server, path="/health", headers=headers)[0], expected
                )
        for host in ("*", "host:0", "host:70000", "https://host", "bad@host", "a/path"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                ServeConfig("base", allow_remote=True, allowed_hosts=(host,))

    def test_dual_stack_and_scoped_socket_hosts(self) -> None:
        with patch.dict(os.environ, {"HEATHEN_TEST_KEY": "test-key"}):
            server = self._start(allow_remote=True, api_key_env="HEATHEN_TEST_KEY")
        server.host = "::"
        for local, host, expected in (
            ("::ffff:192.0.2.1", "192.0.2.1", 200),
            ("::ffff:192.0.2.1", "localhost", 200),
            ("fe80::1%eth0", "[fe80::1]", 200),
            ("fe80::1%eth0", "[fe80::1%eth0]", 200),
            ("fe80::1%eth0", "[fe80::2]", 403),
        ):
            with (
                self.subTest(local=local, host=host),
                patch.object(
                    socket.socket,
                    "getsockname",
                    return_value=(local, server.port, 0, 0),
                ),
            ):
                headers = {
                    "Authorization": "Bearer test-key",
                    "Host": f"{host}:{server.port}",
                }
                self.assertEqual(
                    _json(server, path="/health", headers=headers)[0], expected
                )

    def test_remote_requires_constant_time_bearer_on_all_routes(self) -> None:
        with self.assertRaises(ValueError):
            ServeConfig("demo", host="0.0.0.0")
        with (
            patch.dict(os.environ, {"HEATHEN_API_KEY": ""}),
            self.assertRaises(ValueError),
        ):
            HeathenServer(ServeConfig("base", allow_remote=True, port=0))
        self.loader.assert_not_called()
        with patch.dict(os.environ, {"HEATHEN_TEST_KEY": "test-key"}):
            server = self._start(allow_remote=True, api_key_env="HEATHEN_TEST_KEY")
        auth = {"Authorization": "Bearer test-key"}
        for path, body in (("/health", None), ("/v1/models", None), (_CHAT, _body())):
            with self.subTest(path=path):
                with _open(server, path, body) as response:
                    self.assertEqual(response.status, 401)
                    self.assertNotIn("X-Heathen-Gate-Fingerprint", response.headers)
                    self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
                    self.assertEqual(json.loads(response.read())["error"]["code"], 401)
                self.assertEqual(
                    _json(
                        server,
                        body,
                        path=path,
                        headers={"Authorization": "Bearer wrong"},
                    )[0],
                    401,
                )
                status, result = _json(server, body, path=path, headers=auth)
                self.assertEqual(status, 200)
                self.assertNotIn("test-key", str(result))
                self.assertEqual(
                    _json(
                        server,
                        body,
                        path=path,
                        headers={**auth, "Host": f"bad.test:{server.port}"},
                    )[0],
                    403,
                )
                self.assertEqual(
                    _json(
                        server,
                        body,
                        path=path,
                        headers={**auth, "Origin": "https://bad.test"},
                    )[0],
                    403,
                )

    def test_loading_health_and_failure_cleanup(self) -> None:
        entered = threading.Event()
        ready = threading.Event()

        def load(config: ServeConfig) -> Any:
            entered.set()
            ready.wait(3)
            raise ValueError("load failed")

        self.loader.side_effect = load
        server = HeathenServer(ServeConfig("base", port=0, model_id="demo"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            startup = pool.submit(server.start)
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(
                    _json(server, path="/health"),
                    (503, {"status": "loading", "queue_depth": 0}),
                )
                self.assertEqual(_json(server, _body(stream=True))[0], 503)
            finally:
                ready.set()
            with self.assertRaisesRegex(RuntimeError, "initialize"):
                startup.result()
        self.assertFalse(server._worker.is_alive())
        self.assertFalse(server._listener.is_alive())
        self.assertEqual(server.fileno(), -1)

    def test_load_stack_resolves_paths_and_delegates_to_gate_stack(self) -> None:
        from heathen.gate_runtime import GateStack

        config = ServeConfig("base", gates=(Path("."), Path("tests")))
        sentinel = object()
        with patch.object(GateStack, "load", return_value=sentinel) as loader:
            self.assertIs(serve._load_stack(config), sentinel)
        loader.assert_called_once_with([Path.cwd(), Path("tests").resolve()])
        with self.assertRaises(FileNotFoundError):
            serve._load_stack(
                ServeConfig("base", gates=(Path("definitely-missing-gate-dir"),))
            )

    def test_cli_passes_proxy_hosts_limits_and_exact_response_prefix(self) -> None:
        from heathen.main import _dispatch_fast_subcommand

        with patch.object(serve, "launch_server") as launch, patch("sys.stdout"):
            self.assertTrue(
                _dispatch_fast_subcommand(
                    [
                        "serve",
                        "base",
                        "--allow-remote",
                        "--allowed-host",
                        "one.lan",
                        "--allowed-host",
                        "two.lan:443",
                        "--max-tokens",
                        "37",
                        "--response-prefix",
                        " </think>\n",
                    ]
                )
            )
        config = launch.call_args.args[0]
        self.assertEqual(config.allowed_hosts, ("one.lan", "two.lan:443"))
        self.assertEqual(config.max_tokens, 37)
        self.assertEqual(config.response_prefix, " </think>\n")
        self.assertIsNone(config.revision)
        self.assertFalse(config.trust_remote_code)

        with patch.object(serve, "launch_server") as launch_rev, patch("sys.stdout"):
            self.assertTrue(
                _dispatch_fast_subcommand(
                    [
                        "serve",
                        "org/model",
                        "--revision",
                        "abc1234",
                        "--trust-remote-code",
                    ]
                )
            )
        rev_cfg = launch_rev.call_args.args[0]
        self.assertEqual(rev_cfg.revision, "abc1234")
        self.assertTrue(rev_cfg.trust_remote_code)

    def test_cli_help_before_ml_imports(self) -> None:
        console = Path(sys.executable).with_name("heathen")
        target = [str(console)] if console.is_file() else ["-m", "heathen.main"]
        result = subprocess.run(
            [sys.executable, "-B", "-X", "importtime", *target, "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.assertIn("usage: heathen serve", result.stdout)
        for flag in (
            "--host",
            "--port",
            "--gate",
            "--allow-remote",
            "--allowed-host",
            "--max-tokens",
            "--response-prefix",
            "--api-key-env",
            "--model-id",
            "--revision",
            "--trust-remote-code",
            "--quantization",
        ):
            self.assertIn(flag, result.stdout)
        self.assertNotRegex(
            result.stderr,
            r"\|\s+(?:torch|transformers|optuna|peft|lm_eval|heathen\.model)(?:\.|\s|$)",
        )

    def test_multimodal_text_config_context_limit_and_serve_config_validation(
        self,
    ) -> None:
        self.model.config = SimpleNamespace(
            text_config=SimpleNamespace(max_position_embeddings=6)
        )
        self.tokenizer.model_max_length = 512
        server = self._start()
        body = _body()
        del body["max_tokens"]
        status, result = _json(server, body)
        self.assertEqual((status, result["usage"]["completion_tokens"]), (200, 3))
        self.assertEqual(self.model.options["max_new_tokens"], 3)

        for bad_rev in (
            "",
            "   ",
            " main",
            "main ",
            "main\n",
            "main\r",
            "a\x00b",
            "a\x7fb",
            "../escape",
            "a..b",
            "refs/heads/main",
            "a\\b",
        ):
            with self.subTest(revision=bad_rev), self.assertRaises(ValueError):
                ServeConfig("base", revision=bad_rev)
        with self.assertRaises(TypeError):
            ServeConfig("base", revision=cast(Any, 123))
        for valid_rev in ("main", "v1.2.3", "0123456789abcdef", "release_2026-01"):
            self.assertEqual(
                ServeConfig("base", revision=valid_rev).revision, valid_rev
            )
        with self.assertRaises(TypeError):
            ServeConfig("base", trust_remote_code=cast(Any, "yes"))


class RealModelTests(unittest.TestCase):
    def test_auto_quantization_inspects_resolved_local_path_and_unchanged_hub_id(
        self,
    ) -> None:
        with (
            patch("transformers.utils.find_adapter_config_file", return_value=None),
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "heathen.studio_ui.inspect_model",
                return_value={"recommended_quantization": "none"},
            ) as inspect,
            patch(
                "heathen.model.get_model_class",
                return_value=AutoModelForCausalLM,
            ),
            patch("transformers.AutoTokenizer.from_pretrained"),
            patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                return_value=object(),
            ),
        ):
            serve._load_model(ServeConfig("./tests"))
            inspect.assert_called_once_with(str(Path("tests").resolve()))
            serve._load_model(ServeConfig("org/remote-model"))
            inspect.assert_called_with("org/remote-model")

    def test_load_model_expands_tilde_consistently_for_local_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            model_dir = home / "local_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "llama"}')
            resolved = str(model_dir.resolve())
            with (
                patch.dict(os.environ, {"HOME": str(home)}),
                patch(
                    "transformers.utils.find_adapter_config_file", return_value=None
                ) as find_adapter,
                patch(
                    "heathen.model.get_model_class", return_value=AutoModelForCausalLM
                ) as resolver,
                patch("transformers.AutoTokenizer.from_pretrained") as tok_loader,
                patch(
                    "transformers.AutoModelForCausalLM.from_pretrained",
                    return_value=object(),
                ) as model_loader,
            ):
                serve._load_model(ServeConfig("~/local_model", quantization="none"))
            find_adapter.assert_called_once_with(resolved)
            resolver.assert_called_once_with(
                resolved, revision=None, trust_remote_code=False
            )
            tok_loader.assert_called_once_with(resolved, trust_remote_code=False)
            model_loader.assert_called_once_with(
                resolved,
                trust_remote_code=False,
                dtype="auto",
                device_map="auto",
            )

    def test_load_model_resolves_multimodal_classes_and_forwards_options(self) -> None:
        for model_cls in (
            AutoModelForImageTextToText,
            AutoModelForMultimodalLM,
            AutoModelForCausalLM,
        ):
            fake_model = object()
            fake_tokenizer = object()
            with (
                self.subTest(model_cls=model_cls.__name__),
                patch(
                    "transformers.utils.find_adapter_config_file",
                    return_value=None,
                ) as find_adapter,
                patch(
                    "heathen.model.get_model_class",
                    return_value=model_cls,
                ) as resolver,
                patch(
                    "transformers.AutoTokenizer.from_pretrained",
                    return_value=fake_tokenizer,
                ) as tok_loader,
                patch.object(
                    model_cls,
                    "from_pretrained",
                    return_value=fake_model,
                ) as model_loader,
            ):
                loaded_model, loaded_tokenizer = serve._load_model(
                    ServeConfig(
                        "google/gemma-4-12B-it",
                        quantization="none",
                        revision="rev123",
                        trust_remote_code=True,
                    )
                )
            self.assertIs(loaded_model, fake_model)
            self.assertIs(loaded_tokenizer, fake_tokenizer)
            find_adapter.assert_called_once_with(
                "google/gemma-4-12B-it", revision="rev123"
            )
            resolver.assert_called_once_with(
                "google/gemma-4-12B-it",
                revision="rev123",
                trust_remote_code=True,
            )
            tok_loader.assert_called_once_with(
                "google/gemma-4-12B-it",
                trust_remote_code=True,
                revision="rev123",
            )
            model_loader.assert_called_once_with(
                "google/gemma-4-12B-it",
                trust_remote_code=True,
                dtype="auto",
                device_map="auto",
                revision="rev123",
            )

    def test_load_model_uses_real_get_model_class_on_multimodal_config_dirs(
        self,
    ) -> None:
        cases = (
            (
                "ministral-vision",
                {"model_type": "mistral3", "vision_config": {"hidden_size": 16}},
                AutoModelForImageTextToText,
            ),
            (
                "gemma4-audio",
                {
                    "model_type": "gemma4",
                    "vision_config": {"hidden_size": 16},
                    "audio_config": {"hidden_size": 16},
                },
                AutoModelForMultimodalLM,
            ),
            (
                "causal",
                {"model_type": "llama"},
                AutoModelForCausalLM,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, config_dict, expected_cls in cases:
                model_dir = Path(tmp) / name
                model_dir.mkdir()
                (model_dir / "config.json").write_text(
                    json.dumps(config_dict), encoding="utf-8"
                )
                fake_model = object()
                with (
                    self.subTest(case=name),
                    patch("transformers.AutoTokenizer.from_pretrained"),
                    patch.object(
                        expected_cls,
                        "from_pretrained",
                        return_value=fake_model,
                    ) as loader,
                ):
                    loaded, _ = serve._load_model(
                        ServeConfig(str(model_dir), quantization="none")
                    )
                self.assertIs(loaded, fake_model)
                loader.assert_called_once()

    def test_serve_passes_tokenizer_to_gate_stack_for_non_qwen_whitespace(
        self,
    ) -> None:
        # Build a non-Qwen tokenizer where "\n" is token ID 15 (not Qwen's 198).
        # The prompt ends with "<think>" followed by "\n", so inside_think only
        # detects the open thought phase when serve passes tokenizer=self.tokenizer
        # into GateStack.request() instead of falling back to _QWEN_WHITESPACE.
        from tokenizers import decoders

        vocab = {**_VOCAB, "\n": len(_VOCAB)}
        newline_id = vocab["\n"]
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Split(" ", behavior="removed")
        backend.decoder = decoders.Sequence([])
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="[UNK]",
            eos_token="[EOS]",
            pad_token="[EOS]",
            chat_template=(
                "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
                "{% if add_generation_prompt %}assistant <think> \n{% endif %}"
            ),
        )
        tokenizer.add_tokens(["<think>", "</think>"], special_tokens=True)
        self.assertEqual(tokenizer.encode("\n", add_special_tokens=False), [newline_id])
        self.assertNotIn(newline_id, (197, 198, 220, 271))

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            base = Path(tmp) / "base"
            model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=len(vocab),
                    hidden_size=16,
                    intermediate_size=24,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=64,
                    bos_token_id=None,
                    eos_token_id=vocab["[EOS]"],
                    pad_token_id=vocab["[EOS]"],
                    tie_word_embeddings=False,
                )
            ).eval()
            with torch.no_grad():
                # Force first generated token to be "plain" so the streaming sensor sees it.
                model.lm_head.weight.zero_()
                model.lm_head.weight[vocab["plain"]] = 1.0
            model.save_pretrained(base)
            tokenizer.save_pretrained(base)

            plain_vec = model.get_input_embeddings()(torch.tensor([[vocab["plain"]]]))[
                0, 0
            ].detach()
            name = "model.layers.0.self_attn.o_proj"
            spec = GatedDeltaSpec(name, 0, torch.eye(16), torch.eye(16) * 10)
            gate_dir = ConditionalGateController(
                {0: plain_vec},
                token_mode="streaming",
                gate_mode="sensor",
                sensor_layer=0,
                phase_mode="inside_think",
                ema_alpha=1.0,
                trigger_hits=1,
                metadata={
                    "phase_open_ids": [vocab["<think>"]],
                    "phase_close_ids": [vocab["</think>"]],
                },
                deltas={name: spec},
            ).save(Path(tmp) / "non_qwen_think")

            with HeathenServer(
                ServeConfig(
                    str(base),
                    port=0,
                    gates=(gate_dir,),
                    model_id="demo",
                    quantization="none",
                )
            ) as server:
                status, result = _json(
                    server,
                    _body(max_tokens=2, heathen={"include_gate_summary": True}),
                )
                self.assertEqual(status, 200, result)
                self.assertEqual(
                    result["heathen"]["gate_summary"]["fired_gates"],
                    ["non_qwen_think"],
                )

    def test_offline_tiny_llama_saved_gate_changes_the_served_token(self) -> None:
        # Set the two output rows to distinguish the gated and base hidden states.
        # This verifies the actual saved correction reaches generate, even when
        # merely attaching a hook and reporting a positive score would pass.
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            base, adapter = Path(tmp) / "base", Path(tmp) / "adapter"
            tokenizer = _tokenizer()
            model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=len(_VOCAB),
                    hidden_size=16,
                    intermediate_size=24,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=64,
                    bos_token_id=None,
                    eos_token_id=_VOCAB["[EOS]"],
                    pad_token_id=_VOCAB["[EOS]"],
                    tie_word_embeddings=False,
                )
            ).eval()
            ids = torch.tensor([[_VOCAB[t] for t in ("user", "plain", "assistant")]])
            name = "model.layers.0.self_attn.o_proj"
            spec = GatedDeltaSpec(name, 0, torch.eye(16), torch.eye(16) * 20)
            controller = ConditionalGateController(
                {0: model.get_input_embeddings()(ids)[0, -1].detach()},
                threshold=0.9,
                temperature=0.005,
                deadzone=0.85,
                token_mode="last_prompt_token",
                deltas={name: spec},
            )
            with torch.no_grad():
                before = model(ids, output_hidden_states=True).hidden_states[-1][0, -1]
                with controller.attach(model):
                    after = model(ids, output_hidden_states=True).hidden_states[-1][
                        0, -1
                    ]
                direction = torch.nn.functional.normalize(
                    after, dim=0
                ) - torch.nn.functional.normalize(before, dim=0)
                self.assertGreater(float(direction.norm()), 0.1)
                model.lm_head.weight.zero_()
                model.lm_head.weight[_VOCAB["plain"]] = -direction
                model.lm_head.weight[_VOCAB["target"]] = direction
            model.save_pretrained(base)
            tokenizer.save_pretrained(base)
            gate = controller.save(adapter / "gate_controller")
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

            def launch(*paths: Path) -> HeathenServer:
                return HeathenServer(
                    ServeConfig(
                        str(base),
                        port=0,
                        gates=paths,
                        model_id="demo",
                        quantization="none",
                    )
                )

            with launch() as server:
                self.assertEqual(
                    _json(server, _body(max_tokens=1))[1]["choices"][0]["message"][
                        "content"
                    ],
                    "plain",
                )
                status, result = _json(server, _body(stop="ain"))
                self.assertEqual(status, 200, result)
                self.assertEqual(result["choices"][0]["message"]["content"], "pl")
                self.assertEqual(result["usage"]["completion_tokens"], 1)
                sample = _body(temperature=1.0, seed=23)
                status, result = _json(server, sample)
                self.assertEqual(status, 200, result)
                self.assertEqual(_json(server, sample)[1]["choices"], result["choices"])

            # The first generated token is "plain". Its sensor should fire on
            # decode only if the saved assistant opener survives serve's fallback.
            tokenizer.add_tokens(["<think>", "</think>"], special_tokens=True)
            tokenizer.save_pretrained(base)
            phase_gate = ConditionalGateController(
                {0: model.get_input_embeddings()(ids)[0, 1].detach()},
                token_mode="streaming",
                gate_mode="sensor",
                sensor_layer=0,
                phase_mode="inside_think",
                ema_alpha=1.0,
                trigger_hits=1,
                metadata={
                    "phase_open_ids": [_VOCAB["assistant"]],
                    "phase_close_ids": [_VOCAB["prefix"]],
                },
                deltas={name: spec},
            ).save(Path(tmp) / "channel")
            with launch(phase_gate) as server:
                status, result = _json(
                    server, _body(max_tokens=2, heathen={"include_gate_summary": True})
                )
                self.assertEqual(status, 200, result)
                self.assertEqual(
                    result["heathen"]["gate_summary"]["fired_gates"], ["channel"]
                )

            for path in (gate, adapter):
                with self.subTest(path=path.name), launch(path) as server:
                    self.assertRegex(server.fingerprint, "^[0-9a-f]{16}$")
                    telemetry = {"include_gate_summary": True}
                    status, payload = _json(
                        server, _body(max_tokens=1, heathen=telemetry)
                    )
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(
                        payload["choices"][0]["message"]["content"], "target"
                    )
                    self.assertEqual(payload["usage"]["prompt_tokens"], 3)
                    summary = payload["heathen"]["gate_summary"]
                    self.assertEqual(summary["gate_count"], 1)
                    self.assertGreater(summary["max_gate"], 0.99)
                    self.assertTrue(summary["fired_gates"])
                    with _open(
                        server, body=_body(max_tokens=1, stream=True, heathen=telemetry)
                    ) as response:
                        chunks = _events(response)
                        self.assertEqual(_text(chunks), "target")
                        self.assertEqual(chunks[-1]["heathen"]["gate_summary"], summary)

            # Multi-gate real GateStack integration: two saved controllers on the
            # same writer compose order-independently over HTTP JSON and SSE.
            half_spec = GatedDeltaSpec(
                name,
                0,
                torch.eye(16),
                torch.eye(16) * 10,
                row_scale=torch.linspace(0.95, 1.05, 16),
            )
            gate_a = ConditionalGateController(
                {0: model.get_input_embeddings()(ids)[0, -1].detach()},
                threshold=0.9,
                temperature=0.005,
                deadzone=0.85,
                token_mode="last_prompt_token",
                deltas={name: half_spec},
            ).save(Path(tmp) / "gate_a")
            gate_b = ConditionalGateController(
                {0: model.get_input_embeddings()(ids)[0, -1].detach()},
                threshold=0.9,
                temperature=0.005,
                deadzone=0.85,
                token_mode="last_prompt_token",
                deltas={name: half_spec},
            ).save(Path(tmp) / "gate_b")
            telemetry = {"include_gate_summary": True}
            multi_outputs: list[tuple[str, dict[str, Any]]] = []
            for order in ((gate_a, gate_b), (gate_b, gate_a)):
                with launch(*order) as server:
                    status, payload = _json(
                        server, _body(max_tokens=1, heathen=telemetry)
                    )
                    self.assertEqual(status, 200, payload)
                    summary = payload["heathen"]["gate_summary"]
                    self.assertEqual(summary["gate_count"], 2)
                    self.assertEqual(len(summary["fired_gates"]), 2)
                    self.assertGreater(summary["max_gate"], 0.99)
                    multi_outputs.append(
                        (payload["choices"][0]["message"]["content"], summary)
                    )
            self.assertEqual(multi_outputs[0][0], multi_outputs[1][0])
            self.assertEqual(
                multi_outputs[0][1]["max_gate"], multi_outputs[1][1]["max_gate"]
            )

            (base / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError) as failure:
                launch(adapter).start()
            self.assertIn("plain base", str(failure.exception.__cause__))


if __name__ == "__main__":
    unittest.main()
