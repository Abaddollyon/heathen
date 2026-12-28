# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Local OpenAI-compatible text chat over stdlib HTTP.

Use temperature=0 (default) for greedy decoding, stream_options.include_usage
for a final usage chunk, and heathen.include_gate_summary for aggregate gate
telemetry. The model, tokenizer and optional stack belong to one worker.
"""

from __future__ import annotations

import hashlib
import math
import os
import queue
import re
import select
import socket
import threading
import time
import uuid
from collections import deque
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from importlib import import_module
from pathlib import Path
from typing import Any, Self, cast

from ._http import (
    MAX_REQUESTS,
    BoundedHTTPServer,
    HttpError,
    canonical_host,
    check_loopback_request_origin,
    format_sse_event,
    format_url_host,
    is_loopback_host,
    json_text,
    read_bounded_json_body,
)


@dataclass(frozen=True)
class ServeConfig:
    model: str
    gates: tuple[str | Path, ...] = ()
    host: str = "127.0.0.1"
    port: int = 8000
    allow_remote: bool = False
    api_key_env: str | None = None
    quantization: str = "auto"
    model_id: str | None = None
    queue_size: int = 8
    max_prompt_tokens: int = 8192
    max_tokens: int = 2048
    request_timeout: float = 300.0
    response_prefix: str | None = None

    def __post_init__(self) -> None:
        canonical_host(self.host)
        if not self.allow_remote and not is_loopback_host(self.host):
            raise ValueError("Non-loopback hosts require --allow-remote")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        if not self.model.strip() or (
            self.model_id is not None and not self.model_id.strip()
        ):
            raise ValueError("model and model_id must be nonempty")
        if self.quantization not in ("auto", "none", "bnb_4bit"):
            raise ValueError("Unsupported quantization")
        for value in (self.queue_size, self.max_prompt_tokens, self.max_tokens):
            if type(value) is not int or value < 1:
                raise ValueError("Queue and token limits must be positive integers")
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive and finite")


@dataclass(eq=False)
class _Job:
    request_id: str
    messages: list[dict[str, str]]
    limit: int | None
    deadline: float
    stream: bool = False
    temperature: float = 0
    top_p: float = 1
    include_usage: bool = False
    include_summary: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)
    output: queue.Queue[str | None] = field(default_factory=lambda: queue.Queue(32))
    done: threading.Event = field(default_factory=threading.Event)
    error: HttpError | None = None
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)

    def cancelled(self) -> bool:
        if time.monotonic() >= self.deadline:
            self.cancel.set()
        return self.cancel.is_set()

    def finish(self) -> None:
        # Publish terminal state independently of the bounded text queue.
        self.done.set()
        try:
            self.output.put_nowait(None)
        except queue.Full:
            pass

    def emit(self, text: str) -> None:
        if not text or self.cancelled():
            return
        try:
            self.output.put(text, timeout=1)
        except queue.Full:
            self.cancel.set()


def _parse_job(
    body: dict[str, Any], request_id: str, config: ServeConfig, model_id: str
) -> _Job:
    if body.keys() - {
        "model",
        "messages",
        "n",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "heathen",
    }:
        raise HttpError(400, "Unsupported chat completion field")
    if not isinstance(body.get("model"), str):
        raise HttpError(400, "model is required")
    if body["model"] != model_id:
        raise HttpError(404, "Unknown model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 256:
        raise HttpError(400, "Expected 1 to 256 messages")
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or msg.keys() != {"role", "content"}
            or msg["role"] not in ("system", "user", "assistant")
            or not isinstance(msg["content"], str)
        ):
            raise HttpError(400, "Expected system, user or assistant text messages")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise HttpError(400, "Only n=1 is supported")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise HttpError(400, "Specify one completion limit")
    limit = body.get("max_completion_tokens", body.get("max_tokens"))
    if ("max_completion_tokens" in body or "max_tokens" in body) and (
        type(limit) is not int or not 1 <= limit <= config.max_tokens
    ):
        raise HttpError(
            400, f"Completion limit must be between 1 and {config.max_tokens}"
        )
    temp, top_p = body.get("temperature", 0), body.get("top_p", 1)
    if type(temp) not in (int, float) or not 0 <= temp <= 2:
        raise HttpError(400, "temperature must be between 0 and 2")
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise HttpError(400, "top_p must be in (0, 1]")
    stream = body.get("stream", False)
    if not isinstance(stream, bool) or ("stream_options" in body and not stream):
        raise HttpError(400, "stream must be boolean and enabled for stream_options")

    def option(group: str, key: str) -> bool:
        options = body.get(group, {})
        if (
            not isinstance(options, dict)
            or options.keys() - {key}
            or not isinstance(options.get(key, False), bool)
        ):
            raise HttpError(400, f"Expected a boolean {group}.{key}")
        return options.get(key, False)

    return _Job(
        request_id,
        messages,
        limit,
        time.monotonic() + config.request_timeout,
        stream=stream,
        temperature=float(temp),
        top_p=float(top_p),
        include_usage=option("stream_options", "include_usage"),
        include_summary=option("heathen", "include_gate_summary"),
    )


class _SingleGate:
    """Compatibility for releases predating GateStack. Never compose legacy hooks."""

    def __init__(self, path: Path) -> None:
        from .modifiers.gated_lora import ConditionalGateController

        if (path / "gate_controller").is_dir():
            if (path / "gate_config.json").exists():
                raise ValueError("Ambiguous gate directory")
            path = path / "gate_controller"
        self.controller = ConditionalGateController.load(path)
        digest = hashlib.sha256()
        for filename in ("gate_config.json", "gate_tensors.safetensors"):
            with (path / filename).open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        self.fingerprint = digest.hexdigest()[:16]
        self.model: Any = None

    def attach(self, model: Any) -> None:
        self.model = model

    def detach(self) -> None:
        self.controller.detach()
        self.model = None

    @contextmanager
    def request(self, *, telemetry: bool, **kwargs: Any) -> Generator[_SingleGate]:
        # Legacy controllers clear all latches only on detach.
        self.peaks: list[float] = []

        def record(*_: Any) -> None:
            self.peaks.append(
                max(
                    (float(g.max()) for g in self.controller.last_gates.values()),
                    default=0.0,
                )
            )

        with (
            self.controller.attach(self.model),
            self.model.register_forward_hook(record) if telemetry else nullcontext(),
        ):
            try:
                yield self
            finally:
                self.controller.clear_telemetry()
                self.peaks.clear()

    def summary(self) -> _SingleGate:
        return self

    def to_dict(self) -> dict[str, Any]:
        peak = max(self.peaks, default=0.0)
        active = [i for i, g in enumerate(self.peaks) if g > 0]
        return {
            "fired_gates": ["gate"] if active else [],
            "max_gate": peak,
            "per_gate_max": {"gate": peak},
            "first_fire_step": {"gate": active[0] if active else None},
            "active_steps": {"gate": len(active)},
            "gate_count": 1,
        }


def _load_stack(config: ServeConfig) -> Any:
    if not config.gates:
        return None
    paths = [Path(p).expanduser().resolve(strict=True) for p in config.gates]
    try:
        runtime = import_module("heathen.gate_runtime")
    except ModuleNotFoundError as error:
        if error.name != "heathen.gate_runtime":
            raise
        if len(paths) != 1:
            raise ValueError("Multiple gates require heathen.gate_runtime") from error
        return _SingleGate(paths[0])
    return runtime.GateStack.load(paths)


def _load_model(config: ServeConfig) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from transformers.utils import find_adapter_config_file

    if find_adapter_config_file(config.model) is not None:
        raise ValueError(
            "Serve a plain base model and pass gate directories with --gate"
        )
    quant = config.quantization
    if quant == "auto" and torch.cuda.is_available():
        from .studio_ui import inspect_model

        quant = inspect_model(config.model)["recommended_quantization"]
    options: dict[str, Any] = {"dtype": "auto", "device_map": "auto"}
    if quant == "bnb_4bit":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        config.model, trust_remote_code=False, **options
    )
    if getattr(model, "_hf_peft_config_loaded", False):
        raise ValueError("Cannot serve an active PEFT adapter")
    return model, tokenizer


class _Inference:
    """All calls, including construction and teardown, run on the resident worker."""

    def __init__(self, config: ServeConfig) -> None:
        from .harvest import _eos_token_id_set
        from .model import chat_template_supports_system_role

        self.settings = config
        self.stack = _load_stack(config)
        self.model, self.tokenizer = _load_model(config)
        self.model.eval()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)
        self.eos = _eos_token_id_set(self, self.model)
        self.context = min(
            n
            for n in (
                config.max_prompt_tokens + config.max_tokens,
                getattr(self.model.config, "max_position_embeddings", None),
                getattr(self.tokenizer, "model_max_length", None),
            )
            if isinstance(n, int) and n > 0
        )
        self.phase: dict[str, Any] = {}
        if self.stack is not None:
            for name, tag in (
                ("phase_open_ids", "<think>"),
                ("phase_close_ids", "</think>"),
            ):
                ids = self.tokenizer.encode(tag, add_special_tokens=False)
                if ids and self.tokenizer.unk_token_id not in ids:
                    self.phase[name] = ids
            if len(self.phase) != 2:
                self.phase.clear()
            self.stack.attach(self.model)

    def close(self) -> None:
        if self.stack is not None:
            self.stack.detach()

    def generate(self, job: _Job) -> None:
        from transformers import (
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        from .harvest import (
            ConversationPrompt,
            ConversationRole,
            ConversationTurn,
            _render_conversation_prompts,
        )

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return job.cancelled()

        class Streamer(TextIteratorStreamer):
            def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
                job.emit(text)

        conversation = ConversationPrompt(
            [
                ConversationTurn(cast(ConversationRole, m["role"]), m["content"])
                for m in job.messages
            ]
        )
        try:
            texts = _render_conversation_prompts(self, [conversation])
            inputs = self.tokenizer(
                texts, return_tensors="pt", return_token_type_ids=False
            )
        except Exception as error:
            raise HttpError(400, "Messages cannot be rendered by this model") from error
        length = inputs["input_ids"].shape[1]
        if not length:
            raise HttpError(400, "Empty tokenized prompt")
        limit = job.limit
        if limit is None:
            limit = min(256, self.settings.max_tokens, self.context - length)
        if (
            length > self.settings.max_prompt_tokens
            or limit < 1
            or length + limit > self.context
        ):
            raise HttpError(
                413, "Prompt or requested completion exceeds the context limit"
            )
        if job.cancelled():
            return
        streamer = Streamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        options: dict[str, Any] = {"do_sample": job.temperature > 0}
        if job.temperature:
            options.update(temperature=job.temperature, top_p=job.top_p, top_k=0)
        stack = self.stack
        options_for_run = self.phase
        if isinstance(stack, _SingleGate):
            options_for_run = {"telemetry": job.include_summary}
        request = (
            stack.request(
                request_id=job.request_id, prompt_lengths=[length], **options_for_run
            )
            if stack is not None
            else nullcontext()
        )
        with request as run:
            criteria = StoppingCriteriaList([Cancel()])
            if hasattr(stack, "make_stopping_criteria"):
                criteria.append(
                    stack.make_stopping_criteria(run, self.eos, cancel_event=job.cancel)
                )
            generated = self.model.generate(
                **inputs.to(self.model.device),
                max_new_tokens=limit,
                use_cache=True,
                num_beams=1,
                num_return_sequences=1,
                return_dict_in_generate=False,
                pad_token_id=self.tokenizer.pad_token_id,
                streamer=streamer,
                stopping_criteria=criteria,
                **options,
            )
            if job.cancelled():
                return
            completion = generated[0, length:]
            count = len(completion)
            if count >= limit and int(completion[-1]) not in self.eos:
                job.finish_reason = "length"
            job.usage = {
                "prompt_tokens": length,
                "completion_tokens": count,
                "total_tokens": length + count,
            }
            if job.include_summary and run is not None:
                job.metadata["heathen"] = {"gate_summary": run.summary().to_dict()}


class HeathenServer(BoundedHTTPServer):
    """One HTTP listener, bounded admission queue and resident inference worker."""

    def __init__(self, config: ServeConfig) -> None:
        self.config = config
        self.host = canonical_host(config.host)
        self.model_id = config.model_id or (
            Path(config.model).resolve().name
            if Path(config.model).is_dir()
            else config.model
        )
        self.created = int(time.time())
        self.fingerprint = "none"
        self._key = None
        if config.allow_remote or config.api_key_env is not None:
            variable = (
                config.api_key_env
                if config.api_key_env is not None
                else "HEATHEN_API_KEY"
            )
            self._key = os.environ.get(variable, "")
            if not re.fullmatch(r"[!-~]+", self._key):
                raise ValueError(
                    "Set a non-empty bearer key in the API key environment variable"
                )

        self._condition = threading.Condition()
        self._status = "loading"
        self._pending: deque[_Job] = deque()
        self._active: _Job | None = None
        self._loaded = threading.Event()
        self._stopped = threading.Event()
        self._startup_error: Exception | None = None
        self._worker = threading.Thread(target=self._work, name="heathen-inference")
        self._listener = threading.Thread(
            target=self.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="heathen-http",
        )
        # Leave room for health probes and overload responses even at capacity.
        super().__init__(
            (self.host, config.port),
            _Handler,
            max_requests=max(MAX_REQUESTS, config.queue_size + 4),
        )

    @property
    def port(self) -> int:
        return self.server_port

    @property
    def url(self) -> str:
        return f"http://{format_url_host(self.host)}:{self.port}/"

    def start(self) -> Self:
        if self._stopped.is_set():
            raise RuntimeError("Cannot restart a stopped server")
        if self._listener.is_alive():
            return self
        try:
            self._listener.start()
            self._worker.start()
            self._loaded.wait()
            if self._startup_error is not None:
                raise RuntimeError(
                    "Unable to initialize the inference worker"
                ) from self._startup_error
            return self
        except BaseException:
            self.stop()
            raise

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()

    def wait(self) -> None:
        self._stopped.wait()

    def _drain(self, status: str) -> None:
        with self._condition:
            self._status = status
            if self._active is not None:
                self._active.cancel.set()
            while self._pending:
                pending = self._pending.popleft()
                pending.cancel.set()
                pending.finish()
            self._condition.notify_all()

    def shutdown(self) -> None:
        self._drain("stopping")
        if self._listener.is_alive():
            super().shutdown()
            self._listener.join()
        if self._worker.is_alive():
            self._worker.join()
        self._stopped.set()

    def stop(self) -> None:
        self.shutdown()
        self.server_close()

    def _submit(self, job: _Job) -> None:
        with self._condition:
            if self._status != "ready":
                raise HttpError(503, "Model unavailable")
            if len(self._pending) >= self.config.queue_size:
                raise HttpError(429, "Inference queue is full")
            self._pending.append(job)
            self._condition.notify()

    def _cancel(self, job: _Job) -> None:
        with self._condition:
            job.cancel.set()
            if job in self._pending:
                self._pending.remove(job)
                job.finish()

    def _next_job(self) -> _Job | None:
        with self._condition:
            while self._status == "ready" and not self._pending:
                self._condition.wait()
            if self._status != "ready":
                return None
            self._active = self._pending.popleft()
            return self._active

    def _work(self) -> None:
        engine = None
        try:
            import torch

            engine = _Inference(self.config)
            with torch.inference_mode():
                warmup = _Job(
                    "warmup", [{"role": "user", "content": "Hi"}], 1, math.inf
                )
                engine.generate(warmup)
                with self._condition:
                    if self._status == "stopping":
                        return
                    if engine.stack is not None:
                        self.fingerprint = engine.stack.fingerprint
                    self._status = "ready"
                self._loaded.set()
                while (job := self._next_job()) is not None:
                    try:
                        if not job.cancelled():
                            engine.generate(job)
                    except HttpError as error:
                        job.error = HttpError(error.status, error.message)
                    except Exception as error:
                        if isinstance(
                            error, torch.cuda.OutOfMemoryError
                        ) or "CUDA error" in str(error):
                            job.error = HttpError(503, "Device unavailable")
                            self._drain("faulted")
                            return
                        job.error = HttpError(500, "Generation failed")
                    finally:
                        with self._condition:
                            self._active = None
                        job.finish()
                        del job
        except Exception as error:
            if not self._loaded.is_set():
                self._startup_error = error
            self._drain("faulted")
        finally:
            self._loaded.set()
            if engine is not None:
                engine.close()


def _error_payload(error: HttpError) -> dict[str, Any]:
    kind = {401: "authentication_error", 429: "rate_limit_error"}.get(
        error.status, "server_error" if error.status >= 500 else "invalid_request_error"
    )
    return {
        "error": {
            "message": error.message,
            "type": kind,
            "param": None,
            "code": error.status,
        }
    }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Heathen"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        # Never log prompts, headers or query strings.
        pass

    @property
    def app(self) -> HeathenServer:
        return cast(HeathenServer, self.server)

    def _headers(self, status: int, length: int | None = None) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("X-Request-ID", self.request_id)
        self.send_header("X-Heathen-Gate-Fingerprint", self.app.fingerprint)
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if length is None:
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("X-Accel-Buffering", "no")
        else:
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _json(self, status: int, data: dict[str, Any]) -> None:
        body = json_text(data).encode()
        self._headers(status, len(body))
        self.wfile.write(body)

    def _event(self, payload: dict[str, Any] | str) -> None:
        self.wfile.write(format_sse_event(payload))
        self.wfile.flush()

    def _deltas(self, job: _Job) -> Iterator[str]:
        while not job.done.is_set() or not job.output.empty():
            # Detect a disconnect even while queued or during silent prefill.
            readable, _, _ = select.select([self.connection], [], [], 0)
            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                raise ConnectionError
            if job.cancelled():
                break
            try:
                text = job.output.get(timeout=0.05)
            except queue.Empty:
                continue
            if text is None:
                break
            yield text
        if job.error:
            raise job.error
        if job.cancelled():
            raise HttpError(503, "Generation cancelled or timed out")

    def _complete(self, job: _Job) -> None:
        info = {
            "id": f"chatcmpl-{job.request_id}",
            "created": int(time.time()),
            "model": self.app.model_id,
            "object": "chat.completion.chunk" if job.stream else "chat.completion",
        }

        def chunk(delta: dict[str, Any], reason: str | None = None) -> None:
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            self._event(
                {**info, "choices": [choice], **(job.metadata if reason else {})}
            )

        self.app._submit(job)
        started = False
        try:
            if not job.stream:
                content = "".join(self._deltas(job))
                message = {"role": "assistant", "content": content}
                choice = {
                    "index": 0,
                    "message": message,
                    "finish_reason": job.finish_reason,
                }
                self._json(
                    200,
                    {**info, "choices": [choice], "usage": job.usage, **job.metadata},
                )
                return
            # Wait for the worker's prompt validation before committing SSE headers.
            deltas = self._deltas(job)
            first = next(deltas, None)
            self._headers(200)
            started = True
            chunk({"role": "assistant"})
            if first is not None:
                chunk({"content": first})
            for text in deltas:
                chunk({"content": text})
            chunk({}, job.finish_reason)
            if job.include_usage:
                self._event({**info, "choices": [], "usage": job.usage})
            self._event("[DONE]")
        except HttpError as error:
            if not started:
                raise
            self._event(_error_payload(error))
        finally:
            if not job.done.is_set():
                self.app._cancel(job)

    def _route(self) -> None:
        app = self.app
        allowed = None
        if app.config.allow_remote:
            # A wildcard listen address is not a wildcard Host policy.
            allowed = {app.host, canonical_host(self.connection.getsockname()[0])}
        check_loopback_request_origin(
            self.headers,
            app.host,
            app.port,
            allowed_hosts=allowed,
            bearer_token=app._key,
        )
        path = self.path.partition("?")[0]
        if self.command == "GET" and path == "/health":
            with app._condition:
                status, depth = app._status, len(app._pending)
            self._json(
                200 if status == "ready" else 503,
                {"status": status, "queue_depth": depth},
            )
        elif self.command == "GET" and path == "/v1/models":
            model = {
                "id": app.model_id,
                "object": "model",
                "created": app.created,
                "owned_by": "heathen",
            }
            self._json(200, {"object": "list", "data": [model]})
        elif self.command == "POST" and path == "/v1/chat/completions":
            if self.headers.get_content_type() != "application/json":
                raise HttpError(400, "Expected application/json")
            body = read_bounded_json_body(self)
            self._complete(_parse_job(body, self.request_id, app.config, app.model_id))
        else:
            raise HttpError(404, "Endpoint not found")

    def _handle(self) -> None:
        self.request_id = uuid.uuid4().hex
        try:
            try:
                self._route()
            except HttpError as error:
                self._json(error.status, _error_payload(error))
        except OSError:
            self.close_connection = True

    do_GET = do_POST = do_OPTIONS = do_DELETE = do_PUT = do_PATCH = _handle


def launch_server(config: ServeConfig) -> HeathenServer:
    """Start the listener and return once the resident model has warmed up."""
    return HeathenServer(config).start()
