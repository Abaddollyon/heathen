# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Local OpenAI-compatible text chat over stdlib HTTP.

Use temperature=0 (default) for greedy decoding, stream_options.include_usage
for a final usage chunk, and heathen.include_gate_summary for aggregate gate
telemetry. The model, tokenizer and optional stack belong to one worker.
"""

from __future__ import annotations

import gc
import math
import os
import queue
import re
import selectors
import socket
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Self, cast

from ._http import (
    MAX_REQUESTS,
    SOCKET_TIMEOUT_SECONDS,
    BoundedHTTPServer,
    HttpError,
    authority,
    canonical_host,
    check_loopback_request_origin,
    format_sse_event,
    format_url_host,
    is_loopback_host,
    json_text,
    read_bounded_json_body,
)


def _allowed_authority(value: str) -> tuple[str, int | None]:
    if not isinstance(value, str):
        raise TypeError("Expected a host or host:port")
    if value.count(":") > 1 and not value.startswith("["):
        # Unbracketed IPv6 is always a host. Ports require [address]:port.
        return canonical_host(value), None
    return authority(value, None)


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
    allowed_hosts: tuple[str, ...] = ()
    revision: str | None = None
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        canonical_host(self.host)
        if isinstance(self.allowed_hosts, (str, bytes)):
            raise TypeError("allowed_hosts must be a sequence of hosts")
        for value in self.allowed_hosts:
            _allowed_authority(value)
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
        if self.revision is not None:
            if not isinstance(self.revision, str):
                raise TypeError("revision must be a string")
            if (
                not self.revision
                or self.revision != self.revision.strip()
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in self.revision)
                or ".." in self.revision
                or "/" in self.revision
                or "\\" in self.revision
            ):
                raise ValueError(
                    "revision must be a non-empty identifier without leading/trailing "
                    "whitespace, control characters, '..', or path separators"
                )
        if not isinstance(self.trust_remote_code, bool):
            raise TypeError("trust_remote_code must be boolean")


@dataclass(eq=False)
class _Job:
    request_id: str
    messages: list[dict[str, str]]
    limit: int | None
    deadline: float
    stream: bool = False
    temperature: float = 0
    top_p: float = 1
    stop: tuple[str, ...] = ()
    seed: int | None = None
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
            remaining = max(0.0, self.deadline - time.monotonic())
            self.output.put(text, timeout=min(SOCKET_TIMEOUT_SECONDS, remaining))
        except queue.Full:
            self.cancel.set()


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if (
        isinstance(content, list)
        and content
        and all(
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            for part in content
        )
    ):
        return "".join(part["text"] for part in content)
    raise HttpError(400, "Expected text or a nonempty array of text parts")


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
        "stop",
        "seed",
        "user",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "heathen",
    }:
        raise HttpError(400, "Unsupported chat completion field")
    if not isinstance(body.get("model"), str):
        raise HttpError(400, "model is required")
    if body["model"] != model_id:
        raise HttpError(404, "Unknown model")
    raw_messages = body.get("messages")
    if (
        not isinstance(raw_messages, list)
        or not raw_messages
        or len(raw_messages) > 256
    ):
        raise HttpError(400, "Expected 1 to 256 messages")
    messages = []
    for msg in raw_messages:
        if (
            not isinstance(msg, dict)
            or msg.keys() != {"role", "content"}
            or msg["role"] not in ("system", "user", "assistant")
        ):
            raise HttpError(400, "Expected system, user or assistant text messages")
        messages.append({"role": msg["role"], "content": _message_text(msg["content"])})
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise HttpError(400, "Only n=1 is supported")
    limit = body.get("max_completion_tokens")
    if limit is not None and body.get("max_tokens") is not None:
        raise HttpError(400, "Specify one completion limit")
    if limit is None:
        limit = body.get("max_tokens")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise HttpError(400, "Completion limit must be a positive integer")
        limit = min(limit, config.max_tokens)
    stop = body.get("stop")
    if stop is None:
        stop = []
    elif isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise HttpError(400, "Expected nonempty stop strings")
    seed = body.get("seed")
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**64):
        raise HttpError(400, "Expected an integer seed in the PyTorch seed range")
    for penalty in ("presence_penalty", "frequency_penalty"):
        value = body.get(penalty)
        if value is not None and (type(value) not in (int, float) or value != 0):
            raise HttpError(400, f"Only zero {penalty} is supported")
    if body.get("logit_bias") is not None:
        raise HttpError(400, "logit_bias is not supported")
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
        stop=tuple(stop),
        seed=seed,
        temperature=float(temp),
        top_p=float(top_p),
        include_usage=option("stream_options", "include_usage"),
        include_summary=option("heathen", "include_gate_summary"),
    )


def _load_stack(config: ServeConfig) -> Any:
    if not config.gates:
        return None
    from .gate_runtime import GateStack

    paths = [Path(p).expanduser().resolve(strict=True) for p in config.gates]
    return GateStack.load(paths)


def _load_model(config: ServeConfig) -> tuple[Any, Any]:
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from transformers.utils import find_adapter_config_file

    from .model import get_model_class

    expanded = Path(config.model).expanduser()
    model_ref = str(expanded.resolve()) if expanded.exists() else config.model

    adapter_options: dict[str, Any] = {}
    if config.revision is not None:
        adapter_options["revision"] = config.revision
    if find_adapter_config_file(model_ref, **adapter_options) is not None:
        raise ValueError(
            "Serve a plain base model and pass gate directories with --gate"
        )
    quant = config.quantization
    if quant == "auto" and torch.cuda.is_available():
        from .studio_ui import inspect_model

        quant = inspect_model(model_ref)["recommended_quantization"]
    options: dict[str, Any] = {"dtype": "auto", "device_map": "auto"}
    if config.revision is not None:
        options["revision"] = config.revision
    if quant == "bnb_4bit":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    tokenizer_options: dict[str, Any] = {"trust_remote_code": config.trust_remote_code}
    if config.revision is not None:
        tokenizer_options["revision"] = config.revision
    tokenizer = AutoTokenizer.from_pretrained(model_ref, **tokenizer_options)
    model_cls = get_model_class(
        model_ref,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    model = model_cls.from_pretrained(
        model_ref, trust_remote_code=config.trust_remote_code, **options
    )
    if getattr(model, "_hf_peft_config_loaded", False):
        raise ValueError("Cannot serve an active PEFT adapter")
    return model, tokenizer


def _fallback_phase_markers(stack: Any, tokenizer: Any) -> dict[str, list[int]]:
    # The attached plan resolves marker metadata across the full stack.
    if getattr(stack, "has_phase_markers", False):
        return {}
    for controller in getattr(stack, "_controllers", {}).values():
        if controller.metadata.get("phase_open_ids") or controller.metadata.get(
            "phase_close_ids"
        ):
            return {}

    added = getattr(tokenizer, "get_added_vocab", dict)()
    special = set(getattr(tokenizer, "all_special_ids", ()))
    markers = {}
    for name, tag in (("phase_open_ids", "<think>"), ("phase_close_ids", "</think>")):
        ids = tokenizer.encode(tag, add_special_tokens=False)
        if (
            not ids
            or len(ids) != 1
            or ids[0] == getattr(tokenizer, "unk_token_id", None)
            or (added.get(tag) != ids[0] and ids[0] not in special)
        ):
            return {}
        markers[name] = ids
    if markers["phase_open_ids"] == markers["phase_close_ids"]:
        return {}
    return markers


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
        text_config = getattr(self.model.config, "text_config", None)
        max_position_embeddings = getattr(
            self.model.config, "max_position_embeddings", None
        ) or getattr(text_config, "max_position_embeddings", None)
        self.context = min(
            n
            for n in (
                config.max_prompt_tokens + config.max_tokens,
                max_position_embeddings,
                getattr(self.tokenizer, "model_max_length", None),
            )
            if isinstance(n, int) and n > 0
        )
        self.phase: dict[str, list[int]] = {}
        if self.stack is not None:
            self.stack.attach(self.model)
            try:
                self.phase = _fallback_phase_markers(self.stack, self.tokenizer)
            except BaseException:
                self.stack.detach()
                raise

    def close(self) -> None:
        if self.stack is not None:
            self.stack.detach()

    def generate(self, job: _Job) -> None:
        import torch
        from transformers import (
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        from .harvest import (
            ConversationPrompt,
            ConversationRole,
            ConversationTurn,
            format_conversation_messages,
        )

        conversation = ConversationPrompt(
            [
                ConversationTurn(cast(ConversationRole, m["role"]), m["content"])
                for m in job.messages
            ]
        )
        try:
            messages = format_conversation_messages(
                conversation, supports_system_role=self.supports_system_role
            )
            if getattr(self.tokenizer, "chat_template", None) is not None:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            else:
                text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            if self.settings.response_prefix:
                text += self.settings.response_prefix
            inputs = self.tokenizer(
                [text], return_tensors="pt", return_token_type_ids=False
            )
        except torch.cuda.OutOfMemoryError:
            raise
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

        tokenizer = self.tokenizer
        decode_options = {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        hold = max((len(s) - 1 for s in job.stop), default=0)

        class Streamer(TextIteratorStreamer):
            pending = ""
            stopped = False

            def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
                if self.stopped:
                    return
                if not job.stop:
                    job.emit(text)
                    return
                # Never publish a partial stop sequence across SSE chunks.
                text = self.pending + text
                match = min(
                    (i for s in job.stop if (i := text.find(s)) >= 0), default=-1
                )
                if match >= 0:
                    self.stopped = True
                    job.emit(text[:match])
                elif hold and not stream_end:
                    self.pending = text[-hold:]
                    job.emit(text[:-hold])
                else:
                    job.emit(text)

        class Stop(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                if job.cancelled() or streamer.stopped:
                    return True
                if not job.stop:
                    return False
                # Transformers may check criteria before streaming the current
                # token, and TextStreamer buffers unfinished words until end().
                decoded = tokenizer.decode(input_ids[0, length:], **decode_options)
                return any(s in decoded for s in job.stop)

        streamer = Streamer(
            self.tokenizer,
            skip_prompt=True,
            **decode_options,
        )
        options: dict[str, Any] = {"do_sample": job.temperature > 0}
        if job.temperature:
            options.update(temperature=job.temperature, top_p=job.top_p, top_k=0)
        stack = self.stack
        request = (
            stack.request(
                request_id=job.request_id,
                prompt_lengths=[length],
                tokenizer=self.tokenizer,
                **self.phase,
            )
            if stack is not None
            else nullcontext()
        )
        with request as run, torch.random.fork_rng(enabled=job.seed is not None):
            # Transformers samples via torch.multinomial using the default RNG.
            if job.seed is not None:
                torch.manual_seed(job.seed)
            criteria = StoppingCriteriaList([Stop()])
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
            if (
                not streamer.stopped
                and count >= limit
                and int(completion[-1]) not in self.eos
            ):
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
        self._authorities = frozenset(
            _allowed_authority(h) for h in config.allowed_hosts
        )
        expanded_model = Path(config.model).expanduser()
        self.model_id = config.model_id or (
            expanded_model.resolve().name if expanded_model.is_dir() else config.model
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

    @staticmethod
    def _generate(engine: _Inference, job: _Job) -> None:
        import torch

        try:
            engine.generate(job)
            return
        except torch.cuda.OutOfMemoryError:
            job.error = HttpError(503, "Insufficient device memory for this request")
        # Leave the exception handler first so its traceback no longer owns
        # the failed forward's tensors. Drop cycles before releasing cached blocks.
        gc.collect()
        torch.cuda.empty_cache()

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
                            self._generate(engine, job)
                    except HttpError as error:
                        job.error = HttpError(error.status, error.message)
                    except Exception as error:
                        if "CUDA error" in str(error):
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
    _sent_version = False

    def send_response_only(self, code: int, message: str | None = None) -> None:
        if self._sent_version:
            # A half-close probe has already written the HTTP version.
            reason = message if message is not None else self.responses[code][0]
            self.wfile.write(f"{code} {reason}\r\n".encode("latin-1"))
        else:
            super().send_response_only(code, message)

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
        if status != 401:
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
        probed = streaming = False
        with selectors.DefaultSelector() as selector:
            selector.register(self.connection, selectors.EVENT_READ)
            while not job.done.is_set() or not job.output.empty():
                if selector.select(0):
                    if self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
                        raise ConnectionError
                    if not probed and not self.connection.recv(1, socket.MSG_PEEK):
                        # FIN only closes the request direction. A single valid
                        # response write lets a departed peer signal a reset,
                        # even while queued, without committing a status code.
                        probed = True
                        if streaming:
                            self.wfile.write(b":\n\n")
                        else:
                            self.wfile.write(
                                f"{self.protocol_version} ".encode("ascii")
                            )
                            self._sent_version = True
                if job.cancelled():
                    break
                try:
                    text = job.output.get(timeout=0.05)
                except queue.Empty:
                    continue
                if text is None:
                    break
                yield text
                streaming = job.stream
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
            try:
                local = canonical_host(self.connection.getsockname()[0])
            except ValueError as error:
                raise HttpError(403, "Invalid local address") from error
            # The interface scope is local to this machine and often absent
            # from the client's IPv6 literal.
            allowed = {app.host, local, local.partition("%")[0]}
            if app.host in ("0.0.0.0", "::"):
                allowed.add("localhost")
        check_loopback_request_origin(
            self.headers,
            app.host,
            app.port,
            allowed_hosts=allowed,
            extra_authorities=app._authorities,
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
