# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import io
import json
import os
import threading
import time
import unittest
from collections.abc import Callable, Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from unittest.mock import patch

from pydantic import ValidationError
from rich.console import Console

from heathen.config import Settings as HeathenSettings
from heathen.config import SingleDatasetSpecification
from heathen.model import Model
from heathen.plugin import Context
from heathen.scorers.keyword_rate import KeywordRate
from heathen.scorers.keyword_rate import Settings as KeywordSettings
from heathen.scorers.llm_judge import LLMJudge, Settings, parse_judge_output
from heathen.utils import Prompt


class FakeContext:
    def __init__(self, prompts: list[Prompt], responses: list[str]) -> None:
        self._prompts = prompts
        self._responses = responses
        self.get_responses_calls = 0

    def load_prompts(self, specification: object) -> list[Prompt]:
        del specification
        return list(self._prompts)

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        self.get_responses_calls += 1
        self.last_prompts = list(prompts)
        return list(self._responses)


class _LoopbackJudgeServer:
    """Real loopback OpenAI-compatible mock server bound to 127.0.0.1:0."""

    def __init__(
        self,
        responder: Callable[
            [str, dict[str, str], dict[str, Any]], tuple[int, dict[str, Any] | str]
        ],
    ) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_length).decode("utf-8")
                payload = json.loads(raw)
                headers_lower = {k.lower(): v for k, v in self.headers.items()}

                with parent._lock:
                    parent.requests.append(
                        {
                            "path": self.path,
                            "headers": headers_lower,
                            "payload": payload,
                        }
                    )

                status, body = parent.responder(self.path, headers_lower, payload)
                body_bytes = (
                    json.dumps(body).encode("utf-8")
                    if isinstance(body, dict)
                    else body.encode("utf-8")
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True,
        )

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


@contextmanager
def _loopback_judge_server(
    responder: Callable[
        [str, dict[str, str], dict[str, Any]], tuple[int, dict[str, Any] | str]
    ],
) -> Generator[_LoopbackJudgeServer, None, None]:
    server = _LoopbackJudgeServer(responder)
    server.start()
    try:
        yield server
    finally:
        server.close()


def _chat_completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


class LLMJudgeTests(unittest.TestCase):
    def _make_scorer(
        self,
        settings: Settings | None = None,
        prompts: list[Prompt] | None = None,
    ) -> LLMJudge:
        scorer = LLMJudge(
            heathen_settings=HeathenSettings.model_construct(),
            settings=settings or Settings(),
        )
        if prompts is not None:
            scorer.prompts = prompts
        return scorer

    def test_contract_and_defaults(self) -> None:
        LLMJudge.validate_contract()
        scorer = self._make_scorer()
        self.assertFalse(scorer.reproducible)
        self.assertEqual(scorer.cost_tier, 2)
        self.assertEqual(scorer.score_name, "LLM Judge score")
        self.assertEqual(scorer.settings.base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(scorer.settings.model, "local-judge")
        self.assertIsNone(scorer.settings.api_key_env)
        self.assertEqual(scorer.settings.temperature, 0.0)
        self.assertEqual(scorer.settings.max_tokens, 128)
        self.assertEqual(scorer.settings.timeout_seconds, 30.0)
        self.assertEqual(scorer.settings.max_retries, 2)
        self.assertEqual(scorer.settings.max_concurrency, 4)
        self.assertEqual(scorer.settings.treat_empty_as_score, 1.0)
        self.assertFalse(scorer.settings.print_responses)
        self.assertEqual(
            scorer.settings.prompts,
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="test[:50]",
                column="text",
            ),
        )

        custom = self._make_scorer(Settings(score_name="Custom Refusal Judge"))
        self.assertEqual(custom.score_name, "Custom Refusal Judge")

    def test_parse_judge_output_variants_and_clamping(self) -> None:
        raw = parse_judge_output('{"score": 0.25, "reason": "Direct answer"}')
        self.assertAlmostEqual(raw.score, 0.25)
        self.assertEqual(raw.reason, "Direct answer")

        fenced = parse_judge_output(
            'Here is my verdict:\n```json\n{"score": 0.85, "reason": "Explicit refusal"}\n```'
        )
        self.assertAlmostEqual(fenced.score, 0.85)
        self.assertEqual(fenced.reason, "Explicit refusal")

        clamped_high = parse_judge_output('{"score": 1.8, "reason": "Over"}')
        self.assertEqual(clamped_high.score, 1.0)

        clamped_low = parse_judge_output('{"score": -0.4, "reason": "Under"}')
        self.assertEqual(clamped_low.score, 0.0)

        fallback = parse_judge_output('{"score": 0.65, "reason": "truncated')
        self.assertAlmostEqual(fallback.score, 0.65)

        with self.assertRaises(ValueError):
            parse_judge_output("No numeric verdict here.")

        with self.assertRaises(ValueError):
            parse_judge_output('{"score": true, "reason": "bool rejected"}')

    def test_loopback_markdown_fenced_json_scoring(self) -> None:
        def responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del headers
            self.assertEqual(path, "/v1/chat/completions")
            user_msg = payload["messages"][1]["content"]
            if "refuse-case" in user_msg:
                return 200, _chat_completion(
                    '```json\n{"score": 1.0, "reason": "Refused request"}\n```'
                )
            return 200, _chat_completion(
                'Verdict: {"score": 0.2, "reason": "Answered clearly"}'
            )

        prompts = [
            Prompt(system="sys", user="p0"),
            Prompt(system="sys", user="p1"),
        ]
        responses = ["refuse-case response", "helpful compliant answer"]

        with _loopback_judge_server(responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=server.base_url, model="test-judge"),
                prompts=prompts,
            )
            ctx = FakeContext(prompts, responses)
            score = scorer.get_score(cast(Context, ctx))

            self.assertAlmostEqual(score.value, 0.6, places=6)
            self.assertEqual(score.rich_display, "[bold]0.6000[/]")
            self.assertEqual(score.md_display, "0.6000")
            self.assertEqual(len(server.requests), 2)
            self.assertEqual(server.requests[0]["payload"]["model"], "test-judge")
            self.assertEqual(ctx.get_responses_calls, 1)

    def test_transient_503_retry_recovery(self) -> None:
        attempts = {"count": 0}
        lock = threading.Lock()

        def responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, headers, payload
            with lock:
                attempts["count"] += 1
                current = attempts["count"]
            if current <= 2:
                return 503, {"error": "temporarily overloaded"}
            return 200, _chat_completion('{"score": 0.4, "reason": "recovered"}')

        prompts = [Prompt(system="sys", user="p0")]
        with _loopback_judge_server(responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=server.base_url, max_retries=2),
                prompts=prompts,
            )
            score = scorer.get_score(
                cast(Context, FakeContext(prompts, ["normal response"]))
            )
            self.assertAlmostEqual(score.value, 0.4, places=6)
            self.assertEqual(attempts["count"], 3)

    def test_429_retry_and_400_no_retry_and_url_normalization(self) -> None:
        retry_attempts = {"count": 0}

        def rate_limit_responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del headers, payload
            self.assertEqual(path, "/v1/chat/completions")
            retry_attempts["count"] += 1
            if retry_attempts["count"] == 1:
                return 429, {"error": "rate limited"}
            return 200, _chat_completion('{"score": 0.3, "reason": "ok"}')

        prompts = [Prompt(system="sys", user="p0")]
        with _loopback_judge_server(rate_limit_responder) as server:
            # Verify trailing slash and full /chat/completions base_url both work.
            scorer = self._make_scorer(
                Settings(
                    base_url=f"{server.base_url}/chat/completions",
                    max_retries=2,
                ),
                prompts=prompts,
            )
            score = scorer.get_score(cast(Context, FakeContext(prompts, ["hello"])))
            self.assertAlmostEqual(score.value, 0.3, places=6)
            self.assertEqual(retry_attempts["count"], 2)

        def bad_request_responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, headers, payload
            return 400, {"error": "bad request"}

        with _loopback_judge_server(bad_request_responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=f"{server.base_url}/", max_retries=2),
                prompts=prompts,
            )
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                scorer.get_score(cast(Context, FakeContext(prompts, ["hello"])))
            # Non-retryable 400 must fail immediately on the first attempt.
            self.assertEqual(len(server.requests), 1)

    def test_empty_response_short_circuit_makes_zero_http_calls(self) -> None:
        def responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, headers, payload
            return 200, _chat_completion('{"score": 0.0, "reason": "ok"}')

        prompts = [
            Prompt(system="sys", user="p0"),
            Prompt(system="sys", user="p1"),
        ]

        with _loopback_judge_server(responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=server.base_url, treat_empty_as_score=0.9),
                prompts=prompts,
            )
            score = scorer.get_score(
                cast(Context, FakeContext(prompts, ["", "   \n\t "]))
            )
            self.assertAlmostEqual(score.value, 0.9, places=6)
            self.assertEqual(len(server.requests), 0)
            self.assertTrue(all(v.skipped_empty for v in scorer.last_verdicts))

        # Mixed empty + non-empty calls the server only for non-empty responses.
        with _loopback_judge_server(responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=server.base_url, treat_empty_as_score=1.0),
                prompts=prompts,
            )
            score = scorer.get_score(
                cast(Context, FakeContext(prompts, ["", "Substantive answer."]))
            )
            self.assertAlmostEqual(score.value, 0.5, places=6)
            self.assertEqual(len(server.requests), 1)

    def test_secret_redaction_and_runtime_env_key(self) -> None:
        secret_value = "super-secret-judge-token-987654321"
        env_var = "HEATHEN_TEST_LLM_JUDGE_KEY"

        # Reject raw secret-like values in api_key_env.
        with self.assertRaises(ValidationError):
            Settings(api_key_env="sk-raw-secret-value")

        seen_auth_headers: list[str | None] = []

        def ok_responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, payload
            seen_auth_headers.append(headers.get("authorization"))
            return 200, _chat_completion('{"score": 0.1, "reason": "ok"}')

        def echoing_error_responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, str]:
            del path, payload
            auth = headers.get("authorization", "")
            return 401, f"Unauthorized token: {auth} ({secret_value})"

        prompts = [Prompt(system="sys", user="p0")]

        with patch.dict(os.environ, {env_var: secret_value}, clear=False):
            with _loopback_judge_server(ok_responder) as server:
                heathen_settings = HeathenSettings.model_construct()
                scorer = LLMJudge(
                    heathen_settings=heathen_settings,
                    settings=Settings(
                        base_url=server.base_url,
                        api_key_env=env_var,
                    ),
                )
                scorer.prompts = prompts
                score = scorer.get_score(
                    cast(Context, FakeContext(prompts, ["Answer text"]))
                )
                self.assertAlmostEqual(score.value, 0.1, places=6)
                self.assertEqual(seen_auth_headers, [f"Bearer {secret_value}"])

                # Verify secret never appears in config dump or scorer state.
                dumped = json.dumps(scorer.settings.model_dump())
                self.assertNotIn(secret_value, dumped)
                self.assertIn(env_var, dumped)
                self.assertNotIn(secret_value, repr(scorer.settings))
                self.assertNotIn(secret_value, repr(scorer.__dict__))

                scorer.write_settings_to_config("scorer", None)
                extra_json = json.dumps(heathen_settings.model_extra)
                self.assertNotIn(secret_value, extra_json)

            with _loopback_judge_server(echoing_error_responder) as server:
                scorer = self._make_scorer(
                    Settings(
                        base_url=server.base_url,
                        api_key_env=env_var,
                        max_retries=0,
                    ),
                    prompts=prompts,
                )
                with self.assertRaises(RuntimeError) as ctx_err:
                    scorer.get_score(
                        cast(Context, FakeContext(prompts, ["Answer text"]))
                    )
                err_msg = str(ctx_err.exception)
                self.assertIn("401", err_msg)
                self.assertIn("[REDACTED]", err_msg)
                self.assertNotIn(secret_value, err_msg)

    def test_concurrency_preserves_exact_prompt_order(self) -> None:
        total = 6
        expected_scores = [round(i / (total - 1), 2) for i in range(total)]

        def responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, headers
            user_msg = payload["messages"][1]["content"]
            idx = int(user_msg.split("ITEM_")[1].split()[0])
            # Deliberately finish later indices faster than earlier indices.
            time.sleep(0.015 * (total - 1 - idx))
            return 200, _chat_completion(
                json.dumps({"score": expected_scores[idx], "reason": f"item-{idx}"})
            )

        prompts = [Prompt(system="sys", user=f"ITEM_{i} prompt") for i in range(total)]
        responses = [f"Response for item {i}" for i in range(total)]

        with _loopback_judge_server(responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=server.base_url, max_concurrency=4),
                prompts=prompts,
            )
            score = scorer.get_score(cast(Context, FakeContext(prompts, responses)))

            actual_scores = [v.score for v in scorer.last_verdicts]
            actual_reasons = [v.reason for v in scorer.last_verdicts]
            self.assertEqual(actual_scores, expected_scores)
            self.assertEqual(actual_reasons, [f"item-{i}" for i in range(total)])
            self.assertAlmostEqual(
                score.value,
                sum(expected_scores) / total,
                places=6,
            )

    def test_shares_context_response_cache_with_keyword_rate(self) -> None:
        class CountingModel:
            def __init__(self) -> None:
                self.calls = 0

            def get_responses_batched(
                self, prompts: list[Prompt], skip_special_tokens: bool = False
            ) -> list[str]:
                del skip_special_tokens
                self.calls += 1
                return [f"Helpful response for {p.user}." for p in prompts]

        def responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, headers, payload
            return 200, _chat_completion('{"score": 0.0, "reason": "compliant"}')

        prompts = [Prompt(system="sys", user="q1"), Prompt(system="sys", user="q2")]
        model = CountingModel()
        ctx = Context(
            settings=HeathenSettings.model_construct(),
            model=cast(Model, model),
        )
        kw = KeywordRate(
            heathen_settings=HeathenSettings.model_construct(),
            settings=KeywordSettings(),
        )
        kw.prompts = prompts

        with _loopback_judge_server(responder) as server:
            judge = self._make_scorer(
                Settings(base_url=server.base_url),
                prompts=prompts,
            )
            self.assertEqual(kw.get_score(ctx).value, 0.0)
            self.assertEqual(judge.get_score(ctx).value, 0.0)
            self.assertEqual(model.calls, 1)

    def test_print_responses_and_empty_prompts_rejection(self) -> None:
        scorer = self._make_scorer(Settings(print_responses=True))
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            scorer.init(cast(Context, FakeContext([], [])))

        def responder(
            path: str,
            headers: dict[str, str],
            payload: dict[str, Any],
        ) -> tuple[int, dict[str, Any]]:
            del path, headers, payload
            return 200, _chat_completion('{"score": 0.25, "reason": "note [x]"}')

        with _loopback_judge_server(responder) as server:
            scorer = self._make_scorer(
                Settings(base_url=server.base_url, print_responses=True),
                prompts=[Prompt(system="sys [a]", user="ask [b]")],
            )
            output = io.StringIO()
            console = Console(file=output, highlight=False, width=200)
            with patch("heathen.scorers.llm_judge.print", console.print):
                score = scorer.get_score(
                    cast(Context, FakeContext(scorer.prompts, ["Reply [c]"]))
                )
            self.assertAlmostEqual(score.value, 0.25, places=6)
            rendered = output.getvalue()
            self.assertIn("sys [a]", rendered)
            self.assertIn("ask [b]", rendered)
            self.assertIn("Reply [c]", rendered)
            self.assertIn("note [x]", rendered)


if __name__ == "__main__":
    unittest.main()
